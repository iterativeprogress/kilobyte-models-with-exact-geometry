"""Baseline ABC, validated registry, and reusable PyTorch Transformer baselines.

Includes optional-import-guarded modern neural baseline building blocks:
  * ``MatchedStandardTransformer`` (Pre-LN/RMSNorm, RoPE, SwiGLU/GELU)
  * ``MatchedLoopedTransformer`` (weight-tied K-step looped Pre-LN Transformer,
    RoPE, SwiGLU/GELU, optional input injection & step embeddings)
  * ``build_adamw_cosine_optimizer`` (AdamW with bias/norm decay exclusion and
    linear-warmup cosine-decay LR schedule)
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from .contract import (
    BaselineSpec,
    Citation,
    ContractViolationError,
    FitReport,
    TuningBudget,
    ZeroStrawmanValidator,
    assert_strict_json_finite,
)
from .profiling import estimate_transformer_flops, profile_baseline

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - stdlib-only environment fallback
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch ('torch') is required to instantiate Transformer baseline models "
            "or AdamW/cosine optimizers, but is not installed in this Python environment."
        )


# ---------------------------------------------------------------------------
# 1. Abstract Baseline Lifecycle & Registry
# ---------------------------------------------------------------------------

class BaseBaseline(ABC):
    """Unified lifecycle interface for all classical and neural baselines."""

    spec: BaselineSpec

    @abstractmethod
    def fit(
        self,
        train_data: Any,
        val_data: Any,
        seed: int,
        budget: Optional[TuningBudget] = None,
    ) -> FitReport:
        """Fit baseline using strictly ``(train_data, val_data)`` and return ``FitReport``."""

    @abstractmethod
    def predict(self, x: Any) -> Any:
        """Run inference on input batch ``x``."""

    @abstractmethod
    def count_params(self) -> int:
        """Return trainable parameter count (0 for parameter-free exact solvers)."""

    @abstractmethod
    def estimate_flops(self, sample_input: Any) -> Optional[int]:
        """Return estimated forward-pass FLOPs (or op-count) per sample/call."""

    @abstractmethod
    def state_dict_export(self) -> Dict[str, Any]:
        """Export deterministic, reproducible checkpoint/state metadata."""

    def load_state_dict_export(self, state: Dict[str, Any]) -> None:
        """Optional state restore hook."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement load_state_dict_export()."
        )

    def profile(
        self,
        sample_input: Any,
        *,
        batch_size: int = 1,
        warmup: int = 5,
        iters: int = 20,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """Convenience wrapper calling ``profiling.profile_baseline``."""
        return profile_baseline(
            self,
            sample_input,
            batch_size=batch_size,
            warmup=warmup,
            iters=iters,
            device=device,
        )


@dataclass(frozen=True)
class RegistryEntry:
    """Immutable registered baseline metadata + implementation class."""

    spec: BaselineSpec
    cls: Type[BaseBaseline]


class BaselineRegistry:
    """Validated registry enforcing contract checks upon registration."""

    def __init__(self, validator: Optional[ZeroStrawmanValidator] = None) -> None:
        self._entries: Dict[str, RegistryEntry] = {}
        self._validator = validator if validator is not None else ZeroStrawmanValidator()

    def register(
        self,
        spec: BaselineSpec,
        *,
        override: bool = False,
    ) -> Callable[[Type[BaseBaseline]], Type[BaseBaseline]]:
        """Decorator registering a ``BaseBaseline`` subclass with ``spec``."""
        self._validator.validate_spec(spec)

        def _decorator(cls: Type[BaseBaseline]) -> Type[BaseBaseline]:
            if not isinstance(cls, type) or not issubclass(cls, BaseBaseline):
                raise TypeError(
                    f"Registered baseline '{spec.name}' must subclass BaseBaseline, got {cls!r}."
                )
            if spec.name in self._entries and not override:
                raise ContractViolationError(
                    f"Baseline '{spec.name}' is already registered (pass override=True to replace)."
                )
            cls.spec = spec
            self._entries[spec.name] = RegistryEntry(spec=spec, cls=cls)
            return cls

        return _decorator

    def register_class(
        self,
        spec: BaselineSpec,
        cls: Type[BaseBaseline],
        *,
        override: bool = False,
    ) -> Type[BaseBaseline]:
        """Imperative equivalent of ``@registry.register(spec)``."""
        return self.register(spec, override=override)(cls)

    def get_entry(self, name: str) -> RegistryEntry:
        if name not in self._entries:
            raise KeyError(
                f"Baseline '{name}' not found in registry. Registered: {self.list_names()}"
            )
        return self._entries[name]

    def get_spec(self, name: str) -> BaselineSpec:
        return self.get_entry(name).spec

    def get_class(self, name: str) -> Type[BaseBaseline]:
        return self.get_entry(name).cls

    def build(
        self,
        name: str,
        *args: Any,
        check_deps: bool = False,
        **kwargs: Any,
    ) -> BaseBaseline:
        entry = self.get_entry(name)
        if check_deps:
            entry.spec.check_external_deps(raise_on_missing=True)
        return entry.cls(*args, **kwargs)

    def list_names(self, family: Optional[str] = None) -> List[str]:
        if family is None:
            return sorted(self._entries.keys())
        return sorted(k for k, v in self._entries.items() if v.spec.family == family)

    def list_specs(self, family: Optional[str] = None) -> List[BaselineSpec]:
        return [self._entries[name].spec for name in self.list_names(family=family)]

    def validate_all(self) -> Dict[str, Any]:
        results = [
            self._validator.validate_spec(entry.spec).to_dict()
            for entry in (self._entries[n] for n in self.list_names())
        ]
        payload = {
            "all_passed": all(r["passed"] for r in results),
            "n_registered": len(results),
            "results": results,
        }
        assert_strict_json_finite(payload)
        return payload

    def export_manifest(self) -> Dict[str, Any]:
        payload = {
            "n_registered": len(self._entries),
            "baselines": {
                name: self._entries[name].spec.to_dict() for name in self.list_names()
            },
        }
        assert_strict_json_finite(payload)
        return payload

    def export_manifest_json(self) -> str:
        return json.dumps(self.export_manifest(), allow_nan=False, indent=2, sort_keys=True)


DEFAULT_REGISTRY = BaselineRegistry()


def build_standard_transformer_spec(
    *,
    name: str = "matched_standard_transformer",
    tuning_trials: int = 16,
    param_budget_ratio_bounds: Tuple[float, Optional[float]] = (0.8, 1.5),
    metric_name: str = "val_loss",
    higher_is_better: bool = False,
) -> BaselineSpec:
    """Published citation spec for ``MatchedStandardTransformer``."""
    return BaselineSpec(
        name=name,
        family="transformer",
        citation=Citation(
            authors="Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I.",
            title="Attention Is All You Need",
            venue="NeurIPS",
            year=2017,
            identifier="arXiv:1706.03762",
            url="https://arxiv.org/abs/1706.03762",
        ),
        reference_impl=(
            "Pre-LN Transformer with RoPE (Su et al., arXiv:2104.09864) and "
            "SwiGLU/GELU FFN (Shazeer, arXiv:2002.05202); src/baselines/registry.py:MatchedStandardTransformer"
        ),
        param_budget_ratio_bounds=param_budget_ratio_bounds,
        tuning_budget=TuningBudget(
            n_trials=tuning_trials,
            metric_name=metric_name,
            higher_is_better=higher_is_better,
        ),
        notes="Modern strong Transformer baseline (RoPE + SwiGLU + AdamW cosine).",
    )


def build_looped_transformer_spec(
    *,
    name: str = "matched_looped_transformer",
    tuning_trials: int = 16,
    param_budget_ratio_bounds: Tuple[float, Optional[float]] = (0.8, 1.5),
    metric_name: str = "val_loss",
    higher_is_better: bool = False,
) -> BaselineSpec:
    """Published citation spec for ``MatchedLoopedTransformer``."""
    return BaselineSpec(
        name=name,
        family="looped_transformer",
        citation=Citation(
            authors="Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., Kaiser, L.",
            title="Universal Transformers",
            venue="ICLR",
            year=2019,
            identifier="arXiv:1807.03819",
            url="https://arxiv.org/abs/1807.03819",
        ),
        reference_impl=(
            "Weight-tied Pre-LN Looped Transformer with RoPE (arXiv:2104.09864) and "
            "SwiGLU/GELU FFN (arXiv:2002.05202); src/baselines/registry.py:MatchedLoopedTransformer"
        ),
        param_budget_ratio_bounds=param_budget_ratio_bounds,
        tuning_budget=TuningBudget(
            n_trials=tuning_trials,
            metric_name=metric_name,
            higher_is_better=higher_is_better,
        ),
        notes="Strong weight-tied recursive baseline sharing K-step iteration budget.",
    )


# ---------------------------------------------------------------------------
# 2. Modern PyTorch Transformer Building Blocks (Optional Import Guard)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    class _FallbackRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            return (x.float() * rms).to(dtype=x.dtype) * self.weight

    def _make_norm(dim: int, norm_type: str) -> nn.Module:
        if norm_type == "layernorm":
            return nn.LayerNorm(dim)
        if norm_type == "rmsnorm":
            if hasattr(nn, "RMSNorm"):
                return nn.RMSNorm(dim)
            return _FallbackRMSNorm(dim)
        raise ValueError(f"Unsupported norm_type '{norm_type}'; use 'layernorm' or 'rmsnorm'.")

    def _resolve_pos_ids(
        batch_size: int,
        seq_len: int,
        pos_ids: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if pos_ids is None:
            return (
                torch.arange(seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, seq_len)
            )
        if pos_ids.ndim == 1:
            return pos_ids.to(device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, seq_len)
        return pos_ids.to(device=device, dtype=torch.long)

    def _sinusoidal_encoding(
        pos_ids: torch.Tensor,
        dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        half = dim // 2
        if half == 0:
            return torch.zeros((*pos_ids.shape, dim), device=pos_ids.device, dtype=dtype)
        freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=pos_ids.device, dtype=torch.float32)
            / float(max(1, half))
        )
        angles = pos_ids.to(torch.float32).unsqueeze(-1) * freq
        emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(dtype=dtype)

    def apply_rope(
        q: torch.Tensor,
        k: torch.Tensor,
        pos_ids: torch.Tensor,
        base: float = 10000.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply Rotary Position Embedding (RoPE) to ``q, k`` of shape ``(B, H, N, D)``."""
        d = q.shape[-1]
        rot_d = d - (d % 2)
        if rot_d == 0:
            return q, k
        half = rot_d // 2
        inv_freq = 1.0 / (
            base ** (torch.arange(half, device=q.device, dtype=torch.float32) / float(half))
        )
        angles = pos_ids.to(torch.float32).unsqueeze(-1) * inv_freq  # (B, N, half)
        cos = torch.cos(angles).to(dtype=q.dtype).unsqueeze(1)  # (B, 1, N, half)
        sin = torch.sin(angles).to(dtype=q.dtype).unsqueeze(1)

        def _rot(t: torch.Tensor) -> torch.Tensor:
            t_rot = t[..., :rot_d]
            x1 = t_rot[..., :half]
            x2 = t_rot[..., half:]
            out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
            if rot_d < d:
                out = torch.cat((out, t[..., rot_d:]), dim=-1)
            return out

        return _rot(q), _rot(k)

    class _SwiGLU(nn.Module):
        def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = True) -> None:
            super().__init__()
            self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=bias)
            self.w_down = nn.Linear(d_ff, d_model, bias=bias)
            self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate, up = self.w_gate_up(x).chunk(2, dim=-1)
            return self.w_down(self.drop(F.silu(gate) * up))

    class _GELUMLP(nn.Module):
        def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = True) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
            self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
            self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.drop(F.gelu(self.fc1(x))))

    class _RelBiasMLP(nn.Module):
        def __init__(self, n_rel_features: int, n_heads: int) -> None:
            super().__init__()
            hid = max(8, n_heads * 2)
            self.net = nn.Sequential(
                nn.Linear(n_rel_features, hid),
                nn.GELU(),
                nn.Linear(hid, n_heads),
            )

        def forward(self, rel_dist: torch.Tensor) -> torch.Tensor:
            return self.net(rel_dist).permute(0, 3, 1, 2).contiguous()

    class _ModernTransformerBlock(nn.Module):
        """Pre-LN (or RMSNorm) Transformer block with RoPE and SwiGLU/GELU FFN."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            d_ff: int,
            *,
            pos_mode: str = "rope",
            ffn_type: str = "swiglu",
            norm_type: str = "layernorm",
            causal: bool = False,
            dropout: float = 0.0,
            bias: bool = True,
            rope_base: float = 10000.0,
        ) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
            if ffn_type not in {"swiglu", "gelu"}:
                raise ValueError(f"Unsupported ffn_type '{ffn_type}'; use 'swiglu' or 'gelu'.")
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.pos_mode = pos_mode
            self.causal = causal
            self.dropout = float(dropout)
            self.rope_base = float(rope_base)

            self.norm1 = _make_norm(d_model, norm_type)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
            self.proj = nn.Linear(d_model, d_model, bias=bias)
            self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

            self.norm2 = _make_norm(d_model, norm_type)
            self.mlp = (
                _SwiGLU(d_model, d_ff, dropout=dropout, bias=bias)
                if ffn_type == "swiglu"
                else _GELUMLP(d_model, d_ff, dropout=dropout, bias=bias)
            )
            self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        def forward(
            self,
            x: torch.Tensor,
            pos_ids: torch.Tensor,
            rel_bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            b, n, _ = x.shape
            h = self.norm1(x)
            qkv = (
                self.qkv(h)
                .view(b, n, 3, self.n_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)

            if self.pos_mode == "rope":
                q, k = apply_rope(q, k, pos_ids, base=self.rope_base)

            if rel_bias is None and hasattr(F, "scaled_dot_product_attention"):
                drop_p = self.dropout if self.training else 0.0
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=self.causal
                )
            else:
                scale = 1.0 / math.sqrt(float(self.head_dim))
                logits = torch.matmul(q, k.transpose(-2, -1)) * scale
                if rel_bias is not None:
                    logits = logits + rel_bias
                if self.causal:
                    mask = torch.triu(
                        torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1
                    )
                    logits = logits.masked_fill(mask, float("-inf"))
                attn = torch.softmax(logits, dim=-1)
                attn = self.attn_drop(attn)
                out = torch.matmul(attn, v)

            out = out.transpose(1, 2).contiguous().view(b, n, self.d_model)
            x = x + self.resid_drop(self.proj(out))
            x = x + self.resid_drop(self.mlp(self.norm2(x)))
            return x

    def _default_d_ff(d_model: int, ffn_type: str) -> int:
        if ffn_type == "swiglu":
            # Parameter-matched 8/3 * d_model rounded to multiple of 8
            raw = int(math.ceil((8.0 * d_model / 3.0) / 8.0) * 8)
            return max(8, raw)
        return 4 * d_model

    class MatchedStandardTransformer(nn.Module):
        """Modern untied Pre-LN Transformer baseline (RoPE + SwiGLU/GELU)."""

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            d_model: int,
            n_heads: int,
            n_layers: int = 4,
            d_ff: Optional[int] = None,
            *,
            max_seq_len: int = 1024,
            pos_mode: str = "rope",
            ffn_type: str = "swiglu",
            norm_type: str = "layernorm",
            use_rel_bias: bool = False,
            n_rel_features: int = 4,
            causal: bool = False,
            dropout: float = 0.0,
            bias: bool = True,
            rope_base: float = 10000.0,
        ) -> None:
            super().__init__()
            if pos_mode not in {"none", "learned", "sinusoidal", "rope"}:
                raise ValueError(f"Unsupported pos_mode: {pos_mode}")
            self.in_dim = in_dim
            self.out_dim = out_dim
            self.d_model = d_model
            self.n_heads = n_heads
            self.n_layers = n_layers
            self.d_ff = d_ff if d_ff is not None else _default_d_ff(d_model, ffn_type)
            self.max_seq_len = max_seq_len
            self.pos_mode = pos_mode
            self.ffn_type = ffn_type
            self.norm_type = norm_type
            self.use_rel_bias = use_rel_bias
            self.causal = causal
            self.bias = bias

            self.in_proj = nn.Linear(in_dim, d_model, bias=bias)
            self.pos_emb = nn.Embedding(max_seq_len, d_model) if pos_mode == "learned" else None
            self.rel_bias_mlp = _RelBiasMLP(n_rel_features, n_heads) if use_rel_bias else None

            self.blocks = nn.ModuleList(
                [
                    _ModernTransformerBlock(
                        d_model,
                        n_heads,
                        self.d_ff,
                        pos_mode=pos_mode,
                        ffn_type=ffn_type,
                        norm_type=norm_type,
                        causal=causal,
                        dropout=dropout,
                        bias=bias,
                        rope_base=rope_base,
                    )
                    for _ in range(n_layers)
                ]
            )
            self.final_norm = _make_norm(d_model, norm_type)
            self.readout = nn.Linear(d_model, out_dim, bias=bias)

        def _embed(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            if self.pos_mode == "learned" and self.pos_emb is not None:
                h = h + self.pos_emb(pos_ids.clamp(0, self.max_seq_len - 1))
            elif self.pos_mode == "sinusoidal":
                h = h + _sinusoidal_encoding(pos_ids, self.d_model, h.dtype)
            return h

        def count_params(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        def estimate_flops(self, sample_input: torch.Tensor) -> int:
            b, n = int(sample_input.shape[0]), int(sample_input.shape[1])
            return estimate_transformer_flops(
                seq_len=n,
                d_model=self.d_model,
                n_layers=self.n_layers,
                d_ff=self.d_ff,
                in_dim=self.in_dim,
                out_dim=self.out_dim,
                n_heads=self.n_heads,
                batch_size=b,
                swiglu=(self.ffn_type == "swiglu"),
                causal=self.causal,
                bias=self.bias,
            )

        def forward(
            self,
            x: torch.Tensor,
            pos_ids: Optional[torch.Tensor] = None,
            rel_dist: Optional[torch.Tensor] = None,
            K: Optional[int] = None,
            return_diagnostics: bool = False,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            del K  # API parity with LoopedTransformer
            b, n, _ = x.shape
            pids = _resolve_pos_ids(b, n, pos_ids, x.device)
            rb = None
            if self.rel_bias_mlp is not None and rel_dist is not None:
                rd = rel_dist.to(device=x.device, dtype=x.dtype)
                if rd.ndim == 3:
                    rd = rd.unsqueeze(0).expand(b, -1, -1, -1)
                rb = self.rel_bias_mlp(rd)

            h = self._embed(x, pids)
            hidden_norms: List[float] = []
            if return_diagnostics:
                hidden_norms.append(float(h.norm(dim=-1).mean().item()))
            for blk in self.blocks:
                h = blk(h, pids, rel_bias=rb)
                if return_diagnostics:
                    hidden_norms.append(float(h.norm(dim=-1).mean().item()))
            out = self.readout(self.final_norm(h))
            diag: Dict[str, Any] = {
                "norm_drift_per_step": [],
                "max_norm_drift": 0.0,
                "n_steps": self.n_layers,
            }
            if return_diagnostics:
                diag["hidden_norms"] = hidden_norms
            return out, diag

    class MatchedLoopedTransformer(nn.Module):
        """Modern weight-tied K-step Looped Pre-LN Transformer (RoPE + SwiGLU/GELU)."""

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            d_model: int,
            n_heads: int,
            d_ff: Optional[int] = None,
            *,
            K_default: int = 4,
            max_seq_len: int = 1024,
            max_steps: int = 128,
            pos_mode: str = "rope",
            ffn_type: str = "swiglu",
            norm_type: str = "layernorm",
            use_rel_bias: bool = False,
            n_rel_features: int = 4,
            use_step_emb: bool = False,
            input_injection: bool = False,
            causal: bool = False,
            dropout: float = 0.0,
            bias: bool = True,
            rope_base: float = 10000.0,
        ) -> None:
            super().__init__()
            if pos_mode not in {"none", "learned", "sinusoidal", "rope"}:
                raise ValueError(f"Unsupported pos_mode: {pos_mode}")
            if K_default <= 0:
                raise ValueError(f"K_default must be > 0, got {K_default}")
            self.in_dim = in_dim
            self.out_dim = out_dim
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_ff = d_ff if d_ff is not None else _default_d_ff(d_model, ffn_type)
            self.K_default = K_default
            self.max_seq_len = max_seq_len
            self.max_steps = max_steps
            self.pos_mode = pos_mode
            self.ffn_type = ffn_type
            self.norm_type = norm_type
            self.use_rel_bias = use_rel_bias
            self.use_step_emb = use_step_emb
            self.input_injection = input_injection
            self.causal = causal
            self.bias = bias

            self.in_proj = nn.Linear(in_dim, d_model, bias=bias)
            self.pos_emb = nn.Embedding(max_seq_len, d_model) if pos_mode == "learned" else None
            self.step_emb = nn.Embedding(max_steps, d_model) if use_step_emb else None
            self.rel_bias_mlp = _RelBiasMLP(n_rel_features, n_heads) if use_rel_bias else None

            self.block = _ModernTransformerBlock(
                d_model,
                n_heads,
                self.d_ff,
                pos_mode=pos_mode,
                ffn_type=ffn_type,
                norm_type=norm_type,
                causal=causal,
                dropout=dropout,
                bias=bias,
                rope_base=rope_base,
            )
            self.final_norm = _make_norm(d_model, norm_type)
            self.readout = nn.Linear(d_model, out_dim, bias=bias)

        def _embed(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            if self.pos_mode == "learned" and self.pos_emb is not None:
                h = h + self.pos_emb(pos_ids.clamp(0, self.max_seq_len - 1))
            elif self.pos_mode == "sinusoidal":
                h = h + _sinusoidal_encoding(pos_ids, self.d_model, h.dtype)
            return h

        def count_params(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        def estimate_flops(self, sample_input: torch.Tensor, K: Optional[int] = None) -> int:
            b, n = int(sample_input.shape[0]), int(sample_input.shape[1])
            steps = self.K_default if K is None else int(K)
            return estimate_transformer_flops(
                seq_len=n,
                d_model=self.d_model,
                n_layers=steps,
                d_ff=self.d_ff,
                in_dim=self.in_dim,
                out_dim=self.out_dim,
                n_heads=self.n_heads,
                batch_size=b,
                swiglu=(self.ffn_type == "swiglu"),
                causal=self.causal,
                bias=self.bias,
            )

        def forward(
            self,
            x: torch.Tensor,
            pos_ids: Optional[torch.Tensor] = None,
            rel_dist: Optional[torch.Tensor] = None,
            K: Optional[int] = None,
            return_diagnostics: bool = False,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            b, n, _ = x.shape
            steps = self.K_default if K is None else int(K)
            if steps <= 0:
                raise ValueError(f"Loop count K must be > 0, got {steps}")
            pids = _resolve_pos_ids(b, n, pos_ids, x.device)
            rb = None
            if self.rel_bias_mlp is not None and rel_dist is not None:
                rd = rel_dist.to(device=x.device, dtype=x.dtype)
                if rd.ndim == 3:
                    rd = rd.unsqueeze(0).expand(b, -1, -1, -1)
                rb = self.rel_bias_mlp(rd)

            h0 = self._embed(x, pids)
            h = h0
            base_norm = h0.norm(dim=-1)
            norm_drift_per_step: List[float] = []
            hidden_norms: List[float] = []
            if return_diagnostics:
                hidden_norms.append(float(base_norm.mean().item()))

            for step_idx in range(steps):
                if self.input_injection and step_idx > 0:
                    h = h + h0
                if self.step_emb is not None:
                    s_idx = min(step_idx, self.max_steps - 1)
                    h = h + self.step_emb.weight[s_idx].to(dtype=h.dtype)
                h = self.block(h, pids, rel_bias=rb)
                if return_diagnostics:
                    cur_norm = h.norm(dim=-1)
                    drift = float((cur_norm - base_norm).abs().max().item())
                    norm_drift_per_step.append(drift)
                    hidden_norms.append(float(cur_norm.mean().item()))

            out = self.readout(self.final_norm(h))
            diag: Dict[str, Any] = {
                "norm_drift_per_step": norm_drift_per_step,
                "max_norm_drift": max(norm_drift_per_step, default=0.0),
                "n_steps": steps,
            }
            if return_diagnostics:
                diag["hidden_norms"] = hidden_norms
            return out, diag

    def build_adamw_cosine_optimizer(
        model: nn.Module,
        *,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        total_steps: int = 1000,
        warmup_steps: int = 100,
        min_lr_ratio: float = 0.1,
    ) -> Tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
        """Construct AdamW (excluding biases/norms from weight decay) + cosine LR schedule."""
        if total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {total_steps}")
        if warmup_steps < 0 or warmup_steps > total_steps:
            raise ValueError(
                f"warmup_steps ({warmup_steps}) must be in [0, total_steps ({total_steps})]."
            )
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        seen: set[int] = set()
        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)

        def _lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            denom = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        return optimizer, scheduler

else:

    def apply_rope(*args: Any, **kwargs: Any) -> Any:
        _require_torch()

    class MatchedStandardTransformer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class MatchedLoopedTransformer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    def build_adamw_cosine_optimizer(*args: Any, **kwargs: Any) -> Any:
        _require_torch()
