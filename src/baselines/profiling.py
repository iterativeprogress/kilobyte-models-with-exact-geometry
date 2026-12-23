"""Parameter counting, FLOPs/MAC estimation, and latency/memory profiling.

Works with stdlib-only Python (for classical solvers and CI smoke tests) and
automatically enables PyTorch ``FlopCounterMode`` / module forward hooks /
``torch.cuda.Event`` synchronization when PyTorch is available.
"""

from __future__ import annotations

import json
import math
import platform
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .contract import assert_strict_json_finite

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - tested in stdlib-only environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from torch.utils.flop_counter import FlopCounterMode

    _HAS_FLOP_COUNTER = True
except Exception:  # pragma: no cover
    FlopCounterMode = None  # type: ignore[assignment]
    _HAS_FLOP_COUNTER = False


# ---------------------------------------------------------------------------
# Hardware snapshot & math helpers
# ---------------------------------------------------------------------------

def get_hardware_info(device: str = "cpu") -> Dict[str, Any]:
    """Capture concise, JSON-safe host CPU/GPU metadata."""
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "device_requested": device,
        "torch_available": _HAS_TORCH,
        "cuda_available": False,
    }
    if _HAS_TORCH:
        info["torch_version"] = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            idx = 0
            if ":" in device:
                try:
                    idx = int(device.split(":", 1)[1])
                except ValueError:
                    idx = 0
            info["gpu_name"] = str(torch.cuda.get_device_name(idx))
            props = torch.cuda.get_device_properties(idx)
            info["gpu_total_memory_bytes"] = int(props.total_memory)
    return info


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching NumPy's default method."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def _sample_std_ddof1(values: Sequence[float], mean: float) -> float:
    """Unbiased sample standard deviation (ddof=1)."""
    n = len(values)
    if n <= 1:
        return 0.0
    var = sum((x - mean) ** 2 for x in values) / float(n - 1)
    return math.sqrt(max(0.0, var))


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------

def count_parameters(model: Any, *, trainable_only: bool = False) -> Dict[str, int]:
    """Count unique parameters and byte footprint for PyTorch or custom models.

    Handles tied/shared PyTorch parameters without double-counting.
    """
    if _HAS_TORCH and isinstance(model, nn.Module):
        seen_ids: set[int] = set()
        total = 0
        trainable = 0
        total_bytes = 0
        for p in model.parameters():
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            numel = int(p.numel())
            nbytes = numel * int(p.element_size())
            total += numel
            total_bytes += nbytes
            if p.requires_grad:
                trainable += numel
        if trainable_only:
            return {
                "total": trainable,
                "trainable": trainable,
                "frozen": 0,
                "param_bytes": total_bytes,
            }
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "param_bytes": total_bytes,
        }

    # Custom BaseBaseline or duck-typed object
    if hasattr(model, "count_params") and callable(model.count_params):
        n = int(model.count_params())
        if n < 0:
            raise ValueError(f"count_params() returned negative value: {n}")
        return {
            "total": n,
            "trainable": n,
            "frozen": 0,
            "param_bytes": 0,
        }

    raise TypeError(
        f"Unsupported model type for count_parameters: {type(model).__name__}. "
        "Expected torch.nn.Module or object implementing count_params()."
    )


def count_params(model: Any, *, trainable_only: bool = True) -> int:
    """Convenience integer parameter counter."""
    stats = count_parameters(model, trainable_only=trainable_only)
    return stats["trainable"] if trainable_only else stats["total"]


# ---------------------------------------------------------------------------
# Analytic FLOPs / MAC estimation
# ---------------------------------------------------------------------------

@dataclass
class FlopEstimate:
    """Structured FLOPs/MAC estimate with provenance."""

    flops: int
    macs: int
    method: str
    per_layer: Dict[str, int] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "flops": int(self.flops),
            "macs": int(self.macs),
            "method": self.method,
            "per_layer": {str(k): int(v) for k, v in self.per_layer.items()},
            "notes": self.notes,
        }
        assert_strict_json_finite(payload)
        return payload


def estimate_linear_flops(
    in_dim: int,
    out_dim: int,
    batch_elements: int = 1,
    *,
    bias: bool = True,
) -> int:
    """Exact FLOPs for a dense linear layer (1 MAC = 2 FLOPs; bias adds 1/out)."""
    if in_dim < 0 or out_dim < 0 or batch_elements < 0:
        raise ValueError("Dimensions and batch_elements must be non-negative.")
    macs = batch_elements * in_dim * out_dim
    return 2 * macs + (batch_elements * out_dim if bias else 0)


def estimate_attention_flops(
    seq_len: int,
    d_model: int,
    n_heads: int = 1,
    *,
    batch_size: int = 1,
    causal: bool = False,
    bias: bool = True,
) -> int:
    """Closed-form FLOPs for standard multi-head self-attention.

    Includes Q/K/V projections, QK^T score matmul, softmax (~3 FLOPs/entry),
    AV weighted sum, and output projection. Causal masking halves QK^T and AV
    to the lower triangle ``N*(N+1)/2`` while leaving projections unchanged.
    """
    if seq_len <= 0 or d_model <= 0 or n_heads <= 0 or batch_size <= 0:
        raise ValueError("seq_len, d_model, n_heads, batch_size must be > 0.")
    if d_model % n_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
    tokens = batch_size * seq_len
    # Q, K, V projections + O projection
    qkv_flops = 3 * estimate_linear_flops(d_model, d_model, tokens, bias=bias)
    out_flops = estimate_linear_flops(d_model, d_model, tokens, bias=bias)

    head_dim = d_model // n_heads
    if causal:
        pairs = seq_len * (seq_len + 1) // 2
    else:
        pairs = seq_len * seq_len
    qk_flops = 2 * batch_size * n_heads * pairs * head_dim
    av_flops = 2 * batch_size * n_heads * pairs * head_dim
    softmax_flops = 3 * batch_size * n_heads * pairs
    return int(qkv_flops + qk_flops + softmax_flops + av_flops + out_flops)


def estimate_transformer_flops(
    seq_len: int,
    d_model: int,
    n_layers: int,
    d_ff: int,
    in_dim: int,
    out_dim: int,
    *,
    n_heads: int = 1,
    batch_size: int = 1,
    swiglu: bool = False,
    causal: bool = False,
    bias: bool = True,
) -> int:
    """Closed-form forward-pass FLOPs for a Pre-LN (Looped or Standard) Transformer.

    For a weight-tied Looped Transformer executed for ``K`` steps, pass
    ``n_layers=K`` (same per-forward compute as ``K`` stacked blocks).
    """
    if n_layers < 0 or d_ff <= 0 or in_dim <= 0 or out_dim <= 0:
        raise ValueError("n_layers >= 0 and d_ff, in_dim, out_dim > 0 required.")
    tokens = batch_size * seq_len
    embed_flops = estimate_linear_flops(in_dim, d_model, tokens, bias=bias)
    attn_flops = estimate_attention_flops(
        seq_len, d_model, n_heads=n_heads, batch_size=batch_size, causal=causal, bias=bias
    )
    if swiglu:
        # Gate + Up projections, elementwise SiLU+mul (~5 FLOPs/elem), Down proj
        ffn_flops = (
            2 * estimate_linear_flops(d_model, d_ff, tokens, bias=bias)
            + 5 * tokens * d_ff
            + estimate_linear_flops(d_ff, d_model, tokens, bias=bias)
        )
    else:
        # Up projection, GELU (~5 FLOPs/elem), Down proj
        ffn_flops = (
            estimate_linear_flops(d_model, d_ff, tokens, bias=bias)
            + 5 * tokens * d_ff
            + estimate_linear_flops(d_ff, d_model, tokens, bias=bias)
        )
    norm_flops_per_block = 2 * 5 * tokens * d_model
    final_norm_flops = 5 * tokens * d_model
    readout_flops = estimate_linear_flops(d_model, out_dim, tokens, bias=bias)
    total = embed_flops + n_layers * (attn_flops + ffn_flops + norm_flops_per_block) + final_norm_flops + readout_flops
    return int(total)


def _estimate_torch_hooks_flops(model: Any, sample_input: Any) -> FlopEstimate:
    """Fallback PyTorch forward-hook MAC/FLOP estimator for common layers."""
    per_layer: Dict[str, int] = {}
    handles: List[Any] = []

    def _record(name: str, flops: int) -> None:
        per_layer[name] = per_layer.get(name, 0) + int(flops)

    def _make_hook(name: str) -> Callable[..., None]:
        def _hook(mod: Any, inputs: Tuple[Any, ...], output: Any) -> None:
            if isinstance(mod, nn.Linear):
                inp = inputs[0]
                batch_elems = int(inp.numel() // mod.in_features) if mod.in_features > 0 else 0
                _record(
                    name,
                    estimate_linear_flops(
                        mod.in_features, mod.out_features, batch_elems, bias=(mod.bias is not None)
                    ),
                )
            elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if isinstance(output, torch.Tensor):
                    out_elems = int(output.numel())
                    k_elems = 1
                    for k in mod.kernel_size:
                        k_elems *= int(k)
                    c_in_per_group = int(mod.in_channels // mod.groups)
                    macs = out_elems * c_in_per_group * k_elems
                    bias_ops = out_elems if mod.bias is not None else 0
                    _record(name, 2 * macs + bias_ops)
            elif isinstance(mod, (nn.LayerNorm, nn.GroupNorm)) or (
                hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm)
            ):
                if isinstance(output, torch.Tensor):
                    _record(name, 5 * int(output.numel()))
            elif isinstance(mod, (nn.GELU, nn.SiLU)):
                if isinstance(output, torch.Tensor):
                    _record(name, 4 * int(output.numel()))
            elif isinstance(mod, nn.ReLU):
                if isinstance(output, torch.Tensor):
                    _record(name, int(output.numel()))

        return _hook

    for mod_name, mod in model.named_modules():
        if len(list(mod.children())) == 0:
            handles.append(mod.register_forward_hook(_make_hook(mod_name or type(mod).__name__)))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            if isinstance(sample_input, tuple):
                _ = model(*sample_input)
            elif isinstance(sample_input, dict):
                _ = model(**sample_input)
            else:
                _ = model(sample_input)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    total_flops = sum(per_layer.values())
    return FlopEstimate(
        flops=int(total_flops),
        macs=int(total_flops // 2),
        method="module_hook",
        per_layer=per_layer,
        notes="Estimated via leaf forward hooks (2 FLOPs per MAC; attention matmuls not hooked if functional).",
    )


def estimate_flops(
    model: Any,
    sample_input: Any,
    *,
    custom_fn: Optional[Callable[[Any, Any], int | FlopEstimate]] = None,
    use_torch_counter: bool = True,
) -> FlopEstimate:
    """Estimate forward-pass FLOPs for a baseline or PyTorch module."""
    if custom_fn is not None:
        raw = custom_fn(model, sample_input)
        if isinstance(raw, FlopEstimate):
            return raw
        flops = int(raw)
        return FlopEstimate(flops=flops, macs=flops // 2, method="custom_fn")

    if hasattr(model, "estimate_flops") and callable(model.estimate_flops):
        raw = model.estimate_flops(sample_input)
        if isinstance(raw, FlopEstimate):
            return raw
        if raw is not None:
            flops = int(raw)
            return FlopEstimate(flops=flops, macs=flops // 2, method="analytic_hook")

    if _HAS_TORCH and isinstance(model, nn.Module):
        if use_torch_counter and _HAS_FLOP_COUNTER:
            was_training = model.training
            try:
                model.eval()
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    if isinstance(sample_input, tuple):
                        _ = model(*sample_input)
                    elif isinstance(sample_input, dict):
                        _ = model(**sample_input)
                    else:
                        _ = model(sample_input)
                total = int(fc.get_total_flops())
                if total > 0:
                    return FlopEstimate(
                        flops=total,
                        macs=total // 2,
                        method="torch_flop_counter",
                        notes="Measured via torch.utils.flop_counter.FlopCounterMode.",
                    )
            except Exception:
                pass
            finally:
                model.train(was_training)
        return _estimate_torch_hooks_flops(model, sample_input)

    raise ValueError(
        f"Cannot estimate FLOPs for {type(model).__name__}: provide custom_fn or "
        "implement estimate_flops(sample_input)."
    )


# ---------------------------------------------------------------------------
# Peak memory & latency measurement
# ---------------------------------------------------------------------------

@dataclass
class HardwareLatencyReport:
    """Summary of warmup-excluded latency and peak memory measurements."""

    median_ms: float
    mean_ms: float
    std_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    throughput_samples_per_sec: float
    batch_size: int
    warmup_iters: int
    timed_iters: int
    device: str
    peak_memory_bytes: int
    cuda_synchronized: bool
    timer_backend: str

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "median_ms": float(self.median_ms),
            "mean_ms": float(self.mean_ms),
            "std_ms": float(self.std_ms),
            "p95_ms": float(self.p95_ms),
            "p99_ms": float(self.p99_ms),
            "min_ms": float(self.min_ms),
            "max_ms": float(self.max_ms),
            "throughput_samples_per_sec": float(self.throughput_samples_per_sec),
            "batch_size": int(self.batch_size),
            "warmup_iters": int(self.warmup_iters),
            "timed_iters": int(self.timed_iters),
            "device": self.device,
            "peak_memory_bytes": int(self.peak_memory_bytes),
            "cuda_synchronized": bool(self.cuda_synchronized),
            "timer_backend": self.timer_backend,
        }
        assert_strict_json_finite(payload)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, indent=2, sort_keys=True)


def measure_latency_and_memory(
    fn: Callable[..., Any],
    *args: Any,
    batch_size: int = 1,
    warmup: int = 10,
    iters: int = 50,
    device: str = "cpu",
    sync_cuda: bool = True,
    **kwargs: Any,
) -> HardwareLatencyReport:
    """Time ``fn(*args, **kwargs)`` with warmup and proper device synchronization.

    Uses ``torch.cuda.Event`` and ``torch.cuda.synchronize()`` on CUDA devices,
    and ``time.perf_counter_ns()`` on CPU (or MPS with ``torch.mps.synchronize()``).
    Peak memory is measured in an isolated post-warmup pass so ``tracemalloc``
    adds zero overhead to timed CPU latency iterations.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if iters <= 0:
        raise ValueError(f"iters must be > 0, got {iters}")

    use_cuda = (
        sync_cuda
        and _HAS_TORCH
        and device.startswith("cuda")
        and bool(torch.cuda.is_available())
    )
    use_mps = (
        _HAS_TORCH
        and device == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and bool(torch.backends.mps.is_available())
    )

    def _run_once() -> Any:
        if _HAS_TORCH:
            with torch.no_grad():
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    # Warmup (untimed)
    for _ in range(warmup):
        _ = _run_once()
    if use_cuda:
        torch.cuda.synchronize(device)
    elif use_mps:
        torch.mps.synchronize()

    # Dedicated peak-memory pass (outside timing loop to avoid instrumentation distortion)
    peak_memory_bytes = 0
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        _ = _run_once()
        torch.cuda.synchronize(device)
        peak_memory_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            _ = _run_once()
            _, peak = tracemalloc.get_traced_memory()
            peak_memory_bytes = int(peak)
        finally:
            if not was_tracing:
                tracemalloc.stop()

    # Timed iterations
    samples_ms: List[float] = []
    if use_cuda:
        timer_backend = "cuda_event"
        for _ in range(iters):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            _ = _run_once()
            end_ev.record()
            torch.cuda.synchronize(device)
            samples_ms.append(float(start_ev.elapsed_time(end_ev)))
    else:
        timer_backend = "perf_counter_ns"
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            _ = _run_once()
            if use_mps:
                torch.mps.synchronize()
            t1 = time.perf_counter_ns()
            samples_ms.append(max(1e-9, float(t1 - t0) / 1.0e6))

    sorted_ms = sorted(samples_ms)
    mean_ms = sum(samples_ms) / float(len(samples_ms))
    std_ms = _sample_std_ddof1(samples_ms, mean_ms)
    median_ms = _percentile(sorted_ms, 50.0)
    p95_ms = _percentile(sorted_ms, 95.0)
    p99_ms = _percentile(sorted_ms, 99.0)
    throughput = float(batch_size) * 1000.0 / mean_ms if mean_ms > 0.0 else 0.0

    return HardwareLatencyReport(
        median_ms=median_ms,
        mean_ms=mean_ms,
        std_ms=std_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        min_ms=sorted_ms[0],
        max_ms=sorted_ms[-1],
        throughput_samples_per_sec=throughput,
        batch_size=batch_size,
        warmup_iters=warmup,
        timed_iters=iters,
        device=device,
        peak_memory_bytes=peak_memory_bytes,
        cuda_synchronized=use_cuda,
        timer_backend=timer_backend,
    )


def profile_baseline(
    baseline: Any,
    sample_input: Any,
    *,
    batch_size: int = 1,
    warmup: int = 5,
    iters: int = 20,
    device: str = "cpu",
    custom_flop_fn: Optional[Callable[[Any, Any], int | FlopEstimate]] = None,
) -> Dict[str, Any]:
    """One-shot profile of parameters, FLOPs, latency, peak memory, and hardware."""
    param_stats = count_parameters(baseline)
    flop_est = estimate_flops(baseline, sample_input, custom_fn=custom_flop_fn)
    infer_fn = baseline.predict if hasattr(baseline, "predict") and callable(baseline.predict) else baseline
    latency = measure_latency_and_memory(
        infer_fn,
        sample_input,
        batch_size=batch_size,
        warmup=warmup,
        iters=iters,
        device=device,
    )
    payload = {
        "params": param_stats,
        "flops": flop_est.to_dict(),
        "latency": latency.to_dict(),
        "hardware": get_hardware_info(device=device),
    }
    assert_strict_json_finite(payload)
    return payload
