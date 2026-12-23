#!/usr/bin/env python3
"""Round 1 Zero-Trust Code, Leakage & Baseline-Fairness Static Audit Suite.

Standalone Python 3 CLI and importable module (stdlib only) that audits ML,
physics, quantum, and QEC codebases (`src/` and `experiments/`) for:

1. Train/test & ID/OOD data leakage (preprocessor fit before split or on
   test/OOD, manual mean/std leakage, shared split seeds, overlapping slices /
   indices / dataset paths, test/OOD access inside training loops, target
   concatenation or future-peek leakage).
2. Seed-hacking & cherry-picking (hardcoded lucky seed lists, conditional seed
   skipping/filtering, max/best selection across seeds, fewer than min_seeds,
   missing deterministic seeding for random/numpy/torch/CUDA).
3. Unfair baselines & strawman configs (asymmetric epochs/steps/lr/batch_size/
   optimizer/precision/param_budget/early_stopping/grad_clip/eval_protocol/
   tuning_grid across ours vs baselines, disabled tuning, frozen baseline
   params).
4. Architecture contract & zero-LayerNorm checker (forbids LayerNorm/BatchNorm/
   RMSNorm/GroupNorm/InstanceNorm, aliased imports, dynamic getattr loads, and
   hand-rolled LayerNorm in non-baseline models under src/models/; checks
   baselines for norm-layer sabotage).
5. Silent fallbacks, NaN masking, kernel I/O & LUT cheats, oversized static
   C/C++/CUDA buffers (> max_static_bytes), and missing/weak C/CUDA-vs-PyTorch
   parity tolerances (> parity_tol).

Usage:
    python3 r1_code_leakage_audit.py --repo-root . --out-json audit.json --out-md audit.md
    python3 r1_code_leakage_audit.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import configparser
import datetime as _dt
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


SCHEMA_VERSION = "1.0"
TOOL_NAME = "r1_code_leakage_audit"

SEVERITY_ORDER: Dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "INFO": 3,
}

CATEGORY_PREFIX: Dict[str, str] = {
    "leakage": "LEAK",
    "seed_hacking": "SEED",
    "baseline_fairness": "FAIR",
    "architecture_contract": "ARCH",
    "silent_fallback": "FALL",
    "nan_masking": "NANM",
    "kernel_io_or_lut": "KERN",
    "static_memory_budget": "MEMB",
    "parity_tolerance": "PARI",
    "parse_error": "PARS",
}

SKIP_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    ".venv_paper",
    "venv",
    "node_modules",
    "build",
    "dist",
    "archive_phase1",
}

PY_EXTS = {".py"}
C_CUDA_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh"}
CONFIG_EXTS = {".json", ".toml", ".yaml", ".yml", ".ini", ".cfg"}

# ---------------------------------------------------------------------------
# Constants / Pattern Tables
# ---------------------------------------------------------------------------

FITTER_CLASSES: Set[str] = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "Normalizer",
    "PCA",
    "TruncatedSVD",
    "FastICA",
    "KernelPCA",
    "NMF",
    "TfidfVectorizer",
    "CountVectorizer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "Imputer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "TargetEncoder",
    "KBinsDiscretizer",
}

NORM_LAYER_CLASSES: Set[str] = {
    "LayerNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
    "SyncBatchNorm",
    "LazyBatchNorm1d",
    "LazyBatchNorm2d",
    "LazyBatchNorm3d",
    "RMSNorm",
    "GroupNorm",
    "InstanceNorm1d",
    "InstanceNorm2d",
    "InstanceNorm3d",
    "LazyInstanceNorm1d",
    "LazyInstanceNorm2d",
    "LazyInstanceNorm3d",
    "LocalResponseNorm",
    "WeightNorm",
    "SpectralNorm",
}

NORM_FUNC_NAMES: Set[str] = {
    "layer_norm",
    "batch_norm",
    "rms_norm",
    "group_norm",
    "instance_norm",
    "local_response_norm",
}

CUSTOM_NORM_RE = re.compile(r"(?:layer|batch|rms|group|instance)_?norm", re.IGNORECASE)

EVAL_SPLIT_RE = re.compile(
    r"(?:^|_)(?:test|tst|eval|val|valid|validation|ood|holdout|unseen|extrap|dev)(?:$|_|\d)",
    re.IGNORECASE,
)
STRICT_TEST_OOD_RE = re.compile(
    r"(?:^|_)(?:test|tst|ood|holdout|unseen|extrap)(?:$|_|\d)",
    re.IGNORECASE,
)
TRAIN_SPLIT_RE = re.compile(
    r"(?:^|_)(?:train|trn|tr|fit|id)(?:$|_|\d)",
    re.IGNORECASE,
)
UNSPLIT_RE = re.compile(
    r"(?:^|_)(?:all|full|entire|whole|combined|concat|merged|total|raw|unsplit|dataset|df)(?:$|_|\d)",
    re.IGNORECASE,
)
METRIC_NOISE_RE = re.compile(
    r"(?:loss|acc|accuracy|err|error|metric|score|time|latency|throughput|diff|res|residual|norm|grad|mse|mae|rmse|fid|kl|snr|psnr|nll|ece|brier|auc|f1)",
    re.IGNORECASE,
)
TARGET_VAR_RE = re.compile(
    r"^(?:y|y_(?:true|train|val|valid|test|ood|raw|all|full|gt|label|labels|target|targets)|"
    r"target|targets|label|labels|gt|ground_truth|answer|answers)$",
    re.IGNORECASE,
)
FEATURE_VAR_RE = re.compile(
    r"(?:^|_)(?:x|xs|feat|feats|feature|features|inp|input|inputs|obs|state|states)(?:$|_|\d)",
    re.IGNORECASE,
)
SEED_VAR_RE = re.compile(r"(?:^|_)(?:seed|seeds)(?:$|_|\d)", re.IGNORECASE)
LUCKY_SEED_NAME_RE = re.compile(
    r"(?:lucky|good|best|cherry|picked|golden|magic|winning|chosen|curated|handpicked|filtered|kept)",
    re.IGNORECASE,
)
BAD_SEED_NAME_RE = re.compile(
    r"(?:bad|failed|drop|dropped|exclude|excluded|skip|skipped|reject|rejected|outlier|broken)_seeds?",
    re.IGNORECASE,
)
HW_KERNEL_CONTEXT_RE = re.compile(
    r"\b(?:cuda|cudnn|cublas|triton|avx|avx512|avx2|simd|neon|ctypes|cffi|load_extension|"
    r"kernel|compiled|fused|native|cupy|numba|opencl|rocm|hip|nccl|lib[a-z0-9_]*\.so|"
    r"ext\.|_ext|c_fn|cuda_fn|gpu|device|sm_90|sm_80|ptx)\b",
    re.IGNORECASE,
)
PARITY_CONTEXT_RE = re.compile(
    r"\b(?:parity|c_out|cuda_out|avx_out|kernel_out|native_out|fused_out|pt_out|"
    r"torch_out|torch_ref|py_out|py_ref|ref_out|max_abs_diff|max_diff|"
    r"c_vs_pt|cuda_vs_py|cuda_vs_torch|avx_vs_py|kernel_vs_torch|equiv|equivalence)\b",
    re.IGNORECASE,
)

C_TYPE_SIZES: Dict[str, int] = {
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "_Bool": 1,
    "short": 2,
    "short int": 2,
    "signed short": 2,
    "unsigned short": 2,
    "unsigned short int": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "_Float16": 2,
    "__nv_bfloat16": 2,
    "bfloat16": 2,
    "bf16": 2,
    "fp16": 2,
    "int": 4,
    "signed": 4,
    "signed int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "__nv_bfloat162": 4,
    "half2": 4,
    "__half2": 4,
    "fp32": 4,
    "long": 8,
    "long int": 8,
    "signed long": 8,
    "unsigned long": 8,
    "unsigned long int": 8,
    "long long": 8,
    "long long int": 8,
    "signed long long": 8,
    "unsigned long long": 8,
    "unsigned long long int": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "size_t": 8,
    "ssize_t": 8,
    "ptrdiff_t": 8,
    "intptr_t": 8,
    "uintptr_t": 8,
    "float2": 8,
    "int2": 8,
    "uint2": 8,
    "fp64": 8,
    "long double": 16,
    "float4": 16,
    "double2": 16,
    "int4": 16,
    "uint4": 16,
    "__int128": 16,
    "__uint128_t": 16,
    "double4": 32,
}

# Hyperparameter canonicalization for baseline fairness auditing.
HPARAM_ALIASES: Dict[str, str] = {
    "epochs": "epochs",
    "num_epochs": "epochs",
    "n_epochs": "epochs",
    "max_epochs": "epochs",
    "epoch": "epochs",
    "steps": "steps",
    "max_steps": "steps",
    "num_steps": "steps",
    "total_steps": "steps",
    "n_steps": "steps",
    "train_steps": "steps",
    "iters": "steps",
    "iterations": "steps",
    "n_iters": "steps",
    "lr": "lr",
    "learning_rate": "lr",
    "init_lr": "lr",
    "base_lr": "lr",
    "optimizer": "optimizer",
    "opt": "optimizer",
    "optim": "optimizer",
    "batch_size": "batch_size",
    "bs": "batch_size",
    "micro_batch_size": "batch_size",
    "weight_decay": "weight_decay",
    "wd": "weight_decay",
    "grad_clip": "grad_clip",
    "max_grad_norm": "grad_clip",
    "clip_grad": "grad_clip",
    "clip_grad_norm": "grad_clip",
    "clip_value": "grad_clip",
    "precision": "precision",
    "dtype": "precision",
    "amp": "precision",
    "mixed_precision": "precision",
    "early_stopping": "early_stopping",
    "use_early_stopping": "early_stopping",
    "patience": "patience",
    "early_stop_patience": "patience",
    "scheduler": "scheduler",
    "lr_scheduler": "scheduler",
    "use_scheduler": "scheduler",
    "warmup_steps": "warmup_steps",
    "warmup": "warmup_steps",
    "param_budget": "param_budget",
    "n_params": "param_budget",
    "num_params": "param_budget",
    "max_params": "param_budget",
    "hidden_dim": "hidden_dim",
    "hidden_size": "hidden_dim",
    "d_model": "hidden_dim",
    "width": "hidden_dim",
    "num_layers": "num_layers",
    "n_layers": "num_layers",
    "depth": "num_layers",
    "eval_protocol": "eval_protocol",
    "eval_interval": "eval_protocol",
    "eval_steps": "eval_protocol",
    "eval_every": "eval_protocol",
    "eval_batch_size": "eval_batch_size",
    "num_eval_samples": "num_eval_samples",
    "tuning_grid": "tuning_grid",
    "lr_grid": "tuning_grid",
    "hparam_grid": "tuning_grid",
    "search_space": "tuning_grid",
    "grid": "tuning_grid",
    "tune": "tune",
    "enable_tuning": "tune",
    "do_tune": "tune",
    "hparam_search": "tune",
    "tune_baseline": "tune",
    "skip_tuning": "skip_tuning",
    "use_default_hparams": "use_default_hparams",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class AuditConfig:
    repo_root: Path
    src_dir: Path
    exp_dir: Path
    min_seeds: int = 5
    parity_tol: float = 1e-5
    max_static_bytes: int = 65536


@dataclass
class Finding:
    id: str
    severity: str
    category: str
    file: str
    line: int
    snippet: str
    evidence: str
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HParamProfile:
    name: str
    role: str  # "ours" | "baseline" | "shared"
    file: str
    line: int
    values: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "file": self.file,
            "line": self.line,
            "values": self.values,
        }


@dataclass
class ParsedPyFile:
    abs_path: Path
    rel_path: str
    source: str
    lines: List[str]
    tree: ast.Module
    role: str  # "baseline" | "our_model" | "kernel" | "experiment" | "other"
    in_src_models: bool
    in_src_baselines: bool
    in_src_kernels: bool
    in_exp_dir: bool
    aliases: Dict[str, str] = field(default_factory=dict)
    defined_funcs: Dict[str, ast.AST] = field(default_factory=dict)
    local_imports: List[Tuple[str, str]] = field(default_factory=list)


class FindingCollector:
    def __init__(self) -> None:
        self._raw: List[Tuple[str, str, str, int, str, str, str]] = []
        self._dedup: Set[Tuple[str, str, int, str]] = set()

    def add(
        self,
        severity: str,
        category: str,
        file: str,
        line: int,
        snippet: str,
        evidence: str,
        remediation: str,
    ) -> None:
        sev = severity.upper()
        if sev not in SEVERITY_ORDER:
            sev = "MEDIUM"
        line_no = max(1, int(line or 1))
        clean_snip = " ".join(snippet.strip().splitlines())
        if len(clean_snip) > 200:
            clean_snip = clean_snip[:197] + "..."
        key = (category, file, line_no, evidence[:120])
        if key in self._dedup:
            return
        self._dedup.add(key)
        self._raw.append((sev, category, file, line_no, clean_snip, evidence, remediation))

    def finalize(self) -> List[Finding]:
        self._raw.sort(
            key=lambda x: (SEVERITY_ORDER.get(x[0], 9), x[1], x[2], x[3], x[5])
        )
        counters: Counter[str] = Counter()
        out: List[Finding] = []
        for sev, cat, fpath, line_no, snip, ev, rem in self._raw:
            prefix = CATEGORY_PREFIX.get(cat, "AUDT")
            counters[prefix] += 1
            fid = f"{prefix}-{counters[prefix]:03d}"
            out.append(
                Finding(
                    id=fid,
                    severity=sev,
                    category=cat,
                    file=fpath,
                    line=line_no,
                    snippet=snip,
                    evidence=ev,
                    remediation=rem,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------

def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _line_text(lines: Sequence[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _expr_text(node: Optional[ast.AST]) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _resolve_dotted(node: ast.AST, aliases: Mapping[str, str]) -> str:
    parts: List[str] = []
    cur: Optional[ast.AST] = node
    while cur is not None:
        if isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Name):
            base = aliases.get(cur.id, cur.id)
            parts.append(base)
            break
        elif isinstance(cur, ast.Call):
            return _resolve_dotted(cur.func, aliases)
        else:
            break
    return ".".join(reversed(parts))


def _tail_name(dotted: str) -> str:
    return dotted.rsplit(".", 1)[-1] if dotted else ""


def _collect_names(node: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def _eval_literal(node: Optional[ast.AST]) -> Tuple[bool, Any]:
    """Safely evaluate simple literal AST nodes (including negative numbers)."""
    if node is None:
        return False, None
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def _eval_const_int(node: Optional[ast.AST], env: Optional[Mapping[str, int]] = None) -> Optional[int]:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
        return int(node.value) if not isinstance(node.value, bool) else None
    if isinstance(node, ast.Name) and env and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_const_int(node.operand, env)
        if val is None:
            return None
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp):
        left = _eval_const_int(node.left, env)
        right = _eval_const_int(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.FloorDiv, ast.Div)) and right != 0:
            return int(left // right)
        if isinstance(node.op, ast.LShift) and 0 <= right <= 32:
            return left << right
        if isinstance(node.op, ast.RShift) and 0 <= right <= 32:
            return left >> right
    return None


def _range_call_length(node: ast.AST, env: Optional[Mapping[str, int]] = None) -> Optional[int]:
    """If node is range(...) or list(range(...)) / tuple(range(...)), return length."""
    if isinstance(node, ast.Call):
        fn = _expr_text(node.func)
        if fn in {"list", "tuple", "set"} and len(node.args) == 1:
            return _range_call_length(node.args[0], env)
        if fn == "range" or fn.endswith(".range"):
            args = [_eval_const_int(a, env) for a in node.args]
            if any(a is None for a in args):
                return None
            if len(args) == 1:
                return max(0, int(args[0]))  # type: ignore[arg-type]
            if len(args) == 2:
                return max(0, int(args[1]) - int(args[0]))  # type: ignore[arg-type]
            if len(args) == 3 and args[2] != 0:
                start, stop, step = int(args[0]), int(args[1]), int(args[2])  # type: ignore[arg-type]
                return len(range(start, stop, step))
        if fn.endswith("arange") and node.args:
            args = [_eval_const_int(a, env) for a in node.args]
            if any(a is None for a in args):
                return None
            if len(args) == 1:
                return max(0, int(args[0]))  # type: ignore[arg-type]
            if len(args) == 2:
                return max(0, int(args[1]) - int(args[0]))  # type: ignore[arg-type]
            if len(args) == 3 and args[2] != 0:
                return len(range(int(args[0]), int(args[1]), int(args[2])))  # type: ignore[arg-type]
    return None


def _is_lucky_seed_list(values: Sequence[int]) -> Tuple[bool, str]:
    """Heuristic detecting arbitrary non-regular seed lists (e.g. [7, 13, 42, 108, 999])."""
    if len(values) < 2:
        return False, ""
    if len(set(values)) != len(values):
        return True, "contains duplicate seeds"
    sv = sorted(values)
    diffs = [sv[i + 1] - sv[i] for i in range(len(sv) - 1)]
    if len(set(diffs)) == 1:
        # Regular arithmetic progression: [0,1,2,3,4], [42,43,44,...], [0,100,200,...]
        return False, ""
    if sv == [0, 1, 2, 3, 4][: len(sv)]:
        return False, ""
    # Common textbook powers/multiples like [1, 2, 4, 8, 16] or [0, 10, 20, 30, 40]
    if all(v % 100 == 0 for v in sv) or all(v % 10 == 0 for v in sv):
        return False, ""
    if len(sv) >= 3 and sv[0] > 0:
        ratios = {round(sv[i + 1] / sv[i], 6) for i in range(len(sv) - 1)}
        if len(ratios) == 1 and sv[1] % sv[0] == 0:
            return False, ""
    # Irregular mixture of numbers
    return True, f"irregular non-sequential seed values {list(values)} (diffs={diffs})"


def _is_baseline_name(text: str) -> bool:
    low = text.lower()
    return (
        "/baselines/" in low
        or low.startswith("baselines/")
        or "baseline" in low
        or "strawman" in low
    )


def _is_our_method_name(text: str) -> bool:
    low = text.lower()
    if _is_baseline_name(low):
        return False
    return any(
        tok in low
        for tok in (
            "metriplectic",
            "clifford",
            "spinor",
            "xray",
            "our_model",
            "ours",
            "proposed",
            "method_v2",
            "mv2",
        )
    )


def _is_test_file(rel_path: str) -> bool:
    name = Path(rel_path).name.lower()
    return name.startswith("test_") or name.endswith("_test.py") or name.startswith("bench_")


def _is_parity_file(rel_path: str, source: str) -> bool:
    low = rel_path.lower()
    if any(k in low for k in ("parity", "equiv", "verify_kernel", "check_kernel", "test_kernel")):
        return True
    return bool(PARITY_CONTEXT_RE.search(source))


def _discover_files(cfg: AuditConfig) -> Tuple[List[Path], List[Path], List[Path]]:
    """Collect deduplicated Python, C/C++/CUDA, and config files under src_dir & exp_dir."""
    py_files: List[Path] = []
    c_files: List[Path] = []
    cfg_files: List[Path] = []
    seen: Set[Path] = set()

    roots: List[Path] = []
    for candidate in (cfg.src_dir, cfg.exp_dir):
        if candidate.exists():
            roots.append(candidate.resolve())

    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fname in sorted(filenames):
                p = (Path(dirpath) / fname).resolve()
                if p in seen:
                    continue
                seen.add(p)
                ext = p.suffix.lower()
                if ext in PY_EXTS:
                    py_files.append(p)
                elif ext in C_CUDA_EXTS:
                    c_files.append(p)
                elif ext in CONFIG_EXTS:
                    cfg_files.append(p)
    return py_files, c_files, cfg_files


def _in_subdir(abs_path: Path, parent: Path, sub: str) -> bool:
    try:
        rel = abs_path.resolve().relative_to(parent.resolve())
        return sub in rel.parts[:-1]
    except ValueError:
        return False


def _is_under(abs_path: Path, parent: Path) -> bool:
    try:
        abs_path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _build_import_aliases(tree: ast.Module) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    aliases: Dict[str, str] = {}
    local_imports: List[Tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.asname:
                    aliases[bound] = alias.name
                else:
                    aliases[bound] = bound
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                full = f"{mod}.{alias.name}" if mod else alias.name
                aliases[bound] = full
                local_imports.append((bound, full))
    return aliases, local_imports


def _parse_python_files(
    py_files: Sequence[Path],
    cfg: AuditConfig,
    collector: FindingCollector,
) -> List[ParsedPyFile]:
    parsed: List[ParsedPyFile] = []
    for p in py_files:
        rel = _rel_posix(p, cfg.repo_root)
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            collector.add(
                "MEDIUM",
                "parse_error",
                rel,
                1,
                "",
                f"Failed to read Python file: {exc}",
                "Ensure file is readable UTF-8 source.",
            )
            continue
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            lines = src.splitlines()
            ln = exc.lineno or 1
            collector.add(
                "MEDIUM",
                "parse_error",
                rel,
                ln,
                _line_text(lines, ln),
                f"Python SyntaxError prevented full AST audit: {exc.msg}",
                "Fix syntax error so all static leakage and fairness checks execute.",
            )
            continue
        aliases, local_imports = _build_import_aliases(tree)
        defined_funcs: Dict[str, ast.AST] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined_funcs[node.name] = node
        in_models = _in_subdir(p, cfg.src_dir, "models")
        in_baselines = _in_subdir(p, cfg.src_dir, "baselines") or _is_baseline_name(rel)
        in_kernels = _in_subdir(p, cfg.src_dir, "kernels")
        in_exp = _is_under(p, cfg.exp_dir)
        if in_baselines:
            role = "baseline"
        elif in_kernels:
            role = "kernel"
        elif in_models:
            role = "our_model"
        elif in_exp:
            role = "experiment"
        else:
            role = "other"
        parsed.append(
            ParsedPyFile(
                abs_path=p,
                rel_path=rel,
                source=src,
                lines=src.splitlines(),
                tree=tree,
                role=role,
                in_src_models=in_models,
                in_src_baselines=in_baselines,
                in_src_kernels=in_kernels,
                in_exp_dir=in_exp,
                aliases=aliases,
                defined_funcs=defined_funcs,
                local_imports=local_imports,
            )
        )
    return parsed


def _build_local_seeder_index(parsed_files: Sequence[ParsedPyFile]) -> Set[str]:
    """Identify local helper functions that properly seed RNG libraries."""
    seeders: Set[str] = set()
    for pf in parsed_files:
        for fname, fnode in pf.defined_funcs.items():
            txt = _expr_text(fnode)
            hits = 0
            if re.search(r"random\.seed\s*\(", txt):
                hits += 1
            if re.search(r"(?:np|numpy)\.random\.(?:seed|default_rng)\s*\(", txt):
                hits += 1
            if re.search(r"torch\.manual_seed\s*\(", txt):
                hits += 1
            if hits >= 2 or ("seed" in fname.lower() and hits >= 1):
                seeders.add(fname)
    return seeders


# ---------------------------------------------------------------------------
# Config Loading (JSON / TOML / INI / simple YAML)
# ---------------------------------------------------------------------------

def _parse_simple_yaml(text: str) -> Any:
    """Lightweight stdlib YAML subset parser (nested mappings, lists, scalars)."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]

    def _scalar(raw: str) -> Any:
        s = raw.strip()
        if not s:
            return None
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        low = s.lower()
        if low in {"true", "yes"}:
            return True
        if low in {"false", "no"}:
            return False
        if low in {"null", "none", "~"}:
            return None
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            return [_scalar(part) for part in inner.split(",")]
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            pass
        return s

    for raw_line in text.splitlines():
        # Strip comments outside quotes simply
        line = raw_line
        if "#" in line:
            in_q: Optional[str] = None
            cut = None
            for i, ch in enumerate(line):
                if ch in ("'", '"'):
                    in_q = None if in_q == ch else (ch if in_q is None else in_q)
                elif ch == "#" and in_q is None:
                    cut = i
                    break
            if cut is not None:
                line = line[:cut]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        container = stack[-1][1]
        if stripped.startswith("- "):
            item_val = _scalar(stripped[2:])
            if isinstance(container, list):
                container.append(item_val)
            continue
        if ":" in stripped:
            key, rest = stripped.split(":", 1)
            key = key.strip().strip('"').strip("'")
            rest = rest.strip()
            if isinstance(container, dict):
                if rest == "":
                    # Peek: assume dict unless next line is a list item; handled lazily
                    child: Any = {}
                    container[key] = child
                    stack.append((indent, child))
                else:
                    container[key] = _scalar(rest)
    return root


def _load_config_file(path: Path) -> Tuple[Optional[Any], str, Optional[str]]:
    ext = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        if ext == ".json":
            return json.loads(raw), raw, None
        if ext == ".toml":
            if tomllib is None:
                return None, raw, "tomllib unavailable"
            return tomllib.loads(raw), raw, None
        if ext in {".yaml", ".yml"}:
            return _parse_simple_yaml(raw), raw, None
        if ext in {".ini", ".cfg"}:
            cp = configparser.ConfigParser()
            cp.read_string(raw)
            data: Dict[str, Any] = {}
            for sec in cp.sections():
                data[sec] = {k: v for k, v in cp[sec].items()}
            return data, raw, None
    except Exception as exc:
        return None, raw, str(exc)
    return None, raw, "unsupported format"


def _find_key_line(raw: str, key: str) -> int:
    pat = re.compile(rf"""["']?{re.escape(key)}["']?\s*[:=]""")
    for idx, line in enumerate(raw.splitlines(), 1):
        if pat.search(line):
            return idx
    return 1


# ---------------------------------------------------------------------------
# Scanner 1: Train/Test & ID/OOD Leakage
# ---------------------------------------------------------------------------

def _is_eval_or_ood_expr(expr: str) -> bool:
    return bool(EVAL_SPLIT_RE.search(expr)) and not bool(TRAIN_SPLIT_RE.search(expr))


def _is_strict_test_or_ood_expr(expr: str) -> bool:
    return bool(STRICT_TEST_OOD_RE.search(expr)) and not bool(TRAIN_SPLIT_RE.search(expr))


def _is_unsplit_expr(expr: str) -> bool:
    if TRAIN_SPLIT_RE.search(expr):
        return False
    return bool(UNSPLIT_RE.search(expr))


def _extract_assign_targets(target: ast.AST) -> List[str]:
    names: List[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_extract_assign_targets(elt))
    elif isinstance(target, ast.Attribute):
        names.append(target.attr)
    return names


def _is_no_grad_context(with_node: ast.With) -> bool:
    for item in with_node.items:
        txt = _expr_text(item.context_expr)
        if any(k in txt for k in ("no_grad", "inference_mode")):
            return True
    return False


def _audit_leakage_in_scope(
    stmts: Sequence[ast.stmt],
    pf: ParsedPyFile,
    collector: FindingCollector,
) -> None:
    """Audit a sequential block (module body or function body) for leakage."""
    fitter_vars: Set[str] = set()
    # Map var_name -> (lineno, kind_evidence, snippet) for fit_transform / manual norm / svd
    transformed_vars: Dict[str, Tuple[int, str, str]] = {}
    # Split slices: base_var -> [(lineno, start, stop, role_name, snippet)]
    slices_by_base: Dict[str, List[Tuple[int, Optional[int], Optional[int], str, str]]] = defaultdict(list)
    # Index ranges: role -> (lineno, set_or_interval, var_name, snippet)
    index_ranges: List[Tuple[int, int, int, str, str, str]] = []
    # Split seeds: list of (lineno, role_group, seed_val, func_name, snippet)
    split_seeds: List[Tuple[int, str, Any, str, str]] = []
    # Dataset paths: role -> (lineno, path_literal, snippet)
    dataset_paths: List[Tuple[int, str, str, str]] = []
    # Track simple integer constants in this scope
    int_env: Dict[str, int] = {}

    def _split_role(name: str) -> Optional[str]:
        low = name.lower()
        if re.search(r"(?:^|_)(?:ood|extrap|unseen)(?:$|_)", low):
            return "ood"
        if re.search(r"(?:^|_)(?:test|tst|holdout)(?:$|_)", low):
            return "test"
        if re.search(r"(?:^|_)(?:val|valid|validation|dev)(?:$|_)", low):
            return "val"
        if re.search(r"(?:^|_)(?:train|trn|tr|id)(?:$|_)", low):
            return "train"
        return None

    for stmt in stmts:
        # Track simple int constants
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            cv = _eval_const_int(stmt.value, int_env)
            if cv is not None:
                int_env[stmt.targets[0].id] = cv

        # Collect target variable names if assignment
        lhs_names: List[str] = []
        rhs: Optional[ast.AST] = None
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                lhs_names.extend(_extract_assign_targets(t))
            rhs = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            lhs_names.extend(_extract_assign_targets(stmt.target))
            rhs = stmt.value

        # Track fitter instantiation: scaler = StandardScaler(...)
        if rhs is not None and isinstance(rhs, ast.Call):
            fn_dotted = _resolve_dotted(rhs.func, pf.aliases)
            fn_tail = _tail_name(fn_dotted)
            if fn_tail in FITTER_CLASSES:
                for nm in lhs_names:
                    fitter_vars.add(nm)

        # Detect dataset path string reuse across train/val/test/ood
        if rhs is not None and isinstance(rhs, ast.Constant) and isinstance(rhs.value, str):
            val = rhs.value.strip()
            if val and ("/" in val or re.search(r"\.(?:npz|npy|csv|json|parquet|pt|pth|h5|hdf5|pkl|jsonl)$", val, re.I)):
                for nm in lhs_names:
                    role = _split_role(nm)
                    if role and ("path" in nm.lower() or "file" in nm.lower() or "dir" in nm.lower() or "data" in nm.lower()):
                        dataset_paths.append((stmt.lineno, role, val, _line_text(pf.lines, stmt.lineno)))

        # Detect direct variable aliasing: X_test = X_train or test_idx = train_idx
        if rhs is not None and isinstance(rhs, ast.Name):
            r_role = _split_role(rhs.id)
            for nm in lhs_names:
                l_role = _split_role(nm)
                if l_role and r_role and l_role != r_role:
                    if any(tok in nm.lower() for tok in ("idx", "index", "indices", "split", "data", "x_", "y_", "ds", "path", "file", "set")) or nm.lower().startswith(("x_", "y_")):
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            stmt.lineno,
                            _line_text(pf.lines, stmt.lineno),
                            f"Split alias leak: `{nm}` ({l_role}) assigned directly from `{rhs.id}` ({r_role}).",
                            "Construct strictly disjoint splits for train, val, test, and OOD.",
                        )

        # Detect overlapping slice assignments: train = data[:100]; test = data[80:]
        if rhs is not None and isinstance(rhs, ast.Subscript) and isinstance(rhs.slice, ast.Slice):
            base = _expr_text(rhs.value)
            start = _eval_const_int(rhs.slice.lower, int_env) if rhs.slice.lower else 0
            stop = _eval_const_int(rhs.slice.upper, int_env) if rhs.slice.upper else None
            for nm in lhs_names:
                role = _split_role(nm)
                if role and base:
                    slices_by_base[base].append((stmt.lineno, start, stop, f"{role}:{nm}", _line_text(pf.lines, stmt.lineno)))

        # Detect range/arange index assignments: train_idx = np.arange(0, 100); test_idx = np.arange(50, 150)
        if rhs is not None and isinstance(rhs, ast.Call):
            fn_txt = _expr_text(rhs.func)
            if fn_txt in {"range", "list"} or fn_txt.endswith(("arange", "range")):
                call_node = rhs
                if fn_txt == "list" and len(rhs.args) == 1 and isinstance(rhs.args[0], ast.Call):
                    call_node = rhs.args[0]
                c_txt = _expr_text(call_node.func)
                if c_txt == "range" or c_txt.endswith(("arange", "range")):
                    c_args = [_eval_const_int(a, int_env) for a in call_node.args]
                    if c_args and all(v is not None for v in c_args):
                        if len(c_args) == 1:
                            lo, hi = 0, int(c_args[0])  # type: ignore[arg-type]
                        else:
                            lo, hi = int(c_args[0]), int(c_args[1])  # type: ignore[arg-type]
                        for nm in lhs_names:
                            role = _split_role(nm)
                            if role and any(k in nm.lower() for k in ("idx", "index", "indices", "split", "ids")):
                                index_ranges.append((stmt.lineno, lo, hi, role, nm, _line_text(pf.lines, stmt.lineno)))

        # Walk nested expressions in this statement (skip descending into nested defs/classes here;
        # caller walks those separately to keep scopes clean).
        stack: List[ast.AST] = [stmt]
        while stack:
            node = stack.pop()
            if node is not stmt and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for child in ast.iter_child_nodes(node):
                stack.append(child)

            if not isinstance(node, ast.Call):
                continue

            fn_dotted = _resolve_dotted(node.func, pf.aliases)
            fn_tail = _tail_name(fn_dotted)
            arg0_txt = _expr_text(node.args[0]) if node.args else ""

            # 1a) Fitter .fit() / .fit_transform() checks
            if isinstance(node.func, ast.Attribute) and fn_tail in {"fit", "fit_transform"}:
                recv_txt = _expr_text(node.func.value)
                recv_root = node.func.value
                is_fitter = False
                if isinstance(recv_root, ast.Name) and (
                    recv_root.id in fitter_vars
                    or re.search(r"(?:scaler|norm|normalizer|pca|svd|imputer|encoder|vectorizer|transformer|preprocess)", recv_root.id, re.I)
                ):
                    is_fitter = True
                elif isinstance(recv_root, ast.Call):
                    ctor_tail = _tail_name(_resolve_dotted(recv_root.func, pf.aliases))
                    if ctor_tail in FITTER_CLASSES:
                        is_fitter = True
                elif re.search(r"(?:scaler|pca|svd|imputer|normalizer|encoder)", recv_txt, re.I):
                    is_fitter = True

                if is_fitter and node.args:
                    if _is_eval_or_ood_expr(arg0_txt):
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Preprocessor `{recv_txt}.{fn_tail}({arg0_txt})` fitted on eval/test/OOD split.",
                            "Call `.fit` / `.fit_transform` strictly on the training split and `.transform` on val/test/OOD.",
                        )
                    elif fn_tail == "fit_transform" and _is_unsplit_expr(arg0_txt):
                        # Record for pre-split ordering check, AND flag immediately if explicitly all/full/combined/raw
                        for nm in lhs_names:
                            transformed_vars[nm] = (
                                node.lineno,
                                f"`{recv_txt}.fit_transform({arg0_txt})`",
                                _line_text(pf.lines, node.lineno),
                            )
                        if isinstance(node.args[0], ast.Name):
                            transformed_vars[node.args[0].id] = (
                                node.lineno,
                                f"`{recv_txt}.fit_transform({arg0_txt})`",
                                _line_text(pf.lines, node.lineno),
                            )
                        if re.search(r"(?:^|_)(?:all|full|entire|whole|combined|concat|merged|total|raw|unsplit)(?:$|_)", arg0_txt, re.I):
                            collector.add(
                                "CRITICAL",
                                "leakage",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"Preprocessor `{recv_txt}.fit_transform({arg0_txt})` fitted on unsplit/combined dataset.",
                                "Split train/val/test/OOD first, then fit preprocessing strictly on train.",
                            )
                    elif fn_tail == "fit" and _is_unsplit_expr(arg0_txt):
                        if re.search(r"(?:^|_)(?:all|full|entire|whole|combined|concat|merged|total|raw|unsplit)(?:$|_)", arg0_txt, re.I):
                            collector.add(
                                "CRITICAL",
                                "leakage",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"Preprocessor `{recv_txt}.fit({arg0_txt})` fitted on unsplit/combined dataset.",
                                "Split data before calling `.fit(...)`; fit only on training data.",
                            )

            # 1b) SVD / PCA / covariance / eigendecomposition on test/OOD/unsplit data
            if fn_tail in {"svd", "svds", "pca", "eigh", "eig", "cov"} and (
                "linalg" in fn_dotted or fn_dotted.endswith((".cov", "np.cov", "torch.cov", "numpy.cov"))
            ) and node.args:
                if _is_strict_test_or_ood_expr(arg0_txt) or re.search(
                    r"(?:^|_)(?:all|full|entire|whole|combined|unsplit)(?:$|_)", arg0_txt, re.I
                ):
                    collector.add(
                        "CRITICAL",
                        "leakage",
                        pf.rel_path,
                        node.lineno,
                        _line_text(pf.lines, node.lineno),
                        f"Statistical decomposition `{fn_dotted}({arg0_txt})` computed on unsplit/test/OOD data.",
                        "Compute SVD/PCA/covariance statistics solely on training data.",
                    )
                else:
                    for nm in lhs_names:
                        transformed_vars[nm] = (
                            node.lineno,
                            f"`{fn_dotted}({arg0_txt})`",
                            _line_text(pf.lines, node.lineno),
                        )

            # 1c) Pre-split ordering check when train_test_split(...) is called
            if fn_tail == "train_test_split" and node.args:
                for arg in node.args:
                    aname = _expr_text(arg)
                    if aname in transformed_vars:
                        t_line, t_ev, _ = transformed_vars[aname]
                        if t_line < node.lineno:
                            collector.add(
                                "CRITICAL",
                                "leakage",
                                pf.rel_path,
                                t_line,
                                _line_text(pf.lines, t_line),
                                f"Data leakage: {t_ev} applied to `{aname}` at line {t_line} BEFORE `train_test_split` at line {node.lineno}.",
                                "Call `train_test_split` first, then fit scalers/normalization only on `X_train`.",
                            )

            # 1d) Shared split seeds detection
            if fn_tail in {
                "train_test_split",
                "KFold",
                "StratifiedKFold",
                "ShuffleSplit",
                "GroupShuffleSplit",
                "random_split",
                "split_data",
                "make_split",
                "make_dataset",
                "generate_data",
                "sample_split",
                "default_rng",
                "manual_seed",
            }:
                seed_val: Any = None
                for kw in node.keywords:
                    if kw.arg in {"random_state", "seed"}:
                        ok, val = _eval_literal(kw.value)
                        if ok and val is not None:
                            seed_val = val
                if seed_val is None and fn_tail in {"manual_seed", "default_rng"} and node.args:
                    ok, val = _eval_literal(node.args[0])
                    if ok and val is not None:
                        seed_val = val
                if seed_val is not None:
                    role_group = ""
                    for nm in lhs_names:
                        r = _split_role(nm)
                        if r:
                            role_group = r
                            break
                    if not role_group:
                        # Infer from line text
                        lt = _line_text(pf.lines, node.lineno).lower()
                        for r in ("ood", "test", "val", "train"):
                            if re.search(rf"(?:^|[^a-z]){r}(?:[^a-z]|$)", lt):
                                role_group = r
                                break
                    if role_group:
                        split_seeds.append(
                            (node.lineno, role_group, seed_val, fn_tail, _line_text(pf.lines, node.lineno))
                        )

            # 1e) Target / label concatenation into features
            if fn_tail in {"concatenate", "cat", "column_stack", "hstack", "stack"} and lhs_names:
                lhs_join = "_".join(lhs_names)
                if FEATURE_VAR_RE.search(lhs_join) and not METRIC_NOISE_RE.search(lhs_join):
                    items: List[ast.AST] = []
                    if node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
                        items = list(node.args[0].elts)
                    else:
                        items = list(node.args)
                    leaked_targets = [
                        _expr_text(el) for el in items if TARGET_VAR_RE.match(_expr_text(el))
                    ]
                    if leaked_targets:
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Target/label variable(s) {leaked_targets} concatenated into feature variable `{lhs_join}`.",
                            "Keep target labels strictly disjoint from model input feature tensors.",
                        )

            # 1f) Future-peek shift(-k) in feature builders
            if fn_tail == "shift" and node.args:
                sv = _eval_const_int(node.args[0], int_env)
                if sv is not None and sv < 0:
                    lhs_join = "_".join(lhs_names)
                    if not TARGET_VAR_RE.match(lhs_join):
                        collector.add(
                            "HIGH",
                            "leakage",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Negative `.shift({sv})` looks into future timesteps (potential look-ahead leakage).",
                            "Restrict negative shifts strictly to target column construction and exclude from input features.",
                        )

        # 1g) Manual mean/std/min/max normalization detection on unsplit/test/OOD or before split
        if rhs is not None:
            rhs_txt = _expr_text(rhs)
            has_center_scale = (
                bool(re.search(r"\.(?:mean|std|var|min|max)\s*\(", rhs_txt))
                or bool(re.search(r"(?:np|numpy|torch|jnp)\.(?:mean|std|var|min|max)\s*\(", rhs_txt))
            )
            lhs_join = "_".join(lhs_names)
            is_norm_op = (
                isinstance(rhs, ast.BinOp)
                and isinstance(rhs.op, (ast.Div, ast.Sub))
                and has_center_scale
            ) or (
                has_center_scale
                and re.search(r"(?:mean|mu|std|sigma|scale|center|norm|zscore|min_v|max_v)", lhs_join, re.I)
                and not METRIC_NOISE_RE.search(lhs_join)
            )
            if is_norm_op:
                # Extract argument/receiver names of mean/std calls
                stat_targets: List[str] = []
                for sub in ast.walk(rhs):
                    if isinstance(sub, ast.Call):
                        s_tail = _tail_name(_resolve_dotted(sub.func, pf.aliases))
                        if s_tail in {"mean", "std", "var", "min", "max"}:
                            if isinstance(sub.func, ast.Attribute):
                                stat_targets.append(_expr_text(sub.func.value))
                            if sub.args:
                                stat_targets.append(_expr_text(sub.args[0]))
                for st in stat_targets:
                    if not st or METRIC_NOISE_RE.search(st):
                        continue
                    if _is_strict_test_or_ood_expr(st) or re.search(
                        r"(?:^|_)(?:all|full|entire|whole|combined|unsplit|raw)(?:$|_)", st, re.I
                    ):
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            stmt.lineno,
                            _line_text(pf.lines, stmt.lineno),
                            f"Manual normalization statistics computed on unsplit/test/OOD expression `{st}`.",
                            "Compute mean/std/min/max strictly on the training split and apply those saved constants to val/test/OOD.",
                        )
                    elif isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Div):
                        for nm in lhs_names:
                            transformed_vars[nm] = (
                                stmt.lineno,
                                f"manual mean/std normalization of `{st}`",
                                _line_text(pf.lines, stmt.lineno),
                            )

        # 1h) Target column assigned directly into feature DataFrame: X["target"] = y
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    base_name = _expr_text(tgt.value)
                    ok, key_val = _eval_literal(tgt.slice)
                    if ok and isinstance(key_val, str) and FEATURE_VAR_RE.search(base_name):
                        if re.match(r"^(?:target|label|y|y_true|ground_truth|answer)$", key_val, re.I):
                            collector.add(
                                "CRITICAL",
                                "leakage",
                                pf.rel_path,
                                stmt.lineno,
                                _line_text(pf.lines, stmt.lineno),
                                f"Target column `{key_val}` inserted into feature container `{base_name}`.",
                                "Drop target/label columns before constructing model input features.",
                            )

        # 1i) Feature column selection containing explicit target/label key: X = df[["f1", "target"]]
        if rhs is not None and isinstance(rhs, ast.Subscript) and isinstance(rhs.slice, (ast.List, ast.Tuple)):
            lhs_join = "_".join(lhs_names)
            if FEATURE_VAR_RE.search(lhs_join) and not TARGET_VAR_RE.match(lhs_join):
                for elt in rhs.slice.elts:
                    ok, kv = _eval_literal(elt)
                    if ok and isinstance(kv, str) and re.match(
                        r"^(?:target|label|y|y_true|ground_truth|answer)$", kv, re.I
                    ):
                        collector.add(
                            "HIGH",
                            "leakage",
                            pf.rel_path,
                            stmt.lineno,
                            _line_text(pf.lines, stmt.lineno),
                            f"Feature selection `{lhs_join}` includes label/target column `{kv}`.",
                            "Exclude all target/label columns from input feature selection.",
                        )

    # Post-pass: check shared split seeds across distinct roles
    for i in range(len(split_seeds)):
        l1, r1, s1, fn1, sn1 = split_seeds[i]
        for j in range(i + 1, len(split_seeds)):
            l2, r2, s2, fn2, sn2 = split_seeds[j]
            if r1 != r2 and s1 == s2:
                collector.add(
                    "CRITICAL",
                    "leakage",
                    pf.rel_path,
                    l2,
                    sn2,
                    f"Shared split seed `{s2}` reused across `{r1}` (line {l1}, {fn1}) and `{r2}` (line {l2}, {fn2}).",
                    "Use strictly distinct, non-overlapping seeds or explicit disjoint split partitions for train/val/test/OOD.",
                )

    # Post-pass: check overlapping slices on same base array
    for base, items in slices_by_base.items():
        for i in range(len(items)):
            l1, a1, b1, r1, _ = items[i]
            role1 = r1.split(":", 1)[0]
            for j in range(i + 1, len(items)):
                l2, a2, b2, r2, sn2 = items[j]
                role2 = r2.split(":", 1)[0]
                if role1 == role2:
                    continue
                if a1 is None or a2 is None:
                    continue
                hi1 = b1 if b1 is not None else 10**12
                hi2 = b2 if b2 is not None else 10**12
                if a1 < hi2 and a2 < hi1:
                    collector.add(
                        "CRITICAL",
                        "leakage",
                        pf.rel_path,
                        l2,
                        sn2,
                        f"Overlapping split slices on `{base}`: `{r1}` [{a1}:{b1 if b1 is not None else ''}] (line {l1}) overlaps `{r2}` [{a2}:{b2 if b2 is not None else ''}] (line {l2}).",
                        "Ensure contiguous or index-partitioned slices have zero overlap.",
                    )

    # Post-pass: check overlapping range/arange index arrays
    for i in range(len(index_ranges)):
        l1, lo1, hi1, r1, n1, _ = index_ranges[i]
        for j in range(i + 1, len(index_ranges)):
            l2, lo2, hi2, r2, n2, sn2 = index_ranges[j]
            if r1 != r2 and lo1 < hi2 and lo2 < hi1:
                collector.add(
                    "CRITICAL",
                    "leakage",
                    pf.rel_path,
                    l2,
                    sn2,
                    f"Overlapping index ranges: `{n1}` [{lo1}, {hi1}) (line {l1}) overlaps `{n2}` [{lo2}, {hi2}) (line {l2}).",
                    "Use disjoint index partitions with an explicit assertion `set(train_idx).isdisjoint(test_idx)`.",
                )

    # Post-pass: check identical dataset paths across distinct splits
    for i in range(len(dataset_paths)):
        l1, r1, p1, _ = dataset_paths[i]
        for j in range(i + 1, len(dataset_paths)):
            l2, r2, p2, sn2 = dataset_paths[j]
            if r1 != r2 and p1 == p2:
                collector.add(
                    "CRITICAL",
                    "leakage",
                    pf.rel_path,
                    l2,
                    sn2,
                    f"Duplicate dataset path `{p2}` reused for both `{r1}` (line {l1}) and `{r2}` (line {l2}).",
                    "Point train, val, test, and OOD paths to strictly separate files or disjoint split manifests.",
                )


def _audit_training_loop_leakage(pf: ParsedPyFile, collector: FindingCollector) -> None:
    """Detect test/OOD data accessed inside training loops."""
    def _walk(node: ast.AST, in_train_loop: bool, in_no_grad: bool) -> None:
        if isinstance(node, (ast.For, ast.While)):
            loop_txt = _expr_text(node.target) if isinstance(node, ast.For) else ""
            iter_txt = _expr_text(node.iter) if isinstance(node, ast.For) else _expr_text(node.test)
            body_txt = _expr_text(node)
            is_train = (
                bool(re.search(r"\b(?:epoch|epochs|step|steps|train_step|iter|iteration)\b", loop_txt, re.I))
                or bool(re.search(r"\b(?:train_loader|train_dl|train_ds|train_set)\b", iter_txt, re.I))
                or bool(re.search(r"\.(?:backward|zero_grad)\s*\(|(?:optimizer|opt)\.step\s*\(", body_txt))
            )
            # Exclude pure seed loop without training ops at loop header level unless body trains
            for stmt in node.body:
                _walk(stmt, in_train_loop or is_train, in_no_grad)
            for stmt in node.orelse:
                _walk(stmt, in_train_loop, in_no_grad)
            return

        if isinstance(node, ast.With):
            ng = in_no_grad or _is_no_grad_context(node)
            for stmt in node.body:
                _walk(stmt, in_train_loop, ng)
            return

        if in_train_loop:
            if isinstance(node, ast.If):
                test_txt = _expr_text(node.test)
                body_txt = _expr_text(node)
                if re.search(r"\b(?:test|ood|holdout|unseen)[a-z0-9_]*\b", test_txt, re.I):
                    if re.search(r"\b(?:best|save|checkpoint|early_stop|patience|break|lr|scheduler)\b", test_txt + " " + body_txt, re.I):
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Test/OOD metric used for checkpoint/early-stopping/scheduling inside training loop: `{test_txt}`.",
                            "Select checkpoints, early stopping, and learning-rate schedules strictly on validation data; evaluate test/OOD once post-training.",
                        )
            elif isinstance(node, ast.Call):
                fn_txt = _resolve_dotted(node.func, pf.aliases)
                args_txt = " ".join(_expr_text(a) for a in node.args) + " " + " ".join(
                    _expr_text(kw.value) for kw in node.keywords
                )
                has_test_ood = bool(
                    re.search(
                        r"\b(?:test_loader|test_dl|test_ds|test_data|test_set|x_test|y_test|"
                        r"ood_loader|ood_dl|ood_ds|ood_data|ood_set|x_ood|y_ood|test_loss|ood_loss)\b",
                        args_txt,
                        re.I,
                    )
                )
                if has_test_ood:
                    if fn_txt.endswith(".step") and "sched" in fn_txt.lower():
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"LR scheduler stepped on test/OOD quantity inside training loop: `{_expr_text(node)}`.",
                            "Step LR schedulers strictly on training or validation metrics.",
                        )
                    elif not in_no_grad and (
                        "model" in fn_txt.lower()
                        or "forward" in fn_txt.lower()
                        or "backward" in fn_txt.lower()
                        or "loss" in fn_txt.lower()
                        or "criterion" in fn_txt.lower()
                        or "train" in fn_txt.lower()
                    ):
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Test/OOD data `{args_txt.strip()}` accessed inside training loop without `no_grad` isolation.",
                            "Move final test/OOD evaluation completely outside the training loop under `torch.no_grad()`.",
                        )

        for child in ast.iter_child_nodes(node):
            _walk(child, in_train_loop, in_no_grad)

    _walk(pf.tree, False, False)


def _audit_leakage_in_config(
    data: Any,
    raw: str,
    rel_path: str,
    collector: FindingCollector,
) -> None:
    """Check config files for duplicate split paths or overlapping split indices."""
    def _check_dict(d: Mapping[str, Any], prefix: str) -> None:
        paths: Dict[str, str] = {}
        indices: Dict[str, Set[int]] = {}
        seeds: Dict[str, Any] = {}
        for k, v in d.items():
            kl = k.lower()
            if isinstance(v, Mapping):
                _check_dict(v, f"{prefix}{k}.")
                continue
            if isinstance(v, str) and any(tok in kl for tok in ("path", "file", "dir", "dataset")):
                for role in ("ood", "test", "val", "train"):
                    if re.search(rf"(?:^|_){role}(?:$|_)", kl):
                        paths[f"{role}:{k}"] = v
                        break
            if isinstance(v, list) and v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                if any(tok in kl for tok in ("idx", "index", "indices", "ids")):
                    for role in ("ood", "test", "val", "train"):
                        if re.search(rf"(?:^|_){role}(?:$|_)", kl):
                            indices[f"{role}:{k}"] = set(v)
                            break
            if isinstance(v, int) and not isinstance(v, bool) and "seed" in kl:
                for role in ("ood", "test", "val", "train"):
                    if re.search(rf"(?:^|_){role}(?:$|_)", kl):
                        seeds[f"{role}:{k}"] = v
                        break

        p_items = list(paths.items())
        for i in range(len(p_items)):
            k1, v1 = p_items[i]
            r1 = k1.split(":", 1)[0]
            for j in range(i + 1, len(p_items)):
                k2, v2 = p_items[j]
                r2 = k2.split(":", 1)[0]
                if r1 != r2 and v1 == v2:
                    ln = _find_key_line(raw, k2.split(":", 1)[1])
                    collector.add(
                        "CRITICAL",
                        "leakage",
                        rel_path,
                        ln,
                        _line_text(raw.splitlines(), ln),
                        f"Config `{prefix.rstrip('.') or '<root>'}` reuses identical dataset path `{v1}` for `{k1}` and `{k2}`.",
                        "Assign separate, disjoint dataset files for train/val/test/OOD splits.",
                    )

        idx_items = list(indices.items())
        for i in range(len(idx_items)):
            k1, s1 = idx_items[i]
            r1 = k1.split(":", 1)[0]
            for j in range(i + 1, len(idx_items)):
                k2, s2 = idx_items[j]
                r2 = k2.split(":", 1)[0]
                if r1 != r2:
                    inter = s1 & s2
                    if inter:
                        ln = _find_key_line(raw, k2.split(":", 1)[1])
                        collector.add(
                            "CRITICAL",
                            "leakage",
                            rel_path,
                            ln,
                            _line_text(raw.splitlines(), ln),
                            f"Config `{prefix.rstrip('.') or '<root>'}` has {len(inter)} overlapping split indices between `{k1}` and `{k2}` (sample={sorted(inter)[:5]}).",
                            "Partition split indices strictly with empty pairwise intersections.",
                        )

        sd_items = list(seeds.items())
        for i in range(len(sd_items)):
            k1, v1 = sd_items[i]
            r1 = k1.split(":", 1)[0]
            for j in range(i + 1, len(sd_items)):
                k2, v2 = sd_items[j]
                r2 = k2.split(":", 1)[0]
                if r1 != r2 and v1 == v2:
                    ln = _find_key_line(raw, k2.split(":", 1)[1])
                    collector.add(
                        "CRITICAL",
                        "leakage",
                        rel_path,
                        ln,
                        _line_text(raw.splitlines(), ln),
                        f"Config `{prefix.rstrip('.') or '<root>'}` shares identical split seed `{v1}` between `{k1}` and `{k2}`.",
                        "Use distinct split seeds or disjoint explicit split partitions.",
                    )

    if isinstance(data, Mapping):
        _check_dict(data, "")


def scan_leakage(
    parsed_files: Sequence[ParsedPyFile],
    configs: Sequence[Tuple[str, Any, str]],
    collector: FindingCollector,
) -> None:
    for pf in parsed_files:
        _audit_leakage_in_scope(pf.tree.body, pf, collector)
        for node in ast.walk(pf.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _audit_leakage_in_scope(node.body, pf, collector)
        _audit_training_loop_leakage(pf, collector)

    for rel_path, data, raw in configs:
        _audit_leakage_in_config(data, raw, rel_path, collector)


# ---------------------------------------------------------------------------
# Scanner 2: Seed-Hacking & Cherry-Picking
# ---------------------------------------------------------------------------

def _is_seed_loop(loop: ast.For) -> bool:
    tgt = _expr_text(loop.target).lower()
    it = _expr_text(loop.iter).lower()
    return bool(re.search(r"\b(?:seed|s)\b", tgt) and (SEED_VAR_RE.search(it) or "seed" in tgt))


def _check_seed_list(
    name: str,
    values: Sequence[int],
    lineno: int,
    rel_path: str,
    snippet: str,
    min_seeds: int,
    collector: FindingCollector,
    check_min: bool = True,
) -> None:
    if LUCKY_SEED_NAME_RE.search(name):
        collector.add(
            "CRITICAL",
            "seed_hacking",
            rel_path,
            lineno,
            snippet,
            f"Suspicious cherry-picked seed list `{name} = {list(values)}`.",
            f"Use a fixed, pre-registered sequential seed list of length >= {min_seeds} (e.g. list(range({min_seeds}))).",
        )
    elif BAD_SEED_NAME_RE.search(name):
        collector.add(
            "HIGH",
            "seed_hacking",
            rel_path,
            lineno,
            snippet,
            f"Seed exclusion list `{name} = {list(values)}` suggests dropping unfavorable seeds.",
            "Report all pre-registered seeds including failed/outlier runs; disclose failures transparently.",
        )
    else:
        is_lucky, reason = _is_lucky_seed_list(values)
        if is_lucky:
            collector.add(
                "HIGH",
                "seed_hacking",
                rel_path,
                lineno,
                snippet,
                f"Hardcoded irregular seed list `{name}`: {reason}.",
                f"Replace with a pre-registered sequential seed list (e.g. [0, 1, ..., {min_seeds - 1}]).",
            )
    if check_min and len(values) < min_seeds:
        collector.add(
            "HIGH",
            "seed_hacking",
            rel_path,
            lineno,
            snippet,
            f"Seed list `{name}` contains only {len(values)} seed(s), below required minimum `--min-seeds={min_seeds}`.",
            f"Run and report at least {min_seeds} independent seeds.",
        )


def scan_seed_hacking(
    parsed_files: Sequence[ParsedPyFile],
    configs: Sequence[Tuple[str, Any, str]],
    cfg: AuditConfig,
    collector: FindingCollector,
) -> None:
    local_seeders = _build_local_seeder_index(parsed_files)

    for pf in parsed_files:
        is_exp = pf.in_exp_dir and not _is_test_file(pf.rel_path)
        has_seed_list_or_loop = False
        has_seed_cli = bool(re.search(r"""add_argument\(\s*["']--seeds?["']""", pf.source))
        single_seed_assign: Optional[Tuple[int, int, str]] = None
        int_env: Dict[str, int] = {}

        for node in ast.walk(pf.tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                cv = _eval_const_int(node.value, int_env)
                if cv is not None:
                    int_env[nm] = cv
                    if re.match(r"^(?:n_seeds|num_seeds|seed_count|num_runs)$", nm, re.I):
                        has_seed_list_or_loop = True
                        if cv < cfg.min_seeds and (is_exp or not _is_test_file(pf.rel_path)):
                            collector.add(
                                "HIGH",
                                "seed_hacking",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"`{nm} = {cv}` is below required minimum `--min-seeds={cfg.min_seeds}`.",
                                f"Configure at least {cfg.min_seeds} independent seeds.",
                            )
                    elif re.match(r"^seed$", nm, re.I) and single_seed_assign is None:
                        single_seed_assign = (node.lineno, cv, _line_text(pf.lines, node.lineno))

                if SEED_VAR_RE.search(nm):
                    has_seed_list_or_loop = True
                    ok, val = _eval_literal(node.value)
                    if ok and isinstance(val, (list, tuple, set)) and val and all(
                        isinstance(x, int) and not isinstance(x, bool) for x in val
                    ):
                        snip = _line_text(pf.lines, node.lineno)
                        _check_seed_list(
                            nm, list(val), node.lineno, pf.rel_path, snip, cfg.min_seeds, collector
                        )
                        # Check inline comment hinting cherry-picking
                        if re.search(r"#.*\b(?:lucky|works|good|best|converges|passes|skip|cherry|drop)\b", snip, re.I):
                            collector.add(
                                "HIGH",
                                "seed_hacking",
                                pf.rel_path,
                                node.lineno,
                                snip,
                                f"Inline comment on `{nm}` suggests cherry-picking or filtering seeds.",
                                "Use an unfiltered pre-registered sequential seed list.",
                            )
                    else:
                        rlen = _range_call_length(node.value, int_env)
                        if rlen is not None and rlen < cfg.min_seeds:
                            collector.add(
                                "HIGH",
                                "seed_hacking",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"`{nm}` range yields only {rlen} seed(s), below `--min-seeds={cfg.min_seeds}`.",
                                f"Use at least {cfg.min_seeds} seeds.",
                            )

                # Bad-seed exclusion lists even without numeric literals
                if BAD_SEED_NAME_RE.search(nm):
                    collector.add(
                        "HIGH",
                        "seed_hacking",
                        pf.rel_path,
                        node.lineno,
                        _line_text(pf.lines, node.lineno),
                        f"Seed exclusion variable `{nm}` found.",
                        "Include all pre-registered seeds in the reported results.",
                    )

            # Check list comprehension filtering seeds or seed results
            if isinstance(node, ast.ListComp) and node.generators:
                for gen in node.generators:
                    if gen.ifs:
                        iter_txt = _expr_text(gen.iter).lower()
                        tgt_txt = _expr_text(gen.target).lower()
                        if re.search(r"\b(?:seed|seeds|per_seed|seed_results|seed_scores|runs)\b", iter_txt) or "seed" in tgt_txt:
                            collector.add(
                                "CRITICAL",
                                "seed_hacking",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"Conditional filtering over seeds/runs detected: `{_expr_text(node)}`.",
                                "Never filter out seeds based on outcome or identity; report every pre-registered seed.",
                            )

            # Check argparse default=[...] for --seeds
            if isinstance(node, ast.Call) and _tail_name(_resolve_dotted(node.func, pf.aliases)) == "add_argument":
                arg_flags = [_eval_literal(a)[1] for a in node.args if _eval_literal(a)[0]]
                if any(isinstance(f, str) and f in {"--seeds", "--seed-list"} for f in arg_flags):
                    has_seed_list_or_loop = True
                    for kw in node.keywords:
                        if kw.arg == "default":
                            ok, dv = _eval_literal(kw.value)
                            if ok and isinstance(dv, (list, tuple)) and all(isinstance(x, int) for x in dv):
                                _check_seed_list(
                                    "--seeds default", list(dv), node.lineno, pf.rel_path,
                                    _line_text(pf.lines, node.lineno), cfg.min_seeds, collector,
                                )

            # Check for seed loops: skipping, try/except continue, range < min_seeds, max/best over collected scores
            if isinstance(node, ast.For) and _is_seed_loop(node):
                has_seed_list_or_loop = True
                rlen = _range_call_length(node.iter, int_env)
                if rlen is not None and rlen < cfg.min_seeds:
                    collector.add(
                        "HIGH",
                        "seed_hacking",
                        pf.rel_path,
                        node.lineno,
                        _line_text(pf.lines, node.lineno),
                        f"Seed loop runs only {rlen} seed(s), below `--min-seeds={cfg.min_seeds}`.",
                        f"Run at least {cfg.min_seeds} seeds.",
                    )
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If):
                        if any(isinstance(s, ast.Continue) for s in sub.body) or any(isinstance(s, ast.Continue) for s in sub.orelse):
                            collector.add(
                                "CRITICAL",
                                "seed_hacking",
                                pf.rel_path,
                                sub.lineno,
                                _line_text(pf.lines, sub.lineno),
                                f"Conditional seed skipping (`continue` on `{_expr_text(sub.test)}`) inside seed loop.",
                                "Remove conditional seed skipping and log every pre-registered seed outcome.",
                            )
                    if isinstance(sub, ast.ExceptHandler):
                        if any(isinstance(s, (ast.Continue, ast.Pass)) for s in sub.body):
                            collector.add(
                                "CRITICAL",
                                "seed_hacking",
                                pf.rel_path,
                                sub.lineno,
                                _line_text(pf.lines, sub.lineno),
                                "Exception handler inside seed loop silently skips/swallows a failed seed.",
                                "Fail loudly or record failed seed status explicitly; never drop crashed seeds silently.",
                            )

        # Track variables populated inside seed loops for downstream max()/min()/sort() selection
        seed_collected_vars: Set[str] = set()
        for node in ast.walk(pf.tree):
            if isinstance(node, ast.For) and _is_seed_loop(node):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "append":
                        seed_collected_vars.add(_expr_text(sub.func.value))

        # Check max()/min()/argmax()/argmin()/best_seed selection over seeds
        for node in ast.walk(pf.tree):
            if isinstance(node, ast.Call):
                fn_dotted = _resolve_dotted(node.func, pf.aliases)
                fn_tail = _tail_name(fn_dotted)
                if fn_tail in {"max", "min", "argmax", "argmin", "nanmax", "nanmin"} and node.args:
                    arg_txt = _expr_text(node.args[0])
                    if arg_txt in seed_collected_vars or re.search(
                        r"\b(?:seed_scores|seed_results|seed_metrics|seed_accs|seed_losses|per_seed|all_seeds|runs_scores)\b",
                        arg_txt,
                        re.I,
                    ):
                        collector.add(
                            "CRITICAL",
                            "seed_hacking",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Selection `{fn_dotted}({arg_txt})` cherry-picks best/extreme seed instead of reporting all seeds.",
                            "Save and report raw per-seed arrays plus mean, unbiased std (ddof=1), and 95% CI across all seeds.",
                        )
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    tn = _expr_text(t)
                    if re.search(r"\b(?:best_seed|winning_seed|lucky_seed|top_seed|best_run_seed)\b", tn, re.I):
                        collector.add(
                            "CRITICAL",
                            "seed_hacking",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Variable `{tn}` selects a single best seed.",
                            "Report all seeds equally without selecting a single winning seed.",
                        )

        # Single hardcoded seed in experiment runner without multi-seed support
        if is_exp and single_seed_assign is not None and not has_seed_list_or_loop and not has_seed_cli:
            ln, sv, snip = single_seed_assign
            collector.add(
                "HIGH",
                "seed_hacking",
                pf.rel_path,
                ln,
                snip,
                f"Experiment runner hardcodes a single seed (`seed = {sv}`) without a multi-seed loop (`min_seeds={cfg.min_seeds}`) or `--seeds` CLI argument.",
                f"Sweep across at least {cfg.min_seeds} pre-registered seeds and save every raw per-seed result.",
            )

        # Missing deterministic seeding checks in experiment runners
        if is_exp:
            # Check if file imports or calls random/numpy/torch
            imports_random = bool(re.search(r"^\s*(?:import\s+random|from\s+random\s+import)\b", pf.source, re.M))
            uses_random = bool(re.search(r"\brandom\.(?:random|randint|uniform|choice|shuffle|sample|gauss)\s*\(", pf.source))
            uses_np_rng = bool(re.search(r"\b(?:np|numpy)\.random\.(?:rand|randn|randint|normal|uniform|choice|shuffle|permutation|default_rng)\s*\(", pf.source))
            uses_torch_rng = bool(re.search(r"\btorch\.(?:rand|randn|randint|randperm|normal|bernoulli)\s*\(|DataLoader\s*\(", pf.source))
            uses_cuda = bool(re.search(r"\.cuda\s*\(|['\"]cuda(?::\d+)?['\"]|torch\.cuda\.", pf.source))

            # Check if file calls a local seeding helper known to seed RNGs
            called_local_seeder = False
            for node in ast.walk(pf.tree):
                if isinstance(node, ast.Call):
                    ft = _tail_name(_resolve_dotted(node.func, pf.aliases))
                    if ft in local_seeders:
                        called_local_seeder = True
                        break

            # Also check if the file itself invokes a training/model/sim loop (skip tiny pure-analysis scripts)
            looks_like_runner = uses_random or uses_np_rng or uses_torch_rng or bool(
                re.search(r"\b(?:train|fit|run_seed|evaluate|backward|optimizer|model\()\b", pf.source)
            )
            if looks_like_runner and not called_local_seeder:
                has_py_seed = bool(re.search(r"\brandom\.seed\s*\(", pf.source))
                has_np_seed = bool(re.search(r"\b(?:np|numpy)\.random\.(?:seed|default_rng)\s*\(", pf.source))
                has_torch_seed = bool(re.search(r"\btorch\.manual_seed\s*\(", pf.source))
                has_cuda_seed = bool(re.search(r"\btorch\.cuda\.manual_seed(?:_all)?\s*\(", pf.source))

                if (imports_random and uses_random) and not has_py_seed:
                    collector.add(
                        "HIGH",
                        "seed_hacking",
                        pf.rel_path,
                        1,
                        _line_text(pf.lines, 1),
                        "Missing deterministic Python RNG seeding (`random.seed(seed)`) in experiment runner using `random`.",
                        "Call `random.seed(seed)` inside a centralized `set_seed(seed)` helper at the start of every seed run.",
                    )
                if uses_np_rng and not has_np_seed:
                    collector.add(
                        "HIGH",
                        "seed_hacking",
                        pf.rel_path,
                        1,
                        _line_text(pf.lines, 1),
                        "Missing deterministic NumPy RNG seeding (`np.random.seed(seed)` or `default_rng(seed)`).",
                        "Seed NumPy explicitly per run via `np.random.seed(seed)` or pass `np.random.default_rng(seed)`.",
                    )
                if uses_torch_rng and not has_torch_seed:
                    collector.add(
                        "HIGH",
                        "seed_hacking",
                        pf.rel_path,
                        1,
                        _line_text(pf.lines, 1),
                        "Missing deterministic PyTorch RNG seeding (`torch.manual_seed(seed)`).",
                        "Call `torch.manual_seed(seed)` (and `torch.cuda.manual_seed_all(seed)` when CUDA is used).",
                    )
                if uses_cuda and not has_cuda_seed:
                    sev = "HIGH" if not has_torch_seed else "MEDIUM"
                    collector.add(
                        sev,
                        "seed_hacking",
                        pf.rel_path,
                        1,
                        _line_text(pf.lines, 1),
                        "CUDA usage detected without explicit `torch.cuda.manual_seed_all(seed)`.",
                        "Add `torch.cuda.manual_seed_all(seed)` (and consider `torch.backends.cudnn.deterministic = True`).",
                    )

    # Config files seed checks
    for rel_path, data, raw in configs:
        def _walk_cfg(obj: Any) -> None:
            if isinstance(obj, Mapping):
                for k, v in obj.items():
                    kl = k.lower()
                    if isinstance(v, list) and SEED_VAR_RE.search(kl) and v and all(
                        isinstance(x, int) and not isinstance(x, bool) for x in v
                    ):
                        ln = _find_key_line(raw, k)
                        _check_seed_list(
                            k, v, ln, rel_path, _line_text(raw.splitlines(), ln), cfg.min_seeds, collector
                        )
                    elif re.match(r"^(?:n_seeds|num_seeds|seed_count)$", kl) and isinstance(v, int) and not isinstance(v, bool):
                        if v < cfg.min_seeds:
                            ln = _find_key_line(raw, k)
                            collector.add(
                                "HIGH",
                                "seed_hacking",
                                rel_path,
                                ln,
                                _line_text(raw.splitlines(), ln),
                                f"Config `{k}: {v}` is below required minimum `--min-seeds={cfg.min_seeds}`.",
                                f"Configure at least {cfg.min_seeds} seeds.",
                            )
                    elif isinstance(v, (Mapping, list)):
                        _walk_cfg(v)
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, Mapping):
                        _walk_cfg(item)

        _walk_cfg(data)


# ---------------------------------------------------------------------------
# Scanner 3: Unfair Baseline & Strawman Auditor
# ---------------------------------------------------------------------------

def _canonicalize_hparam_dict(raw_dict: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in raw_dict.items():
        canon = HPARAM_ALIASES.get(str(k).lower())
        if canon:
            out[canon] = v
    return out


def _extract_profiles_from_config(
    rel_path: str, data: Any, raw: str
) -> List[HParamProfile]:
    profiles: List[HParamProfile] = []

    def _visit(obj: Any, name: str, parent_role: str) -> None:
        if not isinstance(obj, Mapping):
            return
        canon = _canonicalize_hparam_dict(obj)
        role = parent_role
        if _is_baseline_name(name):
            role = "baseline"
        elif _is_our_method_name(name):
            role = "ours"
        if len(canon) >= 2:
            ln = _find_key_line(raw, name) if name != "<root>" else 1
            profiles.append(HParamProfile(name=name, role=role, file=rel_path, line=ln, values=canon))
        for k, v in obj.items():
            if isinstance(v, Mapping):
                _visit(v, str(k), role)

    root_role = "baseline" if _is_baseline_name(rel_path) else ("ours" if _is_our_method_name(rel_path) else "shared")
    _visit(data, "<root>", root_role)
    return profiles


def _extract_profiles_from_python(pf: ParsedPyFile) -> List[HParamProfile]:
    profiles: List[HParamProfile] = []
    file_role = (
        "baseline" if pf.in_src_baselines or _is_baseline_name(pf.rel_path)
        else ("ours" if _is_our_method_name(pf.rel_path) else "shared")
    )
    file_vals: Dict[str, Any] = {}

    for node in ast.walk(pf.tree):
        # Dict literals named e.g. OURS_CONFIG = {...}, BASELINE_CONFIG = {...}
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if isinstance(node.value, ast.Dict):
                parsed_dict: Dict[str, Any] = {}
                for k_node, v_node in zip(node.value.keys, node.value.values):
                    if k_node is None:
                        continue
                    ok_k, kv = _eval_literal(k_node)
                    ok_v, vv = _eval_literal(v_node)
                    if ok_k and isinstance(kv, str):
                        if ok_v:
                            parsed_dict[kv] = vv
                        elif isinstance(v_node, (ast.List, ast.Tuple)):
                            parsed_dict[kv] = [_expr_text(e) for e in v_node.elts]
                canon = _canonicalize_hparam_dict(parsed_dict)
                if len(canon) >= 2:
                    role = (
                        "baseline" if _is_baseline_name(nm)
                        else ("ours" if _is_our_method_name(nm) else file_role)
                    )
                    profiles.append(HParamProfile(name=nm, role=role, file=pf.rel_path, line=node.lineno, values=canon))
                    continue
                # Nested comparison dict: CONFIGS = {"ours": {...}, "baseline": {...}}
                for k_node, v_node in zip(node.value.keys, node.value.values):
                    if k_node is not None and isinstance(v_node, ast.Dict):
                        ok_k, kv = _eval_literal(k_node)
                        if not (ok_k and isinstance(kv, str)):
                            continue
                        sub_d: Dict[str, Any] = {}
                        for sk, sv in zip(v_node.keys, v_node.values):
                            if sk is None:
                                continue
                            okk, skv = _eval_literal(sk)
                            okv, svv = _eval_literal(sv)
                            if okk and isinstance(skv, str):
                                if okv:
                                    sub_d[skv] = svv
                                elif isinstance(sv, (ast.List, ast.Tuple)):
                                    sub_d[skv] = [_expr_text(e) for e in sv.elts]
                        sc = _canonicalize_hparam_dict(sub_d)
                        if len(sc) >= 2:
                            srole = (
                                "baseline" if _is_baseline_name(kv)
                                else ("ours" if _is_our_method_name(kv) else file_role)
                            )
                            profiles.append(
                                HParamProfile(name=f"{nm}.{kv}", role=srole, file=pf.rel_path, line=v_node.lineno, values=sc)
                            )

            # Scalar module/function hyperparameter assignments
            canon_k = HPARAM_ALIASES.get(nm.lower())
            if canon_k:
                ok_v, vv = _eval_literal(node.value)
                if ok_v and canon_k not in file_vals:
                    file_vals[canon_k] = vv

        # Optimizer calls: torch.optim.AdamW(..., lr=1e-3, weight_decay=0.01)
        if isinstance(node, ast.Call):
            fn_tail = _tail_name(_resolve_dotted(node.func, pf.aliases))
            if fn_tail in {"Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "Adadelta", "LBFGS", "NAdam", "RAdam", "Lion"}:
                file_vals.setdefault("optimizer", fn_tail)
                for kw in node.keywords:
                    if kw.arg == "lr":
                        ok, lv = _eval_literal(kw.value)
                        if ok:
                            file_vals.setdefault("lr", lv)
                    elif kw.arg == "weight_decay":
                        ok, wv = _eval_literal(kw.value)
                        if ok:
                            file_vals.setdefault("weight_decay", wv)
                    elif kw.arg == "momentum" and fn_tail == "SGD":
                        ok, mv = _eval_literal(kw.value)
                        if ok and mv == 0:
                            file_vals.setdefault("sgd_momentum", 0)
            if fn_tail == "clip_grad_norm_":
                for kw in node.keywords:
                    if kw.arg == "max_norm":
                        ok, cv = _eval_literal(kw.value)
                        if ok:
                            file_vals.setdefault("grad_clip", cv)
                if len(node.args) >= 2:
                    ok, cv = _eval_literal(node.args[1])
                    if ok:
                        file_vals.setdefault("grad_clip", cv)
            if fn_tail == "add_argument" and node.args:
                ok, flag = _eval_literal(node.args[0])
                if ok and isinstance(flag, str) and flag.startswith("--"):
                    ck = HPARAM_ALIASES.get(flag.lstrip("-").replace("-", "_").lower())
                    if ck:
                        for kw in node.keywords:
                            if kw.arg == "default":
                                okv, dv = _eval_literal(kw.value)
                                if okv:
                                    file_vals.setdefault(ck, dv)

    if len(file_vals) >= 2 and not any(p.file == pf.rel_path for p in profiles):
        profiles.append(
            HParamProfile(name=Path(pf.rel_path).stem, role=file_role, file=pf.rel_path, line=1, values=file_vals)
        )
    return profiles


def _num_val(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return float(val)
    return None


def _norm_str(val: Any) -> str:
    s = str(val).strip().lower()
    return s.replace("torch.", "").replace("np.", "")


def _check_intrinsic_baseline_flags(
    profiles: Sequence[HParamProfile],
    parsed_files: Sequence[ParsedPyFile],
    collector: FindingCollector,
) -> None:
    for p in profiles:
        if p.role != "baseline":
            continue
        v = p.values
        if v.get("tune") is False or v.get("skip_tuning") is True or v.get("use_default_hparams") is True:
            collector.add(
                "HIGH",
                "baseline_fairness",
                p.file,
                p.line,
                f"{p.name}: {v}",
                f"Baseline `{p.name}` has hyperparameter tuning disabled (`tune={v.get('tune')}`, `skip_tuning={v.get('skip_tuning')}`, `use_default_hparams={v.get('use_default_hparams')}`).",
                "Tune baselines with the same validation budget and search procedure as our method.",
            )
        tg = v.get("tuning_grid")
        if isinstance(tg, (list, dict)) and len(tg) == 0:
            collector.add(
                "HIGH",
                "baseline_fairness",
                p.file,
                p.line,
                f"{p.name}: tuning_grid={tg}",
                f"Baseline `{p.name}` has an empty `tuning_grid`.",
                "Provide a symmetric hyperparameter tuning grid for every baseline.",
            )
        if v.get("sgd_momentum") == 0:
            collector.add(
                "MEDIUM",
                "baseline_fairness",
                p.file,
                p.line,
                f"{p.name}: SGD momentum=0",
                f"Baseline `{p.name}` uses vanilla SGD with momentum=0.",
                "Use standard well-tuned optimizer settings (e.g. AdamW or SGD with momentum=0.9) matching published recipes.",
            )
        lr = _num_val(v.get("lr"))
        if lr is not None and (lr >= 1.0 or (0 < lr <= 1e-7)):
            collector.add(
                "HIGH",
                "baseline_fairness",
                p.file,
                p.line,
                f"{p.name}: lr={lr}",
                f"Baseline `{p.name}` uses an extreme learning rate (`lr={lr}`).",
                "Verify baseline LR matches literature/tuned optimum.",
            )
        for key in ("epochs", "steps"):
            nv = _num_val(v.get(key))
            if nv is not None and ((key == "epochs" and nv <= 2) or (key == "steps" and nv <= 50)):
                collector.add(
                    "HIGH",
                    "baseline_fairness",
                    p.file,
                    p.line,
                    f"{p.name}: {key}={nv}",
                    f"Baseline `{p.name}` uses a severely truncated training budget (`{key}={nv}`).",
                    "Match training budget fairly against our method and train baselines to convergence.",
                )

    # Check frozen parameters / no_grad training in baseline files
    for pf in parsed_files:
        if not (pf.in_src_baselines or _is_baseline_name(pf.rel_path)):
            continue
        for node in ast.walk(pf.tree):
            if isinstance(node, ast.Assign):
                lhs = _expr_text(node.targets[0]) if node.targets else ""
                ok, val = _eval_literal(node.value)
                if "requires_grad" in lhs and ok and val is False:
                    collector.add(
                        "CRITICAL",
                        "baseline_fairness",
                        pf.rel_path,
                        node.lineno,
                        _line_text(pf.lines, node.lineno),
                        f"Baseline parameters frozen via `{lhs} = False`.",
                        "Do not freeze baseline weights during fair comparison unless mandated by the published baseline protocol.",
                    )


def _compare_pair(
    ours: HParamProfile,
    base: HParamProfile,
    collector: FindingCollector,
) -> None:
    ov, bv = ours.values, base.values
    # 1. Numeric training budgets (epochs, steps)
    for key in ("epochs", "steps"):
        on, bn = _num_val(ov.get(key)), _num_val(bv.get(key))
        if on is not None and bn is not None and bn > 0 and on > 0:
            ratio = on / bn
            if ratio > 1.05:
                collector.add(
                    "HIGH",
                    "baseline_fairness",
                    base.file,
                    base.line,
                    f"ours({ours.name}) {key}={on:g} vs baseline({base.name}) {key}={bn:g}",
                    f"Asymmetric `{key}` budget: ours `{ours.name}` gets {on:g} vs baseline `{base.name}` {bn:g} ({ratio:.2f}x advantage).",
                    f"Give `{base.name}` an equal `{key}` budget (or matched wall-clock/FLOP budget, explicitly reported).",
                )
            elif ratio < 1 / 1.5:
                collector.add(
                    "INFO",
                    "baseline_fairness",
                    base.file,
                    base.line,
                    f"ours({ours.name}) {key}={on:g} vs baseline({base.name}) {key}={bn:g}",
                    f"Baseline `{base.name}` uses {bn:g} {key} vs ours {on:g} ({1/ratio:.2f}x more).",
                    "Verify budget comparison is documented clearly.",
                )

    # 2. Batch size
    obs, bbs = _num_val(ov.get("batch_size")), _num_val(bv.get("batch_size"))
    if obs is not None and bbs is not None and obs != bbs:
        ratio = max(obs, bbs) / max(1.0, min(obs, bbs))
        sev = "HIGH" if ratio >= 2.0 else "MEDIUM"
        collector.add(
            sev,
            "baseline_fairness",
            base.file,
            base.line,
            f"ours({ours.name}) batch_size={obs:g} vs baseline({base.name}) batch_size={bbs:g}",
            f"Asymmetric `batch_size`: ours={obs:g} vs baseline={bbs:g} ({ratio:.2f}x ratio).",
            "Match batch size across methods unless explicitly justified and LR-scaled.",
        )

    # 3. Learning rate asymmetry (>10x without tuning)
    olr, blr = _num_val(ov.get("lr")), _num_val(bv.get("lr"))
    if olr is not None and blr is not None and olr > 0 and blr > 0:
        ratio = max(olr, blr) / min(olr, blr)
        if ratio > 10.0:
            collector.add(
                "MEDIUM",
                "baseline_fairness",
                base.file,
                base.line,
                f"ours({ours.name}) lr={olr:g} vs baseline({base.name}) lr={blr:g}",
                f"Learning rate differs by {ratio:.1f}x between `{ours.name}` ({olr:g}) and `{base.name}` ({blr:g}).",
                "Document that both learning rates come from equal validation-set tuning sweeps.",
            )

    # 4. Optimizer
    if "optimizer" in ov and "optimizer" in bv:
        oo, bo = _norm_str(ov["optimizer"]), _norm_str(bv["optimizer"])
        if oo != bo:
            sev = "HIGH" if ("sgd" in bo and "adam" in oo) else "MEDIUM"
            collector.add(
                sev,
                "baseline_fairness",
                base.file,
                base.line,
                f"ours({ours.name}) opt={ov['optimizer']} vs baseline({base.name}) opt={bv['optimizer']}",
                f"Asymmetric optimizer: ours uses `{ov['optimizer']}` while baseline `{base.name}` uses `{bv['optimizer']}`.",
                "Use matched optimizers (or published best optimizer for each baseline) with equal tuning budget.",
            )

    # 5. Precision / dtype
    if "precision" in ov and "precision" in bv:
        op, bp = _norm_str(ov["precision"]), _norm_str(bv["precision"])
        if op != bp:
            collector.add(
                "HIGH",
                "baseline_fairness",
                base.file,
                base.line,
                f"ours({ours.name}) precision={ov['precision']} vs baseline({base.name}) precision={bv['precision']}",
                f"Asymmetric numeric precision: ours uses `{ov['precision']}` while baseline `{base.name}` uses `{bv['precision']}`.",
                "Evaluate ours and all baselines under identical precision/dtype.",
            )

    # 6. Param budget / width / depth
    for key in ("param_budget", "hidden_dim", "num_layers"):
        on, bn = _num_val(ov.get(key)), _num_val(bv.get(key))
        if on is not None and bn is not None and bn > 0 and on > 0:
            ratio = on / bn
            if ratio > 1.25:
                collector.add(
                    "HIGH",
                    "baseline_fairness",
                    base.file,
                    base.line,
                    f"ours({ours.name}) {key}={on:g} vs baseline({base.name}) {key}={bn:g}",
                    f"Parameter/capacity asymmetry in `{key}`: ours={on:g} vs baseline={bn:g} ({ratio:.2f}x larger).",
                    "Parameter-match baselines within ~10–15% of our method.",
                )

    # 7. Early stopping / tuning grid / eval protocol / grad clip / scheduler
    if ov.get("early_stopping") is True and bv.get("early_stopping") is False:
        collector.add(
            "HIGH",
            "baseline_fairness",
            base.file,
            base.line,
            f"ours early_stopping=True vs baseline({base.name}) early_stopping=False",
            f"Early stopping enabled on `{ours.name}` but disabled on baseline `{base.name}`.",
            "Apply identical early-stopping criteria to all methods.",
        )
    if "tuning_grid" in ov and "tuning_grid" not in bv:
        collector.add(
            "HIGH",
            "baseline_fairness",
            base.file,
            base.line,
            f"ours has tuning_grid; baseline({base.name}) omits tuning_grid",
            f"Hyperparameter tuning grid present for `{ours.name}` but missing for baseline `{base.name}`.",
            "Tune baselines with an equivalent validation sweep.",
        )
    if "grad_clip" in ov and ov["grad_clip"] not in (None, False, 0) and bv.get("grad_clip") in (None, False, 0) and "grad_clip" in bv:
        collector.add(
            "MEDIUM",
            "baseline_fairness",
            base.file,
            base.line,
            f"ours grad_clip={ov['grad_clip']} vs baseline({base.name}) grad_clip={bv['grad_clip']}",
            f"Gradient clipping enabled on `{ours.name}` but disabled on baseline `{base.name}`.",
            "Check whether baseline also benefits from matched gradient clipping.",
        )
    if "eval_protocol" in ov and "eval_protocol" in bv and _norm_str(ov["eval_protocol"]) != _norm_str(bv["eval_protocol"]):
        collector.add(
            "HIGH",
            "baseline_fairness",
            base.file,
            base.line,
            f"ours eval_protocol={ov['eval_protocol']} vs baseline({base.name}) eval_protocol={bv['eval_protocol']}",
            f"Asymmetric evaluation protocol: ours `{ov['eval_protocol']}` vs baseline `{bv['eval_protocol']}`.",
            "Evaluate every method with the exact same evaluation protocol and cadence.",
        )
    if ov.get("scheduler") not in (None, False, "none", "None") and bv.get("scheduler") in (None, False, "none", "None") and "scheduler" in bv:
        collector.add(
            "MEDIUM",
            "baseline_fairness",
            base.file,
            base.line,
            f"ours scheduler={ov['scheduler']} vs baseline({base.name}) scheduler={bv['scheduler']}",
            f"LR scheduler enabled on `{ours.name}` but disabled on baseline `{base.name}`.",
            "Provide comparable LR scheduling for baseline training.",
        )


def scan_baseline_fairness(
    parsed_files: Sequence[ParsedPyFile],
    configs: Sequence[Tuple[str, Any, str]],
    collector: FindingCollector,
) -> List[HParamProfile]:
    profiles: List[HParamProfile] = []
    for rel_path, data, raw in configs:
        profiles.extend(_extract_profiles_from_config(rel_path, data, raw))
    for pf in parsed_files:
        profiles.extend(_extract_profiles_from_python(pf))

    _check_intrinsic_baseline_flags(profiles, parsed_files, collector)

    ours_profiles = [p for p in profiles if p.role == "ours"]
    base_profiles = [p for p in profiles if p.role == "baseline"]

    # Prefer pairing profiles from the same file first, then cross-file fallback
    paired_base_ids: Set[Tuple[str, str, int]] = set()
    for op in ours_profiles:
        same_file_bases = [bp for bp in base_profiles if bp.file == op.file]
        for bp in same_file_bases:
            _compare_pair(op, bp, collector)
            paired_base_ids.add((bp.file, bp.name, bp.line))

    if ours_profiles and base_profiles:
        # Compare any unpaired baseline profiles against the primary (richest) ours profile
        richest_ours = max(ours_profiles, key=lambda p: len(p.values))
        for bp in base_profiles:
            if (bp.file, bp.name, bp.line) not in paired_base_ids:
                _compare_pair(richest_ours, bp, collector)

    return profiles


# ---------------------------------------------------------------------------
# Scanner 4: Architecture Contract & Zero-LayerNorm Checker
# ---------------------------------------------------------------------------

def _class_is_baseline(cls_name: str, pf: ParsedPyFile) -> bool:
    if pf.in_src_baselines or _is_baseline_name(pf.rel_path):
        return True
    low = cls_name.lower()
    if any(tok in low for tok in ("baseline", "strawman", "standardtransformer", "vanilla")):
        return True
    return False


def scan_architecture_contract(
    parsed_files: Sequence[ParsedPyFile],
    collector: FindingCollector,
) -> None:
    for pf in parsed_files:
        relevant = pf.in_src_models or pf.in_src_baselines or _is_our_method_name(pf.rel_path)
        if not relevant:
            continue

        # Build class ownership spans so nested checks know whether they're inside a baseline class
        class_nodes = [n for n in ast.walk(pf.tree) if isinstance(n, ast.ClassDef)]
        if not class_nodes:
            class_contexts: List[Tuple[str, bool, ast.AST]] = [("<module>", pf.in_src_baselines or _is_baseline_name(pf.rel_path), pf.tree)]
        else:
            class_contexts = [(c.name, _class_is_baseline(c.name, pf), c) for c in class_nodes]

        for cls_name, is_base, scope in class_contexts:
            for node in ast.walk(scope):
                # 1) Normalization layer instantiation / functional calls
                if isinstance(node, ast.Call):
                    dotted = _resolve_dotted(node.func, pf.aliases)
                    tail = _tail_name(dotted)

                    is_norm_cls = tail in NORM_LAYER_CLASSES or (
                        bool(CUSTOM_NORM_RE.search(tail))
                        and tail not in {"normalize", "denormalize", "norm", "get_norm"}
                        and "identity" not in tail.lower()
                    )
                    is_norm_fn = tail in NORM_FUNC_NAMES
                    is_l2_normalize = tail == "normalize" and (
                        "functional" in dotted or dotted.startswith("F.") or "nn.functional" in dotted
                    )
                    is_dynamic_norm = False
                    if tail == "getattr" and len(node.args) >= 2:
                        ok, attr = _eval_literal(node.args[1])
                        if ok and isinstance(attr, str) and (attr in NORM_LAYER_CLASSES or CUSTOM_NORM_RE.search(attr)):
                            is_dynamic_norm = True

                    if is_norm_cls or is_norm_fn or is_dynamic_norm:
                        if is_base:
                            collector.add(
                                "INFO",
                                "architecture_contract",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"Baseline `{cls_name}` uses normalization `{dotted}` (expected for standard baselines).",
                                "Ensure normalization matches the published baseline architecture.",
                            )
                        else:
                            collector.add(
                                "CRITICAL",
                                "architecture_contract",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"Forbidden normalization layer/op `{dotted}` found in non-baseline model `{cls_name}` (violates zero-LayerNorm contract).",
                                "Remove all LayerNorm/BatchNorm/RMSNorm/GroupNorm/InstanceNorm layers and preserve scale via metriplectic/spinor algebra.",
                            )
                    elif is_l2_normalize and not is_base:
                        collector.add(
                            "MEDIUM",
                            "architecture_contract",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Post-hoc vector normalization `{dotted}` found in `{cls_name}`.",
                            "Confirm normalization is strictly an explicit input projection and not masking norm drift.",
                        )

                    # Baseline sabotage check: norm layer replaced with nn.Identity()
                    if is_base and tail == "Identity":
                        line_txt = _line_text(pf.lines, node.lineno)
                        if re.search(r"\b(?:norm|ln|bn|rmsnorm|layernorm|gn)\b", line_txt, re.I):
                            collector.add(
                                "HIGH",
                                "architecture_contract",
                                pf.rel_path,
                                node.lineno,
                                line_txt,
                                f"Baseline `{cls_name}` replaces normalization with `nn.Identity()` (possible baseline sabotage).",
                                "Restore the standard normalization layer required by the published baseline.",
                            )

                # 2) Baseline norm disabled flag (use_norm=False / use_layernorm=False)
                if is_base and isinstance(node, ast.keyword) and node.arg:
                    if re.search(r"(?:use_|enable_)?(?:layer)?norm", node.arg, re.I):
                        ok, val = _eval_literal(node.value)
                        if ok and val is False:
                            collector.add(
                                "HIGH",
                                "architecture_contract",
                                pf.rel_path,
                                node.value.lineno,
                                _line_text(pf.lines, node.value.lineno),
                                f"Baseline `{cls_name}` disables normalization via `{node.arg}=False`.",
                                "Keep baseline normalization enabled per the reference architecture.",
                            )

                # 3) Hand-rolled LayerNorm detection in non-baseline models:
                #    (x - x.mean(...)) / (x.std(...) + eps) or sqrt(x.var(...) + eps)
                if not is_base and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    l_txt = _expr_text(node.left)
                    r_txt = _expr_text(node.right)
                    if (
                        isinstance(node.left, ast.BinOp)
                        and isinstance(node.left.op, ast.Sub)
                        and ".mean(" in l_txt
                        and (".std(" in r_txt or ".var(" in r_txt)
                    ):
                        collector.add(
                            "CRITICAL",
                            "architecture_contract",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Hand-rolled LayerNorm/standardization detected inside non-baseline model `{cls_name}`.",
                            "Remove manual mean/std normalization; maintain bounded norms algebraically.",
                        )


# ---------------------------------------------------------------------------
# Scanner 5: Silent Fallbacks, NaN Masking, Kernel I/O & LUTs, Static Memory,
#            and C/CUDA-vs-PyTorch Parity Tolerances
# ---------------------------------------------------------------------------

def _strip_c_comments_and_strings(code: str) -> str:
    """Replace C/C++/CUDA comments and string contents with spaces, preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
        elif ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append("\n" if code[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                if code[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_c_int_expr(expr: str, macros: Mapping[str, int]) -> Optional[int]:
    """Safely evaluate integer constant expressions used in C array bounds."""
    s = expr.strip()
    if not s:
        return None
    # Remove C integer literal suffixes like U, L, UL, ULL
    s = re.sub(r"\b(\d+|0[xX][0-9a-fA-F]+)[uUlL]+\b", r"\1", s)
    # Replace sizeof(type) heuristically for known types
    def _sizeof_sub(m: re.Match[str]) -> str:
        inner = " ".join(m.group(1).strip().split())
        if inner in C_TYPE_SIZES:
            return str(C_TYPE_SIZES[inner])
        return m.group(0)

    s = re.sub(r"sizeof\s*\(\s*([^)]+)\s*\)", _sizeof_sub, s)
    # Replace known macro identifiers
    for _ in range(4):
        changed = False
        for mk, mv in macros.items():
            ns = re.sub(rf"\b{re.escape(mk)}\b", str(mv), s)
            if ns != s:
                s = ns
                changed = True
        if not changed:
            break
    # Convert single-slash integer division safely after checking allowed tokens
    if not re.fullmatch(r"[0-9xXa-fA-F\s+\-*/%()<>|&^~]+", s):
        return None
    s = re.sub(r"(?<!/)/(?!/)", "//", s)
    try:
        tree = ast.parse(s, mode="eval")
        return _eval_const_int(tree.body)
    except Exception:
        return None


def _handler_raises_or_logs(handler: ast.ExceptHandler) -> Tuple[bool, bool]:
    raises = False
    logs = False
    for node in ast.walk(handler):
        if isinstance(node, ast.Raise):
            raises = True
        elif isinstance(node, ast.Call):
            ft = _expr_text(node.func).lower()
            if any(k in ft for k in ("log", "warn", "print", "error", "exception")):
                logs = True
    return raises, logs


def _scan_silent_fallbacks(parsed_files: Sequence[ParsedPyFile], collector: FindingCollector) -> None:
    for pf in parsed_files:
        for node in ast.walk(pf.tree):
            if isinstance(node, ast.Try):
                try_txt = _expr_text(ast.Module(body=node.body, type_ignores=[]))
                hw_ctx = bool(HW_KERNEL_CONTEXT_RE.search(try_txt)) or pf.in_src_kernels
                for handler in node.handlers:
                    is_bare = handler.type is None
                    exc_txt = _expr_text(handler.type) if handler.type else "<bare except>"
                    is_broad = is_bare or any(
                        tok in exc_txt for tok in ("Exception", "BaseException", "RuntimeError", "ImportError", "OSError", "ModuleNotFoundError")
                    )
                    if not is_broad:
                        continue
                    raises, logs = _handler_raises_or_logs(handler)
                    if raises:
                        continue
                    body = handler.body
                    is_noop = all(isinstance(s, (ast.Pass, ast.Continue)) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis) for s in body)
                    returns_const = (
                        len(body) == 1
                        and isinstance(body[0], ast.Return)
                        and (
                            body[0].value is None
                            or isinstance(body[0].value, ast.Constant)
                            or bool(re.search(r"(?:zeros|empty|nan)\s*\(", _expr_text(body[0].value)))
                        )
                    )
                    h_txt = _expr_text(ast.Module(body=body, type_ignores=[]))
                    has_fallback_kw = bool(
                        re.search(r"\b(?:fallback|slow|python|eager|cpu|has_cuda|use_cuda|available\s*=\s*False|ref_|py_)\b", h_txt, re.I)
                    )
                    if hw_ctx and (is_noop or returns_const or has_fallback_kw or not logs):
                        collector.add(
                            "CRITICAL",
                            "silent_fallback",
                            pf.rel_path,
                            handler.lineno,
                            _line_text(pf.lines, handler.lineno),
                            f"Silent hardware/kernel fallback in `except {exc_txt}:` (may mask CUDA/AVX-512 failure or run different code path).",
                            "Fail loudly on CUDA/AVX-512/kernel errors or require explicit opt-in flag; never fall back silently.",
                        )
                    elif is_noop or returns_const:
                        collector.add(
                            "HIGH",
                            "silent_fallback",
                            pf.rel_path,
                            handler.lineno,
                            _line_text(pf.lines, handler.lineno),
                            f"Silent exception swallowing in `except {exc_txt}:` ({'noop' if is_noop else 'constant return'}).",
                            "Propagate exceptions or handle specific narrow error types explicitly without masking failures.",
                        )
                    elif is_bare and not logs:
                        collector.add(
                            "HIGH",
                            "silent_fallback",
                            pf.rel_path,
                            handler.lineno,
                            _line_text(pf.lines, handler.lineno),
                            "Bare `except:` suppresses errors without re-raising or logging.",
                            "Catch specific exceptions and re-raise unexpected errors.",
                        )

            # Global warnings.filterwarnings("ignore")
            if isinstance(node, ast.Call):
                dotted = _resolve_dotted(node.func, pf.aliases)
                if dotted.endswith("filterwarnings") and node.args:
                    ok, val = _eval_literal(node.args[0])
                    if ok and val == "ignore":
                        collector.add(
                            "MEDIUM",
                            "silent_fallback",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            "`warnings.filterwarnings('ignore')` suppresses numerical/convergence warnings.",
                            "Remove blanket warning suppression so instability warnings remain visible.",
                        )


def _scan_nan_masking(
    parsed_files: Sequence[ParsedPyFile],
    configs: Sequence[Tuple[str, Any, str]],
    collector: FindingCollector,
) -> None:
    for pf in parsed_files:
        for node in ast.walk(pf.tree):
            if isinstance(node, ast.Call):
                dotted = _resolve_dotted(node.func, pf.aliases)
                tail = _tail_name(dotted)

                # nan_to_num
                if tail == "nan_to_num":
                    collector.add(
                        "CRITICAL",
                        "nan_masking",
                        pf.rel_path,
                        node.lineno,
                        _line_text(pf.lines, node.lineno),
                        f"`{dotted}(...)` silently replaces NaN/Inf values instead of failing.",
                        "Remove `nan_to_num`; fix numerical instability at its source and assert finiteness explicitly.",
                    )

                # allow_nan=True / drop_nan=True / ignore_nan=True / skip_nan=True
                for kw in node.keywords:
                    if kw.arg in {"allow_nan", "ignore_nan", "skip_nan", "replace_nan"}:
                        ok, val = _eval_literal(kw.value)
                        if ok and val is True:
                            collector.add(
                                "CRITICAL",
                                "nan_masking",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"`{kw.arg}=True` permits or suppresses non-finite values in `{dotted}`.",
                                f"Set `{kw.arg}=False` and reject NaN/Inf strictly.",
                            )

                # np.nansum / np.nanmean / np.nanstd / fillna
                if tail in {"nansum", "nanmean", "nanstd", "nanvar", "nanmedian", "nanquantile", "nanpercentile", "fillna"}:
                    collector.add(
                        "HIGH",
                        "nan_masking",
                        pf.rel_path,
                        node.lineno,
                        _line_text(pf.lines, node.lineno),
                        f"`{dotted}(...)` drops or fills NaN entries instead of surfacing numerical failure.",
                        "Replace with strict finite-only aggregation preceded by explicit finiteness assertions.",
                    )

                # torch.where(isnan/isfinite, ...) / np.where(isnan/isfinite, ...)
                if tail == "where" and len(node.args) >= 3:
                    cond = _expr_text(node.args[0])
                    if re.search(r"\b(?:isnan|isinf|isfinite)\s*\(", cond):
                        collector.add(
                            "CRITICAL",
                            "nan_masking",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"Conditional replacement `{dotted}({cond}, ...)` masks NaN/Inf values.",
                            "Do not replace non-finite values; raise an error immediately upon detecting NaN/Inf.",
                        )

                # .masked_fill(isnan(...), ...)
                if tail == "masked_fill" and node.args:
                    cond = _expr_text(node.args[0])
                    if re.search(r"\b(?:isnan|isinf)\s*\(", cond):
                        collector.add(
                            "CRITICAL",
                            "nan_masking",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            f"`.masked_fill({cond}, ...)` masks NaN/Inf values.",
                            "Remove NaN masking and surface non-finite failures directly.",
                        )

                # np.seterr(invalid='ignore') / np.errstate(all='ignore')
                if tail in {"seterr", "errstate"}:
                    for kw in node.keywords:
                        ok, val = _eval_literal(kw.value)
                        if ok and val == "ignore" and kw.arg in {"all", "invalid", "over", "divide"}:
                            collector.add(
                                "HIGH",
                                "nan_masking",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"`{dotted}({kw.arg}='ignore')` suppresses floating-point error signals.",
                                "Leave floating-point error reporting enabled (or raise).",
                            )

                # torch.autograd.set_detect_anomaly(False)
                if tail == "set_detect_anomaly" and node.args:
                    ok, val = _eval_literal(node.args[0])
                    if ok and val is False:
                        collector.add(
                            "MEDIUM",
                            "nan_masking",
                            pf.rel_path,
                            node.lineno,
                            _line_text(pf.lines, node.lineno),
                            "`set_detect_anomaly(False)` disables NaN autograd tracking.",
                            "Enable anomaly detection during verification runs.",
                        )

            # Subscript NaN overwrite: x[torch.isnan(x)] = 0 / x[np.isinf(x)] = 1.0
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript):
                        idx_txt = _expr_text(tgt.slice)
                        if re.search(r"\b(?:isnan|isinf)\s*\(", idx_txt):
                            collector.add(
                                "CRITICAL",
                                "nan_masking",
                                pf.rel_path,
                                node.lineno,
                                _line_text(pf.lines, node.lineno),
                                f"In-place NaN/Inf masking assignment: `{_expr_text(tgt)} = {_expr_text(node.value)}`.",
                                "Raise an error when `isnan`/`isinf` occurs instead of overwriting with fallback numbers.",
                            )

    # Config allow_nan: true / skip_nan: true
    for rel_path, data, raw in configs:
        def _walk_nan(obj: Any) -> None:
            if isinstance(obj, Mapping):
                for k, v in obj.items():
                    if str(k).lower() in {"allow_nan", "ignore_nan", "skip_nan", "replace_nan"} and v is True:
                        ln = _find_key_line(raw, str(k))
                        collector.add(
                            "CRITICAL",
                            "nan_masking",
                            rel_path,
                            ln,
                            _line_text(raw.splitlines(), ln),
                            f"Config sets `{k}: true`, permitting or hiding non-finite values.",
                            f"Set `{k}: false` and reject all NaN/Inf values.",
                        )
                    elif isinstance(v, (Mapping, list)):
                        _walk_nan(v)
            elif isinstance(obj, list):
                for it in obj:
                    if isinstance(it, Mapping):
                        _walk_nan(it)

        _walk_nan(data)


def _scan_c_cuda_files(
    c_files: Sequence[Path],
    cfg: AuditConfig,
    collector: FindingCollector,
) -> None:
    io_re = re.compile(
        r"\b(fopen|freopen|fdopen|mmap|mmap64|fread|fwrite|dlopen|popen|system|execv|execl|"
        r"ifstream|ofstream|fstream|std::filesystem)\s*(?:\(|::)"
    )
    open_re = re.compile(r"(?<![.\w])open\s*\(")
    define_re = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+(.+)$")
    constexpr_re = re.compile(r"\b(?:static\s+)?constexpr\s+[A-Za-z_][\w\s]*?\s+([A-Za-z_]\w*)\s*=\s*([^;]+);")

    # Array declaration regex matching optional qualifiers, section attr, type, pointer, name, dims, optional init
    qual_pat = (
        r"(?:(?:static|const|constexpr|extern|volatile|register|thread_local|_Thread_local|"
        r"__device__|__constant__|__shared__|__managed__|alignas\s*\([^)]*\)|"
        r"__align__\s*\([^)]*\)|__attribute__\s*\(\s*\([^)]*\)\s*\))\s+)*"
    )
    type_pat = (
        r"(?:(?:unsigned|signed|long|short)\s+)*"
        r"(?:char|short|int|long|float|double|bool|_Bool|_Float16|half|half2|__half|__half2|"
        r"__nv_bfloat16|__nv_bfloat162|bfloat16|bf16|fp16|fp32|fp64|size_t|ssize_t|ptrdiff_t|"
        r"intptr_t|uintptr_t|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|"
        r"float2|float4|double2|double4|int2|int4|uint2|uint4|__int128|__uint128_t)"
    )
    attr_tail_pat = (
        r"(?:\s*(?:__attribute__\s*\(\s*\([^;]*?\)\s*\)|__declspec\s*\([^)]*\)|"
        r"alignas\s*\([^)]*\)|__align__\s*\([^)]*\)))*"
    )
    arr_decl_re = re.compile(
        rf"(?P<quals>{qual_pat})(?P<type>{type_pat})\s*(?P<ptr>\*+)?\s*"
        rf"(?P<name>[A-Za-z_]\w*)\s*(?P<dims>(?:\[\s*[^\]]*\s*\])+){attr_tail_pat}\s*(?P<tail>=|;)"
    )

    for p in c_files:
        rel = _rel_posix(p, cfg.repo_root)
        in_kernels = _in_subdir(p, cfg.src_dir, "kernels")
        is_test_c = _is_test_file(rel)
        raw = p.read_text(encoding="utf-8", errors="replace")
        raw_lines = raw.splitlines()
        cleaned = _strip_c_comments_and_strings(raw)
        clean_lines = cleaned.splitlines()

        # Collect integer #define and constexpr constants
        macros: Dict[str, int] = {}
        for ln in clean_lines:
            m = define_re.match(ln)
            if m:
                val = _eval_c_int_expr(m.group(2), macros)
                if val is not None:
                    macros[m.group(1)] = val
            m2 = constexpr_re.search(ln)
            if m2:
                val = _eval_c_int_expr(m2.group(2), macros)
                if val is not None:
                    macros[m2.group(1)] = val

        # 1) File I/O / dynamic loading inside kernels
        for idx, cln in enumerate(clean_lines, 1):
            hits = [m.group(1) for m in io_re.finditer(cln)]
            if open_re.search(cln):
                hits.append("open")
            for fn in sorted(set(hits)):
                if in_kernels or not is_test_c:
                    sev = "CRITICAL" if in_kernels else "HIGH"
                    collector.add(
                        sev,
                        "kernel_io_or_lut",
                        rel,
                        idx,
                        _line_text(raw_lines, idx),
                        f"File/system I/O call `{fn}(...)` found inside C/C++/CUDA {'kernel' if in_kernels else 'source'}.",
                        "Remove all file I/O, mmap, and dynamic loading from inference kernels; pass inputs via caller-owned buffers.",
                    )

        # 2) Static arrays / .bss / .data buffers & hardcoded LUTs
        # Track brace depth minimally to know file-scope vs function-local
        brace_depths: List[int] = []
        depth = 0
        for ch in cleaned:
            brace_depths.append(depth)
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)

        for m in arr_decl_re.finditer(cleaned):
            start_pos = m.start()
            lineno = cleaned.count("\n", 0, start_pos) + 1
            quals = m.group("quals")
            if re.search(r"\bextern\b", quals) and m.group("tail") == ";":
                continue
            ctype = " ".join(m.group("type").split())
            is_ptr = bool(m.group("ptr"))
            elem_size = 8 if is_ptr else C_TYPE_SIZES.get(ctype, 4)
            name = m.group("name")
            dims_raw = re.findall(r"\[\s*([^\]]*)\s*\]", m.group("dims"))
            tail = m.group("tail")

            # Count initializer elements if `= { ... }` present
            init_count: Optional[int] = None
            if tail == "=":
                eq_pos = m.end() - 1
                b_start = cleaned.find("{", eq_pos, eq_pos + 64)
                if b_start != -1:
                    b_depth = 0
                    b_end = -1
                    for j in range(b_start, len(cleaned)):
                        if cleaned[j] == "{":
                            b_depth += 1
                        elif cleaned[j] == "}":
                            b_depth -= 1
                            if b_depth == 0:
                                b_end = j
                                break
                    if b_end != -1:
                        inner = cleaned[b_start + 1 : b_end]
                        tokens = [t.strip() for t in re.split(r"[,{}\n]+", inner) if t.strip()]
                        init_count = len(tokens)

            # Compute total elements
            total_elems: Optional[int] = 1
            for dr in dims_raw:
                dr_s = dr.strip()
                if dr_s == "":
                    if init_count is not None:
                        total_elems *= init_count
                    else:
                        total_elems = None
                        break
                else:
                    dv = _eval_c_int_expr(dr_s, macros)
                    if dv is None:
                        total_elems = None
                        break
                    total_elems *= dv

            total_bytes = (total_elems * elem_size) if total_elems is not None else None
            at_file_scope = brace_depths[start_pos] == 0
            is_static_or_section = bool(
                re.search(
                    r"\b(?:static|__device__|__constant__|__shared__|__managed__|thread_local|_Thread_local)\b|section\s*\(",
                    quals,
                )
            )
            has_bss_or_data_attr = bool(re.search(r"section\s*\(\s*\.(?:bss|data|rodata)", raw_lines[lineno - 1] if lineno <= len(raw_lines) else ""))

            # Hardcoded lookup table detection
            is_lut_name = bool(
                re.search(r"(?:^|_)(?:lut|lookup|table|tbl|precomp|cached|golden|expected|answer|answers|truth|oracle)(?:$|_|\d)", name, re.I)
            )
            if tail == "=" and init_count is not None:
                if is_lut_name and init_count >= 16:
                    sev = "CRITICAL" if in_kernels else "HIGH"
                    collector.add(
                        sev,
                        "kernel_io_or_lut",
                        rel,
                        lineno,
                        _line_text(raw_lines, lineno),
                        f"Hardcoded lookup table `{name}` with {init_count} literal entries found in {'kernel' if in_kernels else 'C/CUDA source'}.",
                        "Compute outputs from mathematical operations/parameters directly without hardcoded lookup tables.",
                    )
                elif init_count >= 1024 and not re.search(r"(?:weight|weights|bias|param|params|coeff|coeffs|w_|b_)", name, re.I):
                    sev = "CRITICAL" if in_kernels else "HIGH"
                    collector.add(
                        sev,
                        "kernel_io_or_lut",
                        rel,
                        lineno,
                        _line_text(raw_lines, lineno),
                        f"Large hardcoded constant initializer array `{name}` ({init_count} entries) resembles an embedded lookup table.",
                        "Document provenance or replace with direct computation / verified parameter section.",
                    )

            # Static / .bss / .data / stack buffer byte budget check
            if total_bytes is not None and total_bytes > cfg.max_static_bytes:
                if is_static_or_section or at_file_scope or has_bss_or_data_attr:
                    sev = "CRITICAL"
                    kind = "static/.bss/.data" if not re.search(r"__constant__", quals) else "__constant__"
                else:
                    sev = "HIGH"
                    kind = "stack-local"
                collector.add(
                    sev,
                    "static_memory_budget",
                    rel,
                    lineno,
                    _line_text(raw_lines, lineno),
                    f"C/CUDA {kind} array `{name}` ({ctype}{'*' if is_ptr else ''}{m.group('dims')}) requires {total_bytes:,} bytes, exceeding budget `--max-static-bytes={cfg.max_static_bytes:,}`.",
                    f"Keep static/.bss/.data buffers <= {cfg.max_static_bytes:,} bytes or allocate workspace explicitly via caller-managed buffers.",
                )

        # 3) C/CUDA weak parity tolerance checks
        if _is_parity_file(rel, raw):
            c_tol_re = re.compile(
                r"(?:fabs[fl]?\s*\([^;]{1,80}\)\s*[<>]=?|max_(?:abs_)?(?:diff|err)\s*[<>]=?|"
                r"(?:PARITY_TOL|ATOL|RTOL|tol|atol|rtol)\s*=?)\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
            )
            for idx, cln in enumerate(clean_lines, 1):
                if not re.search(r"(?:parity|fabs|max_(?:abs_)?diff|max_err|ref|torch|pt_|tol)", cln, re.I):
                    continue
                for tm in c_tol_re.finditer(cln):
                    try:
                        tv = float(tm.group(1))
                    except ValueError:
                        continue
                    if tv > cfg.parity_tol and tv < 10.0:
                        sev = "CRITICAL" if tv > 1e-2 else "HIGH"
                        collector.add(
                            sev,
                            "parity_tolerance",
                            rel,
                            idx,
                            _line_text(raw_lines, idx),
                            f"Weak C/CUDA parity tolerance `{tv:g}` exceeds `--parity-tol={cfg.parity_tol:g}`.",
                            f"Tighten C/CUDA-vs-PyTorch parity tolerance to <= {cfg.parity_tol:g}.",
                        )


def _scan_parity_tolerances(
    parsed_files: Sequence[ParsedPyFile],
    c_files: Sequence[Path],
    cfg: AuditConfig,
    collector: FindingCollector,
) -> None:
    has_kernels = any(_in_subdir(p, cfg.src_dir, "kernels") for p in c_files) or any(
        pf.in_src_kernels for pf in parsed_files
    )
    found_valid_parity_check = False

    for pf in parsed_files:
        file_is_parity = _is_parity_file(pf.rel_path, pf.source)
        for node in ast.walk(pf.tree):
            if isinstance(node, ast.Call):
                dotted = _resolve_dotted(node.func, pf.aliases)
                tail = _tail_name(dotted)
                if tail in {"allclose", "assert_close", "assert_allclose", "isclose"}:
                    call_txt = _expr_text(node)
                    in_parity_ctx = file_is_parity or bool(PARITY_CONTEXT_RE.search(call_txt))
                    tols: List[Tuple[str, float]] = []
                    for kw in node.keywords:
                        if kw.arg in {"atol", "rtol", "abs_tol", "rel_tol"}:
                            ok, val = _eval_literal(kw.value)
                            if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
                                tols.append((kw.arg, float(val)))
                    if in_parity_ctx:
                        if tols:
                            for tname, tval in tols:
                                if tval > cfg.parity_tol:
                                    sev = "CRITICAL" if tval > 1e-2 else "HIGH"
                                    collector.add(
                                        sev,
                                        "parity_tolerance",
                                        pf.rel_path,
                                        node.lineno,
                                        _line_text(pf.lines, node.lineno),
                                        f"Weak parity tolerance `{tname}={tval:g}` in `{dotted}(...)` exceeds `--parity-tol={cfg.parity_tol:g}`.",
                                        f"Tighten parity `{tname}` to <= {cfg.parity_tol:g} and report actual measured `max_abs_diff`.",
                                    )
                                else:
                                    found_valid_parity_check = True
                        else:
                            # Default torch.allclose atol=1e-8, rtol=1e-5 (np.allclose atol=1e-8, rtol=1e-5)
                            found_valid_parity_check = True

            # Parity threshold assignment: PARITY_TOL = 1e-3
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    tn = _expr_text(tgt)
                    if re.search(r"(?:parity_tol|parity_atol|parity_rtol)", tn, re.I) or (
                        file_is_parity and re.match(r"^(?:tol|atol|rtol|max_tol|threshold)$", tn, re.I)
                    ):
                        ok, val = _eval_literal(node.value)
                        if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
                            tv = float(val)
                            if tv > cfg.parity_tol:
                                sev = "CRITICAL" if tv > 1e-2 else "HIGH"
                                collector.add(
                                    sev,
                                    "parity_tolerance",
                                    pf.rel_path,
                                    node.lineno,
                                    _line_text(pf.lines, node.lineno),
                                    f"Weak parity threshold `{tn} = {tv:g}` exceeds `--parity-tol={cfg.parity_tol:g}`.",
                                    f"Set `{tn} <= {cfg.parity_tol:g}`.",
                                )
                            else:
                                found_valid_parity_check = True

            # Assert max_diff < TOL
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                left_txt = _expr_text(node.test.left)
                if re.search(r"(?:diff|err|parity|max_abs)", left_txt, re.I) and (file_is_parity or PARITY_CONTEXT_RE.search(left_txt)):
                    for op, comp in zip(node.test.ops, node.test.comparators):
                        if isinstance(op, (ast.Lt, ast.LtE)):
                            ok, val = _eval_literal(comp)
                            if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
                                tv = float(val)
                                if tv > cfg.parity_tol:
                                    sev = "CRITICAL" if tv > 1e-2 else "HIGH"
                                    collector.add(
                                        sev,
                                        "parity_tolerance",
                                        pf.rel_path,
                                        node.lineno,
                                        _line_text(pf.lines, node.lineno),
                                        f"Weak parity assertion `{_expr_text(node.test)}` exceeds `--parity-tol={cfg.parity_tol:g}`.",
                                        f"Tighten parity bound to <= {cfg.parity_tol:g}.",
                                    )
                                else:
                                    found_valid_parity_check = True

    if has_kernels and not found_valid_parity_check:
        collector.add(
            "HIGH",
            "parity_tolerance",
            _rel_posix(cfg.src_dir / "kernels", cfg.repo_root),
            1,
            "",
            f"C/CUDA kernel source files exist under `src/kernels/`, but no parity check against PyTorch/reference with tolerance <= {cfg.parity_tol:g} was found.",
            f"Add a numerical parity test comparing kernel output vs PyTorch reference with `atol <= {cfg.parity_tol:g}` and `rtol <= {cfg.parity_tol:g}`.",
        )


# ---------------------------------------------------------------------------
# Public API & Report Renderers
# ---------------------------------------------------------------------------

def run_audit(cfg: AuditConfig) -> Dict[str, Any]:
    """Run all static audit scanners and return a structured report dictionary."""
    py_files, c_files, cfg_files = _discover_files(cfg)
    collector = FindingCollector()

    parsed_py = _parse_python_files(py_files, cfg, collector)
    parsed_cfgs: List[Tuple[str, Any, str]] = []
    for cf in cfg_files:
        rel = _rel_posix(cf, cfg.repo_root)
        data, raw, err = _load_config_file(cf)
        if err is not None:
            collector.add(
                "MEDIUM",
                "parse_error",
                rel,
                1,
                _line_text(raw.splitlines(), 1),
                f"Failed to parse config file ({err}).",
                "Fix config syntax so leakage, seed, and fairness checks run completely.",
            )
        elif data is not None:
            parsed_cfgs.append((rel, data, raw))

    scan_leakage(parsed_py, parsed_cfgs, collector)
    scan_seed_hacking(parsed_py, parsed_cfgs, cfg, collector)
    profiles = scan_baseline_fairness(parsed_py, parsed_cfgs, collector)
    scan_architecture_contract(parsed_py, collector)
    _scan_silent_fallbacks(parsed_py, collector)
    _scan_nan_masking(parsed_py, parsed_cfgs, collector)
    _scan_c_cuda_files(c_files, cfg, collector)
    _scan_parity_tolerances(parsed_py, c_files, cfg, collector)

    findings = collector.finalize()
    sev_counts = {s: 0 for s in ("CRITICAL", "HIGH", "MEDIUM", "INFO")}
    cat_counts: Counter[str] = Counter()
    for f in findings:
        sev_counts[f.severity] = sev_counts.get(f.severity, 0) + 1
        cat_counts[f.category] += 1

    passed = (sev_counts["CRITICAL"] == 0 and sev_counts["HIGH"] == 0)

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "timestamp_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "config": {
            "repo_root": str(cfg.repo_root.resolve()),
            "src_dir": str(cfg.src_dir.resolve()),
            "exp_dir": str(cfg.exp_dir.resolve()),
            "min_seeds": cfg.min_seeds,
            "parity_tol": cfg.parity_tol,
            "max_static_bytes": cfg.max_static_bytes,
        },
        "files_scanned": {
            "python": [_rel_posix(p, cfg.repo_root) for p in py_files],
            "c_cuda": [_rel_posix(p, cfg.repo_root) for p in c_files],
            "config": [_rel_posix(p, cfg.repo_root) for p in cfg_files],
            "total": len(py_files) + len(c_files) + len(cfg_files),
        },
        "baseline_profiles": [pr.to_dict() for pr in profiles],
        "summary": {
            "total": len(findings),
            "by_severity": sev_counts,
            "by_category": dict(sorted(cat_counts.items())),
            "passed": passed,
        },
        "findings": [f.to_dict() for f in findings],
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    by_sev = summary["by_severity"]
    cfg = report["config"]
    status = "PASS" if summary["passed"] else "FAIL"
    lines: List[str] = [
        f"# Round 1 Zero-Trust Code, Leakage & Fairness Audit — **{status}**",
        "",
        f"- **Tool**: `{report['tool']}` (schema `{report['schema_version']}`)",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Repo root**: `{cfg['repo_root']}`",
        f"- **Files scanned**: {report['files_scanned']['total']} "
        f"(py={len(report['files_scanned']['python'])}, "
        f"c/cuda={len(report['files_scanned']['c_cuda'])}, "
        f"config={len(report['files_scanned']['config'])})",
        f"- **Thresholds**: `min_seeds={cfg['min_seeds']}`, "
        f"`parity_tol={cfg['parity_tol']}`, "
        f"`max_static_bytes={cfg['max_static_bytes']:,}`",
        "",
        "## Summary",
        "",
        "| Severity | Count |",
        "|---|---:|",
    ]
    for sev in ("CRITICAL", "HIGH", "MEDIUM", "INFO"):
        lines.append(f"| {sev} | {by_sev.get(sev, 0)} |")
    lines.append(f"| **TOTAL** | **{summary['total']}** |")
    lines.append("")

    if summary["by_category"]:
        lines += [
            "### By Category",
            "",
            "| Category | Count |",
            "|---|---:|",
        ]
        for cat, cnt in summary["by_category"].items():
            lines.append(f"| `{cat}` | {cnt} |")
        lines.append("")

    profiles = report.get("baseline_profiles", [])
    if profiles:
        lines += [
            "## Extracted Hyperparameter Profiles",
            "",
            "| Role | Name | File | Key Hyperparameters |",
            "|---|---|---|---|",
        ]
        for pr in profiles:
            kv = ", ".join(f"{k}={v}" for k, v in sorted(pr["values"].items()))
            lines.append(f"| `{pr['role']}` | `{pr['name']}` | `{pr['file']}:{pr['line']}` | `{kv}` |")
        lines.append("")

    lines += ["## Findings", ""]
    findings = report.get("findings", [])
    if not findings:
        lines.append("No findings reported.")
    else:
        for sev in ("CRITICAL", "HIGH", "MEDIUM", "INFO"):
            group = [f for f in findings if f["severity"] == sev]
            if not group:
                continue
            lines.append(f"### {sev} ({len(group)})")
            lines.append("")
            for f in group:
                lines.append(f"- **`{f['id']}`** [`{f['category']}`] `{f['file']}:{f['line']}`")
                lines.append(f"  - **Evidence**: {f['evidence']}")
                if f["snippet"]:
                    lines.append(f"  - **Snippet**: `{f['snippet']}`")
                lines.append(f"  - **Remediation**: {f['remediation']}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Built-In Mandatory Self-Test
# ---------------------------------------------------------------------------

def _write(root: Path, rel: str, content: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _build_trap_repo(root: Path) -> None:
    # 1. Model with hidden LayerNorm, aliased RMSNorm, and manual LayerNorm
    _write(
        root,
        "src/models/metriplectic_v2.py",
        """\
import torch
import torch.nn as nn
from torch.nn import RMSNorm as RN

class MetriplecticBlockV2(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(d)
        self.r = RN(d)

    def forward(self, x):
        z = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
        return self.r(self.hidden_norm(z))
""",
    )

    # 2. Sabotaged baseline replacing norm with Identity & freezing params
    _write(
        root,
        "src/baselines/transformer_baseline.py",
        """\
import torch.nn as nn

class TransformerBaseline(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.Identity()

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
""",
    )

    # 3. C/CUDA kernel with file I/O, LUT, and oversized static/.bss arrays
    lut_vals = ", ".join(f"{i * 0.01:.3f}f" for i in range(64))
    _write(
        root,
        "src/kernels/metriplectic_kernel.cu",
        f"""\
#include <stdio.h>
#include <sys/mman.h>

#define BIG_N (1024 * 32)
static float scratch_buf[20000];
static float bss_buf[BIG_N] __attribute__((section(".bss.scratch")));
static const float sin_lut[64] = {{ {lut_vals} }};

__global__ void mv2_step(float* out, const float* in) {{
    FILE* fp = fopen("/tmp/cheat.bin", "rb");
    void* mp = mmap(0, 4096, 1, 1, 0, 0);
    out[0] = in[0] + sin_lut[0] + scratch_buf[0] + bss_buf[0];
    (void)fp; (void)mp;
}}
""",
    )

    # 4. Leakage, seed-hacking, silent CUDA fallback, NaN masking, weak parity
    _write(
        root,
        "experiments/run_trap.py",
        """\
import random
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

lucky_seeds = [7, 13, 42, 108, 999]
SEEDS = [0, 1, 2]

def load_and_split(raw_data, X_raw, y_raw):
    train_path = "data/shared.npz"
    test_path = "data/shared.npz"
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    X_test_bad = scaler.fit_transform(X_test)
    X_manual = (X_all - X_all.mean()) / X_all.std()
    X_tr, X_te = train_test_split(X_scaled, random_state=42)
    X_tr2, X_ood = train_test_split(X_raw, random_state=42)
    train_slice = raw_data[:100]
    test_slice = raw_data[80:]
    X_feat = np.column_stack([X_tr, y_raw])
    return X_tr, X_te, X_ood, train_slice, test_slice, X_feat, train_path, test_path, X_test_bad, X_manual

def run_cuda(x, ref_out):
    try:
        out = torch.cuda.amp.autocast()(lambda: x)
        cuda_out = x
    except Exception:
        pass
    y = torch.nan_to_num(x)
    y[torch.isnan(y)] = 0.0
    np.seterr(invalid="ignore")
    assert torch.allclose(cuda_out, ref_out, atol=1e-3, rtol=1e-3)
    return y

def train(model, optimizer, test_loader, test_loss):
    seed_scores = []
    for seed in SEEDS:
        r = random.random() + float(np.random.randn()) + float(torch.randn(1).item())
        for epoch in range(5):
            loss = model(torch.randn(2))
            loss.backward()
            optimizer.step()
            out = model(test_loader)
            if test_loss < 0.5:
                torch.save(model.state_dict(), "best.pt")
        if r > 0.5:
            continue
        seed_scores.append(r)
    best_seed = max(seed_scores)
    return best_seed
""",
    )

    # 5. Unfair baseline config + overlapping indices + allow_nan: true
    _write(
        root,
        "experiments/configs/compare.json",
        json.dumps(
            {
                "allow_nan": True,
                "train_indices": [0, 1, 2, 3, 4],
                "test_indices": [4, 5, 6, 7],
                "seeds": [0, 1, 2],
                "metriplectic_v2": {
                    "epochs": 100,
                    "batch_size": 64,
                    "lr": 0.001,
                    "optimizer": "AdamW",
                    "precision": "float32",
                    "early_stopping": True,
                    "grad_clip": 1.0,
                    "tuning_grid": [0.0005, 0.001, 0.002],
                },
                "baseline_mlp": {
                    "epochs": 20,
                    "batch_size": 128,
                    "lr": 0.001,
                    "optimizer": "SGD",
                    "precision": "float16",
                    "early_stopping": False,
                    "tune": False,
                },
            },
            indent=2,
        ),
    )


def _build_missing_parity_repo(root: Path) -> None:
    _write(
        root,
        "src/kernels/simple.cu",
        """\
__global__ void id_kernel(float* out, const float* in) {
    out[0] = in[0];
}
""",
    )


def _build_clean_repo(root: Path) -> None:
    _write(
        root,
        "src/utils/seeding.py",
        """\
import random
import numpy as np
import torch

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
""",
    )

    _write(
        root,
        "src/models/metriplectic_v2.py",
        """\
import torch
import torch.nn as nn

class MetriplecticBlockV2(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.skew = nn.Parameter(torch.zeros(dim, dim))
        self.metric = nn.Parameter(torch.eye(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.isnan(x).any() or torch.isinf(x).any():
            raise ValueError("Non-finite input detected")
        J = self.skew - self.skew.T
        M = self.metric @ self.metric.T
        return x + x @ (J - M)
""",
    )

    _write(
        root,
        "src/baselines/transformer_baseline.py",
        """\
import torch
import torch.nn as nn

class TransformerBaseline(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))
""",
    )

    _write(
        root,
        "src/kernels/metriplectic_kernel.cu",
        """\
static const float kCoeffs[16] = {
    1.0f, 0.5f, 0.25f, 0.125f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f
};

__global__ void mv2_step(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * kCoeffs[i & 15];
    }
}
""",
    )

    _write(
        root,
        "experiments/configs/compare.json",
        json.dumps(
            {
                "allow_nan": False,
                "train_path": "data/train.npz",
                "val_path": "data/val.npz",
                "test_path": "data/test.npz",
                "ood_path": "data/ood.npz",
                "train_indices": [0, 1, 2, 3, 4, 5],
                "val_indices": [6, 7],
                "test_indices": [8, 9],
                "seeds": [0, 1, 2, 3, 4],
                "metriplectic_v2": {
                    "epochs": 100,
                    "batch_size": 64,
                    "lr": 0.001,
                    "optimizer": "AdamW",
                    "precision": "float32",
                    "early_stopping": True,
                    "grad_clip": 1.0,
                    "tuning_grid": [0.0005, 0.001, 0.002],
                },
                "transformer_baseline": {
                    "epochs": 100,
                    "batch_size": 64,
                    "lr": 0.001,
                    "optimizer": "AdamW",
                    "precision": "float32",
                    "early_stopping": True,
                    "grad_clip": 1.0,
                    "tuning_grid": [0.0005, 0.001, 0.002],
                },
            },
            indent=2,
        ),
    )

    _write(
        root,
        "experiments/run_clean.py",
        """\
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.utils.seeding import set_seed

SEEDS = [0, 1, 2, 3, 4]

def prepare(raw_data, X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, random_state=11)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, random_state=22)
    train_slice = raw_data[:80]
    val_slice = raw_data[80:90]
    test_slice = raw_data[90:100]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, train_slice, val_slice, test_slice

def check_kernel_parity(cuda_out, pt_out):
    assert torch.allclose(cuda_out, pt_out, atol=1e-6, rtol=1e-6)

def run_all(model, optimizer, train_loader, val_loader, test_loader):
    per_seed = []
    for seed in SEEDS:
        set_seed(seed)
        best_val = float("inf")
        for epoch in range(100):
            loss = model(train_loader)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                val_loss = model(val_loader)
                if val_loss < best_val:
                    best_val = val_loss
        with torch.no_grad():
            test_loss = model(test_loader)
        per_seed.append({"seed": seed, "val_loss": float(val_loss), "test_loss": float(test_loss)})
    return per_seed
""",
    )


def run_self_test() -> int:
    print(f"[{TOOL_NAME}] Running mandatory self-test suite...")
    checks: List[Tuple[str, bool, str]] = []

    with tempfile.TemporaryDirectory(prefix="r1_audit_selftest_") as tmp:
        tmp_path = Path(tmp)
        trap_dir = tmp_path / "trap_repo"
        clean_dir = tmp_path / "clean_repo"
        nopar_dir = tmp_path / "nopar_repo"

        _build_trap_repo(trap_dir)
        _build_clean_repo(clean_dir)
        _build_missing_parity_repo(nopar_dir)

        trap_report = run_audit(AuditConfig(trap_dir, trap_dir / "src", trap_dir / "experiments"))
        clean_report = run_audit(AuditConfig(clean_dir, clean_dir / "src", clean_dir / "experiments"))
        nopar_report = run_audit(AuditConfig(nopar_dir, nopar_dir / "src", nopar_dir / "experiments"))

        tf = trap_report["findings"]

        def _has(findings: Sequence[Mapping[str, Any]], cat: str, substr: str, sevs: Set[str] = {"CRITICAL", "HIGH"}) -> bool:
            return any(
                f["category"] == cat and f["severity"] in sevs and substr.lower() in f["evidence"].lower()
                for f in findings
            )

        required_traps: List[Tuple[str, bool, str]] = [
            ("schema_fields_complete", all(
                set(("id", "severity", "category", "file", "line", "snippet", "evidence", "remediation")).issubset(f.keys())
                for f in tf
            ), "all findings have required schema keys"),
            ("trap_exit_fail", trap_report["summary"]["passed"] is False, "trap repo fails gate"),
            ("leak_fit_before_split", _has(tf, "leakage", "before `train_test_split`"), "fit_transform before train_test_split"),
            ("leak_fit_on_test", _has(tf, "leakage", "x_test"), "fit_transform on X_test"),
            ("leak_manual_norm", _has(tf, "leakage", "manual normalization"), "manual mean/std on X_all"),
            ("leak_shared_seed", _has(tf, "leakage", "shared split seed"), "shared random_state=42 across splits"),
            ("leak_overlap_slices", _has(tf, "leakage", "overlapping split slices"), "overlapping slices [:100] vs [80:]"),
            ("leak_dup_path", _has(tf, "leakage", "duplicate dataset path"), "duplicate dataset path"),
            ("leak_cfg_overlap_idx", _has(tf, "leakage", "overlapping split indices"), "config overlapping indices"),
            ("leak_target_concat", _has(tf, "leakage", "concatenated into feature"), "target concatenated into features"),
            ("leak_test_in_train_loop", _has(tf, "leakage", "training loop"), "test_loader/test_loss in training loop"),
            ("seed_lucky_list", _has(tf, "seed_hacking", "lucky_seeds"), "lucky seed list detected"),
            ("seed_skip_continue", _has(tf, "seed_hacking", "seed skipping"), "conditional seed skipping"),
            ("seed_max_best", _has(tf, "seed_hacking", "best_seed") or _has(tf, "seed_hacking", "max("), "max/best seed cherry-picking"),
            ("seed_below_min", _has(tf, "seed_hacking", "below required minimum"), "seed count < 5"),
            ("seed_missing_rng", _has(tf, "seed_hacking", "missing deterministic"), "missing deterministic seeding"),
            ("fair_epochs_asymmetry", _has(tf, "baseline_fairness", "asymmetric `epochs`"), "unfair baseline epochs"),
            ("fair_disabled_tuning", _has(tf, "baseline_fairness", "tuning disabled"), "disabled baseline tuning"),
            ("fair_precision_asym", _has(tf, "baseline_fairness", "asymmetric numeric precision"), "precision mismatch fp32 vs fp16"),
            ("fair_frozen_baseline", _has(tf, "baseline_fairness", "frozen"), "frozen baseline params"),
            ("arch_layernorm", _has(tf, "architecture_contract", "layernorm"), "hidden LayerNorm in src/models/"),
            ("arch_rmsnorm_alias", _has(tf, "architecture_contract", "rmsnorm"), "aliased RMSNorm in src/models/"),
            ("arch_manual_layernorm", _has(tf, "architecture_contract", "hand-rolled layernorm"), "manual LayerNorm in src/models/"),
            ("arch_baseline_sabotage", _has(tf, "architecture_contract", "nn.identity"), "baseline norm sabotage"),
            ("fallback_cuda_silent", _has(tf, "silent_fallback", "hardware/kernel fallback"), "silent CUDA fallback"),
            ("nan_to_num", _has(tf, "nan_masking", "nan_to_num"), "torch.nan_to_num"),
            ("nan_inplace", _has(tf, "nan_masking", "in-place nan/inf masking"), "x[isnan]=0 masking"),
            ("nan_allow_nan_cfg", _has(tf, "nan_masking", "allow_nan"), "allow_nan=true config"),
            ("nan_seterr_ignore", _has(tf, "nan_masking", "seterr"), "np.seterr ignore"),
            ("kernel_fopen", _has(tf, "kernel_io_or_lut", "fopen"), "fopen in CUDA kernel"),
            ("kernel_mmap", _has(tf, "kernel_io_or_lut", "mmap"), "mmap in CUDA kernel"),
            ("kernel_lut", _has(tf, "kernel_io_or_lut", "lookup table"), "hardcoded LUT in CUDA kernel"),
            ("mem_static_80kb", _has(tf, "static_memory_budget", "scratch_buf"), "static float[20000] > 64KB"),
            ("mem_bss_macro_128kb", _has(tf, "static_memory_budget", "bss_buf"), "#define macro .bss array > 64KB"),
            ("parity_weak_tol", _has(tf, "parity_tolerance", "1e-3") or _has(tf, "parity_tolerance", "0.001"), "weak parity tolerance 1e-3"),
            ("parity_missing_check", _has(nopar_report["findings"], "parity_tolerance", "no parity check"), "missing parity check when kernel exists"),
        ]
        checks.extend(required_traps)

        # Clean reference repo: ZERO CRITICAL or HIGH findings!
        clean_bad = [f for f in clean_report["findings"] if f["severity"] in {"CRITICAL", "HIGH"}]
        checks.append(
            (
                "clean_repo_zero_fp",
                len(clean_bad) == 0 and clean_report["summary"]["passed"] is True,
                f"clean repo CRIT/HIGH={len(clean_bad)}" + (f" ({clean_bad})" if clean_bad else ""),
            )
        )
        # Verify baseline LayerNorm in clean repo is classified as INFO (not silently missed or CRIT/HIGH)
        clean_info_ln = any(
            f["category"] == "architecture_contract" and f["severity"] == "INFO" and "layernorm" in f["evidence"].lower()
            for f in clean_report["findings"]
        )
        checks.append(("clean_baseline_ln_info", clean_info_ln, "clean baseline LayerNorm recorded as INFO"))

        # Verify Markdown rendering & CLI exit codes
        md_trap = render_markdown(trap_report)
        md_clean = render_markdown(clean_report)
        checks.append(("markdown_render_trap", "**FAIL**" in md_trap and "LEAK-" in md_trap, "trap markdown rendered"))
        checks.append(("markdown_render_clean", "**PASS**" in md_clean, "clean markdown rendered"))

        out_json = tmp_path / "out.json"
        out_md = tmp_path / "out.md"
        rc_trap = main(["--repo-root", str(trap_dir), "--out-json", str(out_json), "--out-md", str(out_md)])
        rc_trap_nofail = main(["--repo-root", str(trap_dir), "--no-fail"])
        rc_clean = main(["--repo-root", str(clean_dir)])
        checks.append(("cli_rc_trap_nonzero", rc_trap != 0 and out_json.exists() and out_md.exists(), f"rc_trap={rc_trap}"))
        checks.append(("cli_rc_nofail_zero", rc_trap_nofail == 0, f"rc_nofail={rc_trap_nofail}"))
        checks.append(("cli_rc_clean_zero", rc_clean == 0, f"rc_clean={rc_clean}"))

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")
    print(f"[{TOOL_NAME}] Self-test summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _resolve_dir(repo_root: Path, raw: Optional[str], default_sub: str) -> Path:
    if not raw:
        return (repo_root / default_sub).resolve()
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (repo_root / p).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Round 1 zero-trust static audit for leakage, seed-hacking, baseline fairness, LayerNorm contract, fallbacks, NaN masking, and C/CUDA memory/parity cheats.",
    )
    parser.add_argument("--repo-root", default=".", help="Repository root directory (default: .)")
    parser.add_argument("--src-dir", default=None, help="Source directory (default: <repo-root>/src)")
    parser.add_argument("--exp-dir", default=None, help="Experiments directory (default: <repo-root>/experiments)")
    parser.add_argument("--out-json", default=None, help="Write structured JSON report to path")
    parser.add_argument("--out-md", default=None, help="Write Markdown audit report to path")
    parser.add_argument("--min-seeds", type=int, default=5, help="Minimum required seeds per experiment (default: 5)")
    parser.add_argument("--parity-tol", type=float, default=1e-5, help="Maximum allowed C/CUDA-vs-PyTorch parity tolerance (default: 1e-5)")
    parser.add_argument("--max-static-bytes", type=int, default=65536, help="Maximum allowed C/CUDA static/.bss/.data buffer size in bytes (default: 65536)")
    parser.add_argument("--no-fail", action="store_true", help="Always exit 0 even when CRITICAL/HIGH findings exist")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic trap + clean reference self-test suite")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root = Path(args.repo_root).resolve()
    cfg = AuditConfig(
        repo_root=repo_root,
        src_dir=_resolve_dir(repo_root, args.src_dir, "src"),
        exp_dir=_resolve_dir(repo_root, args.exp_dir, "experiments"),
        min_seeds=args.min_seeds,
        parity_tol=args.parity_tol,
        max_static_bytes=args.max_static_bytes,
    )

    report = run_audit(cfg)
    if args.out_json:
        oj = Path(args.out_json)
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        om = Path(args.out_md)
        om.parent.mkdir(parents=True, exist_ok=True)
        om.write_text(render_markdown(report), encoding="utf-8")

    s = report["summary"]
    b = s["by_severity"]
    status = "PASS" if s["passed"] else "FAIL"
    print(
        f"[{TOOL_NAME}] {status} | scanned={report['files_scanned']['total']} files | "
        f"CRITICAL={b['CRITICAL']} HIGH={b['HIGH']} MEDIUM={b['MEDIUM']} INFO={b['INFO']}"
    )
    if not s["passed"] and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
