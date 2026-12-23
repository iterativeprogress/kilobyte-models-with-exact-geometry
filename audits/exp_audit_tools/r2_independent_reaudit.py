#!/usr/bin/env python3
"""Round 2 Independent Post-Fix Re-Audit, Provenance Diff & SOTA Cross-Check Tool.

Implemented completely from scratch using pure Python stdlib (optional numpy
fallback only for exotic .npz dtypes) with algorithms independent of incomplete
beta functions:
  - Welford one-pass mean and unbiased (ddof=1) variance.
  - Student-t PDF integration via adaptive 16-point Gauss-Legendre quadrature
    (plus independent adaptive Simpson quadrature) and safeguarded
    Newton-Raphson + bisection inversion for quantiles and two-sided CIs/p-values.
  - Exact normal quantile via math.erfc + safeguarded Newton/bisection.
  - Exact sign test (exact binomial sums via math.comb / log-space).
  - Exact paired sign-flip & two-sample label permutation tests (deterministic
    Phipson-Smyth Monte Carlo fallback past exact enumeration thresholds).
  - Welch two-sample t-test (Welch-Satterthwaite df, Hedges' g).
  - Wilson score CI and Clopper-Pearson exact binomial CI (direct log-PMF
    summation + safeguarded bisection; no incomplete beta).
  - Speedup & OOD ratio recomputation with strict NaN/Inf/sign guards.
  - Strict RFC-8259 NaN/Inf rejection over .json, .csv, and .npz raw artifacts
    (including a pure-stdlib .npy/.npz v1/v2/v3 parser supporting f2/f4/f8,
    signed/unsigned ints, and bools without pickle).
  - Round 1 -> Round 2 fix-provenance snapshot/diff & stale-artifact detector.
  - Round 1 findings fix-evidence & independent re-check verifier.
  - Published SOTA literature baseline sanity cross-checker.
  - Optional Round 1 vs Round 2 numerical agreement checker (tol=1e-9 default).
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import functools
import hashlib
import itertools
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - environment dependent
    _np = None


SCHEMA_VERSION = "r2_independent_reaudit.v1"
DEFAULT_AGREE_TOL = 1e-9
DEFAULT_PERM_EXACT_PAIRED_LIMIT = 16
DEFAULT_PERM_EXACT_TWO_SAMPLE_COMBS = 200_000
DEFAULT_PERM_MC_ITERS = 20_000
DEFAULT_PERM_SEED = 20261222

IGNORED_DIRS = frozenset(
    {
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        ".ipynb_checkpoints",
    }
)
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db"})
RAW_EXTENSIONS = frozenset({".json", ".csv", ".npz"})

METADATA_IGNORE_KEYS = frozenset(
    {
        "timestamp",
        "created_at_utc",
        "generated_at_utc",
        "created_at_ns",
        "mtime_ns",
        "mtime_iso_utc",
        "elapsed_ms",
        "duration_s",
        "runtime_s",
        "hostname",
        "pid",
        "schema_version",
        "tool",
        "sha256",
        "integrator",
        "method",
        "seed",
        "source",
        "status",
        "note",
        "notes",
        "path",
        "abs_path",
        "rel_path",
        "raw_file",
    }
)

_NONFINITE_STR_TOKENS = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
        "1.#inf",
        "-1.#inf",
        "1.#ind",
        "-1.#ind",
        "snan",
        "qnan",
    }
)
_MISSING_STR_TOKENS = frozenset({"", "none", "null", "na", "n/a", "nil", "-"})


class NonFiniteValueError(ValueError):
    """Raised when NaN, +Inf, or -Inf is encountered where finite numbers are required."""


class AuditSchemaError(ValueError):
    """Raised when an input manifest/spec has an invalid schema."""


# ---------------------------------------------------------------------------
# Basic validation, hashing, timestamp, and JSON utilities
# ---------------------------------------------------------------------------


def _utc_now_ns() -> tuple[int, str]:
    now = dt.datetime.now(dt.timezone.utc)
    ns = int(now.timestamp() * 1_000_000_000)
    return ns, now.isoformat()


def _ns_to_iso_utc(mtime_ns: int) -> str:
    sec, rem_ns = divmod(mtime_ns, 1_000_000_000)
    base = dt.datetime.fromtimestamp(sec, tz=dt.timezone.utc)
    return base.replace(microsecond=rem_ns // 1000).isoformat()


def require_finite(value: Any, context: str = "value") -> float:
    """Validate that value is a finite real number (rejecting booleans, NaN, Inf)."""
    if isinstance(value, bool):
        raise TypeError(f"{context}: boolean {value!r} is not a valid numeric value")
    if isinstance(value, (int, float)):
        fval = float(value)
    else:
        raise TypeError(f"{context}: expected int/float, got {type(value).__name__}")
    if not math.isfinite(fval):
        raise NonFiniteValueError(f"{context}: non-finite value {fval!r}")
    return fval


def _validate_finite_vector(values: Iterable[Any], context: str = "values") -> list[float]:
    out: list[float] = []
    for idx, item in enumerate(values):
        out.append(require_finite(item, f"{context}[{idx}]"))
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_json_value(obj: Any) -> Any:
    """Convert non-finite floats (only from intentional degenerate stats) into tagged dicts."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        if math.isnan(obj):
            return {"__nonfinite__": "NaN"}
        return {"__nonfinite__": "+Infinity" if obj > 0 else "-Infinity"}
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return str(obj)


def safe_json_dump(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def strict_json_load(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    """Load JSON strictly rejecting NaN/Infinity tokens while collecting all violations."""
    issues: list[dict[str, Any]] = []
    raw_text = path.read_text(encoding="utf-8")

    def _bad_const(token: str) -> Any:
        if token in {"NaN", "Infinity", "-Infinity"}:
            return float(token)
        issues.append(
            {
                "file": str(path),
                "location": "<json_constant>",
                "kind": "non_finite_json_constant",
                "token": token,
            }
        )
        return float("nan")

    data = json.loads(raw_text, parse_constant=_bad_const)

    # Also catch any non-finite floats (e.g. extreme exponents like 1e500 -> inf).
    def _scan(node: Any, loc: str) -> None:
        if isinstance(node, float):
            if not math.isfinite(node):
                issues.append(
                    {
                        "file": str(path),
                        "location": loc,
                        "kind": "non_finite_float",
                        "token": repr(node),
                    }
                )
        elif isinstance(node, dict):
            for k, v in node.items():
                _scan(v, f"{loc}.{k}" if loc else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _scan(v, f"{loc}[{i}]")

    _scan(data, "$")
    return data, issues


def _norm_token(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def _compact_token(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def _safe_git_info(root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"available": False}
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if top.returncode != 0:
            return info
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--short"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        info = {
            "available": True,
            "toplevel": top.stdout.strip(),
            "head": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
            "status_lines": status.stdout.splitlines()[:100] if status.returncode == 0 else [],
        }
    except (OSError, subprocess.TimeoutExpired):
        return info
    return info


def _verify_git_commit(root: Path, commit: str) -> bool | None:
    if not commit or not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit.strip()):
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "cat-file", "-e", f"{commit.strip()}^{{commit}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# Independent pure-Python statistical engine (NO incomplete beta!)
# ---------------------------------------------------------------------------


@dataclass
class WelfordAccumulator:
    """One-pass numerically stable Welford mean and M2 accumulator."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float = math.inf
    max_val: float = -math.inf

    def update(self, raw_x: Any, context: str = "sample") -> None:
        x = require_finite(raw_x, context)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if x < self.min_val:
            self.min_val = x
        if x > self.max_val:
            self.max_val = x

    def finalize(self) -> dict[str, Any]:
        if self.count == 0:
            raise ValueError("Cannot finalize WelfordAccumulator with zero observations")
        # Clamp tiny negative rounding noise near zero.
        m2_clean = 0.0 if self.m2 < 0.0 else self.m2
        var_pop = m2_clean / self.count
        var_sample = m2_clean / (self.count - 1) if self.count >= 2 else None
        sd_sample = math.sqrt(var_sample) if var_sample is not None else None
        se = (sd_sample / math.sqrt(self.count)) if sd_sample is not None else None
        return {
            "n": self.count,
            "mean": self.mean,
            "m2": m2_clean,
            "variance_ddof0": var_pop,
            "variance_ddof1": var_sample,
            "sd_ddof1": sd_sample,
            "se": se,
            "min": self.min_val,
            "max": self.max_val,
        }


def _sorted_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated (type 7) quantile on pre-sorted finite floats."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def welford_stats(values: Iterable[Any], context: str = "values") -> dict[str, Any]:
    """Compute one-pass Welford mean, ddof=1 variance/SD/SE, plus median/IQR."""
    acc = WelfordAccumulator()
    collected: list[float] = []
    for idx, item in enumerate(values):
        val = require_finite(item, f"{context}[{idx}]")
        acc.update(val, f"{context}[{idx}]")
        collected.append(val)
    result = acc.finalize()
    collected.sort()
    q25 = _sorted_quantile(collected, 0.25)
    med = _sorted_quantile(collected, 0.5)
    q75 = _sorted_quantile(collected, 0.75)
    result["median"] = med
    result["q25"] = q25
    result["q75"] = q75
    result["iqr"] = q75 - q25
    result["sum"] = math.fsum(collected)
    return result


@functools.lru_cache(maxsize=8)
def _gauss_legendre_rule(order: int = 16) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute Gauss-Legendre nodes and weights on [-1, 1] from scratch via Newton."""
    if order < 2:
        raise ValueError("Gauss-Legendre order must be >= 2")
    nodes = [0.0] * order
    weights = [0.0] * order
    half = (order + 1) // 2
    for i in range(half):
        # Chebyshev initial guess in (0, 1] descending from 1.
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        dp = 0.0
        for _ in range(60):
            p_prev = 0.0
            p_curr = 1.0
            for k in range(1, order + 1):
                p_next = ((2 * k - 1) * x * p_curr - (k - 1) * p_prev) / k
                p_prev, p_curr = p_curr, p_next
            dp = order * (x * p_curr - p_prev) / (x * x - 1.0)
            step = p_curr / dp
            x -= step
            if abs(step) <= 1e-16 * max(1.0, abs(x)):
                break
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        nodes[i] = -x
        nodes[order - 1 - i] = x
        weights[i] = w
        weights[order - 1 - i] = w
    return tuple(nodes), tuple(weights)


def _gl_panel(func: Callable[[float], float], a: float, b: float, order: int = 16) -> float:
    nodes, weights = _gauss_legendre_rule(order)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    acc = 0.0
    for xi, wi in zip(nodes, weights):
        acc += wi * func(mid + half * xi)
    return half * acc


def adaptive_gauss_legendre(
    func: Callable[[float], float],
    a: float,
    b: float,
    abs_tol: float = 1e-15,
    rel_tol: float = 1e-12,
    max_depth: int = 22,
    order: int = 16,
) -> float:
    """Adaptive composite Gauss-Legendre integration on [a, b]."""
    if a == b:
        return 0.0
    if b < a:
        return -adaptive_gauss_legendre(func, b, a, abs_tol, rel_tol, max_depth, order)

    def _rec(lo: float, hi: float, whole: float, tol: float, depth: int) -> float:
        mid = 0.5 * (lo + hi)
        left = _gl_panel(func, lo, mid, order)
        right = _gl_panel(func, mid, hi, order)
        combined = left + right
        if depth >= max_depth or abs(combined - whole) <= max(tol, rel_tol * abs(combined)):
            return combined
        sub_tol = 0.5 * tol
        return _rec(lo, mid, left, sub_tol, depth + 1) + _rec(mid, hi, right, sub_tol, depth + 1)

    initial = _gl_panel(func, a, b, order)
    return _rec(a, b, initial, abs_tol, 0)


def adaptive_simpson(
    func: Callable[[float], float],
    a: float,
    b: float,
    abs_tol: float = 1e-14,
    rel_tol: float = 1e-11,
    max_depth: int = 24,
) -> float:
    """Adaptive composite Simpson's rule with Richardson extrapolation on [a, b]."""
    if a == b:
        return 0.0
    if b < a:
        return -adaptive_simpson(func, b, a, abs_tol, rel_tol, max_depth)

    fa = func(a)
    fb = func(b)
    mid = 0.5 * (a + b)
    fm = func(mid)
    whole = (b - a) * (fa + 4.0 * fm + fb) / 6.0

    def _rec(
        lo: float,
        hi: float,
        flo: float,
        fhi: float,
        fmid: float,
        s_whole: float,
        tol: float,
        depth: int,
    ) -> float:
        m = 0.5 * (lo + hi)
        lm = 0.5 * (lo + m)
        rm = 0.5 * (m + hi)
        flm = func(lm)
        frm = func(rm)
        s_left = (m - lo) * (flo + 4.0 * flm + fmid) / 6.0
        s_right = (hi - m) * (fmid + 4.0 * frm + fhi) / 6.0
        delta = s_left + s_right - s_whole
        if depth >= max_depth or abs(delta) <= 15.0 * max(tol, rel_tol * abs(s_left + s_right)):
            return s_left + s_right + delta / 15.0
        sub_tol = 0.5 * tol
        return _rec(lo, m, flo, fmid, flm, s_left, sub_tol, depth + 1) + _rec(
            m, hi, fmid, fhi, frm, s_right, sub_tol, depth + 1
        )

    return _rec(a, b, fa, fb, fm, whole, abs_tol, 0)


def _integrate_1d(
    func: Callable[[float], float],
    a: float,
    b: float,
    integrator: str = "gauss_legendre",
    abs_tol: float = 1e-15,
    rel_tol: float = 1e-12,
) -> float:
    if integrator == "gauss_legendre":
        return adaptive_gauss_legendre(func, a, b, abs_tol=abs_tol, rel_tol=rel_tol)
    if integrator == "simpson":
        return adaptive_simpson(func, a, b, abs_tol=max(abs_tol, 1e-14), rel_tol=max(rel_tol, 1e-11))
    raise ValueError(f"Unknown integrator {integrator!r}; expected 'gauss_legendre' or 'simpson'")


def normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def normal_ppf(p: float) -> float:
    """Invert standard normal CDF via safeguarded Newton-Raphson + bisection on erfc."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -normal_ppf(1.0 - p)
    q = 1.0 - p
    lo = 0.0
    hi = 1.0
    while normal_sf(hi) > q:
        lo = hi
        hi *= 2.0
    x = 0.5 * (lo + hi)
    for _ in range(100):
        f = normal_sf(x) - q
        if f > 0.0:
            lo = x
        elif f < 0.0:
            hi = x
        else:
            return x
        fp = -normal_pdf(x)
        if fp != 0.0:
            cand = x - f / fp
            if lo < cand < hi:
                x_next = cand
            else:
                x_next = 0.5 * (lo + hi)
        else:
            x_next = 0.5 * (lo + hi)
        if abs(x_next - x) <= 1e-15 * max(1.0, abs(x_next)) or (hi - lo) <= 1e-15 * max(1.0, abs(x_next)):
            return x_next
        x = x_next
    return 0.5 * (lo + hi)


def t_log_norm_const(df: float) -> float:
    """Log normalizing constant of Student-t PDF, cancellation-free for large df."""
    if math.isinf(df) and df > 0:
        return -0.5 * math.log(2.0 * math.pi)
    if not math.isfinite(df) or df < 1.0:
        raise ValueError(f"Degrees of freedom df must be >= 1, got {df}")
    if df >= 100.0:
        # Asymptotic expansion for log(Gamma(z+1/2) / (sqrt(z)*Gamma(z))) with z = df/2.
        # Matches lgamma to ~3e-15 at df=100 while avoiding lgamma cancellation for large df.
        z = 0.5 * df
        inv_z = 1.0 / z
        inv_z2 = inv_z * inv_z
        log_ratio = -0.125 * inv_z + (inv_z2 * inv_z) / 192.0 - (inv_z2 * inv_z2 * inv_z) / 640.0
        return log_ratio - 0.5 * math.log(2.0 * math.pi)
    return (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )


def t_log_pdf(x: float, df: float) -> float:
    if math.isinf(df) and df > 0:
        return -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)
    return t_log_norm_const(df) - 0.5 * (df + 1.0) * math.log1p((x * x) / df)


def t_pdf(x: float, df: float) -> float:
    lp = t_log_pdf(x, df)
    if lp < -745.0:
        return 0.0
    return math.exp(lp)


def t_sf(t: float, df: float, integrator: str = "gauss_legendre") -> float:
    """Upper-tail survival probability P(T_df >= t) by PDF quadrature (no betainc)."""
    if math.isnan(t):
        raise NonFiniteValueError("t statistic is NaN")
    if math.isinf(df) and df > 0:
        return normal_sf(t)
    if not math.isfinite(df) or df < 1.0:
        raise ValueError(f"Degrees of freedom df must be >= 1, got {df}")
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    if t == 0.0:
        return 0.5
    if t < 0.0:
        return 1.0 - t_sf(-t, df, integrator=integrator)
    if df >= 1e12:
        return normal_sf(t)

    log_c = t_log_norm_const(df)
    log_df = math.log(df)
    half_df_p1 = 0.5 * (df + 1.0)
    tail_const = log_c + half_df_p1 * log_df

    def _pdf_fn(x: float) -> float:
        lp = log_c - half_df_p1 * math.log1p((x * x) / df)
        return 0.0 if lp < -745.0 else math.exp(lp)

    def _inv_tail_fn(y: float) -> float:
        # Substitution x = 1/y, dx = dy/y^2 => integral_u^inf pdf(x) dx = integral_0^{1/u} g(y) dy.
        if y <= 0.0:
            if df == 1.0:
                return math.exp(log_c)
            return 0.0
        lp = tail_const + (df - 1.0) * math.log(y) - half_df_p1 * math.log1p(df * y * y)
        return 0.0 if lp < -745.0 else math.exp(lp)

    if t <= 1.0:
        area = _integrate_1d(_pdf_fn, 0.0, t, integrator=integrator, abs_tol=1e-15, rel_tol=1e-12)
        return max(0.0, min(0.5, 0.5 - area))

    if df <= 200.0:
        y_hi = 1.0 / t
        area = _integrate_1d(_inv_tail_fn, 0.0, y_hi, integrator=integrator, abs_tol=1e-16, rel_tol=1e-12)
        return max(0.0, min(0.5, area))

    # For large df (>200), integrate directly over [t, x_hi] (avoiding sharp peak
    # compression near y=1/t) and add the exact y=1/x residual tail [0, 1/x_hi].
    lp_t = log_c - half_df_p1 * math.log1p((t * t) / df)
    target_lp = min(-70.0, lp_t - 45.0)
    x_hi = t + 2.0
    step = 2.0
    while x_hi < t + 200.0:
        lp_hi = log_c - half_df_p1 * math.log1p((x_hi * x_hi) / df)
        if lp_hi <= target_lp:
            break
        step *= 1.5
        x_hi += step

    # Split [t, x_hi] cleanly so rapid decay right above t is always resolved.
    total = 0.0
    cur = t
    span = 1.0
    while cur < x_hi:
        nxt = min(x_hi, cur + span)
        total += _integrate_1d(_pdf_fn, cur, nxt, integrator=integrator, abs_tol=1e-16, rel_tol=1e-12)
        cur = nxt
        span *= 2.0
    tail = _integrate_1d(_inv_tail_fn, 0.0, 1.0 / x_hi, integrator=integrator, abs_tol=1e-16, rel_tol=1e-12)
    return max(0.0, min(0.5, total + tail))


def t_cdf(t: float, df: float, integrator: str = "gauss_legendre") -> float:
    if t >= 0.0:
        return 1.0 - t_sf(t, df, integrator=integrator)
    return t_sf(-t, df, integrator=integrator)


def t_ppf(p: float, df: float, integrator: str = "gauss_legendre") -> float:
    """Student-t quantile via safeguarded Newton-Raphson + bisection on t_sf."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    if math.isinf(df) and df > 0:
        return normal_ppf(p)
    if not math.isfinite(df) or df < 1.0:
        raise ValueError(f"Degrees of freedom df must be >= 1, got {df}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df, integrator=integrator)
    if df >= 1e12:
        return normal_ppf(p)

    q = 1.0 - p
    lo = 0.0
    hi = max(1.0, normal_ppf(p))
    while t_sf(hi, df, integrator=integrator) > q:
        lo = hi
        hi *= 2.0
        if hi > 1e12:
            raise ArithmeticError(f"Failed to bracket t_ppf(p={p}, df={df})")

    x = 0.5 * (lo + hi)
    for _ in range(120):
        f = t_sf(x, df, integrator=integrator) - q
        if f > 0.0:
            lo = x
        elif f < 0.0:
            hi = x
        else:
            return x
        if abs(f) <= 1e-14 * q:
            return x
        fp = -t_pdf(x, df)
        if fp != 0.0:
            cand = x - f / fp
            if lo < cand < hi:
                x_next = cand
            else:
                x_next = 0.5 * (lo + hi)
        else:
            x_next = 0.5 * (lo + hi)
        if abs(x_next - x) <= 1e-12 * max(1.0, abs(x_next)) or (hi - lo) <= 1e-12 * max(1.0, abs(x_next)):
            return x_next
        x = x_next
    return 0.5 * (lo + hi)


def student_t_ci(
    values: Iterable[Any],
    confidence: float = 0.95,
    integrator: str = "gauss_legendre",
) -> dict[str, Any]:
    """Compute Welford summary and exact Student-t confidence interval."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    stats = welford_stats(values, context="student_t_ci")
    n = stats["n"]
    if n < 2:
        raise ValueError(f"Need at least 2 observations for Student-t CI, got {n}")
    df = float(n - 1)
    t_crit = t_ppf(0.5 * (1.0 + confidence), df, integrator=integrator)
    margin = t_crit * stats["se"]
    return {
        **stats,
        "df": df,
        "confidence": confidence,
        "integrator": integrator,
        "t_crit": t_crit,
        "margin": margin,
        "ci_low": stats["mean"] - margin,
        "ci_high": stats["mean"] + margin,
    }


def one_sample_t_test(
    values: Iterable[Any],
    mu0: float = 0.0,
    confidence: float = 0.95,
    integrator: str = "gauss_legendre",
) -> dict[str, Any]:
    mu0_f = require_finite(mu0, "mu0")
    ci = student_t_ci(values, confidence=confidence, integrator=integrator)
    diff = ci["mean"] - mu0_f
    se = ci["se"]
    degenerate = False
    if se == 0.0:
        degenerate = True
        if diff == 0.0:
            t_stat = 0.0
            p_val = 1.0
        else:
            t_stat = math.copysign(math.inf, diff)
            p_val = 0.0
    else:
        t_stat = diff / se
        p_val = min(1.0, 2.0 * t_sf(abs(t_stat), ci["df"], integrator=integrator))
    return {
        **ci,
        "mu0": mu0_f,
        "diff_from_mu0": diff,
        "t_stat": t_stat,
        "p_value_two_sided": p_val,
        "degenerate_zero_variance": degenerate,
    }


def paired_t_test(
    a: Iterable[Any],
    b: Iterable[Any],
    confidence: float = 0.95,
    integrator: str = "gauss_legendre",
) -> dict[str, Any]:
    va = _validate_finite_vector(a, "a")
    vb = _validate_finite_vector(b, "b")
    if len(va) != len(vb):
        raise ValueError(f"Paired vectors must have equal length ({len(va)} != {len(vb)})")
    diffs = [x - y for x, y in zip(va, vb)]
    res = one_sample_t_test(diffs, mu0=0.0, confidence=confidence, integrator=integrator)
    res["test"] = "paired_t_test"
    return res


def welch_t_test(
    group_a: Iterable[Any],
    group_b: Iterable[Any],
    confidence: float = 0.95,
    integrator: str = "gauss_legendre",
) -> dict[str, Any]:
    """Independent two-sample Welch t-test with Welch-Satterthwaite df and Hedges' g."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    sa = welford_stats(group_a, context="group_a")
    sb = welford_stats(group_b, context="group_b")
    n1, n2 = sa["n"], sb["n"]
    if n1 < 2 or n2 < 2:
        raise ValueError(f"Welch t-test requires n >= 2 in each group (got {n1}, {n2})")
    diff = sa["mean"] - sb["mean"]
    v1 = sa["variance_ddof1"] / n1
    v2 = sb["variance_ddof1"] / n2
    se2 = v1 + v2
    se = math.sqrt(se2)

    pooled_var = ((n1 - 1) * sa["variance_ddof1"] + (n2 - 1) * sb["variance_ddof1"]) / (n1 + n2 - 2)
    hedges_g: float | None = None
    if pooled_var > 0.0:
        j_corr = 1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0)
        hedges_g = (diff / math.sqrt(pooled_var)) * j_corr
    elif diff == 0.0:
        hedges_g = 0.0

    degenerate = False
    if se2 == 0.0:
        degenerate = True
        df = float(n1 + n2 - 2)
        if diff == 0.0:
            t_stat = 0.0
            p_val = 1.0
        else:
            t_stat = math.copysign(math.inf, diff)
            p_val = 0.0
        t_crit = t_ppf(0.5 * (1.0 + confidence), df, integrator=integrator)
        ci_low = diff
        ci_high = diff
    else:
        denom = (v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1)
        df = (se2 * se2) / denom
        t_stat = diff / se
        p_val = min(1.0, 2.0 * t_sf(abs(t_stat), df, integrator=integrator))
        t_crit = t_ppf(0.5 * (1.0 + confidence), df, integrator=integrator)
        margin = t_crit * se
        ci_low = diff - margin
        ci_high = diff + margin

    return {
        "test": "welch_t_test",
        "n_a": n1,
        "n_b": n2,
        "mean_a": sa["mean"],
        "mean_b": sb["mean"],
        "sd_a": sa["sd_ddof1"],
        "sd_b": sb["sd_ddof1"],
        "diff_mean": diff,
        "se_diff": se,
        "df": df,
        "t_stat": t_stat,
        "t_crit": t_crit,
        "confidence": confidence,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_two_sided": p_val,
        "hedges_g": hedges_g,
        "integrator": integrator,
        "degenerate_zero_variance": degenerate,
    }


def _binom_log_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return -math.inf
    if p == 0.0:
        return 0.0 if k == 0 else -math.inf
    if p == 1.0:
        return 0.0 if k == n else -math.inf
    log_c = math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)
    return log_c + k * math.log(p) + (n - k) * math.log1p(-p)


def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    total = 0.0
    for i in range(k + 1):
        lp = _binom_log_pmf(i, n, p)
        if lp > -745.0:
            total += math.exp(lp)
    return min(1.0, max(0.0, total))


def _binom_sf_inclusive(k: int, n: int, p: float) -> float:
    """Compute P(Bin(n, p) >= k) by direct log-PMF summation."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    total = 0.0
    for i in range(k, n + 1):
        lp = _binom_log_pmf(i, n, p)
        if lp > -745.0:
            total += math.exp(lp)
    return min(1.0, max(0.0, total))


def exact_sign_test(
    a: Iterable[Any],
    b: Iterable[Any] | None = None,
    mu0: float = 0.0,
) -> dict[str, Any]:
    """Exact binomial sign test dropping zero differences."""
    va = _validate_finite_vector(a, "a")
    if b is not None:
        vb = _validate_finite_vector(b, "b")
        if len(va) != len(vb):
            raise ValueError(f"Paired vectors must have equal length ({len(va)} != {len(vb)})")
        diffs = [x - y for x, y in zip(va, vb)]
    else:
        mu0_f = require_finite(mu0, "mu0")
        diffs = [x - mu0_f for x in va]

    n_pos = sum(1 for d in diffs if d > 0.0)
    n_neg = sum(1 for d in diffs if d < 0.0)
    n_zero = len(diffs) - n_pos - n_neg
    m = n_pos + n_neg
    if m == 0:
        return {
            "test": "exact_sign_test",
            "n_total": len(diffs),
            "n_pos": 0,
            "n_neg": 0,
            "n_zero": n_zero,
            "n_nonzero": 0,
            "p_value_two_sided": 1.0,
            "p_value_greater": 1.0,
            "p_value_less": 1.0,
        }

    k_min = min(n_pos, n_neg)
    if m <= 1000:
        denom = 1 << m
        tail_two = sum(math.comb(m, i) for i in range(k_min + 1)) / denom
        p_greater = sum(math.comb(m, i) for i in range(n_pos, m + 1)) / denom
        p_less = sum(math.comb(m, i) for i in range(n_pos + 1)) / denom
    else:
        tail_two = _binom_cdf(k_min, m, 0.5)
        p_greater = _binom_sf_inclusive(n_pos, m, 0.5)
        p_less = _binom_cdf(n_pos, m, 0.5)

    return {
        "test": "exact_sign_test",
        "n_total": len(diffs),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "n_nonzero": m,
        "p_value_two_sided": min(1.0, 2.0 * tail_two),
        "p_value_greater": min(1.0, p_greater),
        "p_value_less": min(1.0, p_less),
    }


def paired_permutation_test(
    a: Iterable[Any],
    b: Iterable[Any] | None = None,
    mu0: float = 0.0,
    exact_limit: int = DEFAULT_PERM_EXACT_PAIRED_LIMIT,
    n_perm: int = DEFAULT_PERM_MC_ITERS,
    seed: int = DEFAULT_PERM_SEED,
) -> dict[str, Any]:
    """Exact paired sign-flip permutation test (deterministic MC fallback above exact_limit)."""
    va = _validate_finite_vector(a, "a")
    if b is not None:
        vb = _validate_finite_vector(b, "b")
        if len(va) != len(vb):
            raise ValueError(f"Paired vectors must have equal length ({len(va)} != {len(vb)})")
        diffs = [x - y for x, y in zip(va, vb)]
    else:
        mu0_f = require_finite(mu0, "mu0")
        diffs = [x - mu0_f for x in va]

    nz = [d for d in diffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return {
            "test": "paired_permutation_test",
            "method": "exact",
            "n_total": len(diffs),
            "n_nonzero": 0,
            "obs_mean_diff": 0.0,
            "p_value_two_sided": 1.0,
            "permutations": 1,
            "seed": None,
        }

    obs_sum = math.fsum(nz)
    obs_abs = abs(obs_sum)
    sum_abs = math.fsum(abs(d) for d in nz)
    obs_mean = obs_sum / len(diffs)
    tol = 1e-12 * max(obs_abs, sum_abs)

    if m <= exact_limit:
        # Fix the sign of nz[0] to +1 by exact global +/- symmetry (doubles cleanly).
        first = nz[0]
        rest = nz[1:]
        k = len(rest)
        total_half = 1 << k
        ge_half = 0
        for mask in range(total_half):
            s = first
            for bit in range(k):
                if (mask >> bit) & 1:
                    s += rest[bit]
                else:
                    s -= rest[bit]
            if abs(s) >= obs_abs - tol:
                ge_half += 1
        return {
            "test": "paired_permutation_test",
            "method": "exact",
            "n_total": len(diffs),
            "n_nonzero": m,
            "obs_mean_diff": obs_mean,
            "p_value_two_sided": ge_half / total_half,
            "extreme_count": ge_half * 2,
            "permutations": total_half * 2,
            "seed": None,
        }

    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = 0.0
        for d in nz:
            s += d if rng.getrandbits(1) else -d
        if abs(s) >= obs_abs - tol:
            ge += 1
    # Phipson-Smyth exact MC validity bound: (ge + 1) / (n_perm + 1).
    return {
        "test": "paired_permutation_test",
        "method": "monte_carlo",
        "n_total": len(diffs),
        "n_nonzero": m,
        "obs_mean_diff": obs_mean,
        "p_value_two_sided": (ge + 1) / (n_perm + 1),
        "extreme_count": ge,
        "permutations": n_perm,
        "seed": seed,
    }


def two_sample_permutation_test(
    group_a: Iterable[Any],
    group_b: Iterable[Any],
    exact_comb_limit: int = DEFAULT_PERM_EXACT_TWO_SAMPLE_COMBS,
    n_perm: int = DEFAULT_PERM_MC_ITERS,
    seed: int = DEFAULT_PERM_SEED,
) -> dict[str, Any]:
    """Two-sample label permutation test on difference in means."""
    va = _validate_finite_vector(group_a, "group_a")
    vb = _validate_finite_vector(group_b, "group_b")
    n1, n2 = len(va), len(vb)
    if n1 == 0 or n2 == 0:
        raise ValueError("Both groups must be non-empty")
    pooled = va + vb
    n_tot = n1 + n2
    total_sum = math.fsum(pooled)
    obs_diff = (math.fsum(va) / n1) - (math.fsum(vb) / n2)
    obs_abs = abs(obs_diff)
    scale = math.fsum(abs(x) for x in pooled) / min(n1, n2)
    tol = 1e-12 * max(obs_abs, scale)
    n_combs = math.comb(n_tot, n1)

    if n_combs <= exact_comb_limit:
        ge = 0
        for idxs in itertools.combinations(range(n_tot), n1):
            sa = math.fsum(pooled[i] for i in idxs)
            diff = (sa / n1) - ((total_sum - sa) / n2)
            if abs(diff) >= obs_abs - tol:
                ge += 1
        return {
            "test": "two_sample_permutation_test",
            "method": "exact",
            "n_a": n1,
            "n_b": n2,
            "obs_diff_mean": obs_diff,
            "p_value_two_sided": ge / n_combs,
            "extreme_count": ge,
            "permutations": n_combs,
            "seed": None,
        }

    rng = random.Random(seed)
    work = list(pooled)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(work)
        sa = math.fsum(work[:n1])
        diff = (sa / n1) - ((total_sum - sa) / n2)
        if abs(diff) >= obs_abs - tol:
            ge += 1
    return {
        "test": "two_sample_permutation_test",
        "method": "monte_carlo",
        "n_a": n1,
        "n_b": n2,
        "obs_diff_mean": obs_diff,
        "p_value_two_sided": (ge + 1) / (n_perm + 1),
        "extreme_count": ge,
        "permutations": n_perm,
        "seed": seed,
    }


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> dict[str, Any]:
    """Wilson score binomial proportion confidence interval."""
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise TypeError("k and n must be integers")
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    z = normal_ppf(0.5 * (1.0 + confidence))
    z2 = z * z
    phat = k / n
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat)) / n + z2 / (4.0 * n * n))
    return {
        "method": "wilson",
        "k": k,
        "n": n,
        "proportion": phat,
        "confidence": confidence,
        "z": z,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
    }


def clopper_pearson_ci(k: int, n: int, confidence: float = 0.95) -> dict[str, Any]:
    """Exact Clopper-Pearson binomial CI via direct log-PMF summation + bisection."""
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise TypeError("k and n must be integers")
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    alpha_half = 0.5 * (1.0 - confidence)

    if k == 0:
        ci_low = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if _binom_sf_inclusive(k, n, mid) < alpha_half:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-13:
                break
        ci_low = 0.5 * (lo + hi)

    if k == n:
        ci_high = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if _binom_cdf(k, n, mid) > alpha_half:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-13:
                break
        ci_high = 0.5 * (lo + hi)

    return {
        "method": "clopper_pearson_exact_pmf",
        "k": k,
        "n": n,
        "proportion": k / n,
        "confidence": confidence,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def compute_speedup(
    baseline_times: Iterable[Any],
    method_times: Iterable[Any],
    paired: bool = True,
    confidence: float = 0.95,
    integrator: str = "gauss_legendre",
) -> dict[str, Any]:
    """Recompute arithmetic, median, and (when paired) geometric speedup with t-CI."""
    bt = _validate_finite_vector(baseline_times, "baseline_times")
    mt = _validate_finite_vector(method_times, "method_times")
    if not bt or not mt:
        raise ValueError("Timing arrays must be non-empty")
    if any(x <= 0.0 for x in bt):
        raise ValueError("baseline_times must be strictly positive")
    if any(x <= 0.0 for x in mt):
        raise ValueError("method_times must be strictly positive")
    bs = welford_stats(bt, "baseline_times")
    ms = welford_stats(mt, "method_times")
    out: dict[str, Any] = {
        "n_baseline": bs["n"],
        "n_method": ms["n"],
        "baseline_mean": bs["mean"],
        "method_mean": ms["mean"],
        "baseline_median": bs["median"],
        "method_median": ms["median"],
        "speedup_mean_ratio": bs["mean"] / ms["mean"],
        "speedup_median_ratio": bs["median"] / ms["median"],
        "paired": False,
    }
    if paired and len(bt) == len(mt):
        out["paired"] = True
        log_ratios = [math.log(b / m) for b, m in zip(bt, mt)]
        out["speedup_geomean_paired"] = math.exp(math.fsum(log_ratios) / len(log_ratios))
        if len(log_ratios) >= 2:
            ci = student_t_ci(log_ratios, confidence=confidence, integrator=integrator)
            out["speedup_geomean_ci_low"] = math.exp(ci["ci_low"])
            out["speedup_geomean_ci_high"] = math.exp(ci["ci_high"])
            out["confidence"] = confidence
    return out


def compute_ood_ratio(
    id_errors: Iterable[Any],
    ood_errors: Iterable[Any],
    zero_tol: float = 1e-12,
) -> dict[str, Any]:
    """Recompute OOD/ID error ratios and relative degradation with zero guards."""
    id_vals = _validate_finite_vector(id_errors, "id_errors")
    ood_vals = _validate_finite_vector(ood_errors, "ood_errors")
    if not id_vals or not ood_vals:
        raise ValueError("ID and OOD error arrays must be non-empty")
    id_s = welford_stats(id_vals, "id_errors")
    ood_s = welford_stats(ood_vals, "ood_errors")
    zero_mean = abs(id_s["mean"]) <= zero_tol
    zero_med = abs(id_s["median"]) <= zero_tol
    mean_ratio = None if zero_mean else ood_s["mean"] / id_s["mean"]
    med_ratio = None if zero_med else ood_s["median"] / id_s["median"]
    deg_rel = None if zero_mean else (ood_s["mean"] - id_s["mean"]) / abs(id_s["mean"])
    return {
        "n_id": id_s["n"],
        "n_ood": ood_s["n"],
        "id_mean": id_s["mean"],
        "ood_mean": ood_s["mean"],
        "id_median": id_s["median"],
        "ood_median": ood_s["median"],
        "ood_to_id_mean_ratio": mean_ratio,
        "ood_to_id_median_ratio": med_ratio,
        "degradation_rel_mean": deg_rel,
        "degradation_pct_mean": None if deg_rel is None else deg_rel * 100.0,
        "zero_id_denominator": zero_mean,
    }


# ---------------------------------------------------------------------------
# Pure-stdlib .npy / .npz reader (pickle-free) + raw artifact scanner
# ---------------------------------------------------------------------------


def _decode_float16(bits: int) -> float:
    sign = -1.0 if (bits & 0x8000) else 1.0
    exp = (bits >> 10) & 0x1F
    frac = bits & 0x03FF
    if exp == 0x1F:
        return math.nan if frac else math.copysign(math.inf, sign)
    if exp == 0:
        return math.copysign((frac / 1024.0) * (2.0**-14), sign) if frac else math.copysign(0.0, sign)
    return sign * (1.0 + frac / 1024.0) * (2.0 ** (exp - 15))


def _read_npy_bytes(buf: bytes, label: str) -> dict[str, Any]:
    """Decode standard numeric NumPy .npy (v1.0, v2.0, v3.0) bytes without pickle."""
    if not buf.startswith(b"\x93NUMPY"):
        raise AuditSchemaError(f"{label}: invalid .npy magic header")
    major, minor = buf[6], buf[7]
    if major == 1:
        header_len = struct.unpack_from("<H", buf, 8)[0]
        header_start = 10
    elif major in (2, 3):
        header_len = struct.unpack_from("<I", buf, 8)[0]
        header_start = 12
    else:
        raise AuditSchemaError(f"{label}: unsupported .npy version {major}.{minor}")
    header_end = header_start + header_len
    encoding = "utf-8" if major >= 3 else "latin1"
    header = ast.literal_eval(buf[header_start:header_end].decode(encoding).strip())
    if not isinstance(header, dict):
        raise AuditSchemaError(f"{label}: malformed .npy header")
    descr = header.get("descr")
    shape = header.get("shape")
    if not isinstance(descr, str) or not isinstance(shape, tuple):
        raise AuditSchemaError(f"{label}: invalid .npy descr/shape")
    count = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise AuditSchemaError(f"{label}: invalid shape dimension {dim!r}")
        count *= dim
    payload = buf[header_end:]

    if descr.endswith("O") or descr.startswith("|V"):
        raise AuditSchemaError(f"{label}: disallowed object/structured dtype {descr!r}")

    match = re.fullmatch(r"([<>=|])([biufSUVc])(\d+)", descr)
    if not match:
        if _np is not None:
            import io

            arr = _np.load(io.BytesIO(buf), allow_pickle=False)
            return _inspect_numpy_array(arr, label, descr, list(shape))
        raise AuditSchemaError(f"{label}: unsupported .npy dtype {descr!r}")

    endian_ch, kind, width_s = match.groups()
    width = int(width_s)
    if kind in ("S", "U"):
        return {
            "dtype": descr,
            "shape": list(shape),
            "count": count,
            "kind": "string",
            "non_finite_count": 0,
            "stats": None,
        }
    if kind == "c":
        if _np is not None:
            import io

            arr = _np.load(io.BytesIO(buf), allow_pickle=False)
            return _inspect_numpy_array(arr, label, descr, list(shape))
        raise AuditSchemaError(f"{label}: complex dtype {descr!r} requires numpy")

    expected_bytes = count * width
    if len(payload) < expected_bytes:
        raise AuditSchemaError(
            f"{label}: truncated .npy payload ({len(payload)} < {expected_bytes})"
        )

    if endian_ch in ("|", "="):
        prefix = "<" if sys.byteorder == "little" else ">"
    else:
        prefix = endian_ch

    if kind == "b" and width == 1:
        n_true = sum(1 for b in payload[:count] if b != 0)
        return {
            "dtype": descr,
            "shape": list(shape),
            "count": count,
            "kind": "bool",
            "non_finite_count": 0,
            "n_true": n_true,
            "n_false": count - n_true,
            "stats": None,
        }

    fmt_map = {
        ("f", 4): "f",
        ("f", 8): "d",
        ("i", 1): "b",
        ("i", 2): "h",
        ("i", 4): "i",
        ("i", 8): "q",
        ("u", 1): "B",
        ("u", 2): "H",
        ("u", 4): "I",
        ("u", 8): "Q",
    }
    acc = WelfordAccumulator()
    non_finite = 0
    if kind == "f" and width == 2:
        vals_raw = struct.iter_unpack(f"{prefix}H", payload[:expected_bytes])
        for (bits,) in vals_raw:
            fv = _decode_float16(bits)
            if not math.isfinite(fv):
                non_finite += 1
            else:
                acc.update(fv, label)
    else:
        code = fmt_map.get((kind, width))
        if code is None:
            raise AuditSchemaError(f"{label}: unsupported dtype {descr!r}")
        for (raw_val,) in struct.iter_unpack(f"{prefix}{code}", payload[:expected_bytes]):
            fv = float(raw_val)
            if not math.isfinite(fv):
                non_finite += 1
            else:
                acc.update(fv, label)

    stats = acc.finalize() if acc.count > 0 else None
    return {
        "dtype": descr,
        "shape": list(shape),
        "count": count,
        "kind": "numeric",
        "non_finite_count": non_finite,
        "stats": stats,
    }


def _inspect_numpy_array(arr: Any, label: str, descr: str, shape: list[int]) -> dict[str, Any]:
    flat = arr.reshape(-1)
    non_finite = 0
    acc = WelfordAccumulator()
    for elem in flat:
        if hasattr(elem, "real") and hasattr(elem, "imag") and isinstance(elem.item(), complex):
            c = elem.item()
            if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                non_finite += 1
        else:
            fv = float(elem.item())
            if not math.isfinite(fv):
                non_finite += 1
            else:
                acc.update(fv, label)
    return {
        "dtype": descr,
        "shape": shape,
        "count": int(flat.size),
        "kind": "numeric",
        "non_finite_count": non_finite,
        "stats": acc.finalize() if acc.count > 0 else None,
    }


def _parse_csv_numeric_cell(cell: str) -> tuple[str, float | None]:
    s = cell.strip()
    low = s.lower()
    if low in _NONFINITE_STR_TOKENS:
        return "non_finite", None
    if low in _MISSING_STR_TOKENS:
        return "missing", None
    try:
        v = float(s)
    except ValueError:
        return "text", None
    if not math.isfinite(v):
        return "non_finite", None
    return "number", v


def _extract_json_series_and_observations(
    data: Any,
    rel_path: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Extract numeric vector stats and candidate baseline/benchmark/metric observations."""
    series_stats: dict[str, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []

    def _walk_series(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                child = f"{path}.{k}" if path else str(k)
                _walk_series(v, child)
        elif isinstance(node, list):
            if node and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in node):
                finite_vals = [float(x) for x in node if math.isfinite(float(x))]
                if len(finite_vals) >= 2:
                    st = welford_stats(finite_vals, path)
                    ci = student_t_ci(finite_vals, confidence=0.95)
                    st["ci95_low"] = ci["ci_low"]
                    st["ci95_high"] = ci["ci_high"]
                    st["t_crit_95"] = ci["t_crit"]
                    series_stats[path] = st
                elif len(finite_vals) == 1:
                    series_stats[path] = welford_stats(finite_vals, path)
            else:
                for idx, item in enumerate(node):
                    _walk_series(item, f"{path}[{idx}]")

    _walk_series(data, "")

    baseline_keys = ("baseline", "method", "model", "algorithm", "system")
    bench_keys = ("benchmark", "dataset", "task", "suite")
    metric_container_keys = ("metrics", "scores", "summary")
    reserved_keys = set(baseline_keys) | set(bench_keys) | set(metric_container_keys) | {
        "seed",
        "run",
        "run_id",
        "fold",
        "split",
        "epoch",
        "step",
        "id",
        "n",
        "count",
        "timestamp",
        "source",
        "version",
        "config",
        "params",
        "notes",
        "note",
        "status",
    }

    def _emit_obs(baseline: str, benchmark: str, metric: str, value: float, origin: str) -> None:
        if math.isfinite(value):
            observations.append(
                {
                    "baseline": str(baseline),
                    "benchmark": str(benchmark),
                    "metric": str(metric),
                    "value": float(value),
                    "origin": f"{rel_path}:{origin}",
                }
            )

    def _extract_record(rec: Mapping[str, Any], origin: str) -> None:
        b_val = next((rec[k] for k in baseline_keys if k in rec and isinstance(rec[k], str)), None)
        d_val = next((rec[k] for k in bench_keys if k in rec and isinstance(rec[k], str)), None)
        if b_val is None or d_val is None:
            return
        if "metric" in rec and "value" in rec:
            m_name = rec["metric"]
            v = rec["value"]
            if isinstance(m_name, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                _emit_obs(b_val, d_val, m_name, float(v), origin)
        for mk in metric_container_keys:
            sub = rec.get(mk)
            if isinstance(sub, Mapping):
                for k, v in sub.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        _emit_obs(b_val, d_val, k, float(v), f"{origin}.{mk}.{k}")
                    elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                        for i, x in enumerate(v):
                            _emit_obs(b_val, d_val, k, float(x), f"{origin}.{mk}.{k}[{i}]")
        for k, v in rec.items():
            if k in reserved_keys or k in ("metric", "value"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                _emit_obs(b_val, d_val, k, float(v), f"{origin}.{k}")
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                for i, x in enumerate(v):
                    _emit_obs(b_val, d_val, k, float(x), f"{origin}.{k}[{i}]")

    def _walk_obs(node: Any, origin: str) -> None:
        if isinstance(node, dict):
            has_b = any(k in node and isinstance(node[k], str) for k in baseline_keys)
            has_d = any(k in node and isinstance(node[k], str) for k in bench_keys)
            if has_b and has_d:
                _extract_record(node, origin)
                return
            # Nested 3-level mapping: node[outer][inner][metric] = num (or list of nums).
            for k1, v1 in node.items():
                child_orig = f"{origin}.{k1}" if origin else str(k1)
                if isinstance(v1, dict):
                    # Check if v1 looks like {inner: {metric: scalar_or_list}}.
                    if v1 and all(isinstance(v2, dict) for v2 in v1.values()):
                        for k2, v2 in v1.items():
                            if any(
                                (isinstance(mv, (int, float)) and not isinstance(mv, bool))
                                or (
                                    isinstance(mv, list)
                                    and mv
                                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in mv)
                                )
                                for mv in v2.values()
                            ):
                                for mk, mv in v2.items():
                                    if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                                        # Record both (k1=benchmark, k2=baseline) and (k1=baseline, k2=benchmark)
                                        # tagged as nested so matching works unambiguously for either layout.
                                        _emit_obs(k2, k1, mk, float(mv), f"{child_orig}.{k2}.{mk}")
                                        _emit_obs(k1, k2, mk, float(mv), f"{child_orig}.{k2}.{mk}")
                                    elif (
                                        isinstance(mv, list)
                                        and mv
                                        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in mv)
                                    ):
                                        for i, x in enumerate(mv):
                                            _emit_obs(k2, k1, mk, float(x), f"{child_orig}.{k2}.{mk}[{i}]")
                                            _emit_obs(k1, k2, mk, float(x), f"{child_orig}.{k2}.{mk}[{i}]")
                    _walk_obs(v1, child_orig)
                elif isinstance(v1, list):
                    _walk_obs(v1, child_orig)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk_obs(item, f"{origin}[{idx}]")

    _walk_obs(data, "")
    return series_stats, observations


def inspect_raw_directory(raw_dir: Path) -> dict[str, Any]:
    """Scan all .json, .csv, and .npz artifacts under raw_dir strictly rejecting NaN/Inf."""
    non_finite_issues: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    artifact_summaries: dict[str, Any] = {}
    recomputed_stats: dict[str, Any] = {}
    observations: list[dict[str, Any]] = []
    raw_json_cache: dict[str, Any] = {}

    if not raw_dir.exists():
        return {
            "raw_dir": str(raw_dir),
            "exists": False,
            "file_count": 0,
            "non_finite_issues": [],
            "parse_errors": [{"file": str(raw_dir), "error": "raw_dir does not exist"}],
            "artifacts": {},
            "recomputed_stats": {},
            "observations": [],
            "_json_cache": {},
        }

    files = sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in RAW_EXTENSIONS
        and p.name not in IGNORED_FILES
        and not any(part in IGNORED_DIRS for part in p.relative_to(raw_dir).parts)
    )

    for path in files:
        rel = path.relative_to(raw_dir).as_posix()
        ext = path.suffix.lower()
        digest = sha256_file(path)
        st = path.stat()
        meta: dict[str, Any] = {
            "rel_path": rel,
            "ext": ext,
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "mtime_iso_utc": _ns_to_iso_utc(st.st_mtime_ns),
            "sha256": digest,
        }
        try:
            if ext == ".json":
                data, nf = strict_json_load(path)
                raw_json_cache[rel] = data
                non_finite_issues.extend(nf)
                series_stats, obs = _extract_json_series_and_observations(data, rel)
                meta["non_finite_count"] = len(nf)
                meta["series_count"] = len(series_stats)
                if series_stats:
                    recomputed_stats[rel] = series_stats
                observations.extend(obs)
            elif ext == ".csv":
                col_vals: dict[str, list[float]] = {}
                col_text: dict[str, int] = {}
                col_nf: dict[str, int] = {}
                with path.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh)
                    fieldnames = reader.fieldnames or []
                    rows = list(reader)
                for row_idx, row in enumerate(rows, start=2):
                    for col in fieldnames:
                        cell = row.get(col, "")
                        kind, num = _parse_csv_numeric_cell(cell if cell is not None else "")
                        if kind == "non_finite":
                            col_nf[col] = col_nf.get(col, 0) + 1
                            non_finite_issues.append(
                                {
                                    "file": rel,
                                    "location": f"row {row_idx}, col {col}",
                                    "kind": "non_finite_csv_cell",
                                    "token": cell,
                                }
                            )
                        elif kind == "number" and num is not None:
                            col_vals.setdefault(col, []).append(num)
                        elif kind == "text":
                            col_text[col] = col_text.get(col, 0) + 1

                # Extract baseline/benchmark/metric observations from CSV rows.
                low_map = {c.strip().lower(): c for c in fieldnames}
                b_col = next((low_map[k] for k in ("baseline", "method", "model", "algorithm") if k in low_map), None)
                d_col = next((low_map[k] for k in ("benchmark", "dataset", "task", "suite") if k in low_map), None)
                if b_col and d_col:
                    if "metric" in low_map and "value" in low_map:
                        mc, vc = low_map["metric"], low_map["value"]
                        for row_idx, row in enumerate(rows, start=2):
                            kind, num = _parse_csv_numeric_cell(row.get(vc, "") or "")
                            if kind == "number" and num is not None:
                                observations.append(
                                    {
                                        "baseline": row[b_col],
                                        "benchmark": row[d_col],
                                        "metric": row[mc],
                                        "value": num,
                                        "origin": f"{rel}:row{row_idx}",
                                    }
                                )
                    else:
                        skip_cols = {b_col, d_col} | {
                            low_map[k] for k in ("seed", "run", "run_id", "fold", "split", "id") if k in low_map
                        }
                        for row_idx, row in enumerate(rows, start=2):
                            for col in fieldnames:
                                if col in skip_cols:
                                    continue
                                kind, num = _parse_csv_numeric_cell(row.get(col, "") or "")
                                if kind == "number" and num is not None:
                                    observations.append(
                                        {
                                            "baseline": row[b_col],
                                            "benchmark": row[d_col],
                                            "metric": col,
                                            "value": num,
                                            "origin": f"{rel}:row{row_idx}.{col}",
                                        }
                                    )

                csv_stats: dict[str, Any] = {}
                for col, vals in col_vals.items():
                    if len(vals) >= 2:
                        st_c = welford_stats(vals, f"{rel}:{col}")
                        ci = student_t_ci(vals, confidence=0.95)
                        st_c["ci95_low"] = ci["ci_low"]
                        st_c["ci95_high"] = ci["ci_high"]
                        st_c["t_crit_95"] = ci["t_crit"]
                        csv_stats[col] = st_c
                    elif len(vals) == 1:
                        csv_stats[col] = welford_stats(vals, f"{rel}:{col}")
                meta["row_count"] = len(rows)
                meta["columns"] = fieldnames
                meta["non_finite_count"] = sum(col_nf.values())
                if csv_stats:
                    recomputed_stats[rel] = csv_stats
            elif ext == ".npz":
                arr_meta: dict[str, Any] = {}
                npz_stats: dict[str, Any] = {}
                nf_total = 0
                with zipfile.ZipFile(path, "r") as zf:
                    for member in sorted(zf.namelist()):
                        if not member.endswith(".npy"):
                            continue
                        key = member[:-4]
                        info = _read_npy_bytes(zf.read(member), f"{rel}:{key}")
                        arr_meta[key] = info
                        if info["non_finite_count"] > 0:
                            nf_total += info["non_finite_count"]
                            non_finite_issues.append(
                                {
                                    "file": rel,
                                    "location": f"array:{key}",
                                    "kind": "non_finite_npz_element",
                                    "count": info["non_finite_count"],
                                    "dtype": info["dtype"],
                                }
                            )
                        if info.get("stats") is not None:
                            npz_stats[key] = info["stats"]
                meta["arrays"] = {
                    k: {kk: vv for kk, vv in v.items() if kk != "stats"} for k, v in arr_meta.items()
                }
                meta["non_finite_count"] = nf_total
                if npz_stats:
                    recomputed_stats[rel] = npz_stats
        except Exception as exc:  # noqa: BLE001
            parse_errors.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})
            meta["parse_error"] = str(exc)

        artifact_summaries[rel] = meta

    return {
        "raw_dir": str(raw_dir),
        "exists": True,
        "file_count": len(files),
        "non_finite_issues": non_finite_issues,
        "parse_errors": parse_errors,
        "artifacts": artifact_summaries,
        "recomputed_stats": recomputed_stats,
        "observations": observations,
        "_json_cache": raw_json_cache,
    }


# ---------------------------------------------------------------------------
# Snapshot manifest, fix-provenance diff & stale-artifact detector
# ---------------------------------------------------------------------------


def _scan_dir_manifest(
    root: Path,
    exclude_dirs: Sequence[Path] = (),
    group_prefix: str = "",
) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    if not root.exists():
        return entries
    root_res = root.resolve()
    excl_res = [p.resolve() for p in exclude_dirs]

    for dirpath, dirnames, filenames in os.walk(root_res):
        dp = Path(dirpath)
        # Prune ignored and excluded subdirectories.
        kept_dirs: list[str] = []
        for dn in sorted(dirnames):
            if dn in IGNORED_DIRS:
                continue
            cand = (dp / dn).resolve()
            if any(cand == ex or ex in cand.parents for ex in excl_res):
                continue
            kept_dirs.append(dn)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if fn in IGNORED_FILES or fn.endswith(".pyc") or fn.endswith(".tmp"):
                continue
            fp = dp / fn
            if not fp.is_file():
                continue
            rel = fp.relative_to(root_res).as_posix()
            key = f"{group_prefix}{rel}" if group_prefix else rel
            st = fp.stat()
            entries[key] = {
                "rel_path": key,
                "abs_path": str(fp),
                "size_bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "mtime_iso_utc": _ns_to_iso_utc(st.st_mtime_ns),
                "sha256": sha256_file(fp),
            }
    return entries


def build_snapshot_manifest(
    code_dirs: Sequence[Path],
    raw_dir: Path,
    git_root: Path | None = None,
) -> dict[str, Any]:
    """Capture file path, size, mtime_ns, and SHA-256 digest of code and raw artifacts."""
    created_ns, created_iso = _utc_now_ns()
    code_files: dict[str, dict[str, Any]] = {}
    resolved_raw = raw_dir.resolve() if raw_dir.exists() else raw_dir

    seen_code_roots: list[Path] = []
    for cdir in code_dirs:
        if not cdir.exists():
            continue
        cr = cdir.resolve()
        if cr in seen_code_roots:
            continue
        seen_code_roots.append(cr)
        prefix = f"{cdir.name}/"
        scanned = _scan_dir_manifest(cr, exclude_dirs=[resolved_raw], group_prefix=prefix)
        code_files.update(scanned)

    raw_files = _scan_dir_manifest(raw_dir, exclude_dirs=(), group_prefix="")
    groot = git_root if git_root is not None else (seen_code_roots[0] if seen_code_roots else Path.cwd())
    return {
        "schema_version": SCHEMA_VERSION,
        "manifest_type": "pre_fix_snapshot",
        "created_at_ns": created_ns,
        "created_at_utc": created_iso,
        "code_dirs": [str(p) for p in code_dirs],
        "raw_dir": str(raw_dir),
        "git": _safe_git_info(groot),
        "code_files": code_files,
        "raw_files": raw_files,
    }


def _diff_manifests(
    pre: Mapping[str, Mapping[str, Any]],
    post: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    added: list[str] = []
    removed: list[str] = []
    modified_sha256: list[str] = []
    mtime_only: list[str] = []
    unchanged: list[str] = []

    all_keys = sorted(set(pre.keys()) | set(post.keys()))
    for k in all_keys:
        if k not in pre:
            added.append(k)
        elif k not in post:
            removed.append(k)
        else:
            p0, p1 = pre[k], post[k]
            if p0["sha256"] != p1["sha256"]:
                modified_sha256.append(k)
            elif p0["mtime_ns"] != p1["mtime_ns"]:
                mtime_only.append(k)
            else:
                unchanged.append(k)
    return {
        "added": added,
        "removed": removed,
        "modified_sha256": modified_sha256,
        "mtime_only": mtime_only,
        "unchanged": unchanged,
    }


def check_provenance_and_staleness(
    pre_snapshot: Mapping[str, Any] | None,
    code_dirs: Sequence[Path],
    raw_dir: Path,
) -> dict[str, Any]:
    """Compare pre-fix snapshot vs post-fix state and flag stale raw artifacts."""
    post_snapshot = build_snapshot_manifest(code_dirs=code_dirs, raw_dir=raw_dir)
    post_code = post_snapshot["code_files"]
    post_raw = post_snapshot["raw_files"]

    findings: list[dict[str, Any]] = []
    code_diff: dict[str, Any] | None = None
    raw_diff: dict[str, Any] | None = None
    code_changed_after_r1 = False
    latest_changed_code_mtime_ns: int | None = None
    latest_changed_code_file: str | None = None

    if pre_snapshot is not None:
        pre_code = pre_snapshot.get("code_files", {})
        pre_raw = pre_snapshot.get("raw_files", {})
        code_diff = _diff_manifests(pre_code, post_code)
        raw_diff = _diff_manifests(pre_raw, post_raw)

        changed_code_keys = sorted(
            set(code_diff["added"]) | set(code_diff["modified_sha256"])
        )
        code_changed_after_r1 = bool(changed_code_keys or code_diff["removed"])

        for k in changed_code_keys:
            mt = int(post_code[k]["mtime_ns"])
            if latest_changed_code_mtime_ns is None or mt > latest_changed_code_mtime_ns:
                latest_changed_code_mtime_ns = mt
                latest_changed_code_file = k

        if code_changed_after_r1:
            # If a code file was removed without another file edited, anchor at snapshot time.
            anchor_ns = (
                latest_changed_code_mtime_ns
                if latest_changed_code_mtime_ns is not None
                else int(pre_snapshot.get("created_at_ns", 0))
            )
            for rk, rmeta in sorted(post_raw.items()):
                r_mtime = int(rmeta["mtime_ns"])
                pre_rmeta = pre_raw.get(rk)
                same_sha = pre_rmeta is not None and pre_rmeta["sha256"] == rmeta["sha256"]
                same_mtime = pre_rmeta is not None and int(pre_rmeta["mtime_ns"]) == r_mtime

                if r_mtime < anchor_ns:
                    findings.append(
                        {
                            "severity": "CRITICAL",
                            "code": "stale_artifact_older_than_code",
                            "artifact": rk,
                            "artifact_mtime_ns": r_mtime,
                            "artifact_mtime_iso_utc": rmeta["mtime_iso_utc"],
                            "latest_changed_code_file": latest_changed_code_file,
                            "latest_changed_code_mtime_ns": anchor_ns,
                            "sha256_unchanged": same_sha,
                            "message": (
                                f"Raw artifact '{rk}' was last modified before latest code change "
                                f"'{latest_changed_code_file}'."
                            ),
                        }
                    )
                elif same_sha and same_mtime:
                    findings.append(
                        {
                            "severity": "CRITICAL",
                            "code": "stale_artifact_not_regenerated",
                            "artifact": rk,
                            "artifact_mtime_ns": r_mtime,
                            "latest_changed_code_file": latest_changed_code_file,
                            "sha256_unchanged": True,
                            "message": (
                                f"Code changed after Round 1, yet raw artifact '{rk}' kept both "
                                "identical mtime and identical SHA-256."
                            ),
                        }
                    )
                elif same_sha:
                    findings.append(
                        {
                            "severity": "WARNING",
                            "code": "regenerated_identical_bytes",
                            "artifact": rk,
                            "artifact_mtime_ns": r_mtime,
                            "latest_changed_code_file": latest_changed_code_file,
                            "sha256_unchanged": True,
                            "message": (
                                f"Raw artifact '{rk}' has newer mtime than latest code change "
                                "but identical SHA-256 to pre-fix snapshot; verify fix impact."
                            ),
                        }
                    )
            if not post_raw:
                findings.append(
                    {
                        "severity": "CRITICAL",
                        "code": "no_raw_artifacts_after_code_change",
                        "artifact": str(raw_dir),
                        "message": "Code changed after Round 1, but no raw artifacts exist.",
                    }
                )
    else:
        # Without a pre-fix snapshot, still catch raw artifacts older than the newest code file.
        latest_code_ns: int | None = None
        latest_code_file: str | None = None
        for ck, cmeta in sorted(post_code.items()):
            mt = int(cmeta["mtime_ns"])
            if latest_code_ns is None or mt > latest_code_ns:
                latest_code_ns = mt
                latest_code_file = ck
        latest_changed_code_mtime_ns = latest_code_ns
        latest_changed_code_file = latest_code_file
        if latest_code_ns is not None:
            for rk, rmeta in sorted(post_raw.items()):
                if int(rmeta["mtime_ns"]) < latest_code_ns:
                    findings.append(
                        {
                            "severity": "CRITICAL",
                            "code": "stale_artifact_older_than_code",
                            "artifact": rk,
                            "artifact_mtime_ns": int(rmeta["mtime_ns"]),
                            "artifact_mtime_iso_utc": rmeta["mtime_iso_utc"],
                            "latest_changed_code_file": latest_code_file,
                            "latest_changed_code_mtime_ns": latest_code_ns,
                            "sha256_unchanged": None,
                            "message": (
                                f"Raw artifact '{rk}' is older than code file '{latest_code_file}' "
                                "(no pre-fix snapshot supplied)."
                            ),
                        }
                    )

    critical_count = sum(1 for f in findings if f["severity"] == "CRITICAL")
    warning_count = sum(1 for f in findings if f["severity"] == "WARNING")
    return {
        "snapshot_provided": pre_snapshot is not None,
        "code_changed_after_r1": code_changed_after_r1,
        "latest_changed_code_file": latest_changed_code_file,
        "latest_changed_code_mtime_ns": latest_changed_code_mtime_ns,
        "latest_changed_code_mtime_iso_utc": (
            _ns_to_iso_utc(latest_changed_code_mtime_ns)
            if latest_changed_code_mtime_ns is not None
            else None
        ),
        "code_diff": code_diff,
        "raw_diff": raw_diff,
        "post_snapshot_summary": {
            "code_file_count": len(post_code),
            "raw_file_count": len(post_raw),
        },
        "stale_findings": findings,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "passed": critical_count == 0,
        "_post_code": post_code,
        "_post_raw": post_raw,
    }


# ---------------------------------------------------------------------------
# Round 1 findings fix-evidence & independent re-check verifier
# ---------------------------------------------------------------------------


def _resolve_dotted_path(obj: Any, field_path: str) -> tuple[bool, Any]:
    cur = obj
    tokens = re.findall(r"[^.\[\]]+|\[\d+\]", field_path)
    for tok in tokens:
        if tok.startswith("[") and tok.endswith("]"):
            idx = int(tok[1:-1])
            if isinstance(cur, list) and 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return False, None
        elif isinstance(cur, Mapping) and tok in cur:
            cur = cur[tok]
        else:
            return False, None
    return True, cur


def _run_independent_recheck(
    spec: Mapping[str, Any],
    raw_scan: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> tuple[bool, str]:
    rtype = str(spec.get("type", "")).strip().lower()
    if rtype == "no_nan_inf":
        target = spec.get("file")
        issues = raw_scan["non_finite_issues"]
        if target:
            matched = [i for i in issues if i.get("file") == target]
            return (len(matched) == 0, f"{len(matched)} non-finite issue(s) in {target}")
        return (len(issues) == 0, f"{len(issues)} total non-finite issue(s)")

    if rtype == "file_exists":
        target = str(spec.get("file", ""))
        exists = target in provenance.get("_post_raw", {}) or Path(target).exists()
        return (exists, f"file_exists({target})={exists}")

    if rtype == "file_regenerated":
        target = str(spec.get("file", ""))
        post_raw = provenance.get("_post_raw", {})
        if target not in post_raw:
            return (False, f"raw artifact '{target}' missing")
        stale = [
            f for f in provenance.get("stale_findings", [])
            if f.get("artifact") == target and f.get("severity") == "CRITICAL"
        ]
        return (len(stale) == 0, f"stale_critical_for({target})={len(stale)}")

    if rtype == "sha256_changed":
        target = str(spec.get("file", ""))
        raw_diff = provenance.get("raw_diff") or {}
        code_diff = provenance.get("code_diff") or {}
        changed = set(raw_diff.get("modified_sha256", [])) | set(code_diff.get("modified_sha256", []))
        ok = target in changed
        return (ok, f"sha256_changed({target})={ok}")

    if rtype in ("min_n", "metric_bounds", "max_value", "min_value"):
        rfile = str(spec.get("raw_file", spec.get("file", "")))
        fpath = str(spec.get("field_path", ""))
        json_cache = raw_scan.get("_json_cache", {})
        if rfile not in json_cache:
            return (False, f"raw JSON '{rfile}' not loaded")
        found, val = _resolve_dotted_path(json_cache[rfile], fpath)
        if not found:
            return (False, f"path '{fpath}' not found in '{rfile}'")
        if rtype == "min_n":
            min_n = int(spec["min_n"])
            actual_n = len(val) if isinstance(val, list) else int(val)
            return (actual_n >= min_n, f"actual_n={actual_n} vs min_n={min_n}")
        if isinstance(val, list):
            stats = welford_stats(val, f"{rfile}:{fpath}")
            num = stats["mean"]
        else:
            num = require_finite(val, f"{rfile}:{fpath}")
        lo = spec.get("min_value", spec.get("min"))
        hi = spec.get("max_value", spec.get("max"))
        ok = True
        if lo is not None and num < float(lo):
            ok = False
        if hi is not None and num > float(hi):
            ok = False
        return (ok, f"value={num:.8g} bounds=[{lo}, {hi}]")

    if rtype == "paired_ci_excludes_zero":
        rfile = str(spec.get("raw_file", ""))
        fa = str(spec.get("field_a", ""))
        fb = str(spec.get("field_b", ""))
        json_cache = raw_scan.get("_json_cache", {})
        if rfile not in json_cache:
            return (False, f"raw JSON '{rfile}' not loaded")
        ok_a, va = _resolve_dotted_path(json_cache[rfile], fa)
        ok_b, vb = _resolve_dotted_path(json_cache[rfile], fb)
        if not (ok_a and ok_b and isinstance(va, list) and isinstance(vb, list)):
            return (False, f"paired arrays '{fa}', '{fb}' not found in '{rfile}'")
        res = paired_t_test(va, vb, confidence=float(spec.get("confidence", 0.95)))
        excludes = (res["ci_low"] > 0.0) or (res["ci_high"] < 0.0)
        return (excludes, f"paired_95ci=[{res['ci_low']:.6g}, {res['ci_high']:.6g}], p={res['p_value_two_sided']:.4g}")

    return (False, f"unknown recheck type {rtype!r}")


def verify_r1_findings(
    r1_findings_data: Any,
    provenance: Mapping[str, Any],
    raw_scan: Mapping[str, Any],
    git_root: Path | None = None,
) -> dict[str, Any]:
    """Verify every Round 1 finding has documented fix evidence and passes R2 re-check."""
    if isinstance(r1_findings_data, list):
        items = r1_findings_data
    elif isinstance(r1_findings_data, Mapping) and isinstance(r1_findings_data.get("findings"), list):
        items = r1_findings_data["findings"]
    else:
        raise AuditSchemaError("r1_findings JSON must be a list or contain a 'findings' list")

    accepted_statuses = {"fixed", "resolved", "closed", "verified_fixed", "retracted", "wontfix_accepted"}
    results: list[dict[str, Any]] = []
    stale_by_art = {
        f["artifact"] for f in provenance.get("stale_findings", []) if f.get("severity") == "CRITICAL"
    }
    code_diff = provenance.get("code_diff") or {}
    changed_code = (
        set(code_diff.get("added", []))
        | set(code_diff.get("modified_sha256", []))
        | set(code_diff.get("removed", []))
    )

    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise AuditSchemaError(f"r1_findings[{idx}] must be an object")
        fid = str(item.get("id", f"R1-{idx + 1:03d}"))
        sev = str(item.get("severity", "UNKNOWN")).upper()
        status = str(item.get("status", "")).strip().lower()
        issues: list[str] = []

        if status not in accepted_statuses:
            issues.append(f"unresolved_status:{status or 'missing'}")

        fix_commit = item.get("fix_commit")
        fix_diff = item.get("fix_diff") or item.get("diff_evidence")
        fix_ev = item.get("fix_evidence")
        has_evidence = bool(
            (isinstance(fix_commit, str) and fix_commit.strip())
            or (isinstance(fix_diff, str) and fix_diff.strip())
            or (isinstance(fix_ev, str) and fix_ev.strip())
            or (isinstance(fix_ev, Mapping) and any(str(v).strip() for v in fix_ev.values()))
        )
        if not has_evidence:
            issues.append("missing_fix_commit_or_diff_evidence")

        git_verified: bool | None = None
        commit_str = fix_commit if isinstance(fix_commit, str) else (
            fix_ev.get("commit") if isinstance(fix_ev, Mapping) and isinstance(fix_ev.get("commit"), str) else None
        )
        if commit_str and git_root is not None:
            git_verified = _verify_git_commit(git_root, commit_str)
            if git_verified is False:
                issues.append(f"git_commit_not_found:{commit_str}")

        # Check affected code files changed since snapshot when snapshot diff is available.
        affected = item.get("affected_files") or ([item["file"]] if isinstance(item.get("file"), str) else [])
        if provenance.get("snapshot_provided") and affected and status in {"fixed", "resolved", "closed", "verified_fixed"}:
            if not item.get("no_code_change_justification"):
                post_code_keys = set(provenance.get("_post_code", {}).keys())
                for af in affected:
                    af_norm = str(af).replace("\\", "/").lstrip("./")
                    # Match exact key or suffix relative path.
                    in_code = af_norm in post_code_keys or any(k.endswith(f"/{af_norm}") or k == af_norm for k in post_code_keys)
                    if in_code:
                        was_changed = af_norm in changed_code or any(k.endswith(f"/{af_norm}") for k in changed_code)
                        if not was_changed:
                            issues.append(f"claimed_fixed_but_file_unchanged:{af_norm}")

        # Check dependent raw artifacts were regenerated.
        dep_raw = item.get("dependent_raw_artifacts") or []
        for dr in dep_raw:
            dr_s = str(dr).replace("\\", "/").lstrip("./")
            if dr_s in stale_by_art:
                issues.append(f"dependent_raw_artifact_stale:{dr_s}")

        # Run explicit independent re-check(s) if specified.
        rechecks_out: list[dict[str, Any]] = []
        raw_recheck = item.get("recheck")
        recheck_list: list[Mapping[str, Any]] = []
        if isinstance(raw_recheck, Mapping):
            recheck_list = [raw_recheck]
        elif isinstance(raw_recheck, list):
            recheck_list = [rc for rc in raw_recheck if isinstance(rc, Mapping)]
        for rc in recheck_list:
            rc_ok, rc_detail = _run_independent_recheck(rc, raw_scan, provenance)
            rechecks_out.append({"type": rc.get("type"), "passed": rc_ok, "detail": rc_detail})
            if not rc_ok:
                issues.append(f"recheck_failed:{rc.get('type')}:{rc_detail}")

        results.append(
            {
                "id": fid,
                "severity": sev,
                "title": item.get("title") or item.get("description") or "",
                "status": status or "missing",
                "has_fix_evidence": has_evidence,
                "git_commit_verified": git_verified,
                "rechecks": rechecks_out,
                "passed": len(issues) == 0,
                "issues": issues,
            }
        )

    failed = [r for r in results if not r["passed"]]
    return {
        "total_findings": len(results),
        "passed_count": len(results) - len(failed),
        "failed_count": len(failed),
        "passed": len(failed) == 0,
        "findings": results,
    }


# ---------------------------------------------------------------------------
# Published SOTA baseline sanity cross-checker
# ---------------------------------------------------------------------------


def cross_check_sota_baselines(
    sota_ref_data: Any,
    raw_scan: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare reproduced baseline results in raw artifacts against published SOTA numbers."""
    if isinstance(sota_ref_data, list):
        refs = sota_ref_data
    elif isinstance(sota_ref_data, Mapping):
        if isinstance(sota_ref_data.get("references"), list):
            refs = sota_ref_data["references"]
        elif isinstance(sota_ref_data.get("sota"), list):
            refs = sota_ref_data["sota"]
        else:
            raise AuditSchemaError("sota_ref JSON must be a list or contain 'references'/'sota' list")
    else:
        raise AuditSchemaError("sota_ref JSON must be a list or object")

    observations: list[Mapping[str, Any]] = raw_scan.get("observations", [])
    json_cache: Mapping[str, Any] = raw_scan.get("_json_cache", {})
    checks: list[dict[str, Any]] = []
    underperforming_count = 0
    unmatched_count = 0
    error_count = 0

    for idx, ref in enumerate(refs):
        if not isinstance(ref, Mapping):
            raise AuditSchemaError(f"sota_ref[{idx}] must be an object")
        baseline = str(ref["baseline"])
        benchmark = str(ref["benchmark"])
        metric = str(ref["metric"])
        direction = str(ref["direction"]).strip().lower()
        if direction not in ("lower_is_better", "higher_is_better"):
            raise AuditSchemaError(
                f"sota_ref[{idx}]: direction must be 'lower_is_better' or 'higher_is_better', got {direction!r}"
            )
        published = require_finite(ref["published_value"], f"sota_ref[{idx}].published_value")
        tol_rel = require_finite(
            ref.get("max_allowed_degradation_rel", 0.05),
            f"sota_ref[{idx}].max_allowed_degradation_rel",
        )
        tol_abs = (
            require_finite(ref["max_allowed_degradation_abs"], f"sota_ref[{idx}].max_allowed_degradation_abs")
            if "max_allowed_degradation_abs" in ref and ref["max_allowed_degradation_abs"] is not None
            else None
        )
        source = str(ref.get("source", ""))
        susp_imp_rel = float(ref.get("suspicious_improvement_rel", 0.50))

        matched_vals: list[float] = []
        match_origins: list[str] = []
        match_mode = "none"

        # Priority 1: explicit raw_file + field_path if specified.
        explicit_file = ref.get("raw_file")
        explicit_path = ref.get("field_path")
        if explicit_file and explicit_path and explicit_file in json_cache:
            found, val = _resolve_dotted_path(json_cache[explicit_file], str(explicit_path))
            if found:
                match_mode = "explicit_path"
                if isinstance(val, list):
                    for vi, elem in enumerate(val):
                        if not isinstance(elem, (int, float)) or isinstance(elem, bool) or not math.isfinite(float(elem)):
                            error_count += 1
                            checks.append(
                                {
                                    "baseline": baseline,
                                    "benchmark": benchmark,
                                    "metric": metric,
                                    "published_value": published,
                                    "direction": direction,
                                    "source": source,
                                    "status": "ERROR_NONFINITE",
                                    "message": f"Non-finite reproduced value at {explicit_file}:{explicit_path}[{vi}]",
                                }
                            )
                            matched_vals = []
                            break
                        matched_vals.append(float(elem))
                        match_origins.append(f"{explicit_file}:{explicit_path}[{vi}]")
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    if not math.isfinite(float(val)):
                        error_count += 1
                        checks.append(
                            {
                                "baseline": baseline,
                                "benchmark": benchmark,
                                "metric": metric,
                                "published_value": published,
                                "direction": direction,
                                "source": source,
                                "status": "ERROR_NONFINITE",
                                "message": f"Non-finite reproduced value at {explicit_file}:{explicit_path}",
                            }
                        )
                        continue
                    matched_vals.append(float(val))
                    match_origins.append(f"{explicit_file}:{explicit_path}")
                if not matched_vals and checks and checks[-1].get("status") == "ERROR_NONFINITE":
                    continue

        # Priority 2: normalized token matching on extracted observations.
        if not matched_vals:
            nb, nd, nm = _norm_token(baseline), _norm_token(benchmark), _norm_token(metric)
            hits = [
                o for o in observations
                if _norm_token(o["baseline"]) == nb
                and _norm_token(o["benchmark"]) == nd
                and _norm_token(o["metric"]) == nm
            ]
            if hits:
                match_mode = "normalized_exact"
            else:
                cb, cd, cm = _compact_token(baseline), _compact_token(benchmark), _compact_token(metric)
                hits = [
                    o for o in observations
                    if _compact_token(o["baseline"]) == cb
                    and _compact_token(o["benchmark"]) == cd
                    and _compact_token(o["metric"]) == cm
                ]
                if hits:
                    match_mode = "compact_token"
            # Deduplicate identical origin entries (from symmetric nested dict scan).
            seen_origins: set[str] = set()
            for o in hits:
                if o["origin"] in seen_origins:
                    continue
                seen_origins.add(o["origin"])
                matched_vals.append(float(o["value"]))
                match_origins.append(str(o["origin"]))

        if not matched_vals:
            unmatched_count += 1
            checks.append(
                {
                    "baseline": baseline,
                    "benchmark": benchmark,
                    "metric": metric,
                    "published_value": published,
                    "reproduced_value": None,
                    "direction": direction,
                    "tolerance_rel": tol_rel,
                    "tolerance_abs": tol_abs,
                    "source": source,
                    "match_mode": "none",
                    "status": "WARNING_UNMATCHED",
                    "message": "No reproduced baseline observation matched this SOTA reference.",
                }
            )
            continue

        st = welford_stats(matched_vals, f"{baseline}:{benchmark}:{metric}")
        reproduced = st["mean"]
        ci95 = None
        if st["n"] >= 2:
            tci = student_t_ci(matched_vals, confidence=0.95)
            ci95 = [tci["ci_low"], tci["ci_high"]]

        if direction == "lower_is_better":
            degradation_abs = reproduced - published
        else:
            degradation_abs = published - reproduced

        if abs(published) > 1e-15:
            degradation_rel: float | None = degradation_abs / abs(published)
        else:
            degradation_rel = None

        exceeds = False
        if tol_abs is not None and degradation_abs > tol_abs:
            exceeds = True
        if degradation_rel is not None:
            if degradation_rel > tol_rel:
                exceeds = True
        else:
            # published == 0 fallback
            if degradation_abs > (tol_abs if tol_abs is not None else 1e-6):
                exceeds = True

        suspiciously_better = (
            degradation_rel is not None and (-degradation_rel) > susp_imp_rel
        )

        if exceeds:
            underperforming_count += 1
            status = "FAIL_UNDERPERFORMS_SOTA"
            msg = (
                f"Reproduced {baseline} on {benchmark} ({metric}={reproduced:.6g}) is worse than "
                f"published {published:.6g} by {degradation_abs:.6g}"
                + (f" ({degradation_rel * 100:.2f}% > allowed {tol_rel * 100:.2f}%)." if degradation_rel is not None else ".")
            )
        elif suspiciously_better:
            status = "INFO_BETTER_THAN_PUBLISHED"
            msg = (
                f"Reproduced {baseline} beats published SOTA by {-degradation_rel * 100:.2f}%; "
                "double-check metric units and potential data leakage."
            )
        else:
            status = "PASS"
            msg = "Reproduced baseline matches or beats published SOTA within tolerance."

        checks.append(
            {
                "baseline": baseline,
                "benchmark": benchmark,
                "metric": metric,
                "direction": direction,
                "published_value": published,
                "reproduced_value": reproduced,
                "reproduced_n": st["n"],
                "reproduced_sd": st["sd_ddof1"],
                "reproduced_ci95": ci95,
                "degradation_abs": degradation_abs,
                "degradation_rel": degradation_rel,
                "tolerance_rel": tol_rel,
                "tolerance_abs": tol_abs,
                "source": source,
                "match_mode": match_mode,
                "origins": match_origins[:10],
                "status": status,
                "message": msg,
            }
        )

    return {
        "total_references": len(refs),
        "underperforming_count": underperforming_count,
        "unmatched_count": unmatched_count,
        "error_count": error_count,
        "passed": (underperforming_count == 0 and error_count == 0),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Cross-round agreement checker (R1 recomputed stats vs R2 independent stats)
# ---------------------------------------------------------------------------


def _flatten_numeric_map(
    obj: Any,
    ignore_keys: frozenset[str] = METADATA_IGNORE_KEYS,
) -> tuple[dict[str, Any], list[str]]:
    flat: dict[str, Any] = {}
    non_finite_paths: list[str] = []

    def _walk(node: Any, path: str, leaf_key: str) -> None:
        if leaf_key.lower() in ignore_keys:
            return
        if isinstance(node, bool) or node is None or isinstance(node, str):
            return
        if isinstance(node, (int, float)):
            fv = float(node)
            if not math.isfinite(fv):
                non_finite_paths.append(path)
            flat[path] = fv
        elif isinstance(node, Mapping):
            for k, v in sorted(node.items(), key=lambda kv: str(kv[0])):
                ks = str(k)
                child = f"{path}.{ks}" if path else ks
                _walk(v, child, ks)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _walk(v, f"{path}[{i}]", "")

    _walk(obj, "", "")
    return flat, non_finite_paths


def compare_r1_r2_stats(
    r1_stats: Any,
    r2_stats: Any,
    tol: float = DEFAULT_AGREE_TOL,
) -> dict[str, Any]:
    """Flag any numerical disagreement > tol between independent R1 and R2 recomputations."""
    tol_f = require_finite(tol, "agree_tol")
    if tol_f < 0.0:
        raise ValueError("agree_tol must be non-negative")

    # Auto-align if r1_stats wraps values inside a matching top-level container.
    r1_root = r1_stats
    r2_root = r2_stats
    aligned_key: str | None = None
    if isinstance(r1_stats, Mapping) and isinstance(r2_stats, Mapping):
        for cand in ("recomputed_stats", "stats_by_artifact", "stats", "artifacts"):
            if cand in r1_stats and cand not in r2_stats:
                r1_root = r1_stats[cand]
                aligned_key = f"r1.{cand}"
                break
            if cand in r1_stats and cand in r2_stats:
                r1_root = r1_stats[cand]
                r2_root = r2_stats[cand]
                aligned_key = f"both.{cand}"
                break

    m1, nf1 = _flatten_numeric_map(r1_root)
    m2, nf2 = _flatten_numeric_map(r2_root)

    keys_1 = set(m1.keys())
    keys_2 = set(m2.keys())
    shared = sorted(keys_1 & keys_2)
    missing_in_r2 = sorted(keys_1 - keys_2)
    missing_in_r1 = sorted(keys_2 - keys_1)

    disagreements: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    max_rel_diff = 0.0

    for k in shared:
        v1, v2 = m1[k], m2[k]
        if not (math.isfinite(v1) and math.isfinite(v2)):
            if not (math.isnan(v1) and math.isnan(v2)) and v1 != v2:
                disagreements.append(
                    {
                        "key": k,
                        "r1": repr(v1),
                        "r2": repr(v2),
                        "abs_diff": None,
                        "rel_diff": None,
                        "kind": "non_finite_mismatch",
                    }
                )
            continue
        abs_diff = abs(v1 - v2)
        denom = max(abs(v1), abs(v2), 1e-15)
        rel_diff = abs_diff / denom
        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff
        if rel_diff > max_rel_diff:
            max_rel_diff = rel_diff
        if abs_diff > tol_f:
            disagreements.append(
                {
                    "key": k,
                    "r1": v1,
                    "r2": v2,
                    "abs_diff": abs_diff,
                    "rel_diff": rel_diff,
                    "kind": "numerical_disagreement",
                }
            )

    return {
        "aligned_key": aligned_key,
        "tolerance": tol_f,
        "compared_count": len(shared),
        "disagreement_count": len(disagreements),
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "missing_in_r1_count": len(missing_in_r1),
        "missing_in_r2_count": len(missing_in_r2),
        "missing_in_r1": missing_in_r1[:50],
        "missing_in_r2": missing_in_r2[:50],
        "non_finite_in_r1": nf1,
        "non_finite_in_r2": nf2,
        "disagreements": disagreements,
        "passed": len(disagreements) == 0 and len(nf1) == 0 and len(nf2) == 0,
    }


# ---------------------------------------------------------------------------
# Full Round 2 Re-Audit Orchestrator & Markdown Reporter
# ---------------------------------------------------------------------------


def run_reaudit(
    raw_dir: Path,
    code_dirs: Sequence[Path],
    snapshot_path: Path | None = None,
    r1_findings_path: Path | None = None,
    sota_ref_path: Path | None = None,
    r1_stats_path: Path | None = None,
    agree_tol: float = DEFAULT_AGREE_TOL,
    git_root: Path | None = None,
) -> dict[str, Any]:
    """Execute full independent Round 2 re-audit and return structured report."""
    created_ns, created_iso = _utc_now_ns()
    raw_scan = inspect_raw_directory(raw_dir)

    pre_snapshot = None
    if snapshot_path is not None:
        pre_snapshot, snap_nf = strict_json_load(snapshot_path)
        if snap_nf:
            raise AuditSchemaError(f"Snapshot manifest contains non-finite values: {snap_nf[:3]}")

    provenance = check_provenance_and_staleness(
        pre_snapshot=pre_snapshot,
        code_dirs=code_dirs,
        raw_dir=raw_dir,
    )

    r1_findings_res = None
    if r1_findings_path is not None:
        f_data, f_nf = strict_json_load(r1_findings_path)
        if f_nf:
            raise AuditSchemaError(f"r1_findings contains non-finite values: {f_nf[:3]}")
        r1_findings_res = verify_r1_findings(
            f_data, provenance=provenance, raw_scan=raw_scan, git_root=git_root
        )

    sota_res = None
    if sota_ref_path is not None:
        s_data, s_nf = strict_json_load(sota_ref_path)
        if s_nf:
            raise AuditSchemaError(f"sota_ref contains non-finite values: {s_nf[:3]}")
        sota_res = cross_check_sota_baselines(s_data, raw_scan=raw_scan)

    agreement_res = None
    if r1_stats_path is not None:
        r1_data, r1_nf = strict_json_load(r1_stats_path)
        if r1_nf:
            agreement_res = {
                "passed": False,
                "error": "r1_stats JSON contains non-finite constants",
                "non_finite_in_r1": r1_nf,
                "disagreement_count": len(r1_nf),
                "disagreements": [],
            }
        else:
            agreement_res = compare_r1_r2_stats(
                r1_data, raw_scan["recomputed_stats"], tol=agree_tol
            )

    raw_passed = (
        raw_scan["exists"]
        and len(raw_scan["non_finite_issues"]) == 0
        and len(raw_scan["parse_errors"]) == 0
    )
    overall_passed = (
        raw_passed
        and provenance["passed"]
        and (r1_findings_res["passed"] if r1_findings_res is not None else True)
        and (sota_res["passed"] if sota_res is not None else True)
        and (agreement_res["passed"] if agreement_res is not None else True)
    )

    # Strip internal caches before emitting report.
    clean_prov = {k: v for k, v in provenance.items() if not k.startswith("_")}
    clean_raw = {k: v for k, v in raw_scan.items() if k not in ("_json_cache", "observations")}
    clean_raw["observation_count"] = len(raw_scan["observations"])
    clean_raw["passed"] = raw_passed

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_ns": created_ns,
        "generated_at_utc": created_iso,
        "overall_status": "PASS" if overall_passed else "FAIL",
        "overall_passed": overall_passed,
        "inputs": {
            "raw_dir": str(raw_dir),
            "code_dirs": [str(p) for p in code_dirs],
            "snapshot_path": str(snapshot_path) if snapshot_path else None,
            "r1_findings_path": str(r1_findings_path) if r1_findings_path else None,
            "sota_ref_path": str(sota_ref_path) if sota_ref_path else None,
            "r1_stats_path": str(r1_stats_path) if r1_stats_path else None,
            "agree_tol": agree_tol,
        },
        "raw_audit": clean_raw,
        "recomputed_stats": raw_scan["recomputed_stats"],
        "provenance": clean_prov,
        "r1_findings_verification": r1_findings_res,
        "sota_cross_check": sota_res,
        "r1_r2_agreement": agreement_res,
    }
    return _sanitize_json_value(report)


def render_markdown_report(report: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# Round 2 Independent Re-Audit Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Overall Verdict:** **{report['overall_status']}**",
        f"- **Schema:** `{report['schema_version']}`",
        "",
        "## 1. Raw Data & Non-Finite Integrity",
        "",
    ]
    ra = report["raw_audit"]
    lines.append(
        f"- Files scanned: `{ra['file_count']}` | "
        f"Non-finite issues: `{len(ra['non_finite_issues'])}` | "
        f"Parse errors: `{len(ra['parse_errors'])}` | "
        f"Status: **{'PASS' if ra['passed'] else 'FAIL'}**"
    )
    for nf in ra["non_finite_issues"][:20]:
        lines.append(f"  - `NON-FINITE` `{nf['file']}` @ `{nf['location']}`: `{nf.get('token', nf.get('count'))}`")
    for pe in ra["parse_errors"][:20]:
        lines.append(f"  - `PARSE-ERROR` `{pe['file']}`: {pe['error']}")

    lines.extend(["", "## 2. Fix-Provenance & Stale-Artifact Check", ""])
    prov = report["provenance"]
    lines.append(
        f"- Snapshot provided: `{prov['snapshot_provided']}` | "
        f"Code changed after R1: `{prov['code_changed_after_r1']}` | "
        f"Critical stale findings: `{prov['critical_count']}` | "
        f"Warnings: `{prov['warning_count']}` | "
        f"Status: **{'PASS' if prov['passed'] else 'FAIL'}**"
    )
    if prov.get("latest_changed_code_file"):
        lines.append(
            f"- Latest changed/newest code file: `{prov['latest_changed_code_file']}` "
            f"(`{prov['latest_changed_code_mtime_iso_utc']}`)"
        )
    for sf in prov["stale_findings"]:
        lines.append(f"  - **{sf['severity']}** `{sf['code']}` (`{sf['artifact']}`): {sf['message']}")

    if report.get("r1_findings_verification") is not None:
        rf = report["r1_findings_verification"]
        lines.extend(["", "## 3. Round 1 Findings Verification", ""])
        lines.append(
            f"- Total: `{rf['total_findings']}` | Passed: `{rf['passed_count']}` | "
            f"Failed: `{rf['failed_count']}` | Status: **{'PASS' if rf['passed'] else 'FAIL'}**"
        )
        lines.append("")
        lines.append("| ID | Severity | Status | Evidence | Passed | Issues |")
        lines.append("|---|---|---|---|---|---|")
        for row in rf["findings"]:
            iss = "; ".join(row["issues"]) if row["issues"] else "-"
            lines.append(
                f"| `{row['id']}` | {row['severity']} | {row['status']} | "
                f"{row['has_fix_evidence']} | {row['passed']} | {iss} |"
            )

    if report.get("sota_cross_check") is not None:
        sc = report["sota_cross_check"]
        lines.extend(["", "## 4. Published SOTA Baseline Sanity Cross-Check", ""])
        lines.append(
            f"- References: `{sc['total_references']}` | "
            f"Underperforming: `{sc['underperforming_count']}` | "
            f"Unmatched warnings: `{sc['unmatched_count']}` | "
            f"Errors: `{sc['error_count']}` | "
            f"Status: **{'PASS' if sc['passed'] else 'FAIL'}**"
        )
        lines.append("")
        lines.append("| Baseline | Benchmark | Metric | Published | Reproduced | Deg (%) | Tol (%) | Status | Source |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|---|")
        for c in sc["checks"]:
            rep_s = f"{c['reproduced_value']:.6g}" if c.get("reproduced_value") is not None else "MISSING"
            deg_s = f"{c['degradation_rel'] * 100:+.2f}%" if c.get("degradation_rel") is not None else "N/A"
            tol_s = f"{c['tolerance_rel'] * 100:.2f}%" if c.get("tolerance_rel") is not None else "N/A"
            lines.append(
                f"| {c['baseline']} | {c['benchmark']} | {c['metric']} | "
                f"{c['published_value']:.6g} | {rep_s} | {deg_s} | {tol_s} | `{c['status']}` | {c['source']} |"
            )

    if report.get("r1_r2_agreement") is not None:
        ag = report["r1_r2_agreement"]
        lines.extend(["", "## 5. Cross-Round R1 vs R2 Numerical Agreement", ""])
        lines.append(
            f"- Tolerance: `{ag.get('tolerance')}` | "
            f"Compared: `{ag.get('compared_count', 0)}` | "
            f"Disagreements: `{ag.get('disagreement_count', 0)}` | "
            f"Max abs diff: `{ag.get('max_abs_diff', 'N/A')}` | "
            f"Status: **{'PASS' if ag['passed'] else 'FAIL'}**"
        )
        for d in ag.get("disagreements", [])[:30]:
            lines.append(
                f"  - `{d['key']}`: R1=`{d['r1']}` vs R2=`{d['r2']}` (abs_diff=`{d['abs_diff']}`)"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in mandatory self-test suite
# ---------------------------------------------------------------------------


def _assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected:.12g}, got {actual:.12g} (|diff|={abs(actual-expected):.3e} > {tol:.3e})")


def _write_test_npy(path_or_zf: zipfile.ZipFile, member: str, dtype: str, shape: tuple[int, ...], fmt: str, values: Sequence[Any]) -> None:
    header_dict = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin1")
    # Pad total prefix (10 + len) to multiple of 64 bytes with trailing newline.
    pad = 64 - ((10 + len(header_bytes) + 1) % 64)
    if pad == 64:
        pad = 0
    full_header = header_bytes + (b" " * pad) + b"\n"
    raw = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(full_header)) + full_header
    raw += struct.pack(f"<{len(values)}{fmt}", *values)
    path_or_zf.writestr(member, raw)


def run_self_test() -> dict[str, Any]:
    """Verify every independent statistical, provenance, SOTA, and agreement check."""
    checks_passed: list[str] = []

    # 1. Welford mean & ddof=1 variance (exact check + large-offset cancellation stress test).
    ws0 = welford_stats((2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0))
    _assert_close(ws0["mean"], 5.0, 1e-14, "welford_mean_exact")
    _assert_close(ws0["variance_ddof0"], 4.0, 1e-14, "welford_var_ddof0_exact")
    _assert_close(ws0["variance_ddof1"], 32.0 / 7.0, 1e-14, "welford_var_ddof1_exact")
    _assert_close(ws0["sd_ddof1"], math.sqrt(32.0 / 7.0), 1e-14, "welford_sd_ddof1_exact")
    # At offset=1e9, 1 ULP of float64 is ~1.19e-7; Welford preserves variance accuracy.
    offset = 1e9
    xs = [offset + v for v in (2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0)]
    ws = welford_stats(xs)
    _assert_close(ws["mean"], offset + 5.0, 1e-6, "welford_mean_offset")
    _assert_close(ws["variance_ddof0"], 4.0, 1e-6, "welford_var_ddof0_offset")
    _assert_close(ws["variance_ddof1"], 32.0 / 7.0, 1e-6, "welford_var_ddof1_offset")
    _assert_close(ws["sd_ddof1"], math.sqrt(32.0 / 7.0), 1e-6, "welford_sd_ddof1_offset")
    checks_passed.append("welford_offset_stability_and_ddof1")

    # 2. Student-t log norm constant Stirling branch vs math.lgamma.
    for df_chk, tol_chk in ((100.0, 1e-13), (1000.0, 1e-12), (50_000.0, 1e-10)):
        z = 0.5 * df_chk
        stirling = -0.5 * math.log(2.0 * math.pi) - 1.0 / (8.0 * z) + 1.0 / (192.0 * z**3) - 1.0 / (640.0 * z**5)
        exact = math.lgamma(0.5 * (df_chk + 1.0)) - math.lgamma(0.5 * df_chk) - 0.5 * math.log(df_chk * math.pi)
        _assert_close(stirling, exact, tol_chk, f"t_log_norm_stirling_df_{df_chk}")
    checks_passed.append("t_log_norm_stirling_accuracy")

    # 3. Student-t CDF/PPF critical values vs known textbook ground truth (GL and Simpson!).
    known_t_crit = [
        (1.0, 0.975, 12.706204736432095),
        (2.0, 0.975, 4.302652729911275),
        (5.0, 0.975, 2.5705818366147395),
        (9.0, 0.975, 2.2621571627409915),
        (30.0, 0.975, 2.0422724563012373),
        (100.0, 0.975, 1.9839715184496334),
        (500.0, 0.975, 1.9647198374979698),
        (1e6, 0.975, 1.9599663568222177),
        (10.0, 0.995, 3.1692726726169497),
    ]
    for df_v, p_v, truth in known_t_crit:
        got_gl = t_ppf(p_v, df_v, integrator="gauss_legendre")
        _assert_close(got_gl, truth, 1e-9, f"t_ppf_gl_df_{df_v}_p_{p_v}")
    # Cross-check independent Simpson quadrature against Gauss-Legendre.
    _assert_close(t_ppf(0.975, 9.0, integrator="simpson"), 2.2621571627409915, 1e-9, "t_ppf_simpson_df_9")
    _assert_close(t_sf(1.0, 1.0, integrator="gauss_legendre"), 0.25, 1e-12, "cauchy_sf_1")
    _assert_close(t_sf(1.0, 1.0, integrator="simpson"), 0.25, 1e-11, "cauchy_sf_1_simpson")
    # Student-t CI on [1..10]: mean=5.5, sd=sqrt(9.1666667), n=10, df=9.
    tci = student_t_ci(list(range(1, 11)), confidence=0.95)
    expected_margin = 2.2621571627409915 * math.sqrt(55.0 / 6.0) / math.sqrt(10.0)
    _assert_close(tci["ci_low"], 5.5 - expected_margin, 1e-9, "student_t_ci_low")
    _assert_close(tci["ci_high"], 5.5 + expected_margin, 1e-9, "student_t_ci_high")
    checks_passed.append("student_t_gl_and_simpson_vs_ground_truth")

    # 4. Exact sign test & exact paired/two-sample permutation tests.
    st_res = exact_sign_test([1, 2, 3, 4, 5, 6, 0, -1])
    # m=7, n_pos=6, n_neg=1 => 2 * (C(7,0)+C(7,1))/128 = 16/128 = 0.125
    _assert_close(st_res["p_value_two_sided"], 0.125, 1e-15, "exact_sign_test")
    perm_p = paired_permutation_test([1.0, 2.0, 3.0, 4.0, 5.0])
    # Only +/- (all +, all -) achieve |sum|==15 out of 32 => 2/32 = 0.0625.
    assert perm_p["method"] == "exact"
    _assert_close(perm_p["p_value_two_sided"], 2.0 / 32.0, 1e-15, "paired_perm_exact")
    perm_2 = two_sample_permutation_test([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
    # C(6,3)=20, 2 extreme labelings => 2/20 = 0.1
    assert perm_2["method"] == "exact"
    _assert_close(perm_2["p_value_two_sided"], 0.1, 1e-15, "two_sample_perm_exact")
    checks_passed.append("exact_sign_and_permutation_tests")

    # 5. Welch t-test, Wilson CI, Clopper-Pearson exact CI, speedup, OOD ratio.
    wt = welch_t_test([10.0, 12.0, 11.0, 13.0, 14.0], [8.0, 9.0, 7.0, 10.0, 6.0])
    # Means 12 vs 8, both s^2=2.5, n=5 -> se=1.0, t=4.0, df=8.0, exact p=2*t_sf(4,8)
    _assert_close(wt["df"], 8.0, 1e-12, "welch_df")
    _assert_close(wt["t_stat"], 4.0, 1e-12, "welch_t")
    _assert_close(wt["p_value_two_sided"], 0.003949772803445322, 1e-9, "welch_p")
    wc = wilson_ci(8, 10, 0.95)
    _assert_close(wc["ci_low"], 0.4901624715366418, 1e-12, "wilson_lo")
    _assert_close(wc["ci_high"], 0.9433178485456248, 1e-12, "wilson_hi")
    cp = clopper_pearson_ci(8, 10, 0.95)
    # Exact Clopper-Pearson polynomial definition: P(Bin(10,lo)>=8)=0.025 and P(Bin(10,hi)<=8)=0.025.
    cp_sf_lo = sum(math.comb(10, i) * (cp["ci_low"] ** i) * ((1.0 - cp["ci_low"]) ** (10 - i)) for i in range(8, 11))
    cp_cdf_hi = sum(math.comb(10, i) * (cp["ci_high"] ** i) * ((1.0 - cp["ci_high"]) ** (10 - i)) for i in range(0, 9))
    _assert_close(cp_sf_lo, 0.025, 1e-12, "cp_exact_sf_residual")
    _assert_close(cp_cdf_hi, 0.025, 1e-12, "cp_exact_cdf_residual")
    _assert_close(cp["ci_low"], 0.4439045376923616, 1e-11, "cp_lo")
    _assert_close(cp["ci_high"], 0.9747892736731671, 1e-11, "cp_hi")
    # Closed-form Student-t quantiles for df=1 (Cauchy) and df=2 across tail depths.
    for pv in (0.75, 0.9, 0.975, 0.995, 0.999):
        _assert_close(t_ppf(pv, 1.0), math.tan(math.pi * (pv - 0.5)), 1e-10, f"t_ppf_cauchy_{pv}")
        _assert_close(t_ppf(pv, 2.0), (2.0 * pv - 1.0) / math.sqrt(2.0 * pv * (1.0 - pv)), 1e-12, f"t_ppf_df2_{pv}")
    sp = compute_speedup([10.0, 20.0, 40.0], [5.0, 5.0, 10.0], paired=True)
    _assert_close(sp["speedup_mean_ratio"], 3.5, 1e-12, "speedup_mean")
    _assert_close(sp["speedup_geomean_paired"], (2.0 * 4.0 * 4.0) ** (1.0 / 3.0), 1e-12, "speedup_geomean")
    ood = compute_ood_ratio([0.1, 0.3], [0.4, 0.8])
    _assert_close(ood["ood_to_id_mean_ratio"], 3.0, 1e-12, "ood_ratio")
    checks_passed.append("welch_wilson_clopper_pearson_speedup_ood")

    # 6. Strict NaN/Inf rejection across JSON, CSV, and NPZ + stale-artifact + SOTA + R1/R2 mismatch.
    with tempfile.TemporaryDirectory(prefix="r2_reaudit_selftest_") as td:
        root = Path(td)
        src_dir = root / "src"
        exp_dir = root / "experiments"
        raw_dir = exp_dir / "raw"
        src_dir.mkdir(parents=True)
        raw_dir.mkdir(parents=True)

        code_file = src_dir / "model.py"
        code_file.write_text("VALUE = 1\n", encoding="utf-8")
        raw_json = raw_dir / "results.json"
        raw_json.write_text(
            json.dumps(
                {
                    "results": [
                        {"baseline": "BaselineA", "benchmark": "Bench1", "metric": "mae", "value": 0.42},
                        {"baseline": "BaselineB", "benchmark": "Bench1", "metric": "acc", "value": 0.72},
                    ],
                    "latencies": [1.0, 2.0, 3.0, 4.0, 5.0],
                }
            ),
            encoding="utf-8",
        )
        raw_csv = raw_dir / "runs.csv"
        raw_csv.write_text("baseline,benchmark,mae\nBaselineA,Bench1,0.44\nBaselineA,Bench1,0.40\n", encoding="utf-8")
        raw_npz = raw_dir / "arrays.npz"
        with zipfile.ZipFile(raw_npz, "w") as zf:
            _write_test_npy(zf, "clean.npy", "<f8", (3,), "d", [1.0, 2.0, 3.0])

        # Capture pre-fix snapshot.
        snap_path = root / "pre_snapshot.json"
        pre_snap = build_snapshot_manifest([src_dir, exp_dir], raw_dir, git_root=root)
        safe_json_dump(pre_snap, snap_path)

        # Ensure strict mtime ordering: modify code AFTER snapshot & raw files without regenerating raw!
        base_ns = max(code_file.stat().st_mtime_ns, raw_json.stat().st_mtime_ns, raw_csv.stat().st_mtime_ns)
        code_file.write_text("VALUE = 2  # fixed bug\n", encoding="utf-8")
        new_code_ns = base_ns + 5_000_000_000
        os.utime(code_file, ns=(new_code_ns, new_code_ns))

        # SOTA reference: BaselineA matches (0.42 <= 0.40*1.08), BaselineB underperforms (0.72 < 0.90*0.95)!
        sota_path = root / "sota.json"
        safe_json_dump(
            [
                {
                    "baseline": "BaselineA",
                    "benchmark": "Bench1",
                    "metric": "mae",
                    "published_value": 0.40,
                    "direction": "lower_is_better",
                    "max_allowed_degradation_rel": 0.08,
                    "source": "Smith et al. 2024",
                },
                {
                    "baseline": "BaselineB",
                    "benchmark": "Bench1",
                    "metric": "acc",
                    "published_value": 0.90,
                    "direction": "higher_is_better",
                    "max_allowed_degradation_rel": 0.05,
                    "source": "Jones et al. 2025",
                },
            ],
            sota_path,
        )

        # R1 findings: F1 passes evidence + code edit, F2 fails (missing evidence & stale raw artifact).
        findings_path = root / "r1_findings.json"
        safe_json_dump(
            [
                {
                    "id": "R1-001",
                    "severity": "HIGH",
                    "status": "fixed",
                    "file": "src/model.py",
                    "fix_diff": "changed VALUE 1 -> 2",
                    "recheck": {"type": "min_n", "raw_file": "results.json", "field_path": "latencies", "min_n": 5},
                },
                {
                    "id": "R1-002",
                    "severity": "CRITICAL",
                    "status": "open",
                    "dependent_raw_artifacts": ["results.json"],
                },
            ],
            findings_path,
        )

        # R1 stats with deliberate 1e-6 mismatch on latencies.mean (> 1e-9!).
        r1_stats_path = root / "r1_stats.json"
        safe_json_dump(
            {
                "results.json": {
                    "latencies": {
                        "mean": 3.000001,
                        "variance_ddof1": 2.5,
                    }
                }
            },
            r1_stats_path,
        )

        rep = run_reaudit(
            raw_dir=raw_dir,
            code_dirs=[src_dir, exp_dir],
            snapshot_path=snap_path,
            r1_findings_path=findings_path,
            sota_ref_path=sota_path,
            r1_stats_path=r1_stats_path,
            agree_tol=1e-9,
            git_root=root,
        )
        assert rep["overall_passed"] is False, "Expected FAIL when stale, SOTA fail, R1 fail, mismatch present"
        stale_codes = {f["code"] for f in rep["provenance"]["stale_findings"]}
        assert "stale_artifact_older_than_code" in stale_codes, f"Expected stale alert, got {stale_codes}"
        assert rep["sota_cross_check"]["underperforming_count"] == 1
        assert rep["sota_cross_check"]["checks"][0]["status"] == "PASS"
        assert rep["sota_cross_check"]["checks"][1]["status"] == "FAIL_UNDERPERFORMS_SOTA"
        assert rep["r1_findings_verification"]["passed_count"] == 1
        assert rep["r1_findings_verification"]["failed_count"] == 1
        assert rep["r1_r2_agreement"]["disagreement_count"] == 1
        assert rep["r1_r2_agreement"]["disagreements"][0]["key"] == "results.json.latencies.mean"
        checks_passed.append("stale_artifact_sota_alert_r1_findings_r1_r2_mismatch")

        # 7. Now test clean regenerated pass AND strict unchanged-hash/mtime detection within same ns.
        fresh_ns = new_code_ns + 5_000_000_000
        # Regenerate all raw files with clean values (BaselineB=0.89 passes 0.90*(1-0.05)=0.855).
        raw_json.write_text(
            json.dumps(
                {
                    "results": [
                        {"baseline": "BaselineA", "benchmark": "Bench1", "metric": "mae", "value": 0.41},
                        {"baseline": "BaselineB", "benchmark": "Bench1", "metric": "acc", "value": 0.89},
                    ],
                    "latencies": [1.0, 2.0, 3.0, 4.0, 5.0],
                }
            ),
            encoding="utf-8",
        )
        os.utime(raw_json, ns=(fresh_ns, fresh_ns))
        os.utime(raw_csv, ns=(fresh_ns, fresh_ns))
        os.utime(raw_npz, ns=(fresh_ns, fresh_ns))
        safe_json_dump(
            [{"id": "R1-001", "severity": "HIGH", "status": "fixed", "file": "src/model.py", "fix_diff": "diff", "dependent_raw_artifacts": ["results.json"]}],
            findings_path,
        )
        safe_json_dump({"results.json": {"latencies": {"mean": 3.0, "variance_ddof1": 2.5}}}, r1_stats_path)
        rep_ok = run_reaudit(
            raw_dir=raw_dir,
            code_dirs=[src_dir, exp_dir],
            snapshot_path=snap_path,
            r1_findings_path=findings_path,
            sota_ref_path=sota_path,
            r1_stats_path=r1_stats_path,
            agree_tol=1e-9,
            git_root=root,
        )
        assert rep_ok["overall_passed"] is True, f"Expected clean PASS, got: {json.dumps(rep_ok, indent=2)}"
        md = render_markdown_report(rep_ok)
        assert "PASS" in md and "BaselineB" in md
        checks_passed.append("clean_regenerated_pass_and_markdown_render")

        # 8. Test hash-unchanged + mtime-unchanged detection (same timestamp as code edit).
        pre_mtime_ns = pre_snap["raw_files"]["results.json"]["mtime_ns"]
        raw_json.write_text(
            json.dumps(
                {
                    "results": [
                        {"baseline": "BaselineA", "benchmark": "Bench1", "metric": "mae", "value": 0.42},
                        {"baseline": "BaselineB", "benchmark": "Bench1", "metric": "acc", "value": 0.72},
                    ],
                    "latencies": [1.0, 2.0, 3.0, 4.0, 5.0],
                }
            ),
            encoding="utf-8",
        )
        os.utime(raw_json, ns=(pre_mtime_ns, pre_mtime_ns))
        os.utime(code_file, ns=(pre_mtime_ns, pre_mtime_ns))
        rep_same = run_reaudit(raw_dir=raw_dir, code_dirs=[src_dir, exp_dir], snapshot_path=snap_path)
        same_codes = {f["code"] for f in rep_same["provenance"]["stale_findings"] if f["artifact"] == "results.json"}
        assert "stale_artifact_not_regenerated" in same_codes, f"Expected not_regenerated, got {same_codes}"
        checks_passed.append("hash_and_mtime_unchanged_stale_detection")

        # 9. Test strict NaN/Inf rejection in JSON, CSV, and NPZ (including float16 NaN!).
        bad_raw = root / "bad_raw"
        bad_raw.mkdir()
        (bad_raw / "bad.json").write_text('{"x": [1.0, NaN, 2.0], "y": Infinity}', encoding="utf-8")
        (bad_raw / "bad.csv").write_text("a,b\n1.0,2.0\ninf,3.0\n", encoding="utf-8")
        with zipfile.ZipFile(bad_raw / "bad.npz", "w") as zf:
            _write_test_npy(zf, "f64.npy", "<f8", (2,), "d", [1.0, float("nan")])
            _write_test_npy(zf, "f16.npy", "<f2", (2,), "H", [0x3C00, 0x7C00])  # 1.0, +inf
        bad_scan = inspect_raw_directory(bad_raw)
        assert len(bad_scan["non_finite_issues"]) == 5, f"Expected 5 non-finite issues, got {bad_scan['non_finite_issues']}"
        checks_passed.append("strict_nan_inf_rejection_json_csv_npz_f16")

    return {"passed": True, "checks_count": len(checks_passed), "checks": checks_passed}


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _default_code_dirs(src_dir_args: Sequence[str] | None, exp_dir_arg: str | None) -> list[Path]:
    dirs: list[Path] = []
    if src_dir_args:
        for entry in src_dir_args:
            for part in entry.split(","):
                p = part.strip()
                if p:
                    dirs.append(Path(p))
        if exp_dir_arg:
            dirs.append(Path(exp_dir_arg))
    else:
        if Path("src").exists():
            dirs.append(Path("src"))
        if exp_dir_arg:
            dirs.append(Path(exp_dir_arg))
        elif Path("experiments").exists():
            dirs.append(Path("experiments"))
        if not dirs:
            dirs.append(Path("src"))
    return dirs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Round 2 Independent Post-Fix Re-Audit, Provenance Diff & SOTA Cross-Check Tool"
    )
    parser.add_argument(
        "--snapshot",
        nargs="?",
        const="__USE_OUT_JSON__",
        default=None,
        help="Snapshot manifest path (write in snapshot mode; read as pre-fix manifest with --reaudit).",
    )
    parser.add_argument("--reaudit", action="store_true", help="Run full Round 2 independent re-audit.")
    parser.add_argument("--raw-dir", default="experiments/raw", help="Raw artifacts directory (default: experiments/raw).")
    parser.add_argument(
        "--src-dir",
        action="append",
        default=None,
        help="Source/code directory (repeatable or comma-separated). Defaults to src/ + experiments/ if present.",
    )
    parser.add_argument(
        "--experiments-dir",
        default=None,
        help="Optional extra experiments code directory (raw-dir is automatically excluded).",
    )
    parser.add_argument("--r1-findings", default=None, help="Path to Round 1 findings JSON.")
    parser.add_argument("--sota-ref", default=None, help="Path to published SOTA reference JSON.")
    parser.add_argument("--r1-stats", default=None, help="Path to Round 1 recomputed stats JSON for agreement check.")
    parser.add_argument(
        "--agree-tol",
        type=float,
        default=DEFAULT_AGREE_TOL,
        help=f"Max allowed absolute disagreement between R1 and R2 stats (default: {DEFAULT_AGREE_TOL}).",
    )
    parser.add_argument("--out-json", default=None, help="Output path for JSON report (or snapshot).")
    parser.add_argument("--out-md", default=None, help="Output path for Markdown report.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification suite and exit.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed"] else 1

    code_dirs = _default_code_dirs(args.src_dir, args.experiments_dir)
    raw_dir = Path(args.raw_dir)

    if args.snapshot is not None and not args.reaudit:
        snap_out = Path(args.out_json) if args.snapshot == "__USE_OUT_JSON__" else Path(args.snapshot)
        if args.snapshot == "__USE_OUT_JSON__" and not args.out_json:
            parser.error("--snapshot requires a path or --out-json when used without --reaudit")
        manifest = build_snapshot_manifest(code_dirs=code_dirs, raw_dir=raw_dir)
        safe_json_dump(manifest, snap_out)
        print(
            json.dumps(
                {
                    "mode": "snapshot",
                    "out": str(snap_out),
                    "code_file_count": len(manifest["code_files"]),
                    "raw_file_count": len(manifest["raw_files"]),
                },
                indent=2,
            )
        )
        return 0

    if not args.reaudit:
        parser.error("Specify one of --self-test, --snapshot <path>, or --reaudit")

    snap_in: Path | None = None
    if args.snapshot is not None:
        if args.snapshot == "__USE_OUT_JSON__":
            parser.error("--reaudit with --snapshot requires the pre-fix manifest path")
        snap_in = Path(args.snapshot)

    try:
        report = run_reaudit(
            raw_dir=raw_dir,
            code_dirs=code_dirs,
            snapshot_path=snap_in,
            r1_findings_path=Path(args.r1_findings) if args.r1_findings else None,
            sota_ref_path=Path(args.sota_ref) if args.sota_ref else None,
            r1_stats_path=Path(args.r1_stats) if args.r1_stats else None,
            agree_tol=args.agree_tol,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.out_json:
        safe_json_dump(report, Path(args.out_json))
    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_report(report), encoding="utf-8")

    summary = {
        "mode": "reaudit",
        "overall_status": report["overall_status"],
        "raw_files": report["raw_audit"]["file_count"],
        "non_finite_issues": len(report["raw_audit"]["non_finite_issues"]),
        "parse_errors": len(report["raw_audit"]["parse_errors"]),
        "stale_critical": report["provenance"]["critical_count"],
        "stale_warnings": report["provenance"]["warning_count"],
        "r1_findings_failed": (
            report["r1_findings_verification"]["failed_count"]
            if report["r1_findings_verification"] is not None
            else None
        ),
        "sota_underperforming": (
            report["sota_cross_check"]["underperforming_count"]
            if report["sota_cross_check"] is not None
            else None
        ),
        "r1_r2_disagreements": (
            report["r1_r2_agreement"]["disagreement_count"]
            if report["r1_r2_agreement"] is not None
            else None
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
