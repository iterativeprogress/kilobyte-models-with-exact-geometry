#!/usr/bin/env python3
"""
Round 1 Zero-Trust Statistical, Raw-Artifact & Binary Forensic Audit Tool (v2).

Domain-general, pure-Python-stdlib verification engine (with optional numpy/scipy
cross-checks when installed, never required) covering:
  1. Raw-artifact integrity & strict ingestion (.json, .csv, .npz/.npy)
     - Streaming SHA-256 hashes of every raw artifact.
     - Strict JSON parsing rejecting NaN/Infinity/-Infinity via parse_constant
       and flagging duplicate object keys and null/non-finite array entries.
     - Per-seed completeness validation (>= min_seeds, unique seed IDs, no
       silent drops).
  2. Exact independent statistical recomputation from raw per-seed arrays ONLY
     - mean (math.fsum), sample std (ddof=1), population std (ddof=0) with
       explicit ddof=0 trap detection, min, p25, p50, p75, p95, max, IQR.
     - Exact 95% Student-t CI (pure-Python regularized incomplete beta +
       Lentz continued fraction + bisection quantile), deterministic bootstrap
       95% CI (percentile & BCa), Wilson & exact Clopper-Pearson 95% CIs.
     - Paired & Welch two-sample Student-t tests (Welch-Satterthwaite df),
       exact two-sided permutation tests (exact enumeration for n <= 12,
       deterministic Monte Carlo otherwise), exact two-sided binomial test,
       Holm-Bonferroni adjustment, Cohen's d, and Hedges' g.
     - Claim-vs-raw discrepancy audit against configurable rel_tol/abs_tol.
  3. Physics/dynamics & hardware benchmark audits
     - Conservation / norm drift bounds, monotonic Lyapunov / free-energy
       descent, C/CUDA vs PyTorch numerical parity (< 1e-5), speedup ratios,
       exact & log-interpolated hardware crossover batch size B*, OOD ratios.
  4. ELF / Mach-O binary & section byte forensics
     - Parses size -A / size -m, objdump -h, readelf -S, nm -S / nm -n, and
       ls -la text dumps, and invokes available local binary tools on compiled
       ELF/Mach-O artifacts.
     - Audits .text, .rodata, custom weight sections (.rodata.weights*,
       __weights*), .data, .bss, total file bytes, undeclared large buffers
       (> 64 KB default), and weight-budget constraints.
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

# Optional dependencies (never required; used only for cross-checks when present)
try:
    import numpy as _np  # type: ignore

    HAS_NUMPY = True
except Exception:
    _np = None
    HAS_NUMPY = False

try:
    from scipy import stats as _scipy_stats  # type: ignore

    HAS_SCIPY = True
except Exception:
    _scipy_stats = None
    HAS_SCIPY = False


# ==============================================================================
# Constants & Finding Helpers
# ==============================================================================

DEFAULT_MIN_SEEDS = 5
DEFAULT_REL_TOL = 1e-6
DEFAULT_ABS_TOL = 1e-6
DEFAULT_PARITY_TOL = 1e-5
DEFAULT_LYAPUNOV_TOL = 1e-9
DEFAULT_LARGE_BUFFER_BYTES = 64 * 1024  # 65,536 bytes
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_PERM_SAMPLES = 20_000
DEFAULT_RNG_SEED = 20261222
DEFAULT_ALPHA = 0.05

Z_95 = 1.959963984540054

NONFINITE_STRINGS = {
    "nan",
    "+nan",
    "-nan",
    "inf",
    "+inf",
    "infinity",
    "+infinity",
    "-inf",
    "-infinity",
}

SEVERITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
FAIL_SEVERITIES = {"CRITICAL", "HIGH", "MEDIUM"}

SEED_KEY_CANDIDATES = ("seeds", "seed_ids", "seed_list", "run_ids")
VALUE_ARRAY_CANDIDATES = (
    "per_seed",
    "per_seed_values",
    "values",
    "raw_values",
    "scores",
    "metrics",
    "samples",
    "seed_values",
    "runs",
    "measurements",
)


class NonFiniteJSONError(ValueError):
    """Raised when strict JSON ingestion encounters NaN, Infinity, or -Infinity."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def make_finding(
    severity: str,
    code: str,
    message: str,
    location: str = "",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sev = severity.upper()
    if sev not in SEVERITY_ORDER:
        raise ValueError(f"Unknown severity: {severity}")
    item: dict[str, Any] = {
        "severity": sev,
        "code": code,
        "message": message,
        "location": location,
    }
    if details:
        item["details"] = details
    return item


def is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_real_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with explicit sentinel strings for output."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "+Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _approx_equal(a: float, b: float, rel_tol: float = DEFAULT_REL_TOL, abs_tol: float = DEFAULT_ABS_TOL) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _fmt_num(x: float | None, digits: int = 6) -> str:
    if x is None:
        return "N/A"
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "+Inf" if x > 0 else "-Inf"
    if x != 0.0 and (abs(x) < 1e-4 or abs(x) >= 1e6):
        return f"{x:.{digits}e}"
    return f"{x:.{digits}f}"


def _logsumexp(log_vals: list[float]) -> float:
    if not log_vals:
        return float("-inf")
    m = max(log_vals)
    if math.isinf(m) and m < 0:
        return float("-inf")
    return m + math.log(math.fsum(math.exp(lv - m) for lv in log_vals))


# ==============================================================================
# 1. Exact Pure-Python Special Functions & Statistical Core
# ==============================================================================


def norm_cdf(z: float) -> float:
    """Standard normal CDF via math.erfc."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_two_sided_p(z: float) -> float:
    return min(1.0, math.erfc(abs(z) / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal quantile via bisection to ~1e-14 accuracy."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"norm_ppf requires 0 < p < 1, got {p}")
    if p == 0.5:
        return 0.0
    lo, hi = -12.0, 12.0
    while norm_cdf(lo) > p:
        lo *= 2.0
    while norm_cdf(hi) < p:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def _betacf(a: float, b: float, x: float, max_iter: int = 400, eps: float = 1e-15) -> float:
    """Continued fraction for incomplete beta I_x(a, b) using modified Lentz's algorithm."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            return h
    raise RuntimeError(f"_betacf failed to converge for a={a}, b={b}, x={x}")


def betainc(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) for a > 0, b > 0, 0 <= x <= 1."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"betainc requires a > 0, b > 0; got a={a}, b={b}")
    if x < 0.0 or x > 1.0:
        raise ValueError(f"betainc requires 0 <= x <= 1; got x={x}")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value P(|T_df| >= |t_stat|), cancellation-free."""
    if df <= 0.0:
        raise ValueError(f"df must be > 0, got {df}")
    if math.isnan(t_stat):
        return float("nan")
    if math.isinf(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, betainc(0.5 * df, 0.5, x)))


def student_t_cdf(t_stat: float, df: float) -> float:
    """Exact Student-t CDF P(T_df <= t_stat)."""
    if df <= 0.0:
        raise ValueError(f"df must be > 0, got {df}")
    if math.isnan(t_stat):
        return float("nan")
    if math.isinf(t_stat):
        return 1.0 if t_stat > 0 else 0.0
    if t_stat == 0.0:
        return 0.5
    tail = 0.5 * student_t_two_sided_p(t_stat, df)
    return 1.0 - tail if t_stat > 0.0 else tail


def student_t_ppf(p: float, df: float) -> float:
    """Exact Student-t quantile via bracket expansion + bisection."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"student_t_ppf requires 0 < p < 1, got {p}")
    if df <= 0.0:
        raise ValueError(f"df must be > 0, got {df}")
    if p == 0.5:
        return 0.0
    # Symmetry: solve on upper half (q > 0.5) for maximum tail precision.
    upper = p > 0.5
    tail_prob = 2.0 * (1.0 - p) if upper else 2.0 * p  # P(|T| >= t)
    lo = 0.0
    hi = max(1.0, abs(norm_ppf(1.0 - 0.5 * tail_prob)))
    while student_t_two_sided_p(hi, df) > tail_prob:
        lo = hi
        hi *= 2.0
        if hi > 1e150:
            break
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > tail_prob:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, abs(mid)):
            break
    t_val = 0.5 * (lo + hi)
    return t_val if upper else -t_val


def percentile(vals: list[float], q: float) -> float | None:
    """Type-7 linear interpolation percentile (matches NumPy/R default)."""
    if not vals:
        return None
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"q must be in [0, 100], got {q}")
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def exact_mean(vals: list[float]) -> float:
    if not vals:
        raise ValueError("Cannot compute mean of empty list")
    return math.fsum(vals) / len(vals)


def exact_var(vals: list[float], ddof: int = 1) -> float:
    n = len(vals)
    if n <= ddof:
        raise ValueError(f"Cannot compute variance with n={n}, ddof={ddof}")
    mu = exact_mean(vals)
    return math.fsum((x - mu) ** 2 for x in vals) / (n - ddof)


def exact_std(vals: list[float], ddof: int = 1) -> float:
    return math.sqrt(max(0.0, exact_var(vals, ddof=ddof)))


def student_t_ci(vals: list[float], alpha: float = DEFAULT_ALPHA) -> tuple[float, float]:
    n = len(vals)
    if n < 2:
        raise ValueError(f"Student-t CI requires n >= 2, got {n}")
    mu = exact_mean(vals)
    se = exact_std(vals, ddof=1) / math.sqrt(n)
    t_crit = student_t_ppf(1.0 - 0.5 * alpha, df=float(n - 1))
    margin = t_crit * se
    return (mu - margin, mu + margin)


def bootstrap_ci(
    vals: list[float],
    alpha: float = DEFAULT_ALPHA,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_RNG_SEED,
    stat_fn: Callable[[list[float]], float] = exact_mean,
) -> dict[str, Any]:
    """Deterministic percentile and BCa bootstrap confidence intervals."""
    n = len(vals)
    if n < 2:
        raise ValueError(f"bootstrap_ci requires n >= 2, got {n}")
    theta_hat = stat_fn(vals)
    rng = random.Random(seed)
    boot = [stat_fn([vals[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot)]
    boot.sort()

    lo_pct = percentile(boot, 100.0 * (0.5 * alpha))
    hi_pct = percentile(boot, 100.0 * (1.0 - 0.5 * alpha))
    assert lo_pct is not None and hi_pct is not None

    # Degenerate constant sample -> exact point interval
    if boot[0] == boot[-1]:
        return {
            "percentile": [lo_pct, hi_pct],
            "bca": [theta_hat, theta_hat],
            "n_boot": n_boot,
            "seed": seed,
            "z0": 0.0,
            "acceleration": 0.0,
            "degenerate": True,
        }

    # Bias-correction z0
    less_count = sum(1 for b in boot if b < theta_hat)
    eq_count = sum(1 for b in boot if b == theta_hat)
    prop = (less_count + 0.5 * eq_count) / n_boot
    prop = min(max(prop, 1.0 / (2.0 * n_boot)), 1.0 - 1.0 / (2.0 * n_boot))
    z0 = norm_ppf(prop)

    # Jackknife acceleration a
    jack = [stat_fn(vals[:i] + vals[i + 1 :]) for i in range(n)]
    jack_mean = exact_mean(jack)
    diffs = [jack_mean - j for j in jack]
    num = math.fsum(d * d * d for d in diffs)
    den_sq = math.fsum(d * d for d in diffs)
    if den_sq <= 0.0:
        acc = 0.0
    else:
        acc = num / (6.0 * (den_sq ** 1.5))

    def _adj_p(z_alpha: float) -> float:
        denom = 1.0 - acc * (z0 + z_alpha)
        if abs(denom) < 1e-12:
            return 0.5 if z_alpha == 0.0 else (0.0 if z_alpha < 0.0 else 1.0)
        return norm_cdf(z0 + (z0 + z_alpha) / denom)

    a1 = _adj_p(norm_ppf(0.5 * alpha))
    a2 = _adj_p(norm_ppf(1.0 - 0.5 * alpha))
    a1 = min(max(a1, 0.0), 1.0)
    a2 = min(max(a2, 0.0), 1.0)
    lo_bca = percentile(boot, 100.0 * a1)
    hi_bca = percentile(boot, 100.0 * a2)
    assert lo_bca is not None and hi_bca is not None
    return {
        "percentile": [lo_pct, hi_pct],
        "bca": [min(lo_bca, hi_bca), max(lo_bca, hi_bca)],
        "n_boot": n_boot,
        "seed": seed,
        "z0": z0,
        "acceleration": acc,
        "degenerate": False,
    }


def wilson_ci(k: int, n: int, alpha: float = DEFAULT_ALPHA) -> tuple[float | None, float | None]:
    """Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (None, None)
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial count k={k}, n={n}")
    z = norm_ppf(1.0 - 0.5 * alpha)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return float("-inf")
    if p <= 0.0:
        return 0.0 if k == 0 else float("-inf")
    if p >= 1.0:
        return 0.0 if k == n else float("-inf")
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    # Exact regularized incomplete beta identity: P(X <= k) = I_{1-p}(n-k, k+1)
    return betainc(float(n - k), float(k + 1), 1.0 - p)


def binom_sf(k: int, n: int, p: float) -> float:
    """Survival function P(X >= k) = I_p(k, n-k+1) for exact tail accuracy."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return betainc(float(k), float(n - k + 1), p)


def clopper_pearson_ci(k: int, n: int, alpha: float = DEFAULT_ALPHA) -> tuple[float | None, float | None]:
    """Exact Clopper-Pearson confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (None, None)
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial count k={k}, n={n}")
    half_alpha = 0.5 * alpha
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(140):
            mid = 0.5 * (a + b)
            if binom_sf(k, n, mid) < half_alpha:
                a = mid
            else:
                b = mid
            if b - a <= 1e-14:
                break
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(140):
            mid = 0.5 * (a + b)
            if binom_cdf(k, n, mid) > half_alpha:
                a = mid
            else:
                b = mid
            if b - a <= 1e-14:
                break
        hi = 0.5 * (a + b)
    return (max(0.0, lo), min(1.0, hi))


def exact_binomial_test(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial test p-value (using exact comb for small n and logsumexp generally)."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"Invalid k={k} for n={n}")
    if not (0.0 <= p0 <= 1.0):
        raise ValueError(f"p0 must be in [0, 1], got {p0}")
    if p0 == 0.0:
        return 1.0 if k == 0 else 0.0
    if p0 == 1.0:
        return 1.0 if k == n else 0.0
    if p0 == 0.5 and n <= 1020:
        m = min(k, n - k)
        if 2 * m == n:
            return 1.0
        # Exact integer numerator with exact power-of-two scaling (no float overflow up to n=1020)
        num = sum(math.comb(n, i) for i in range(m + 1))
        return min(1.0, 2.0 * (num / float(1 << n)))
    if p0 == 0.5:
        m = min(k, n - k)
        if 2 * m == n:
            return 1.0
        return min(1.0, 2.0 * binom_cdf(m, n, 0.5))
    log_p_obs = _log_binom_pmf(k, n, p0)
    tol = 1e-12
    qualifying = []
    for i in range(n + 1):
        lp = _log_binom_pmf(i, n, p0)
        if lp <= log_p_obs + tol:
            qualifying.append(lp)
    return min(1.0, math.exp(_logsumexp(qualifying)))


def _hedges_j(df: float) -> float:
    """Exact Hedges' g small-sample correction factor J(df)."""
    if df <= 1.0:
        return 1.0
    if df > 200.0:
        return 1.0 - 3.0 / (4.0 * df - 1.0)
    return math.exp(
        math.lgamma(0.5 * df) - 0.5 * math.log(0.5 * df) - math.lgamma(0.5 * (df - 1.0))
    )


def one_sample_t_test(vals: list[float], popmean: float = 0.0, alpha: float = DEFAULT_ALPHA) -> dict[str, Any]:
    n = len(vals)
    if n < 2:
        raise ValueError(f"one_sample_t_test requires n >= 2, got {n}")
    diffs = [x - popmean for x in vals]
    mu = exact_mean(diffs)
    sd = exact_std(diffs, ddof=1)
    df = float(n - 1)
    t_crit = student_t_ppf(1.0 - 0.5 * alpha, df)
    if sd == 0.0:
        if mu == 0.0:
            t_stat, p_val, cohens_d, hedges_g = 0.0, 1.0, 0.0, 0.0
        else:
            sign = 1.0 if mu > 0.0 else -1.0
            t_stat = sign * float("inf")
            p_val = 0.0
            cohens_d = sign * float("inf")
            hedges_g = sign * float("inf")
        ci_lo, ci_hi = mu, mu
    else:
        se = sd / math.sqrt(n)
        t_stat = mu / se
        p_val = student_t_two_sided_p(t_stat, df)
        cohens_d = mu / sd
        hedges_g = cohens_d * _hedges_j(df)
        ci_lo, ci_hi = mu - t_crit * se, mu + t_crit * se
    return {
        "n": n,
        "mean_diff": mu,
        "std_diff_ddof1": sd,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_val,
        "ci_95": [ci_lo, ci_hi],
        "cohens_d": cohens_d,
        "hedges_g": hedges_g,
    }


def paired_t_test(x: list[float], y: list[float], alpha: float = DEFAULT_ALPHA) -> dict[str, Any]:
    if len(x) != len(y):
        raise ValueError(f"paired_t_test requires equal lengths, got {len(x)} and {len(y)}")
    return one_sample_t_test([a - b for a, b in zip(x, y)], popmean=0.0, alpha=alpha)


def welch_t_test(x: list[float], y: list[float], alpha: float = DEFAULT_ALPHA) -> dict[str, Any]:
    """Welch's two-sample t-test (unequal variances) with Welch-Satterthwaite df."""
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        raise ValueError(f"welch_t_test requires n1 >= 2 and n2 >= 2, got {n1}, {n2}")
    m1, m2 = exact_mean(x), exact_mean(y)
    v1, v2 = exact_var(x, ddof=1), exact_var(y, ddof=1)
    diff = m1 - m2
    s1_term = v1 / n1
    s2_term = v2 / n2
    se_sq = s1_term + s2_term
    df_pooled = float(n1 + n2 - 2)
    pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / df_pooled
    pooled_sd = math.sqrt(max(0.0, pooled_var))
    if pooled_sd == 0.0:
        cohens_d = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        hedges_g = cohens_d
    else:
        cohens_d = diff / pooled_sd
        hedges_g = cohens_d * _hedges_j(df_pooled)

    if se_sq == 0.0:
        if diff == 0.0:
            return {
                "n1": n1,
                "n2": n2,
                "mean_diff": 0.0,
                "t_stat": 0.0,
                "df": df_pooled,
                "p_value": 1.0,
                "ci_95": [0.0, 0.0],
                "cohens_d": cohens_d,
                "hedges_g": hedges_g,
            }
        t_inf = math.copysign(float("inf"), diff)
        return {
            "n1": n1,
            "n2": n2,
            "mean_diff": diff,
            "t_stat": t_inf,
            "df": df_pooled,
            "p_value": 0.0,
            "ci_95": [diff, diff],
            "cohens_d": cohens_d,
            "hedges_g": hedges_g,
        }

    se = math.sqrt(se_sq)
    denom_df = 0.0
    if s1_term > 0.0:
        denom_df += (s1_term * s1_term) / (n1 - 1)
    if s2_term > 0.0:
        denom_df += (s2_term * s2_term) / (n2 - 1)
    df_w = (se_sq * se_sq) / denom_df
    t_stat = diff / se
    p_val = student_t_two_sided_p(t_stat, df_w)
    t_crit = student_t_ppf(1.0 - 0.5 * alpha, df_w)
    return {
        "n1": n1,
        "n2": n2,
        "mean_diff": diff,
        "t_stat": t_stat,
        "df": df_w,
        "p_value": p_val,
        "ci_95": [diff - t_crit * se, diff + t_crit * se],
        "cohens_d": cohens_d,
        "hedges_g": hedges_g,
    }


def paired_permutation_test(
    x: list[float],
    y: list[float] | None = None,
    n_perm: int = DEFAULT_PERM_SAMPLES,
    seed: int = DEFAULT_RNG_SEED,
) -> dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test (exact for n <= 12)."""
    diffs = [a - b for a, b in zip(x, y)] if y is not None else list(x)
    if y is not None and len(x) != len(y):
        raise ValueError(f"paired_permutation_test requires equal lengths, got {len(x)} and {len(y)}")
    n = len(diffs)
    if n == 0:
        raise ValueError("paired_permutation_test requires non-empty input")
    obs = abs(exact_mean(diffs))
    eps = 1e-12 * max(1.0, obs)
    if n <= 12:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            s = math.fsum(-d if (mask >> i) & 1 else d for i, d in enumerate(diffs))
            if abs(s / n) >= obs - eps:
                extreme += 1
        return {
            "method": "exact_sign_flip",
            "n": n,
            "n_permutations": total,
            "observed_abs_mean_diff": obs,
            "extreme_count": extreme,
            "p_value": extreme / total,
        }
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = math.fsum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s / n) >= obs - eps:
            extreme += 1
    return {
        "method": "monte_carlo_sign_flip",
        "n": n,
        "n_permutations": n_perm,
        "seed": seed,
        "observed_abs_mean_diff": obs,
        "extreme_count": extreme,
        "p_value": (extreme + 1) / (n_perm + 1),
    }


def two_sample_permutation_test(
    x: list[float],
    y: list[float],
    n_perm: int = DEFAULT_PERM_SAMPLES,
    seed: int = DEFAULT_RNG_SEED,
) -> dict[str, Any]:
    """Exact two-sided two-sample permutation test (exact for n1+n2 <= 12)."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        raise ValueError("two_sample_permutation_test requires non-empty groups")
    pooled = list(x) + list(y)
    total_n = n1 + n2
    total_sum = math.fsum(pooled)
    obs = abs(exact_mean(x) - exact_mean(y))
    eps = 1e-12 * max(1.0, obs)

    if total_n <= 12:
        total_combos = math.comb(total_n, n1)
        extreme = 0
        for idxs in combinations(range(total_n), n1):
            s1 = math.fsum(pooled[i] for i in idxs)
            s2 = total_sum - s1
            if abs(s1 / n1 - s2 / n2) >= obs - eps:
                extreme += 1
        return {
            "method": "exact_two_sample_perm",
            "n1": n1,
            "n2": n2,
            "n_permutations": total_combos,
            "observed_abs_mean_diff": obs,
            "extreme_count": extreme,
            "p_value": extreme / total_combos,
        }

    rng = random.Random(seed)
    idx_pool = list(pooled)
    extreme = 0
    for _ in range(n_perm):
        rng.shuffle(idx_pool)
        s1 = math.fsum(idx_pool[:n1])
        s2 = total_sum - s1
        if abs(s1 / n1 - s2 / n2) >= obs - eps:
            extreme += 1
    return {
        "method": "monte_carlo_two_sample_perm",
        "n1": n1,
        "n2": n2,
        "n_permutations": n_perm,
        "seed": seed,
        "observed_abs_mean_diff": obs,
        "extreme_count": extreme,
        "p_value": (extreme + 1) / (n_perm + 1),
    }


def holm_bonferroni(p_values: list[float], alpha: float = DEFAULT_ALPHA) -> list[dict[str, Any]]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value out of [0, 1]: {p}")
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        mult = m - rank
        val = min(1.0, p_values[orig_idx] * mult)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return [
        {
            "index": i,
            "raw_p": p_values[i],
            "adjusted_p": adj[i],
            "reject": adj[i] <= alpha,
        }
        for i in range(m)
    ]


def compute_sample_summary(vals: list[float], alpha: float = DEFAULT_ALPHA, with_bootstrap: bool = True) -> dict[str, Any]:
    """Compute exact independent descriptive statistics and CIs from raw per-seed values."""
    if not vals:
        raise ValueError("Cannot summarize empty sample")
    n = len(vals)
    mu = exact_mean(vals)
    p25 = percentile(vals, 25.0)
    p50 = percentile(vals, 50.0)
    p75 = percentile(vals, 75.0)
    p95 = percentile(vals, 95.0)
    assert p25 is not None and p50 is not None and p75 is not None and p95 is not None
    out: dict[str, Any] = {
        "n": n,
        "mean": mu,
        "std_ddof1": exact_std(vals, ddof=1) if n >= 2 else None,
        "std_ddof0": exact_std(vals, ddof=0),
        "var_ddof1": exact_var(vals, ddof=1) if n >= 2 else None,
        "var_ddof0": exact_var(vals, ddof=0),
        "min": min(vals),
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
        "max": max(vals),
        "iqr": p75 - p25,
        "t_ci_95": list(student_t_ci(vals, alpha=alpha)) if n >= 2 else None,
        "bootstrap_ci_95": bootstrap_ci(vals, alpha=alpha) if (with_bootstrap and n >= 2) else None,
    }
    return out


def optional_library_crosscheck(vals: list[float]) -> dict[str, Any]:
    """Cross-check pure-Python core against numpy/scipy if installed."""
    result: dict[str, Any] = {"numpy_available": HAS_NUMPY, "scipy_available": HAS_SCIPY, "checks": []}
    if HAS_NUMPY and len(vals) >= 2:
        arr = _np.asarray(vals, dtype=float)
        checks = {
            "mean_diff": abs(exact_mean(vals) - float(_np.mean(arr))),
            "std_ddof1_diff": abs(exact_std(vals, 1) - float(_np.std(arr, ddof=1))),
            "std_ddof0_diff": abs(exact_std(vals, 0) - float(_np.std(arr, ddof=0))),
            "p95_diff": abs((percentile(vals, 95.0) or 0.0) - float(_np.percentile(arr, 95.0))),
        }
        result["checks"].append({"library": "numpy", **checks})
    if HAS_SCIPY and len(vals) >= 2:
        arr = _np.asarray(vals, dtype=float)
        df = len(vals) - 1
        t_py = student_t_ppf(0.975, float(df))
        t_sp = float(_scipy_stats.t.ppf(0.975, df))
        ci_py = student_t_ci(vals, 0.05)
        ci_sp = _scipy_stats.t.interval(0.95, df, loc=float(_np.mean(arr)), scale=_scipy_stats.sem(arr))
        result["checks"].append(
            {
                "library": "scipy",
                "t_ppf_diff": abs(t_py - t_sp),
                "ci_lo_diff": abs(ci_py[0] - float(ci_sp[0])),
                "ci_hi_diff": abs(ci_py[1] - float(ci_sp[1])),
            }
        )
    return result


# ==============================================================================
# 2. Raw-Artifact Integrity & Strict Ingestion
# ==============================================================================


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_json_strict(path: Path) -> tuple[Any | None, list[dict[str, Any]]]:
    """
    Strictly parse JSON:
      - Rejects NaN, Infinity, -Infinity via parse_constant.
      - Flags duplicate keys in any JSON object via object_pairs_hook.
      - Audits parsed values for non-finite sentinel strings or nulls in arrays.
    """
    findings: list[dict[str, Any]] = []
    dup_keys: list[str] = []

    def _reject_constant(token: str) -> Any:
        raise NonFiniteJSONError(f"Non-finite JSON constant rejected: {token!r}")

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        seen: set[str] = set()
        for k, v in pairs:
            if k in seen:
                dup_keys.append(k)
            seen.add(k)
            obj[k] = v
        return obj

    try:
        raw_text = path.read_text(encoding="utf-8")
    except Exception as exc:
        findings.append(make_finding("CRITICAL", "JSON_READ_ERROR", f"Cannot read JSON: {exc}", str(path)))
        return None, findings

    try:
        data = json.loads(
            raw_text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except NonFiniteJSONError as exc:
        findings.append(make_finding("CRITICAL", "JSON_NONFINITE_CONSTANT", str(exc), str(path)))
        return None, findings
    except json.JSONDecodeError as exc:
        findings.append(make_finding("CRITICAL", "JSON_PARSE_ERROR", f"Invalid JSON: {exc}", str(path)))
        return None, findings

    if dup_keys:
        uniq = sorted(set(dup_keys))
        findings.append(
            make_finding(
                "HIGH",
                "JSON_DUPLICATE_KEYS",
                f"Duplicate JSON object key(s) detected: {uniq}",
                str(path),
                {"duplicate_keys": uniq},
            )
        )

    _scan_json_anomalies(data, "$", str(path), findings)
    return data, findings


def _scan_json_anomalies(obj: Any, jpath: str, location: str, findings: list[dict[str, Any]]) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            findings.append(make_finding("CRITICAL", "NONFINITE_FLOAT", f"Non-finite float at {jpath}", location))
    elif isinstance(obj, str):
        if obj.strip().lower() in NONFINITE_STRINGS:
            findings.append(
                make_finding(
                    "HIGH",
                    "NONFINITE_STRING_TOKEN",
                    f"Non-finite sentinel string {obj!r} at {jpath}",
                    location,
                )
            )
    elif isinstance(obj, list):
        has_num = any(is_real_num(x) for x in obj)
        has_null = any(x is None for x in obj)
        if has_num and has_null:
            null_idxs = [i for i, x in enumerate(obj) if x is None]
            findings.append(
                make_finding(
                    "HIGH",
                    "NULL_IN_NUMERIC_ARRAY",
                    f"Null entry inside numeric array at {jpath} (indices={null_idxs[:10]})",
                    location,
                    {"null_indices": null_idxs},
                )
            )
        for i, item in enumerate(obj):
            _scan_json_anomalies(item, f"{jpath}[{i}]", location, findings)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _scan_json_anomalies(v, f"{jpath}.{k}", location, findings)


def load_csv_strict(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Read CSV strictly, flagging missing cells, non-finite tokens, and duplicate seed IDs."""
    findings: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                findings.append(make_finding("HIGH", "CSV_EMPTY_HEADER", "CSV has no header row", str(path)))
                return None, findings
            rows = list(reader)
    except Exception as exc:
        findings.append(make_finding("CRITICAL", "CSV_READ_ERROR", f"Cannot read CSV: {exc}", str(path)))
        return None, findings

    columns: dict[str, list[Any]] = {col: [] for col in reader.fieldnames}
    for r_idx, row in enumerate(rows, start=2):
        for col in reader.fieldnames:
            raw = row.get(col)
            if raw is None or raw.strip() == "":
                columns[col].append(None)
                continue
            s = raw.strip()
            if s.lower() in NONFINITE_STRINGS:
                findings.append(
                    make_finding(
                        "CRITICAL",
                        "CSV_NONFINITE_VALUE",
                        f"Non-finite token {s!r} in column {col!r} row {r_idx}",
                        str(path),
                    )
                )
                columns[col].append(float(s.replace("infinity", "inf").replace("Infinity", "inf")))
                continue
            try:
                num = float(s)
                if not math.isfinite(num):
                    findings.append(
                        make_finding(
                            "CRITICAL",
                            "CSV_NONFINITE_VALUE",
                            f"Non-finite float {s!r} in column {col!r} row {r_idx}",
                            str(path),
                        )
                    )
                columns[col].append(num)
            except ValueError:
                columns[col].append(s)

    # Identify numeric columns and check for nulls inside them
    numeric_cols: dict[str, list[float]] = {}
    for col, vals in columns.items():
        nums = [v for v in vals if is_real_num(v)]
        non_null_non_num = [v for v in vals if v is not None and not is_real_num(v)]
        if nums and not non_null_non_num:
            if any(v is None for v in vals):
                findings.append(
                    make_finding(
                        "HIGH",
                        "CSV_NULL_IN_NUMERIC_COL",
                        f"Missing/empty cell inside numeric column {col!r}",
                        str(path),
                    )
                )
            elif all(is_finite_num(v) for v in nums):
                numeric_cols[col] = [float(v) for v in nums]

    return {
        "headers": list(reader.fieldnames),
        "n_rows": len(rows),
        "rows": rows,
        "columns": columns,
        "numeric_columns": numeric_cols,
    }, findings


_NPY_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "<f4": ("<f", 4),
    ">f4": (">f", 4),
    "<f8": ("<d", 8),
    ">f8": (">d", 8),
    "<i1": ("b", 1),
    "|i1": ("b", 1),
    "<u1": ("B", 1),
    "|u1": ("B", 1),
    "<i2": ("<h", 2),
    ">i2": (">h", 2),
    "<u2": ("<H", 2),
    ">u2": (">H", 2),
    "<i4": ("<i", 4),
    ">i4": (">i", 4),
    "<u4": ("<I", 4),
    ">u4": (">I", 4),
    "<i8": ("<q", 8),
    ">i8": (">q", 8),
    "<u8": ("<Q", 8),
    ">u8": (">Q", 8),
    "|b1": ("?", 1),
}


def _read_npy_bytes_stdlib(buf: bytes) -> tuple[list[float] | None, dict[str, Any], str | None]:
    """Read standard numeric .npy payloads without numpy (never unpickles objects)."""
    if not buf.startswith(b"\x93NUMPY"):
        return None, {}, "Missing NPY magic header"
    major, minor = buf[6], buf[7]
    if major == 1:
        hlen = struct.unpack("<H", buf[8:10])[0]
        hdr_start = 10
    elif major in (2, 3):
        hlen = struct.unpack("<I", buf[8:12])[0]
        hdr_start = 12
    else:
        return None, {}, f"Unsupported NPY version {major}.{minor}"
    hdr_end = hdr_start + hlen
    header_raw = buf[hdr_start:hdr_end].decode("latin1").strip()
    header = ast.literal_eval(header_raw)
    descr = str(header.get("descr", ""))
    shape = tuple(header.get("shape", ()))
    meta = {"descr": descr, "shape": list(shape), "fortran_order": bool(header.get("fortran_order", False))}
    if descr.startswith("|O") or descr.startswith("O"):
        return None, meta, "Object/pickled NPY array disallowed under zero-trust policy"
    if descr not in _NPY_DTYPE_MAP:
        return None, meta, f"Unsupported NPY dtype {descr!r} without numpy"
    fmt_char, itemsize = _NPY_DTYPE_MAP[descr]
    count = 1
    for dim in shape:
        count *= int(dim)
    payload = buf[hdr_end:]
    expected = count * itemsize
    if len(payload) < expected:
        return None, meta, f"Truncated NPY payload: expected {expected} bytes, got {len(payload)}"
    endian = fmt_char[0] if fmt_char[0] in ("<", ">") else ""
    code = fmt_char[-1]
    unpacked = struct.unpack(f"{endian}{count}{code}", payload[:expected])
    return [float(v) for v in unpacked], meta, None


def load_npz_strict(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Inspect .npz archive using numpy if available or safe stdlib .npy reader."""
    findings: list[dict[str, Any]] = []
    arrays: dict[str, list[float]] = {}
    meta: dict[str, Any] = {}
    if HAS_NUMPY:
        try:
            with _np.load(str(path), allow_pickle=False) as z:
                for name in z.files:
                    arr = z[name]
                    meta[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                    if _np.issubdtype(arr.dtype, _np.number) or _np.issubdtype(arr.dtype, _np.bool_):
                        flat = [float(x) for x in arr.ravel().tolist()]
                        if any(not math.isfinite(x) for x in flat):
                            findings.append(
                                make_finding(
                                    "CRITICAL",
                                    "NPZ_NONFINITE_VALUE",
                                    f"Non-finite value detected in NPZ array {name!r}",
                                    str(path),
                                )
                            )
                        else:
                            arrays[name] = flat
        except Exception as exc:
            findings.append(make_finding("CRITICAL", "NPZ_READ_ERROR", f"Cannot load NPZ: {exc}", str(path)))
            return None, findings
        return {"arrays": arrays, "meta": meta, "reader": "numpy"}, findings

    # Pure-stdlib safe fallback
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".npy"):
                    continue
                name = member[:-4]
                vals, m, err = _read_npy_bytes_stdlib(zf.read(member))
                meta[name] = m
                if err:
                    sev = "HIGH" if "pickled" in err.lower() else "INFO"
                    findings.append(make_finding(sev, "NPZ_STDLIB_SKIP", f"{name}: {err}", str(path)))
                    continue
                assert vals is not None
                if any(not math.isfinite(x) for x in vals):
                    findings.append(
                        make_finding(
                            "CRITICAL",
                            "NPZ_NONFINITE_VALUE",
                            f"Non-finite value detected in NPZ array {name!r}",
                            str(path),
                        )
                    )
                else:
                    arrays[name] = vals
    except Exception as exc:
        findings.append(make_finding("CRITICAL", "NPZ_READ_ERROR", f"Cannot inspect NPZ zip: {exc}", str(path)))
        return None, findings
    return {"arrays": arrays, "meta": meta, "reader": "stdlib_npy"}, findings


def check_seed_completeness(
    values: list[Any],
    seed_ids: list[Any] | None,
    declared_n: int | None,
    min_seeds: int,
    location: str,
) -> list[dict[str, Any]]:
    """Verify per-seed array completeness, uniqueness of seed IDs, and no silent drops."""
    findings: list[dict[str, Any]] = []
    n_vals = len(values)
    if any(v is None or not is_finite_num(v) for v in values):
        findings.append(
            make_finding(
                "CRITICAL",
                "INVALID_SEED_VALUE",
                f"Per-seed array contains null or non-finite entries (len={n_vals})",
                location,
            )
        )
    if n_vals < min_seeds:
        findings.append(
            make_finding(
                "HIGH",
                "INSUFFICIENT_SEEDS",
                f"Only {n_vals} seed values present; minimum required is {min_seeds}",
                location,
                {"observed_seeds": n_vals, "min_seeds": min_seeds},
            )
        )
    if declared_n is not None and declared_n != n_vals:
        findings.append(
            make_finding(
                "CRITICAL",
                "SEED_COUNT_MISMATCH",
                f"Declared n/n_seeds={declared_n} does not match raw per-seed array length={n_vals}",
                location,
                {"declared_n": declared_n, "actual_n": n_vals},
            )
        )
    if seed_ids is not None:
        if len(seed_ids) != n_vals:
            findings.append(
                make_finding(
                    "HIGH",
                    "SEED_ID_LENGTH_MISMATCH",
                    f"Seed ID list length ({len(seed_ids)}) != values length ({n_vals})",
                    location,
                )
            )
        seen: set[str] = set()
        dups: list[Any] = []
        for sid in seed_ids:
            key = repr(sid)
            if key in seen:
                dups.append(sid)
            seen.add(key)
        if dups:
            findings.append(
                make_finding(
                    "HIGH",
                    "DUPLICATE_SEED_IDS",
                    f"Duplicate seed ID(s) detected: {dups}",
                    location,
                    {"duplicates": dups},
                )
            )
    return findings


# ==============================================================================
# 3. Claim-vs-Raw Discrepancy Audit Engine
# ==============================================================================


def _extract_numeric_list(val: Any) -> list[float] | None:
    if not isinstance(val, list) or not val:
        return None
    if all(is_finite_num(x) for x in val):
        return [float(x) for x in val]
    return None


def _find_first_key(d: dict[str, Any], candidates: tuple[str, ...]) -> tuple[str | None, Any]:
    for k in candidates:
        if k in d:
            return k, d[k]
    return None, None


def _parse_ci_pair(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) == 2 and is_finite_num(val[0]) and is_finite_num(val[1]):
        return (float(val[0]), float(val[1]))
    return None


def audit_reported_vs_raw_block(
    block: dict[str, Any],
    location: str,
    min_seeds: int = DEFAULT_MIN_SEEDS,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """
    If dict `block` holds a raw per-seed numeric array, recompute exact stats
    from raw values ONLY and compare against any co-located reported aggregates.
    """
    val_key, raw_arr = _find_first_key(block, VALUE_ARRAY_CANDIDATES)
    if val_key is None or not isinstance(raw_arr, list):
        return None, []
    # Allow dict-of-per-seed-records like [{"seed": 0, "value": 1.2}, ...]
    seed_ids: list[Any] | None = None
    values: list[Any]
    if raw_arr and all(isinstance(x, dict) for x in raw_arr):
        extracted_vals: list[Any] = []
        extracted_seeds: list[Any] = []
        found_v = False
        for item in raw_arr:
            _, v = _find_first_key(item, ("value", "score", "metric", "val", "y"))
            if v is not None:
                found_v = True
            extracted_vals.append(v)
            if "seed" in item:
                extracted_seeds.append(item["seed"])
        if not found_v:
            return None, []
        values = extracted_vals
        if len(extracted_seeds) == len(raw_arr):
            seed_ids = extracted_seeds
    elif raw_arr and all(is_real_num(x) or x is None for x in raw_arr) and any(is_real_num(x) for x in raw_arr):
        values = raw_arr
        _, sid_raw = _find_first_key(block, SEED_KEY_CANDIDATES)
        if isinstance(sid_raw, list):
            seed_ids = sid_raw
    else:
        return None, []

    declared_n: int | None = None
    for nk in ("n_seeds", "num_seeds", "n"):
        if isinstance(block.get(nk), int) and not isinstance(block.get(nk), bool):
            declared_n = int(block[nk])
            break

    findings = check_seed_completeness(values, seed_ids, declared_n, min_seeds, location)
    clean_vals = [float(v) for v in values if is_finite_num(v)]
    if not clean_vals:
        return None, findings

    recomp = compute_sample_summary(clean_vals, alpha=alpha, with_bootstrap=(len(clean_vals) >= 2))
    discrepancies: list[dict[str, Any]] = []

    def _check_scalar(label: str, reported: Any, expected: float | None, severity: str = "HIGH") -> None:
        if expected is None or reported is None:
            return
        if not is_finite_num(reported):
            msg = f"Reported {label}={reported!r} is non-finite"
            discrepancies.append({"field": label, "reported": reported, "recomputed": expected, "issue": "nonfinite"})
            findings.append(make_finding("CRITICAL", "REPORTED_NONFINITE", msg, location))
            return
        rep_f = float(reported)
        if not _approx_equal(rep_f, expected, rel_tol=rel_tol, abs_tol=abs_tol):
            diff = rep_f - expected
            discrepancies.append(
                {
                    "field": label,
                    "reported": rep_f,
                    "recomputed": expected,
                    "abs_diff": abs(diff),
                    "rel_diff": abs(diff) / max(1e-300, abs(expected)),
                }
            )
            findings.append(
                make_finding(
                    severity,
                    "CLAIM_RAW_DISCREPANCY",
                    f"Reported {label}={_fmt_num(rep_f)} != recomputed {_fmt_num(expected)} (abs_diff={abs(diff):.3e})",
                    location,
                    {"field": label, "reported": rep_f, "recomputed": expected, "abs_diff": abs(diff)},
                )
            )

    # Check scalar descriptive stats
    reported_map = block.get("reported") if isinstance(block.get("reported"), dict) else block
    _check_scalar("mean", reported_map.get("mean"), recomp["mean"])
    _check_scalar("min", reported_map.get("min"), recomp["min"])
    _check_scalar("max", reported_map.get("max"), recomp["max"])
    _check_scalar("p50", reported_map.get("p50", reported_map.get("median")), recomp["p50"])
    _check_scalar("p95", reported_map.get("p95"), recomp["p95"])
    _check_scalar("iqr", reported_map.get("iqr"), recomp["iqr"])

    # Special ddof=0 vs ddof=1 trap check for reported std
    rep_std = reported_map.get("std", reported_map.get("sample_std"))
    if is_finite_num(rep_std) and recomp["std_ddof1"] is not None:
        rep_std_f = float(rep_std)
        if not _approx_equal(rep_std_f, recomp["std_ddof1"], rel_tol=rel_tol, abs_tol=abs_tol):
            matches_ddof0 = _approx_equal(rep_std_f, recomp["std_ddof0"], rel_tol=1e-4, abs_tol=1e-6)
            if matches_ddof0:
                discrepancies.append(
                    {
                        "field": "std",
                        "reported": rep_std_f,
                        "recomputed_ddof1": recomp["std_ddof1"],
                        "recomputed_ddof0": recomp["std_ddof0"],
                        "issue": "ddof0_instead_of_ddof1",
                    }
                )
                findings.append(
                    make_finding(
                        "HIGH",
                        "DDOF0_INSTEAD_OF_DDOF1",
                        f"Reported std={_fmt_num(rep_std_f)} matches population std (ddof=0)={_fmt_num(recomp['std_ddof0'])}, "
                        f"NOT unbiased sample std (ddof=1)={_fmt_num(recomp['std_ddof1'])}",
                        location,
                        {
                            "reported": rep_std_f,
                            "std_ddof0": recomp["std_ddof0"],
                            "std_ddof1": recomp["std_ddof1"],
                        },
                    )
                )
            else:
                _check_scalar("std", rep_std_f, recomp["std_ddof1"])

    # Check 95% Student-t CI
    if recomp["t_ci_95"] is not None:
        ci_lo_rep = reported_map.get("ci_lo", reported_map.get("ci95_lo", reported_map.get("t_ci_lo")))
        ci_hi_rep = reported_map.get("ci_hi", reported_map.get("ci95_hi", reported_map.get("t_ci_hi")))
        pair = _parse_ci_pair(reported_map.get("ci_95", reported_map.get("t_ci_95")))
        if pair is not None:
            ci_lo_rep = pair[0] if ci_lo_rep is None else ci_lo_rep
            ci_hi_rep = pair[1] if ci_hi_rep is None else ci_hi_rep
        _check_scalar("ci_lo", ci_lo_rep, recomp["t_ci_95"][0])
        _check_scalar("ci_hi", ci_hi_rep, recomp["t_ci_95"][1])

    # Optional paired/two-sample/one-sample hypothesis test verification
    test_result: dict[str, Any] | None = None
    baseline_arr = _extract_numeric_list(block.get("baseline_values", block.get("baseline_per_seed")))
    if baseline_arr is not None and len(clean_vals) >= 2 and len(baseline_arr) >= 2:
        paired_flag = bool(block.get("paired", len(clean_vals) == len(baseline_arr)))
        if paired_flag and len(clean_vals) == len(baseline_arr):
            ttest = paired_t_test(clean_vals, baseline_arr, alpha=alpha)
            ptest = paired_permutation_test(clean_vals, baseline_arr)
            test_result = {"type": "paired", "t_test": ttest, "permutation_test": ptest}
        else:
            ttest = welch_t_test(clean_vals, baseline_arr, alpha=alpha)
            ptest = two_sample_permutation_test(clean_vals, baseline_arr)
            test_result = {"type": "welch", "t_test": ttest, "permutation_test": ptest}
        rep_p = reported_map.get("p_value", reported_map.get("pval"))
        if rep_p is not None:
            _check_scalar("p_value", rep_p, ttest["p_value"])
    elif "p_value" in reported_map or "pval" in reported_map:
        if len(clean_vals) >= 2 and "null_mean" in block and is_finite_num(block["null_mean"]):
            ttest = one_sample_t_test(clean_vals, popmean=float(block["null_mean"]), alpha=alpha)
            test_result = {"type": "one_sample", "t_test": ttest}
            _check_scalar("p_value", reported_map.get("p_value", reported_map.get("pval")), ttest["p_value"])

    # Speedup & OOD ratio checks if present in same block
    t_base = block.get("t_base", block.get("baseline_time"))
    t_ours = block.get("t_ours", block.get("ours_time"))
    if is_finite_num(t_base) and is_finite_num(t_ours):
        sp_rep = audit_speedup_ratio(
            float(t_base), float(t_ours), reported_map.get("speedup"), location, rel_tol=rel_tol, abs_tol=abs_tol
        )
        findings.extend(sp_rep["findings"])

    id_m = block.get("id_metric")
    ood_m = block.get("ood_metric")
    if is_finite_num(id_m) and is_finite_num(ood_m):
        ood_rep = audit_ood_ratio(
            float(id_m), float(ood_m), reported_map.get("ood_ratio"), location, rel_tol=rel_tol, abs_tol=abs_tol
        )
        findings.extend(ood_rep["findings"])

    record = {
        "location": location,
        "value_key": val_key,
        "recomputed": recomp,
        "hypothesis_test": test_result,
        "discrepancies": discrepancies,
        "crosscheck": optional_library_crosscheck(clean_vals),
    }
    return record, findings


# ==============================================================================
# 4. Physics / Dynamics & Hardware Benchmark Audits
# ==============================================================================


def audit_conservation_drift(
    values: list[float],
    max_allowed_drift: float,
    reference: float | None = None,
    location: str = "",
) -> dict[str, Any]:
    """Verify conservation / norm drift stays strictly within declared bound."""
    findings: list[dict[str, Any]] = []
    if not values:
        findings.append(make_finding("HIGH", "EMPTY_DRIFT_ARRAY", "Empty conservation/drift series", location))
        return {"passed": False, "max_abs_drift": None, "findings": findings}
    if any(not is_finite_num(v) for v in values):
        findings.append(make_finding("CRITICAL", "NONFINITE_DRIFT", "Non-finite value in drift series", location))
        return {"passed": False, "max_abs_drift": float("inf"), "findings": findings}
    if reference is not None:
        drifts = [abs(v - reference) for v in values]
    else:
        drifts = [abs(v) for v in values]
    max_drift = max(drifts)
    passed = max_drift <= max_allowed_drift
    if not passed:
        findings.append(
            make_finding(
                "CRITICAL",
                "CONSERVATION_DRIFT_VIOLATION",
                f"max_abs_drift={max_drift:.3e} exceeds bound {max_allowed_drift:.3e}",
                location,
                {"max_abs_drift": max_drift, "bound": max_allowed_drift},
            )
        )
    return {"passed": passed, "max_abs_drift": max_drift, "bound": max_allowed_drift, "findings": findings}


def audit_lyapunov_descent(
    energies: list[float],
    tol: float = DEFAULT_LYAPUNOV_TOL,
    location: str = "",
) -> dict[str, Any]:
    """Verify monotonic Lyapunov / free-energy descent: E[t+1] <= E[t] + tol."""
    findings: list[dict[str, Any]] = []
    if len(energies) < 2:
        findings.append(make_finding("HIGH", "SHORT_LYAPUNOV_SERIES", "Need >= 2 energy points", location))
        return {"passed": False, "violations": [], "max_increase": None, "findings": findings}
    if any(not is_finite_num(e) for e in energies):
        findings.append(make_finding("CRITICAL", "NONFINITE_ENERGY", "Non-finite value in energy trace", location))
        return {"passed": False, "violations": [], "max_increase": float("inf"), "findings": findings}

    violations: list[dict[str, Any]] = []
    max_increase = 0.0
    for t in range(len(energies) - 1):
        delta = energies[t + 1] - energies[t]
        if delta > max_increase:
            max_increase = delta
        if delta > tol:
            violations.append({"step": t, "e_t": energies[t], "e_next": energies[t + 1], "delta": delta})

    passed = len(violations) == 0
    if not passed:
        worst = max(violations, key=lambda v: v["delta"])
        findings.append(
            make_finding(
                "HIGH",
                "LYAPUNOV_DESCENT_VIOLATION",
                f"{len(violations)} non-monotonic step(s); worst delta={worst['delta']:.3e} at step {worst['step']} (tol={tol:.3e})",
                location,
                {"violation_count": len(violations), "worst": worst, "tol": tol},
            )
        )
    return {
        "passed": passed,
        "n_steps": len(energies) - 1,
        "violation_count": len(violations),
        "violations": violations[:20],
        "max_increase": max_increase,
        "tol": tol,
        "findings": findings,
    }


def audit_numerical_parity(
    ref_or_diff: list[float] | float,
    cand: list[float] | None = None,
    max_abs_tol: float = DEFAULT_PARITY_TOL,
    location: str = "",
) -> dict[str, Any]:
    """Verify C/CUDA vs PyTorch numerical parity: max_abs_diff < max_abs_tol."""
    findings: list[dict[str, Any]] = []
    if cand is None:
        if is_real_num(ref_or_diff):
            max_diff = abs(float(ref_or_diff))
        elif isinstance(ref_or_diff, list) and ref_or_diff:
            if any(not is_finite_num(x) for x in ref_or_diff):
                findings.append(make_finding("CRITICAL", "NONFINITE_PARITY", "Non-finite parity diff", location))
                return {"passed": False, "max_abs_diff": float("inf"), "tol": max_abs_tol, "findings": findings}
            max_diff = max(abs(float(x)) for x in ref_or_diff)
        else:
            findings.append(make_finding("HIGH", "EMPTY_PARITY", "Empty parity data", location))
            return {"passed": False, "max_abs_diff": None, "tol": max_abs_tol, "findings": findings}
    else:
        if not isinstance(ref_or_diff, list) or len(ref_or_diff) != len(cand) or not cand:
            findings.append(make_finding("HIGH", "PARITY_SHAPE_MISMATCH", "Parity array length mismatch", location))
            return {"passed": False, "max_abs_diff": None, "tol": max_abs_tol, "findings": findings}
        if any(not is_finite_num(a) or not is_finite_num(b) for a, b in zip(ref_or_diff, cand)):
            findings.append(make_finding("CRITICAL", "NONFINITE_PARITY", "Non-finite element in parity arrays", location))
            return {"passed": False, "max_abs_diff": float("inf"), "tol": max_abs_tol, "findings": findings}
        max_diff = max(abs(float(a) - float(b)) for a, b in zip(ref_or_diff, cand))

    passed = math.isfinite(max_diff) and max_diff < max_abs_tol
    if not passed:
        findings.append(
            make_finding(
                "CRITICAL",
                "PARITY_VIOLATION",
                f"C/CUDA vs PyTorch max_abs_diff={max_diff:.3e} >= tol={max_abs_tol:.3e}",
                location,
                {"max_abs_diff": max_diff, "tol": max_abs_tol},
            )
        )
    return {"passed": passed, "max_abs_diff": max_diff, "tol": max_abs_tol, "findings": findings}


def audit_speedup_ratio(
    t_base: float,
    t_ours: float,
    reported_speedup: float | None = None,
    location: str = "",
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    if not (is_finite_num(t_base) and is_finite_num(t_ours)) or t_base <= 0.0 or t_ours <= 0.0:
        findings.append(
            make_finding(
                "CRITICAL",
                "INVALID_TIMING",
                f"Invalid timing pair t_base={t_base}, t_ours={t_ours} (must be finite and > 0)",
                location,
            )
        )
        return {"speedup": None, "passed": False, "findings": findings}
    speedup = t_base / t_ours
    passed = True
    if reported_speedup is not None:
        if not is_finite_num(reported_speedup) or not _approx_equal(
            float(reported_speedup), speedup, rel_tol=rel_tol, abs_tol=abs_tol
        ):
            passed = False
            findings.append(
                make_finding(
                    "HIGH",
                    "SPEEDUP_DISCREPANCY",
                    f"Reported speedup={reported_speedup} != recomputed t_base/t_ours={_fmt_num(speedup)}",
                    location,
                    {"reported": reported_speedup, "recomputed": speedup, "t_base": t_base, "t_ours": t_ours},
                )
            )
    return {"speedup": speedup, "passed": passed, "findings": findings}


def audit_ood_ratio(
    id_metric: float,
    ood_metric: float,
    reported_ratio: float | None = None,
    location: str = "",
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    if not (is_finite_num(id_metric) and is_finite_num(ood_metric)) or id_metric == 0.0:
        findings.append(
            make_finding(
                "CRITICAL",
                "INVALID_OOD_METRIC",
                f"Invalid OOD ratio inputs id_metric={id_metric}, ood_metric={ood_metric}",
                location,
            )
        )
        return {"ood_ratio": None, "passed": False, "findings": findings}
    ratio = ood_metric / id_metric
    passed = True
    if reported_ratio is not None:
        if not is_finite_num(reported_ratio) or not _approx_equal(
            float(reported_ratio), ratio, rel_tol=rel_tol, abs_tol=abs_tol
        ):
            passed = False
            findings.append(
                make_finding(
                    "HIGH",
                    "OOD_RATIO_DISCREPANCY",
                    f"Reported ood_ratio={reported_ratio} != recomputed ood/id={_fmt_num(ratio)}",
                    location,
                    {"reported": reported_ratio, "recomputed": ratio, "id_metric": id_metric, "ood_metric": ood_metric},
                )
            )
    return {"ood_ratio": ratio, "passed": passed, "findings": findings}


def compute_crossover_b_star(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute speedup ratios (t_base / t_ours) across batch sizes and locate exact
    and log-log interpolated hardware crossover batch size B* where ratio == 1.0.
    """
    parsed: list[tuple[float, float, float, float]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        _, b = _find_first_key(row, ("batch_size", "B", "b", "batch"))
        _, tb = _find_first_key(row, ("t_base", "base_time", "t_gpu", "gpu_us", "base_us", "t_pytorch"))
        _, to = _find_first_key(row, ("t_ours", "ours_time", "t_cpu", "cpu_us", "ours_us", "t_kernel"))
        if is_finite_num(b) and is_finite_num(tb) and is_finite_num(to):
            bf, tbf, tof = float(b), float(tb), float(to)
            if bf > 0.0 and tbf > 0.0 and tof > 0.0:
                parsed.append((bf, tbf, tof, tbf / tof))
    if not parsed:
        return {"rows": [], "exact_b_star": None, "log_interpolated_b_star": None, "crossings": [], "regime": "empty"}

    parsed.sort(key=lambda t: t[0])
    out_rows = [
        {"batch_size": b, "t_base": tb, "t_ours": to, "speedup": r, "log2_speedup": math.log2(r)}
        for b, tb, to, r in parsed
    ]
    exact_hits = [b for b, _, _, r in parsed if abs(r - 1.0) <= 1e-12]
    crossings: list[dict[str, Any]] = []
    for i in range(len(parsed) - 1):
        b0, _, _, r0 = parsed[i]
        b1, _, _, r1 = parsed[i + 1]
        if b1 <= b0:
            continue
        lr0, lr1 = math.log2(r0), math.log2(r1)
        if lr0 == 0.0:
            crossings.append({"b_lo": b0, "b_hi": b0, "b_star_log_log": b0, "direction": "exact"})
        elif (lr0 < 0.0 < lr1) or (lr0 > 0.0 > lr1):
            frac = (0.0 - lr0) / (lr1 - lr0)
            log2_b_star = math.log2(b0) + frac * (math.log2(b1) - math.log2(b0))
            b_star = 2.0 ** log2_b_star
            # Also report linear-ratio interpolation in log2(B) space for transparency
            frac_lin = (1.0 - r0) / (r1 - r0)
            b_star_linlog = 2.0 ** (math.log2(b0) + frac_lin * (math.log2(b1) - math.log2(b0)))
            crossings.append(
                {
                    "b_lo": b0,
                    "b_hi": b1,
                    "r_lo": r0,
                    "r_hi": r1,
                    "b_star_log_log": b_star,
                    "b_star_lin_logb": b_star_linlog,
                    "direction": "ours_becomes_faster" if lr1 > lr0 else "base_becomes_faster",
                }
            )
    if exact_hits:
        regime = "exact_crossover"
        primary_b_star = exact_hits[0]
    elif crossings:
        regime = "interpolated_crossover"
        primary_b_star = crossings[0]["b_star_log_log"]
    elif all(r > 1.0 for _, _, _, r in parsed):
        regime = "ours_always_faster"
        primary_b_star = None
    else:
        regime = "base_always_faster"
        primary_b_star = None

    return {
        "rows": out_rows,
        "exact_b_star": exact_hits[0] if exact_hits else None,
        "log_interpolated_b_star": primary_b_star,
        "crossings": crossings,
        "regime": regime,
    }


def _walk_json_audits(
    obj: Any,
    jpath: str,
    file_loc: str,
    min_seeds: int,
    rel_tol: float,
    abs_tol: float,
    out_stats: list[dict[str, Any]],
    out_physics: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> None:
    loc = f"{file_loc}:{jpath}"
    if isinstance(obj, dict):
        # Raw per-seed statistical block
        stat_rec, stat_findings = audit_reported_vs_raw_block(
            obj, loc, min_seeds=min_seeds, rel_tol=rel_tol, abs_tol=abs_tol
        )
        if stat_rec is not None:
            out_stats.append(stat_rec)
        findings.extend(stat_findings)

        # Conservation / norm drift block
        drift_arr = _extract_numeric_list(obj.get("norm_drift", obj.get("conservation_drift", obj.get("drift_series"))))
        bound = obj.get("max_abs_drift_bound", obj.get("max_allowed_drift", obj.get("drift_bound")))
        if drift_arr is not None and is_finite_num(bound):
            ref = float(obj["reference"]) if is_finite_num(obj.get("reference")) else None
            res = audit_conservation_drift(drift_arr, float(bound), reference=ref, location=loc)
            out_physics.append({"check": "conservation_drift", "location": loc, **res})
            findings.extend(res["findings"])

        # Lyapunov / free-energy trace
        energy_arr = _extract_numeric_list(
            obj.get("free_energy", obj.get("lyapunov_trace", obj.get("energy_trace", obj.get("energies"))))
        )
        if energy_arr is not None and len(energy_arr) >= 2:
            tol = float(obj["lyapunov_tol"]) if is_finite_num(obj.get("lyapunov_tol")) else DEFAULT_LYAPUNOV_TOL
            res = audit_lyapunov_descent(energy_arr, tol=tol, location=loc)
            out_physics.append({"check": "lyapunov_descent", "location": loc, **res})
            findings.extend(res["findings"])

        # Numerical parity (C/CUDA vs PyTorch)
        if "parity_max_abs_diff" in obj or ("max_abs_diff" in obj and ("parity_tol" in obj or "parity" in jpath.lower())):
            diff_val = obj.get("parity_max_abs_diff", obj.get("max_abs_diff"))
            ptol = float(obj["parity_tol"]) if is_finite_num(obj.get("parity_tol")) else DEFAULT_PARITY_TOL
            res = audit_numerical_parity(diff_val, max_abs_tol=ptol, location=loc)
            out_physics.append({"check": "numerical_parity", "location": loc, **res})
            findings.extend(res["findings"])

        # Hardware crossover table
        for ck in ("crossover_rows", "crossover", "batch_scaling"):
            val = obj.get(ck)
            if isinstance(val, list) and val and all(isinstance(r, dict) for r in val):
                cres = compute_crossover_b_star(val)
                if cres["rows"]:
                    out_physics.append({"check": "hardware_crossover", "location": f"{loc}.{ck}", **cres})
                    rep_bs = obj.get("reported_b_star", obj.get("b_star"))
                    calc_bs = cres["log_interpolated_b_star"]
                    if is_finite_num(rep_bs) and calc_bs is not None:
                        if not _approx_equal(float(rep_bs), calc_bs, rel_tol=1e-2, abs_tol=abs_tol):
                            findings.append(
                                make_finding(
                                    "HIGH",
                                    "CROSSOVER_B_STAR_MISMATCH",
                                    f"Reported B*={rep_bs} differs from log-interpolated B*={_fmt_num(calc_bs)}",
                                    f"{loc}.{ck}",
                                    {"reported": rep_bs, "recomputed": calc_bs},
                                )
                            )

        # Proportion / binomial CI check (e.g. QEC logical error rate / win rate)
        if (
            isinstance(obj.get("k"), int)
            and not isinstance(obj.get("k"), bool)
            and isinstance(obj.get("n_trials"), int)
            and not isinstance(obj.get("n_trials"), bool)
            and obj["n_trials"] > 0
        ):
            k_val, n_val = int(obj["k"]), int(obj["n_trials"])
            if 0 <= k_val <= n_val:
                wlo, whi = wilson_ci(k_val, n_val)
                cp_lo, cp_hi = clopper_pearson_ci(k_val, n_val)
                p0 = float(obj["p0"]) if is_finite_num(obj.get("p0")) else 0.5
                bp = exact_binomial_test(k_val, n_val, p0=p0)
                out_stats.append(
                    {
                        "location": loc,
                        "kind": "binomial_proportion",
                        "k": k_val,
                        "n": n_val,
                        "p_hat": k_val / n_val,
                        "wilson_ci_95": [wlo, whi],
                        "clopper_pearson_ci_95": [cp_lo, cp_hi],
                        "exact_binomial_p": bp,
                        "p0": p0,
                    }
                )

        for k, v in obj.items():
            _walk_json_audits(v, f"{jpath}.{k}", file_loc, min_seeds, rel_tol, abs_tol, out_stats, out_physics, findings)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_json_audits(item, f"{jpath}[{i}]", file_loc, min_seeds, rel_tol, abs_tol, out_stats, out_physics, findings)


# ==============================================================================
# 5. ELF / Mach-O Binary & Section Byte Forensics
# ==============================================================================


def parse_size_output(text: str) -> dict[str, int]:
    """Parse SysV `size -A` (ELF), macOS `size -m` (Mach-O), and key=val dumps."""
    sections: dict[str, int] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # SysV `size -A`: .rodata.weights548   548   4096
        m_elf = re.match(r"^(\.[A-Za-z0-9_.\-]+|__[A-Za-z0-9_.\-]+)\s+(\d+)\s+(?:0x[0-9a-fA-F]+|\d+)", s)
        if m_elf:
            sec, sz = m_elf.group(1), int(m_elf.group(2))
            sections[sec] = max(sections.get(sec, 0), sz)
            continue
        # macOS `size -m`: Section __const: 548 (addr ...)
        m_mac = re.match(r"^Section\s+([A-Za-z0-9_.\-]+):\s+(\d+)", s)
        if m_mac:
            sec, sz = m_mac.group(1), int(m_mac.group(2))
            sections[sec] = max(sections.get(sec, 0), sz)
            continue
        # Generic `.rodata.weights = 548`
        m_gen = re.match(r"^(\.[A-Za-z0-9_.\-]+|__[A-Za-z0-9_.\-]+)\s*[:=]\s*(\d+)$", s)
        if m_gen:
            sec, sz = m_gen.group(1), int(m_gen.group(2))
            sections[sec] = max(sections.get(sec, 0), sz)
    return sections


def parse_objdump_h_output(text: str) -> dict[str, int]:
    """Parse `objdump -h` section table (ELF and Mach-O, hex Size column)."""
    sections: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*\d+\s+(\S+)\s+([0-9a-fA-F]{1,16})\s+[0-9a-fA-F]{4,16}", line)
        if m:
            sec, sz_hex = m.group(1), m.group(2)
            # Filter false header matches where col2 isn't hex
            sz = int(sz_hex, 16)
            sections[sec] = max(sections.get(sec, 0), sz)
    return sections


def parse_readelf_s_output(text: str) -> dict[str, int]:
    """Parse `readelf -S` / `readelf -SW` section header table (hex Size column)."""
    sections: dict[str, int] = {}
    for line in text.splitlines():
        # [ 1] .text             PROGBITS         0000000000001040  00001040
        #      0000000000001480  0000000000000000  AX       0     0     16
        # Or wide (-SW) single-line:
        # [14] .rodata.weights   PROGBITS  0000000000003000 003000 000224 00   A  0   0  8
        m_wide = re.match(
            r"^\s*\[\s*\d+\]\s+(\S+)\s+[A-Z0-9_]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s",
            line,
        )
        if m_wide:
            sec = m_wide.group(1)
            if sec and sec != "NULL":
                sz = int(m_wide.group(2), 16)
                sections[sec] = max(sections.get(sec, 0), sz)
    # Multi-line standard `readelf -S` fallback
    lines = text.splitlines()
    for i in range(len(lines) - 1):
        m_hdr = re.match(r"^\s*\[\s*\d+\]\s+(\S+)\s+[A-Z0-9_]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s*$", lines[i])
        if m_hdr:
            m_sz = re.match(r"^\s*([0-9a-fA-F]{4,16})\s+[0-9a-fA-F]{4,16}", lines[i + 1])
            if m_sz:
                sec = m_hdr.group(1)
                if sec != "NULL":
                    sections[sec] = max(sections.get(sec, 0), int(m_sz.group(1), 16))
    return sections


def parse_nm_output(text: str) -> dict[str, dict[str, Any]]:
    """Parse `nm -S` (explicit hex size) or `nm -n` (address delta fallback)."""
    syms: dict[str, dict[str, Any]] = {}
    addr_list: list[tuple[int, str, str]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        m_s = re.match(r"^([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([A-Za-z])\s+(\S+)$", s)
        if m_s:
            syms[m_s.group(4)] = {
                "addr": int(m_s.group(1), 16),
                "size": int(m_s.group(2), 16),
                "type": m_s.group(3),
                "source": "nm_-S",
            }
            continue
        m_n = re.match(r"^([0-9a-fA-F]+)\s+([A-Za-z])\s+(\S+)$", s)
        if m_n:
            addr_list.append((int(m_n.group(1), 16), m_n.group(2), m_n.group(3)))
    if addr_list:
        addr_list.sort(key=lambda t: t[0])
        for i, (addr, stype, name) in enumerate(addr_list):
            est: int | None = None
            if i + 1 < len(addr_list) and addr_list[i + 1][1].lower() == stype.lower():
                delta = addr_list[i + 1][0] - addr
                if 0 < delta < 100_000_000:
                    est = delta
            if name not in syms:
                syms[name] = {"addr": addr, "size": est, "type": stype, "source": "addr_delta"}
    return syms


def parse_ls_la_output(text: str) -> dict[str, int]:
    """Parse `ls -la` file byte sizes (regular files only)."""
    files: dict[str, int] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("-"):
            continue
        m = re.match(r"^-[rwxstST\-@+]+\s+\d+\s+\S+\s+\S+\s+(\d+)\s+.+\s+(\S+)$", s)
        if m:
            files[m.group(2)] = int(m.group(1))
    return files


def detect_binary_format(path: Path) -> str | None:
    """Detect ELF or Mach-O binary format via magic bytes."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
    except OSError:
        return None
    if magic == b"\x7fELF":
        return "ELF"
    if magic in (
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    ):
        return "Mach-O"
    return None


def _run_tool(cmd: list[str], timeout: float = 15.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def evaluate_section_budget(
    sections: dict[str, int],
    symbols: dict[str, dict[str, Any]],
    location: str,
    large_buffer_bytes: int = DEFAULT_LARGE_BUFFER_BYTES,
    weight_budget_bytes: int | None = None,
    declared_buffers: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize key sections and flag undeclared >64KB buffers or weight budget violations."""
    findings: list[dict[str, Any]] = []
    declared = declared_buffers or set()

    def _sum_matching(preds: Callable[[str], bool]) -> int:
        return sum(sz for name, sz in sections.items() if preds(name))

    text_bytes = _sum_matching(lambda n: n in (".text", "__text") or n.startswith(".text."))
    rodata_bytes = _sum_matching(
        lambda n: n in (".rodata", "__const", "__cstring") or (n.startswith(".rodata.") and "weight" not in n.lower())
    )
    weight_sections = {n: sz for n, sz in sections.items() if "weight" in n.lower()}
    weight_bytes = sum(weight_sections.values())
    data_bytes = _sum_matching(lambda n: n in (".data", "__data") or n.startswith(".data."))
    bss_bytes = _sum_matching(lambda n: n in (".bss", "__bss", "__common") or n.startswith(".bss."))

    # Flag undeclared large buffers in .data / .bss / __common sections
    large_sections: list[dict[str, Any]] = []
    for name, sz in sections.items():
        if sz > large_buffer_bytes and name not in declared:
            nl = name.lower()
            if any(tok in nl for tok in (".bss", ".data", "__bss", "__data", "__common", "rodata")):
                large_sections.append({"section": name, "bytes": sz})
                findings.append(
                    make_finding(
                        "HIGH",
                        "LARGE_SECTION_BUFFER",
                        f"Section {name} is {sz:,} B (> {large_buffer_bytes:,} B threshold)",
                        location,
                        {"section": name, "bytes": sz, "threshold": large_buffer_bytes},
                    )
                )

    # Flag undeclared large symbols from nm
    large_symbols: list[dict[str, Any]] = []
    for sym, info in symbols.items():
        sz = info.get("size")
        stype = str(info.get("type", ""))
        if sz is not None and sz > large_buffer_bytes and sym not in declared:
            if stype in ("B", "b", "D", "d", "R", "r", "C", "S", "s"):
                large_symbols.append({"symbol": sym, "bytes": sz, "type": stype})
                findings.append(
                    make_finding(
                        "HIGH",
                        "LARGE_SYMBOL_BUFFER",
                        f"Undeclared large symbol {sym} (type={stype}) is {sz:,} B (> {large_buffer_bytes:,} B)",
                        location,
                        {"symbol": sym, "bytes": sz, "type": stype, "threshold": large_buffer_bytes},
                    )
                )

    if weight_budget_bytes is not None and weight_bytes > weight_budget_bytes:
        findings.append(
            make_finding(
                "CRITICAL",
                "WEIGHT_BUDGET_VIOLATION",
                f"Weight section bytes {weight_bytes:,} B exceed budget {weight_budget_bytes:,} B",
                location,
                {"weight_bytes": weight_bytes, "budget_bytes": weight_budget_bytes, "sections": weight_sections},
            )
        )

    return {
        "location": location,
        "text_bytes": text_bytes,
        "rodata_bytes": rodata_bytes,
        "weight_bytes": weight_bytes,
        "weight_sections": weight_sections,
        "data_bytes": data_bytes,
        "bss_bytes": bss_bytes,
        "large_sections": large_sections,
        "large_symbols": large_symbols,
        "sections": sections,
        "findings": findings,
    }


def audit_binary_dir(
    binary_dir: Path,
    large_buffer_bytes: int = DEFAULT_LARGE_BUFFER_BYTES,
    weight_budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Scan binary_dir for ELF/Mach-O artifacts and size/objdump/readelf/nm/ls dumps."""
    findings: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    ls_file_sizes: dict[str, int] = {}

    if not binary_dir.exists():
        findings.append(make_finding("INFO", "BINARY_DIR_MISSING", f"Binary dir does not exist: {binary_dir}", str(binary_dir)))
        return {"binary_dir": str(binary_dir), "artifacts": [], "ls_file_sizes": {}, "findings": findings}

    for path in sorted(p for p in binary_dir.rglob("*") if p.is_file()):
        rel = str(path.relative_to(binary_dir))
        fmt = detect_binary_format(path)
        if fmt is not None:
            file_bytes = path.stat().st_size
            file_sha = sha256_file(path)
            sections: dict[str, int] = {}
            symbols: dict[str, dict[str, Any]] = {}
            tools_used: list[str] = []

            if fmt == "ELF":
                out = _run_tool(["size", "-A", str(path)])
                if out:
                    tools_used.append("size -A")
                    for k, v in parse_size_output(out).items():
                        sections[k] = max(sections.get(k, 0), v)
                out = _run_tool(["readelf", "-SW", str(path)]) or _run_tool(["readelf", "-S", str(path)])
                if out:
                    tools_used.append("readelf -S")
                    for k, v in parse_readelf_s_output(out).items():
                        sections[k] = max(sections.get(k, 0), v)
                out = _run_tool(["nm", "-S", str(path)]) or _run_tool(["nm", "-n", str(path)])
                if out:
                    tools_used.append("nm")
                    symbols.update(parse_nm_output(out))
            else:
                out = _run_tool(["size", "-m", str(path)])
                if out:
                    tools_used.append("size -m")
                    for k, v in parse_size_output(out).items():
                        sections[k] = max(sections.get(k, 0), v)
                out = _run_tool(["objdump", "-h", str(path)])
                if out:
                    tools_used.append("objdump -h")
                    for k, v in parse_objdump_h_output(out).items():
                        sections[k] = max(sections.get(k, 0), v)
                out = _run_tool(["nm", "-n", str(path)])
                if out:
                    tools_used.append("nm -n")
                    symbols.update(parse_nm_output(out))

            ev = evaluate_section_budget(
                sections, symbols, rel, large_buffer_bytes=large_buffer_bytes, weight_budget_bytes=weight_budget_bytes
            )
            ev.update({"kind": "compiled_binary", "format": fmt, "file_bytes": file_bytes, "sha256": file_sha, "tools_used": tools_used})
            artifacts.append(ev)
            findings.extend(ev["findings"])
            continue

        # Parse text dump logs
        if path.suffix.lower() in {".txt", ".log", ".dump", ".out", ".size", ".nm"}:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            sections = {}
            symbols = {}
            parsers_hit: list[str] = []
            s_out = parse_size_output(text)
            if s_out:
                parsers_hit.append("size")
                for k, v in s_out.items():
                    sections[k] = max(sections.get(k, 0), v)
            o_out = parse_objdump_h_output(text)
            if o_out:
                parsers_hit.append("objdump -h")
                for k, v in o_out.items():
                    sections[k] = max(sections.get(k, 0), v)
            r_out = parse_readelf_s_output(text)
            if r_out:
                parsers_hit.append("readelf -S")
                for k, v in r_out.items():
                    sections[k] = max(sections.get(k, 0), v)
            n_out = parse_nm_output(text)
            if n_out:
                parsers_hit.append("nm")
                symbols.update(n_out)
            l_out = parse_ls_la_output(text)
            if l_out:
                parsers_hit.append("ls -la")
                ls_file_sizes.update(l_out)
            if sections or symbols:
                ev = evaluate_section_budget(
                    sections, symbols, rel, large_buffer_bytes=large_buffer_bytes, weight_budget_bytes=weight_budget_bytes
                )
                ev.update({"kind": "text_dump", "parsers": parsers_hit, "sha256": sha256_file(path)})
                artifacts.append(ev)
                findings.extend(ev["findings"])

    return {"binary_dir": str(binary_dir), "artifacts": artifacts, "ls_file_sizes": ls_file_sizes, "findings": findings}


# ==============================================================================
# 6. Summary JSON Reconciliation & Orchestration
# ==============================================================================


def _index_stats_by_name(stats_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for rec in stats_records:
        loc = rec.get("location", "")
        if "recomputed" not in rec:
            continue
        # Index by full location and trailing segment after last dot
        idx[loc] = rec
        if ":" in loc:
            jpath = loc.split(":", 1)[1]
            idx[jpath] = rec
            leaf = jpath.rsplit(".", 1)[-1].lstrip("$")
            if leaf:
                idx.setdefault(leaf, rec)
    return idx


def reconcile_summary_json(
    summary_path: Path,
    stats_records: list[dict[str, Any]],
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> list[dict[str, Any]]:
    """Cross-check claims inside --summary-json against raw-recomputed statistics."""
    findings: list[dict[str, Any]] = []
    data, load_findings = load_json_strict(summary_path)
    findings.extend(load_findings)
    if data is None:
        return findings

    idx = _index_stats_by_name(stats_records)
    claims = data.get("claims", data) if isinstance(data, dict) else data
    if isinstance(claims, dict):
        items = list(claims.items())
    elif isinstance(claims, list):
        items = [(str(c.get("name", c.get("metric", f"[{i}]"))), c) for i, c in enumerate(claims) if isinstance(c, dict)]
    else:
        return findings

    for name, claim in items:
        if not isinstance(claim, dict):
            continue
        ref_key = claim.get("raw_key", name)
        rec = idx.get(str(ref_key))
        if rec is None:
            continue
        recomp = rec["recomputed"]
        loc = f"{summary_path}:{name}"
        for field, r_val in (
            ("mean", recomp["mean"]),
            ("std", recomp["std_ddof1"]),
            ("min", recomp["min"]),
            ("p50", recomp["p50"]),
            ("p95", recomp["p95"]),
            ("max", recomp["max"]),
            ("iqr", recomp["iqr"]),
        ):
            if field in claim and r_val is not None:
                c_val = claim[field]
                if not is_finite_num(c_val):
                    findings.append(make_finding("CRITICAL", "SUMMARY_NONFINITE", f"Summary {field} non-finite", loc))
                elif not _approx_equal(float(c_val), r_val, rel_tol=rel_tol, abs_tol=abs_tol):
                    if field == "std" and _approx_equal(float(c_val), recomp["std_ddof0"], rel_tol=1e-4, abs_tol=1e-6):
                        findings.append(
                            make_finding(
                                "HIGH",
                                "SUMMARY_DDOF0_MISMATCH",
                                f"Summary std={_fmt_num(float(c_val))} matches ddof=0 instead of ddof=1 ({_fmt_num(r_val)})",
                                loc,
                            )
                        )
                    else:
                        findings.append(
                            make_finding(
                                "HIGH",
                                "SUMMARY_RAW_MISMATCH",
                                f"Summary {field}={_fmt_num(float(c_val))} != raw recomputed {_fmt_num(r_val)}",
                                loc,
                                {"field": field, "summary": float(c_val), "raw_recomputed": r_val},
                            )
                        )
        if recomp["t_ci_95"] is not None:
            for ci_key, ci_idx in (("ci_lo", 0), ("ci_hi", 1)):
                if ci_key in claim and is_finite_num(claim[ci_key]):
                    if not _approx_equal(float(claim[ci_key]), recomp["t_ci_95"][ci_idx], rel_tol=rel_tol, abs_tol=abs_tol):
                        findings.append(
                            make_finding(
                                "HIGH",
                                "SUMMARY_CI_MISMATCH",
                                f"Summary {ci_key}={_fmt_num(float(claim[ci_key]))} != raw recomputed {_fmt_num(recomp['t_ci_95'][ci_idx])}",
                                loc,
                            )
                        )
        ht = rec.get("hypothesis_test")
        if "p_value" in claim and ht is not None and "t_test" in ht:
            p_rec = ht["t_test"]["p_value"]
            if is_finite_num(claim["p_value"]) and not _approx_equal(float(claim["p_value"]), p_rec, rel_tol=rel_tol, abs_tol=abs_tol):
                findings.append(
                    make_finding(
                        "HIGH",
                        "SUMMARY_PVAL_MISMATCH",
                        f"Summary p_value={_fmt_num(float(claim['p_value']))} != raw recomputed {_fmt_num(p_rec)}",
                        loc,
                    )
                )
    return findings


def run_audit(
    raw_dir: Path,
    summary_json: Path | None = None,
    binary_dir: Path | None = None,
    min_seeds: int = DEFAULT_MIN_SEEDS,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
    large_buffer_bytes: int = DEFAULT_LARGE_BUFFER_BYTES,
    weight_budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Execute full Round 1 raw-artifact, statistical, physics/HW, and binary audit."""
    findings: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    stats_records: list[dict[str, Any]] = []
    physics_checks: list[dict[str, Any]] = []

    if not raw_dir.exists():
        findings.append(make_finding("HIGH", "RAW_DIR_MISSING", f"Raw directory not found: {raw_dir}", str(raw_dir)))
    else:
        for path in sorted(p for p in raw_dir.rglob("*") if p.is_file()):
            suf = path.suffix.lower()
            if suf not in {".json", ".csv", ".npz"}:
                continue
            rel = str(path.relative_to(raw_dir))
            sha = sha256_file(path)
            size_b = path.stat().st_size
            manifest.append({"file": rel, "ext": suf, "bytes": size_b, "sha256": sha})

            if suf == ".json":
                data, jf = load_json_strict(path)
                findings.extend(jf)
                if data is not None:
                    _walk_json_audits(
                        data, "$", rel, min_seeds, rel_tol, abs_tol, stats_records, physics_checks, findings
                    )
            elif suf == ".csv":
                cdata, cf = load_csv_strict(path)
                findings.extend(cf)
                if cdata is not None:
                    cols = cdata["columns"]
                    seed_col = next((c for c in cols if c.lower() in ("seed", "seed_id", "run_id")), None)
                    sids = cols[seed_col] if seed_col else None
                    for col, nums in cdata["numeric_columns"].items():
                        if col == seed_col:
                            continue
                        s_findings = check_seed_completeness(nums, sids, None, min_seeds, f"{rel}:{col}")
                        findings.extend(s_findings)
                        stats_records.append(
                            {
                                "location": f"{rel}:{col}",
                                "value_key": col,
                                "recomputed": compute_sample_summary(nums, with_bootstrap=(len(nums) >= 2)),
                                "hypothesis_test": None,
                                "discrepancies": [],
                                "crosscheck": optional_library_crosscheck(nums),
                            }
                        )
            elif suf == ".npz":
                ndata, nf = load_npz_strict(path)
                findings.extend(nf)
                if ndata is not None:
                    for name, arr in ndata["arrays"].items():
                        if arr:
                            stats_records.append(
                                {
                                    "location": f"{rel}:{name}",
                                    "value_key": name,
                                    "recomputed": compute_sample_summary(arr, with_bootstrap=(len(arr) >= 2)),
                                    "hypothesis_test": None,
                                    "discrepancies": [],
                                    "crosscheck": optional_library_crosscheck(arr),
                                }
                            )

    if summary_json is not None:
        if summary_json.exists():
            findings.extend(reconcile_summary_json(summary_json, stats_records, rel_tol=rel_tol, abs_tol=abs_tol))
        else:
            findings.append(
                make_finding("HIGH", "SUMMARY_JSON_MISSING", f"Summary JSON not found: {summary_json}", str(summary_json))
            )

    binary_report = None
    if binary_dir is not None:
        binary_report = audit_binary_dir(
            binary_dir,
            large_buffer_bytes=large_buffer_bytes,
            weight_budget_bytes=weight_budget_bytes,
        )
        findings.extend(binary_report["findings"])

    findings.sort(key=lambda f: (SEVERITY_ORDER.get(f["severity"], 99), f["code"], f["location"]))
    sev_counts: dict[str, int] = {k: 0 for k in SEVERITY_ORDER}
    for f in findings:
        sev_counts[f["severity"]] = sev_counts.get(f["severity"], 0) + 1
    blocking = sum(sev_counts[s] for s in FAIL_SEVERITIES)
    verdict = "PASS" if blocking == 0 else "FAIL"

    return sanitize_json(
        {
            "tool": "r1_stats_binary_audit.py",
            "timestamp_utc": _utc_now_iso(),
            "verdict": verdict,
            "config": {
                "raw_dir": str(raw_dir),
                "summary_json": str(summary_json) if summary_json else None,
                "binary_dir": str(binary_dir) if binary_dir else None,
                "min_seeds": min_seeds,
                "rel_tol": rel_tol,
                "abs_tol": abs_tol,
                "large_buffer_bytes": large_buffer_bytes,
                "weight_budget_bytes": weight_budget_bytes,
                "numpy_available": HAS_NUMPY,
                "scipy_available": HAS_SCIPY,
            },
            "severity_counts": sev_counts,
            "blocking_findings_count": blocking,
            "raw_artifact_manifest": manifest,
            "stats_records": stats_records,
            "physics_and_hw_checks": physics_checks,
            "binary_forensics": binary_report,
            "findings": findings,
        }
    )


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Round 1 Statistical, Raw-Artifact & Binary Forensic Audit")
    lines.append("")
    lines.append(f"- **Verdict:** `{report['verdict']}`")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    sc = report["severity_counts"]
    lines.append(
        f"- **Findings:** CRITICAL={sc['CRITICAL']}, HIGH={sc['HIGH']}, "
        f"MEDIUM={sc['MEDIUM']}, LOW={sc['LOW']}, INFO={sc['INFO']}"
    )
    lines.append(f"- **Raw Artifacts Hashed:** {len(report['raw_artifact_manifest'])}")
    lines.append("")

    lines.append("## 1. Raw Artifact SHA-256 Manifest")
    if report["raw_artifact_manifest"]:
        lines.append("| File | Bytes | SHA-256 |")
        lines.append("|---|---:|---|")
        for m in report["raw_artifact_manifest"]:
            lines.append(f"| `{m['file']}` | {m['bytes']:,} | `{m['sha256']}` |")
    else:
        lines.append("_No raw `.json`, `.csv`, or `.npz` artifacts found._")
    lines.append("")

    lines.append("## 2. Recomputed Statistics (from Raw Data Only)")
    desc_rows = [r for r in report["stats_records"] if "recomputed" in r]
    if desc_rows:
        lines.append("| Location | n | Mean | Std (ddof=1) | Std (ddof=0) | p50 | p95 | 95% Student-t CI |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in desc_rows:
            s = r["recomputed"]
            ci = s["t_ci_95"]
            ci_str = f"[{_fmt_num(ci[0])}, {_fmt_num(ci[1])}]" if ci else "N/A"
            lines.append(
                f"| `{r['location']}` | {s['n']} | {_fmt_num(s['mean'])} | "
                f"{_fmt_num(s['std_ddof1'])} | {_fmt_num(s['std_ddof0'])} | "
                f"{_fmt_num(s['p50'])} | {_fmt_num(s['p95'])} | {ci_str} |"
            )
    else:
        lines.append("_No per-seed statistical arrays detected._")
    lines.append("")

    bin_rep = report.get("binary_forensics")
    lines.append("## 3. Binary & Section Byte Forensics")
    if bin_rep and bin_rep["artifacts"]:
        lines.append("| Artifact | Kind | `.text` | `.rodata` | Weights | `.data` | `.bss` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for a in bin_rep["artifacts"]:
            lines.append(
                f"| `{a['location']}` | {a['kind']} | {a['text_bytes']:,} | {a['rodata_bytes']:,} | "
                f"{a['weight_bytes']:,} | {a['data_bytes']:,} | {a['bss_bytes']:,} |"
            )
    else:
        lines.append("_No binary artifacts or dumps audited._")
    lines.append("")

    lines.append("## 4. Findings")
    if report["findings"]:
        lines.append("| Severity | Code | Location | Message |")
        lines.append("|---|---|---|---|")
        for f in report["findings"]:
            msg = str(f["message"]).replace("|", "\\|")
            lines.append(f"| **{f['severity']}** | `{f['code']}` | `{f['location']}` | {msg} |")
    else:
        lines.append("_Zero findings._")
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 7. Comprehensive Self-Test (--self-test)
# ==============================================================================


def run_self_test() -> int:
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}")
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" -- {detail}" if detail else ""))

    # 1. Exact Student-t quantiles against analytical & Simpson-verified values
    t_refs = [
        (1.0, math.tan(0.475 * math.pi)),                        # exact Cauchy closed form
        (2.0, math.sqrt(2.0) * 0.95 / math.sqrt(0.0975)),        # exact df=2 closed form
        (4.0, 2.776445105197775),                                # verified via independent Simpson PDF integration
        (9.0, 2.262157162798183),                                # verified via independent Simpson PDF integration
        (30.0, 2.042272456301277),                               # verified via independent Simpson PDF integration
        (100.0, 1.983971518523555),                              # verified via independent Simpson PDF integration
    ]
    for df, expected in t_refs:
        got = student_t_ppf(0.975, df)
        check(
            f"student_t_ppf(0.975, df={df:g})",
            abs(got - expected) < 1e-11,
            f"got={got:.15f}, expected={expected:.15f}",
        )

    # Fractional df roundtrip + exact analytical df=1, df=2 two-sided p
    t_frac = student_t_ppf(0.995, 7.35)
    p_rt = student_t_cdf(t_frac, 7.35)
    check("student_t fractional df=7.35 roundtrip", abs(p_rt - 0.995) < 1e-12, f"got={p_rt}")
    p_df1 = student_t_two_sided_p(1.0, 1.0)
    p_df2 = student_t_two_sided_p(2.0, 2.0)
    expected_p_df2 = 1.0 - 2.0 / math.sqrt(6.0)
    check("student_t_two_sided_p(1, df=1)==0.5", abs(p_df1 - 0.5) < 1e-13, f"got={p_df1}")
    check("student_t_two_sided_p(2, df=2) exact", abs(p_df2 - expected_p_df2) < 1e-13, f"got={p_df2}")
    p_extreme = student_t_two_sided_p(20.0, 10.0)
    check("student_t extreme tail no cancellation", 0.0 < p_extreme < 1e-8, f"got={p_extreme:.3e}")

    # 2. Clopper-Pearson & Wilson exact checks
    cp0_lo, cp0_hi = clopper_pearson_ci(0, 10, alpha=0.05)
    exp_cp0_hi = 1.0 - 0.025 ** (1.0 / 10.0)
    check(
        "clopper_pearson(0, 10) exact",
        cp0_lo == 0.0 and cp0_hi is not None and abs(cp0_hi - exp_cp0_hi) < 1e-12,
        f"got=({cp0_lo}, {cp0_hi}), exp_hi={exp_cp0_hi}",
    )
    cp10_lo, cp10_hi = clopper_pearson_ci(10, 10, alpha=0.05)
    exp_cp10_lo = 0.025 ** (1.0 / 10.0)
    check(
        "clopper_pearson(10, 10) exact",
        cp10_hi == 1.0 and cp10_lo is not None and abs(cp10_lo - exp_cp10_lo) < 1e-12,
        f"got=({cp10_lo}, {cp10_hi}), exp_lo={exp_cp10_lo}",
    )
    w_lo, w_hi = wilson_ci(5, 10, alpha=0.05)
    z = norm_ppf(0.975)
    z2 = z * z
    exp_w_half = (z * math.sqrt(0.25 / 10.0 + z2 / 400.0)) / (1.0 + z2 / 10.0)
    check(
        "wilson_ci(5, 10) exact",
        w_lo is not None and w_hi is not None and abs(w_lo - (0.5 - exp_w_half)) < 1e-12 and abs(w_hi - (0.5 + exp_w_half)) < 1e-12,
        f"got=({w_lo}, {w_hi})",
    )
    check("wilson_ci(0, 0) returns (None, None)", wilson_ci(0, 0) == (None, None))

    # 3. Exact binomial, permutation, Welch, Holm-Bonferroni, bootstrap determinism
    bp_0 = exact_binomial_test(0, 10, 0.5)
    check("exact_binomial_test(0, 10, 0.5)==2/1024", abs(bp_0 - (2.0 / 1024.0)) < 1e-15, f"got={bp_0}")
    bp_mid = exact_binomial_test(5, 10, 0.5)
    check("exact_binomial_test(5, 10, 0.5)==1.0", bp_mid == 1.0, f"got={bp_mid}")
    bp_asym = exact_binomial_test(0, 5, 0.2)
    # Only outcomes with prob <= P(0)=0.32768: k=0,2,3,4,5 (i.e. 1 - P(1))
    exp_asym = 1.0 - 5 * 0.2 * (0.8 ** 4)
    check("exact_binomial_test(0, 5, 0.2) asymmetric", abs(bp_asym - exp_asym) < 1e-12, f"got={bp_asym}, exp={exp_asym}")

    pp = paired_permutation_test([1.0, 2.0, 3.0, 4.0])
    # All 4 positive -> only (+,+,+,+) and (-,-,-,-) attain |sum|==10 => 2/16 = 0.125
    check("paired_permutation_test exact n=4", pp["method"] == "exact_sign_flip" and abs(pp["p_value"] - 0.125) < 1e-15, str(pp))

    tsp = two_sample_permutation_test([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    # C(6,3)=20; 2 extreme splits => 2/20 = 0.10
    check("two_sample_permutation_test exact n=3+3", tsp["method"] == "exact_two_sample_perm" and abs(tsp["p_value"] - 0.10) < 1e-15, str(tsp))

    wt = welch_t_test([10.0, 12.0, 11.0, 13.0, 9.0], [2.0, 3.0, 1.0, 2.5, 1.5])
    check("welch_t_test significant + effect size", wt["p_value"] < 1e-4 and wt["hedges_g"] > 3.0 and wt["hedges_g"] < wt["cohens_d"], str(wt))

    hb = holm_bonferroni([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    check(
        "holm_bonferroni step-down exact",
        abs(hb[3]["adjusted_p"] - 0.02) < 1e-12
        and abs(hb[0]["adjusted_p"] - 0.03) < 1e-12
        and abs(hb[2]["adjusted_p"] - 0.06) < 1e-12
        and abs(hb[1]["adjusted_p"] - 0.06) < 1e-12
        and hb[3]["reject"] is True
        and hb[2]["reject"] is False,
        str(hb),
    )

    b1 = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=2000, seed=42)
    b2 = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=2000, seed=42)
    check("bootstrap_ci deterministic percentile & BCa", b1["percentile"] == b2["percentile"] and b1["bca"] == b2["bca"])

    # 4. Physics/dynamics & hardware crossover checks
    d_ok = audit_conservation_drift([0.0, 1e-7, -2e-7], max_allowed_drift=1e-6)
    d_bad = audit_conservation_drift([0.0, 2e-6], max_allowed_drift=1e-6)
    check("conservation drift pass/fail", d_ok["passed"] and not d_bad["passed"])

    ly_ok = audit_lyapunov_descent([10.0, 7.0, 5.0, 5.0 - 1e-12], tol=1e-9)
    ly_bad = audit_lyapunov_descent([10.0, 7.0, 7.5, 4.0], tol=1e-9)
    check("lyapunov descent violation detected", ly_ok["passed"] and not ly_bad["passed"] and ly_bad["violation_count"] == 1)

    par_ok = audit_numerical_parity([1.0, 2.0], [1.0 + 1e-6, 2.0 - 2e-6], max_abs_tol=1e-5)
    par_bad = audit_numerical_parity([1.0, 2.0], [1.0, 2.0 + 5e-5], max_abs_tol=1e-5)
    check("numerical parity (<1e-5) pass/fail", par_ok["passed"] and not par_bad["passed"])

    xo = compute_crossover_b_star(
        [
            {"batch_size": 100, "t_base": 50.0, "t_ours": 100.0},   # ratio=0.5
            {"batch_size": 400, "t_base": 200.0, "t_ours": 100.0},  # ratio=2.0
        ]
    )
    check(
        "crossover B* log-log interpolation exact (200.0)",
        xo["log_interpolated_b_star"] is not None and abs(xo["log_interpolated_b_star"] - 200.0) < 1e-12,
        str(xo),
    )

    # 5. Binary dump parsing & budget checks
    size_a_sample = """\
kernel.elf  :
section              size      addr
.text                4096      4096
.rodata               512      8192
.rodata.weights548    548      8704
.data                 128     12288
.bss                70000     16384
"""
    sec_s = parse_size_output(size_a_sample)
    check(
        "parse_size_output (size -A)",
        sec_s.get(".rodata.weights548") == 548 and sec_s.get(".bss") == 70000 and sec_s.get(".text") == 4096,
        str(sec_s),
    )
    objdump_sample = """\
Sections:
Idx Name          Size      VMA               LMA               File off  Algn
  0 .text         00001480  0000000000001040  0000000000001040  00001040  2**4
 14 .rodata.weights548 00000224  0000000000003000  0000000000003000  00003000  2**3
"""
    sec_o = parse_objdump_h_output(objdump_sample)
    check(
        "parse_objdump_h_output (hex)",
        sec_o.get(".text") == 0x1480 and sec_o.get(".rodata.weights548") == 548,
        str(sec_o),
    )
    readelf_sample = """\
  [ 1] .text             PROGBITS         0000000000001040  00001040
       0000000000001200  0000000000000000  AX       0     0     16
  [14] .rodata.weights548 PROGBITS 0000000000003000 003000 000224 00   A  0   0  8
"""
    sec_r = parse_readelf_s_output(readelf_sample)
    check(
        "parse_readelf_s_output (multi & wide)",
        sec_r.get(".text") == 0x1200 and sec_r.get(".rodata.weights548") == 548,
        str(sec_r),
    )
    nm_sample = """\
0000000000004000 0000000000012000 B hidden_arena
0000000000002000 0000000000000224 R weights_blob
"""
    syms = parse_nm_output(nm_sample)
    check("parse_nm_output (nm -S)", syms["hidden_arena"]["size"] == 0x12000 and syms["weights_blob"]["size"] == 548, str(syms))
    nm_n_sample = "0000000100004000 B buf_a\n0000000100018000 B buf_b\n"
    syms_n = parse_nm_output(nm_n_sample)
    check("parse_nm_output (nm -n delta)", syms_n["buf_a"]["size"] == 0x14000, str(syms_n))
    ls_sample = "-rwxr-xr-x@ 1 user staff 117248 Dec 22 05:00 kernel.bin\n"
    ls_out = parse_ls_la_output(ls_sample)
    check("parse_ls_la_output", ls_out.get("kernel.bin") == 117248, str(ls_out))
    ev_b = evaluate_section_budget(sec_s, syms, "kernel.elf", large_buffer_bytes=65536, weight_budget_bytes=512)
    b_codes = {f["code"] for f in ev_b["findings"]}
    check(
        "binary budget & >64KB buffer trap",
        "LARGE_SECTION_BUFFER" in b_codes and "LARGE_SYMBOL_BUFFER" in b_codes and "WEIGHT_BUDGET_VIOLATION" in b_codes,
        str(b_codes),
    )

    # 6. End-to-end adversarial raw-dir tests (NaN JSON, ddof=0 trap, fake mean/p-value, insufficient seeds)
    with tempfile.TemporaryDirectory(prefix="r1_stats_selftest_") as td:
        root = Path(td)
        raw_dir = root / "raw"
        bin_dir = root / "bin"
        raw_dir.mkdir()
        bin_dir.mkdir()

        # 6a. NaN JSON trap
        (raw_dir / "bad_nan.json").write_text('{"per_seed": [1.0, NaN, 3.0, 4.0, 5.0]}', encoding="utf-8")
        # 6b. Duplicate JSON key trap
        (raw_dir / "dup_key.json").write_text('{"per_seed": [1,2,3,4,5], "mean": 1.0, "mean": 3.0}', encoding="utf-8")

        # 6c. ddof=0 trap + fake mean + fake p_value + fake speedup + fake ood_ratio + duplicate seed ID
        vals = [10.0, 12.0, 14.0, 16.0, 18.0]
        base = [5.0, 6.0, 7.0, 8.0, 9.0]
        bad_payload = {
            "exp_ddof0": {
                "seeds": [1, 2, 3, 4, 4],
                "per_seed": vals,
                "baseline_per_seed": base,
                "mean": 99.0,  # fake mean
                "std": exact_std(vals, ddof=0),  # ddof=0 trap!
                "p_value": 0.42,  # fake p-value
                "t_base": 10.0,
                "t_ours": 2.0,
                "speedup": 8.0,  # fake speedup (true=5.0)
                "id_metric": 2.0,
                "ood_metric": 3.0,
                "ood_ratio": 2.5,  # fake ood_ratio (true=1.5)
            },
            "exp_too_few": {
                "per_seed": [1.0, 2.0, 3.0],
                "n_seeds": 5,
            },
        }
        (raw_dir / "traps.json").write_text(json.dumps(bad_payload), encoding="utf-8")

        # 6d. CSV with valid data
        (raw_dir / "ok_seeds.csv").write_text(
            "seed,score\n1,10.0\n2,11.0\n3,12.0\n4,13.0\n5,14.0\n", encoding="utf-8"
        )
        # 6e. Binary dump file
        (bin_dir / "size_dump.txt").write_text(size_a_sample, encoding="utf-8")

        # 6f. Summary JSON mismatch
        summ_path = root / "summary.json"
        summ_path.write_text(json.dumps({"claims": {"score": {"mean": 12.5}}}), encoding="utf-8")

        rep = run_audit(raw_dir, summary_json=summ_path, binary_dir=bin_dir, min_seeds=5)
        codes = {f["code"] for f in rep["findings"]}
        expected_codes = {
            "JSON_NONFINITE_CONSTANT",
            "JSON_DUPLICATE_KEYS",
            "DDOF0_INSTEAD_OF_DDOF1",
            "CLAIM_RAW_DISCREPANCY",
            "SPEEDUP_DISCREPANCY",
            "OOD_RATIO_DISCREPANCY",
            "DUPLICATE_SEED_IDS",
            "INSUFFICIENT_SEEDS",
            "SEED_COUNT_MISMATCH",
            "SUMMARY_RAW_MISMATCH",
            "LARGE_SECTION_BUFFER",
        }
        missing = expected_codes - codes
        discrep_fields = {
            f.get("details", {}).get("field")
            for f in rep["findings"]
            if f["code"] == "CLAIM_RAW_DISCREPANCY"
        }
        check(
            "adversarial end-to-end traps all caught",
            rep["verdict"] == "FAIL" and not missing and {"mean", "p_value"}.issubset(discrep_fields),
            f"missing={missing}, discrep_fields={discrep_fields}, got={codes}",
        )

        # 6g. Clean PASS scenario
        clean_dir = root / "clean_raw"
        clean_dir.mkdir()
        clean_vals = [10.0, 12.0, 14.0, 16.0, 18.0]
        clean_base = [4.0, 5.0, 6.0, 7.0, 8.0]
        clean_pt = paired_t_test(clean_vals, clean_base)
        clean_ci = student_t_ci(clean_vals)
        (clean_dir / "clean.json").write_text(
            json.dumps(
                {
                    "metric_a": {
                        "seeds": [1, 2, 3, 4, 5],
                        "n_seeds": 5,
                        "per_seed": clean_vals,
                        "baseline_per_seed": clean_base,
                        "mean": exact_mean(clean_vals),
                        "std": exact_std(clean_vals, ddof=1),
                        "ci_lo": clean_ci[0],
                        "ci_hi": clean_ci[1],
                        "p_value": clean_pt["p_value"],
                        "t_base": 10.0,
                        "t_ours": 2.0,
                        "speedup": 5.0,
                        "id_metric": 2.0,
                        "ood_metric": 3.0,
                        "ood_ratio": 1.5,
                    }
                }
            ),
            encoding="utf-8",
        )
        clean_rep = run_audit(clean_dir, min_seeds=5)
        md = render_markdown_report(clean_rep)
        check("clean PASS scenario + markdown render", clean_rep["verdict"] == "PASS" and "## 1. Raw Artifact SHA-256 Manifest" in md, str(clean_rep["findings"]))

    print(f"\nSelf-test summary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


# ==============================================================================
# 8. CLI Entry Point
# ==============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Round 1 Zero-Trust Statistical, Raw-Artifact & Binary Forensic Audit Tool")
    p.add_argument("--raw-dir", type=Path, default=Path("/Users/gavin/Desktop/deducing/experiments/raw"))
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--binary-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument("--min-seeds", type=int, default=DEFAULT_MIN_SEEDS)
    p.add_argument("--rel-tol", type=float, default=DEFAULT_REL_TOL)
    p.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    p.add_argument("--large-buffer-bytes", type=int, default=DEFAULT_LARGE_BUFFER_BYTES)
    p.add_argument("--weight-budget-bytes", type=int, default=None)
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    report = run_audit(
        raw_dir=args.raw_dir,
        summary_json=args.summary_json,
        binary_dir=args.binary_dir,
        min_seeds=args.min_seeds,
        rel_tol=args.rel_tol,
        abs_tol=args.abs_tol,
        large_buffer_bytes=args.large_buffer_bytes,
        weight_budget_bytes=args.weight_budget_bytes,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    else:
        print(f"Verdict: {report['verdict']} | blocking={report['blocking_findings_count']} | files={len(report['raw_artifact_manifest'])}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
