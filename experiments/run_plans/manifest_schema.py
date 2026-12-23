#!/usr/bin/env python3
"""Strict run-manifest validator and unbiased multi-seed statistical aggregator.

Stdlib-only module + CLI (Python 3.9+) backing 02_main_multiseed_plan.md.

CLI modes:
  --validate <manifest.json>   Validate manifest schema, strict finite JSON,
                               split isolation, seed completeness, budget cap,
                               and optional raw artifact SHA-256 verification.
  --aggregate <runs_dir>       Aggregate raw per-seed JSON records into unbiased
                               sample statistics (mean, std ddof=1, sem, exact
                               95% Student-t CI), paired exact sign-flip
                               permutation / Wilcoxon / paired-t tests, effect
                               sizes (Cohen's d_z, Hedges' g_z), and
                               Holm-Bonferroni adjusted p-values.
  --self-test                  Run comprehensive unit & integration tests
                               covering schema rejection rules, Student-t
                               critical values for n=5..30, exact permutation
                               and Wilcoxon p-values, non-finite rejection, and
                               end-to-end aggregation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"
MIN_SEEDS = 5
MAX_EXACT_PERM_N = 16
MAX_EXACT_WILCOXON_N = 16
MAX_DP_WILCOXON_UNTIED_N = 20
DEFAULT_MC_SAMPLES = 20000
DEFAULT_MC_SEED = 20261222
DEFAULT_PARITY_MAX_ABS_ERR = 1e-5
DEFAULT_HARD_CAP_USD = 50.0
DEFAULT_SOFT_WARN_USD = 35.0

ALLOWED_STATUSES = frozenset({"planned", "running", "complete", "failed", "superseded"})
ALLOWED_ROLES = frozenset({"proposed", "baseline", "ablation"})
ALLOWED_DIRECTIONS = frozenset({"lower_is_better", "higher_is_better"})
REQUIRED_SPLITS = ("train", "val", "id_test", "ood_test")

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.\-]*$")

# Exact two-sided 95% Student-t critical values (t_{0.975, df = n - 1}) for n = 5..30.
# Verified in --self-test against regularized incomplete beta inversion to < 1e-6.
STUDENT_T_975_BY_N: Dict[int, float] = {
    5: 2.7764451052,   # df=4
    6: 2.5705818356,   # df=5
    7: 2.4469118511,   # df=6
    8: 2.3646242516,   # df=7
    9: 2.3060041352,   # df=8
    10: 2.2621571628,  # df=9
    11: 2.2281388520,  # df=10
    12: 2.2009851601,  # df=11
    13: 2.1788128297,  # df=12
    14: 2.1603686565,  # df=13
    15: 2.1447866879,  # df=14
    16: 2.1314495456,  # df=15
    17: 2.1199052992,  # df=16
    18: 2.1098155778,  # df=17
    19: 2.1009220402,  # df=18
    20: 2.0930240544,  # df=19
    21: 2.0859634473,  # df=20
    22: 2.0796138447,  # df=21
    23: 2.0738730679,  # df=22
    24: 2.0686576104,  # df=23
    25: 2.0638985616,  # df=24
    26: 2.0595385528,  # df=25
    27: 2.0555294386,  # df=26
    28: 2.0518305165,  # df=27
    29: 2.0484071418,  # df=28
    30: 2.0452296421,  # df=29
}


# ---------------------------------------------------------------------------
# Strict JSON & Type Helpers
# ---------------------------------------------------------------------------


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant forbidden: {token!r}")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def assert_no_nonfinite(obj: Any, path: str = "$") -> None:
    """Recursively reject NaN, +Infinity, and -Infinity in Python structures."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, f"{path}[{i}]")


def load_json_strict(path: Path | str) -> Any:
    """Parse JSON file while rejecting NaN/Infinity/-Infinity constants."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh, parse_constant=_reject_nonfinite_constant)
    assert_no_nonfinite(data)
    return data


def dump_json_strict(obj: Any, path: Optional[Path | str] = None) -> str:
    """Serialize JSON with allow_nan=False, sorted keys, and trailing newline."""
    assert_no_nonfinite(obj)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path is not None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    return text


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_safe_rel_path(rel_path: str) -> bool:
    if not isinstance(rel_path, str) or not rel_path or rel_path.startswith(("/", "\\")):
        return False
    if "\x00" in rel_path or "\\" in rel_path:
        return False
    parts = Path(rel_path).parts
    if not parts or any(part in ("", "..") for part in parts):
        return False
    return True


def _is_valid_iso8601_utc(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    if dt.tzinfo is None:
        return False
    offset = dt.utcoffset()
    return offset is not None and offset.total_seconds() == 0.0


# ---------------------------------------------------------------------------
# Exact Regularized Incomplete Beta & Student-t Distribution (Stdlib Only)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the incomplete beta function."""
    max_iter = 500
    eps = 3.0e-15
    fpmin = 1.0e-300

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
    raise RuntimeError(f"Continued fraction _betacf failed to converge (a={a}, b={b}, x={x})")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute I_x(a, b) accurately for a > 0, b > 0, 0 <= x <= 1."""
    if x < 0.0 or x > 1.0:
        raise ValueError(f"x must be in [0, 1], got {x}")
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
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def student_t_two_sided_pvalue(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value P(|T_df| >= t_abs)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if t_abs < 0.0 or not math.isfinite(t_abs):
        if math.isinf(t_abs) and t_abs > 0:
            return 0.0
        raise ValueError(f"Invalid t_abs: {t_abs}")
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return regularized_incomplete_beta(0.5 * df, 0.5, x)


def student_t_crit_95_exact(df: int) -> float:
    """Compute exact two-sided 95% Student-t critical value t_{0.975, df} via bisection."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    target = 0.05
    lo = 0.0
    hi = 2.0
    while student_t_two_sided_pvalue(hi, df) > target:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_pvalue(mid, df) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def student_t_crit_95_for_n(n: int) -> float:
    """Return exact t_{0.975, n-1}, using verified table for n=5..30 else beta inversion."""
    if n < 2:
        raise ValueError(f"Need n >= 2 for Student-t critical value, got {n}")
    if n in STUDENT_T_975_BY_N:
        return STUDENT_T_975_BY_N[n]
    return student_t_crit_95_exact(n - 1)


def _normal_two_sided_pvalue(z_abs: float) -> float:
    return math.erfc(z_abs / math.sqrt(2.0))


def _hedges_j_correction(df: int) -> float:
    """Exact small-sample Hedges' g bias correction J(df) = Gamma(df/2)/(sqrt(df/2)*Gamma((df-1)/2))."""
    if df < 2:
        return 1.0
    half = 0.5 * df
    return math.exp(math.lgamma(half) - 0.5 * math.log(half) - math.lgamma(half - 0.5))


# ---------------------------------------------------------------------------
# Unbiased Sample Statistics & Exact Paired Nonparametric Tests
# ---------------------------------------------------------------------------


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (NumPy 'linear' / R type 7)."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_sample_stats(values: Sequence[float]) -> Dict[str, Any]:
    """Compute unbiased sample statistics (ddof=1) and exact 95% Student-t CI."""
    if len(values) < 2:
        raise ValueError(f"Need at least 2 observations, got {len(values)}")
    vals = [float(v) for v in values]
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite observation in sample: {v!r}")
    n = len(vals)
    mean = math.fsum(vals) / n
    ss = math.fsum((v - mean) * (v - mean) for v in vals)
    var = ss / (n - 1)
    std = math.sqrt(max(0.0, var))
    sem = std / math.sqrt(n)
    t_crit = student_t_crit_95_for_n(n)
    half_width = t_crit * sem
    s = sorted(vals)
    q1 = _quantile_linear(s, 0.25)
    med = _quantile_linear(s, 0.50)
    q3 = _quantile_linear(s, 0.75)
    return {
        "n": n,
        "mean": mean,
        "var": var,
        "std": std,
        "ddof": 1,
        "sem": sem,
        "t_crit_95": t_crit,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "median": med,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": s[0],
        "max": s[-1],
    }


def exact_paired_sign_flip_pvalue(
    diffs: Sequence[float],
    max_exact_n: int = MAX_EXACT_PERM_N,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    mc_seed: int = DEFAULT_MC_SEED,
) -> Dict[str, Any]:
    """Two-sided paired sign-flip permutation test on diffs (exact for n <= max_exact_n)."""
    n = len(diffs)
    if n < 1:
        raise ValueError("diffs must be non-empty")
    d = [float(x) for x in diffs]
    for x in d:
        if not math.isfinite(x):
            raise ValueError(f"Non-finite difference: {x!r}")
    obs_abs_sum = abs(math.fsum(d))
    scale = max(1.0, max(abs(x) for x in d))
    tol = 1e-12 * n * scale
    if obs_abs_sum <= tol:
        return {
            "pvalue": 1.0,
            "method": "exact" if n <= max_exact_n else "monte_carlo",
            "num_assignments": (1 << n) if n <= max_exact_n else mc_samples,
            "min_achievable_pvalue": (2.0 / (1 << n)) if n <= max_exact_n else (1.0 / (mc_samples + 1)),
        }

    if n <= max_exact_n:
        # Use sign[0] = +1 symmetry: flipping all signs negates sum, leaving |sum| identical.
        total_half = 1 << (n - 1)
        exceed_half = 0
        # Iterative Gray-code-like update would be faster, direct bit loop is crystal clear for n <= 16.
        d0 = d[0]
        rest = d[1:]
        for mask in range(total_half):
            s = d0
            for j in range(n - 1):
                s += rest[j] if (mask & (1 << j)) else -rest[j]
            if abs(s) >= obs_abs_sum - tol:
                exceed_half += 1
        return {
            "pvalue": exceed_half / total_half,
            "method": "exact",
            "num_assignments": 1 << n,
            "min_achievable_pvalue": 2.0 / (1 << n),
        }

    rng = random.Random(mc_seed)
    exceed = 0
    for _ in range(mc_samples):
        s = 0.0
        for x in d:
            s += x if rng.getrandbits(1) else -x
        if abs(s) >= obs_abs_sum - tol:
            exceed += 1
    return {
        "pvalue": (exceed + 1) / (mc_samples + 1),
        "method": "monte_carlo",
        "num_assignments": mc_samples,
        "mc_seed": mc_seed,
        "min_achievable_pvalue": 1.0 / (mc_samples + 1),
    }


def _average_ranks(abs_vals: Sequence[float]) -> Tuple[List[float], List[int]]:
    """Assign 1-based average ranks for ties; return (ranks, tie_group_sizes)."""
    indexed = sorted(enumerate(abs_vals), key=lambda kv: kv[1])
    n = len(indexed)
    ranks = [0.0] * n
    tie_sizes: List[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        group_size = j - i
        if group_size > 1:
            tie_sizes.append(group_size)
        i = j
    return ranks, tie_sizes


def exact_wilcoxon_signed_rank_pvalue(diffs: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Wilcoxon signed-rank p-value (exact when feasible, normal fallback otherwise)."""
    nz = [float(x) for x in diffs if float(x) != 0.0]
    n_nz = len(nz)
    if n_nz == 0:
        return {"w_stat": 0.0, "n_nonzero": 0, "pvalue": 1.0, "method": "degenerate_all_zero"}

    abs_nz = [abs(x) for x in nz]
    ranks, tie_sizes = _average_ranks(abs_nz)
    w_plus = math.fsum(r for r, x in zip(ranks, nz) if x > 0.0)
    total_rank = 0.5 * n_nz * (n_nz + 1)
    w_minus = total_rank - w_plus
    w_stat = min(w_plus, w_minus)

    # Exact DP for untied ranks up to MAX_DP_WILCOXON_UNTIED_N.
    if not tie_sizes and n_nz <= MAX_DP_WILCOXON_UNTIED_N:
        max_sum = n_nz * (n_nz + 1) // 2
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        running_max = 0
        for r in range(1, n_nz + 1):
            for s in range(running_max, -1, -1):
                dp[s + r] += dp[s]
            running_max += r
        target = int(round(w_stat))
        tail = sum(dp[: target + 1])
        total = 1 << n_nz
        return {
            "w_stat": w_stat,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "n_nonzero": n_nz,
            "has_ties": False,
            "pvalue": min(1.0, 2.0 * tail / total),
            "method": "exact_dp",
        }

    # Exact sign-flip enumeration with doubled integer ranks when ties exist and n_nz <= 16.
    if n_nz <= MAX_EXACT_WILCOXON_N:
        ranks2 = [int(round(2.0 * r)) for r in ranks]
        total2 = sum(ranks2)
        target2 = min(int(round(2.0 * w_plus)), total2 - int(round(2.0 * w_plus)))
        # Exact subset-sum DP on doubled integer ranks (fast even with ties!).
        dp = [0] * (total2 + 1)
        dp[0] = 1
        running_max = 0
        for r2 in ranks2:
            for s in range(running_max, -1, -1):
                dp[s + r2] += dp[s]
            running_max += r2
        tail = sum(dp[: target2 + 1])
        return {
            "w_stat": w_stat,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "n_nonzero": n_nz,
            "has_ties": bool(tie_sizes),
            "pvalue": min(1.0, 2.0 * tail / (1 << n_nz)),
            "method": "exact_dp_tied",
        }

    # Asymptotic normal approximation with tie and continuity correction.
    mean_w = 0.5 * total_rank
    tie_corr = math.fsum(t * t * t - t for t in tie_sizes) / 48.0
    var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - tie_corr
    if var_w <= 0.0:
        return {
            "w_stat": w_stat,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "n_nonzero": n_nz,
            "has_ties": bool(tie_sizes),
            "pvalue": 1.0,
            "method": "normal_approx_zero_var",
        }
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    return {
        "w_stat": w_stat,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "n_nonzero": n_nz,
        "has_ties": bool(tie_sizes),
        "pvalue": min(1.0, _normal_two_sided_pvalue(z)),
        "method": "normal_approx",
    }


def compute_paired_comparison(
    ours_by_seed: Mapping[int, float],
    base_by_seed: Mapping[int, float],
    direction: str,
    max_exact_n: int = MAX_EXACT_PERM_N,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    mc_seed: int = DEFAULT_MC_SEED,
) -> Dict[str, Any]:
    """Compute full paired statistical comparison matched strictly on shared seeds."""
    if direction not in ALLOWED_DIRECTIONS:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {sorted(ALLOWED_DIRECTIONS)}")
    seeds_ours = set(ours_by_seed.keys())
    seeds_base = set(base_by_seed.keys())
    if seeds_ours != seeds_base:
        raise ValueError(
            f"Paired seed mismatch: ours={sorted(seeds_ours)}, base={sorted(seeds_base)}"
        )
    seeds = sorted(seeds_ours)
    if len(seeds) < MIN_SEEDS:
        raise ValueError(f"Need at least {MIN_SEEDS} paired seeds, got {len(seeds)}")

    ours = [float(ours_by_seed[s]) for s in seeds]
    base = [float(base_by_seed[s]) for s in seeds]
    diffs = [o - b for o, b in zip(ours, base)]
    sign_good = 1.0 if direction == "higher_is_better" else -1.0
    improvements = [sign_good * d for d in diffs]

    diff_stats = compute_sample_stats(diffs)
    imp_stats = compute_sample_stats(improvements)
    n = len(seeds)
    df = n - 1
    mean_diff = diff_stats["mean"]
    std_diff = diff_stats["std"]
    sem_diff = diff_stats["sem"]

    degenerate_zero_var = std_diff == 0.0
    if degenerate_zero_var:
        if mean_diff == 0.0:
            t_stat: Optional[float] = 0.0
            t_pvalue = 1.0
            cohens_dz: Optional[float] = 0.0
            hedges_gz: Optional[float] = 0.0
        else:
            # Finite JSON cannot store inf; encode null explicitly with degenerate flag.
            t_stat = None
            t_pvalue = 0.0
            cohens_dz = None
            hedges_gz = None
    else:
        t_stat = mean_diff / sem_diff
        t_pvalue = student_t_two_sided_pvalue(abs(t_stat), df)
        cohens_dz = mean_diff / std_diff
        hedges_gz = cohens_dz * _hedges_j_correction(df)

    # Signed effect sizes so positive always favors proposed method.
    imp_cohens_dz = None if cohens_dz is None else sign_good * cohens_dz
    imp_hedges_gz = None if hedges_gz is None else sign_good * hedges_gz

    perm = exact_paired_sign_flip_pvalue(
        diffs, max_exact_n=max_exact_n, mc_samples=mc_samples, mc_seed=mc_seed
    )
    wilcoxon = exact_wilcoxon_signed_rank_pvalue(diffs)
    wins = sum(1 for imp in improvements if imp > 0.0)
    ties = sum(1 for imp in improvements if imp == 0.0)
    losses = sum(1 for imp in improvements if imp < 0.0)

    return {
        "seeds": seeds,
        "n_pairs": n,
        "df": df,
        "direction": direction,
        "diff_ours_minus_base": diff_stats,
        "improvement_positive_favors_ours": imp_stats,
        "wins_ties_losses": {"wins": wins, "ties": ties, "losses": losses},
        "paired_t": {
            "t_stat": t_stat,
            "df": df,
            "pvalue": t_pvalue,
            "degenerate_zero_variance": degenerate_zero_var,
        },
        "permutation_sign_flip": perm,
        "wilcoxon_signed_rank": wilcoxon,
        "effect_size": {
            "cohens_dz_ours_minus_base": cohens_dz,
            "hedges_gz_ours_minus_base": hedges_gz,
            "cohens_dz_improvement": imp_cohens_dz,
            "hedges_gz_improvement": imp_hedges_gz,
            "degenerate_zero_variance": degenerate_zero_var,
        },
    }


def holm_bonferroni(pvalues: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving original order."""
    m = len(pvalues)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        factor = m - rank_idx
        val = min(1.0, max(0.0, factor * float(p)))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# Manifest Schema Validation
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    files_verified: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "files_verified": self.files_verified,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _check_hex64(val: Any, label: str, errors: List[str]) -> bool:
    if not isinstance(val, str) or not HEX64_RE.match(val):
        errors.append(f"{label} must be a 64-char lowercase hex SHA-256 string, got {val!r}")
        return False
    return True


def _check_nonempty_str(val: Any, label: str, errors: List[str]) -> bool:
    if not isinstance(val, str) or not val.strip():
        errors.append(f"{label} must be a non-empty string")
        return False
    return True


def _verify_file_digest(
    base_dir: Path,
    rel_path: str,
    expected_sha: str,
    expected_bytes: Optional[int],
    label: str,
    errors: List[str],
) -> Optional[Path]:
    full = (base_dir / rel_path).resolve()
    base_resolved = base_dir.resolve()
    try:
        full.relative_to(base_resolved)
    except ValueError:
        errors.append(f"{label}: path escapes base_dir: {rel_path!r}")
        return None
    if not full.is_file():
        errors.append(f"{label}: referenced file does not exist: {rel_path!r}")
        return None
    if expected_bytes is not None:
        actual_bytes = full.stat().st_size
        if actual_bytes != expected_bytes:
            errors.append(f"{label}: byte size mismatch for {rel_path!r} (expected {expected_bytes}, got {actual_bytes})")
    actual_sha = sha256_file(full)
    if actual_sha != expected_sha:
        errors.append(f"{label}: SHA-256 mismatch for {rel_path!r} (expected {expected_sha}, got {actual_sha})")
    return full


def _validate_artifact_entry(
    entry: Any,
    label: str,
    base_dir: Optional[Path],
    verify_files: bool,
    errors: List[str],
) -> int:
    verified = 0
    if not isinstance(entry, Mapping):
        errors.append(f"{label} must be an object")
        return 0
    path = entry.get("path")
    sha = entry.get("sha256")
    size_bytes = entry.get("bytes")
    kind = entry.get("kind")

    path_ok = isinstance(path, str) and _is_safe_rel_path(path)
    if not path_ok:
        errors.append(f"{label}.path must be a safe relative path without '..' or leading '/': {path!r}")
    sha_ok = _check_hex64(sha, f"{label}.sha256", errors)
    bytes_ok = _is_strict_int(size_bytes) and size_bytes >= 0
    if not bytes_ok:
        errors.append(f"{label}.bytes must be a non-negative integer, got {size_bytes!r}")
    _check_nonempty_str(kind, f"{label}.kind", errors)

    if verify_files and base_dir is not None and path_ok and sha_ok:
        _verify_file_digest(
            base_dir,
            path,
            sha,
            int(size_bytes) if bytes_ok else None,
            label,
            errors,
        )
        verified = 1
    return verified


def validate_manifest(
    manifest: Any,
    base_dir: Optional[Path | str] = None,
    verify_files: bool = False,
    max_cap_usd: float = DEFAULT_HARD_CAP_USD,
) -> ValidationResult:
    """Validate a run_manifest.json dict against the strict campaign schema."""
    errors: List[str] = []
    warnings: List[str] = []
    files_verified = 0
    base_path = Path(base_dir) if base_dir is not None else None

    try:
        assert_no_nonfinite(manifest)
    except ValueError as exc:
        return ValidationResult(ok=False, errors=[str(exc)], warnings=warnings)

    if not isinstance(manifest, Mapping):
        return ValidationResult(ok=False, errors=["Manifest root must be a JSON object"])

    if verify_files and base_path is None:
        errors.append("verify_files=True requires base_dir to be provided")

    # 1. Core metadata
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {manifest.get('schema_version')!r}")

    campaign_id = manifest.get("campaign_id")
    if not isinstance(campaign_id, str) or not SLUG_RE.match(campaign_id):
        errors.append(f"campaign_id must match {SLUG_RE.pattern}, got {campaign_id!r}")

    domain = manifest.get("domain")
    if not isinstance(domain, str) or not SLUG_RE.match(domain):
        errors.append(f"domain must match {SLUG_RE.pattern}, got {domain!r}")

    created_utc = manifest.get("created_utc")
    if not isinstance(created_utc, str) or not _is_valid_iso8601_utc(created_utc):
        errors.append(f"created_utc must be a valid ISO-8601 UTC timestamp, got {created_utc!r}")

    status = manifest.get("status")
    if status not in ALLOWED_STATUSES:
        errors.append(f"status must be one of {sorted(ALLOWED_STATUSES)}, got {status!r}")

    # 2. Seeds (>= 5 unique strict ints)
    seeds_raw = manifest.get("seeds")
    required_seeds: List[int] = []
    if not isinstance(seeds_raw, list):
        errors.append("seeds must be a list of integers")
    else:
        if len(seeds_raw) < MIN_SEEDS:
            errors.append(f"seeds must have length >= {MIN_SEEDS}, got {len(seeds_raw)}")
        seen_seeds = set()
        for idx, s in enumerate(seeds_raw):
            if not _is_strict_int(s):
                errors.append(f"seeds[{idx}] must be an integer (not bool/float/str), got {s!r}")
                continue
            if s < 0:
                errors.append(f"seeds[{idx}] must be non-negative, got {s}")
            if s in seen_seeds:
                errors.append(f"Duplicate seed detected in seeds: {s}")
            seen_seeds.add(s)
            required_seeds.append(s)

    # 3. Code provenance
    code = manifest.get("code")
    if not isinstance(code, Mapping):
        errors.append("code must be an object")
    else:
        git_dirty = code.get("git_dirty")
        if not isinstance(git_dirty, bool):
            errors.append("code.git_dirty must be a boolean")
        git_commit = code.get("git_commit")
        if not isinstance(git_commit, str) or not (COMMIT_RE.match(git_commit) or (git_dirty is True and git_commit == "uncommitted")):
            errors.append(f"code.git_commit must be 7-40 lowercase hex chars (or 'uncommitted' only if git_dirty=true), got {git_commit!r}")
        if git_dirty is True:
            warnings.append("code.git_dirty is true; ensure code_sha256 captures the exact patched source snapshot")
        _check_hex64(code.get("code_sha256"), "code.code_sha256", errors)
        _check_hex64(code.get("config_sha256"), "code.config_sha256", errors)
        _check_hex64(code.get("split_manifest_sha256"), "code.split_manifest_sha256", errors)

    # 4. Hardware metadata
    hw = manifest.get("hardware")
    if not isinstance(hw, Mapping):
        errors.append("hardware must be an object")
    else:
        for field_name in ("host", "gpu_model", "cpu_model", "cuda_version", "driver_version", "torch_version", "python_version", "os_kernel"):
            _check_nonempty_str(hw.get(field_name), f"hardware.{field_name}", errors)
        gpu_count = hw.get("gpu_count")
        if not _is_strict_int(gpu_count) or gpu_count < 0:
            errors.append(f"hardware.gpu_count must be an integer >= 0, got {gpu_count!r}")
        avx = hw.get("avx512_flags")
        if not isinstance(avx, list) or not all(isinstance(flag, str) and flag.strip() for flag in avx):
            errors.append("hardware.avx512_flags must be a list of non-empty strings")

    # 5. Metrics specification
    metrics_spec = manifest.get("metrics_spec")
    primary_metrics: List[str] = []
    if not isinstance(metrics_spec, Mapping) or not metrics_spec:
        errors.append("metrics_spec must be a non-empty object")
    else:
        for mname, spec in metrics_spec.items():
            if not isinstance(mname, str) or not mname.strip():
                errors.append("metrics_spec keys must be non-empty strings")
                continue
            if not isinstance(spec, Mapping):
                errors.append(f"metrics_spec.{mname} must be an object")
                continue
            if spec.get("direction") not in ALLOWED_DIRECTIONS:
                errors.append(f"metrics_spec.{mname}.direction must be in {sorted(ALLOWED_DIRECTIONS)}")
            _check_nonempty_str(spec.get("unit"), f"metrics_spec.{mname}.unit", errors)
            is_primary = spec.get("primary")
            if not isinstance(is_primary, bool):
                errors.append(f"metrics_spec.{mname}.primary must be a boolean")
            elif is_primary:
                primary_metrics.append(mname)
        if not primary_metrics:
            errors.append("metrics_spec must designate at least one metric with primary=true")

    # 6. Splits (strict separation via pairwise distinct SHA-256)
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping):
        errors.append("splits must be an object")
    else:
        seen_split_sha: Dict[str, str] = {}
        for split_name in REQUIRED_SPLITS:
            s_obj = splits.get(split_name)
            if not isinstance(s_obj, Mapping):
                errors.append(f"splits.{split_name} is required and must be an object")
                continue
            sha = s_obj.get("sha256")
            if _check_hex64(sha, f"splits.{split_name}.sha256", errors):
                if sha in seen_split_sha:
                    errors.append(
                        f"Data leakage detected: splits.{split_name}.sha256 equals splits.{seen_split_sha[sha]}.sha256"
                    )
                else:
                    seen_split_sha[sha] = split_name
            ns = s_obj.get("num_samples")
            if not _is_strict_int(ns) or ns <= 0:
                errors.append(f"splits.{split_name}.num_samples must be an integer > 0, got {ns!r}")

    # 7. Budget policy check
    budget = manifest.get("budget")
    if not isinstance(budget, Mapping):
        errors.append("budget must be an object")
    else:
        soft_warn = budget.get("soft_warn_usd", DEFAULT_SOFT_WARN_USD)
        hard_cap = budget.get("hard_cap_usd")
        actual_usd = budget.get("actual_usd")
        gpu_hours = budget.get("gpu_hours")
        if not _is_finite_real(soft_warn) or float(soft_warn) <= 0:
            errors.append(f"budget.soft_warn_usd must be finite and > 0, got {soft_warn!r}")
        if not _is_finite_real(hard_cap) or float(hard_cap) <= 0:
            errors.append(f"budget.hard_cap_usd must be finite and > 0, got {hard_cap!r}")
        elif float(hard_cap) > max_cap_usd:
            errors.append(f"budget.hard_cap_usd ({hard_cap}) exceeds policy maximum (${max_cap_usd:.2f})")
        if _is_finite_real(soft_warn) and _is_finite_real(hard_cap) and float(soft_warn) > float(hard_cap):
            errors.append("budget.soft_warn_usd cannot exceed budget.hard_cap_usd")
        if not _is_finite_real(actual_usd) or float(actual_usd) < 0:
            errors.append(f"budget.actual_usd must be finite and >= 0, got {actual_usd!r}")
        elif _is_finite_real(hard_cap) and float(actual_usd) > float(hard_cap):
            errors.append(f"budget.actual_usd ({actual_usd}) exceeds budget.hard_cap_usd ({hard_cap})")
        elif _is_finite_real(soft_warn) and float(actual_usd) > float(soft_warn):
            warnings.append(f"budget.actual_usd ({actual_usd}) exceeds soft warning threshold ({soft_warn})")
        if not _is_finite_real(gpu_hours) or float(gpu_hours) < 0:
            errors.append(f"budget.gpu_hours must be finite and >= 0, got {gpu_hours!r}")

    # 8. Methods & per-seed raw metrics/artifacts
    methods = manifest.get("methods")
    expected_seed_keys = {str(s) for s in required_seeds}
    proposed_count = 0
    if not isinstance(methods, Mapping) or not methods:
        errors.append("methods must be a non-empty object")
    else:
        for mname, mobj in methods.items():
            if not isinstance(mname, str) or not SLUG_RE.match(mname):
                errors.append(f"methods key {mname!r} must match {SLUG_RE.pattern}")
            if not isinstance(mobj, Mapping):
                errors.append(f"methods.{mname} must be an object")
                continue
            role = mobj.get("role")
            if role not in ALLOWED_ROLES:
                errors.append(f"methods.{mname}.role must be in {sorted(ALLOWED_ROLES)}, got {role!r}")
            elif role == "proposed":
                proposed_count += 1
            pc = mobj.get("param_count")
            if not _is_strict_int(pc) or pc < 0:
                errors.append(f"methods.{mname}.param_count must be integer >= 0, got {pc!r}")
            flops = mobj.get("flops_per_sample")
            if not _is_finite_real(flops) or float(flops) < 0:
                errors.append(f"methods.{mname}.flops_per_sample must be finite >= 0, got {flops!r}")

            mseeds = mobj.get("seeds")
            if not isinstance(mseeds, Mapping):
                errors.append(f"methods.{mname}.seeds must be an object keyed by seed string")
                continue
            actual_seed_keys = set(mseeds.keys())
            if expected_seed_keys and actual_seed_keys != expected_seed_keys:
                missing = sorted(expected_seed_keys - actual_seed_keys)
                extra = sorted(actual_seed_keys - expected_seed_keys)
                errors.append(
                    f"methods.{mname}.seeds mismatch vs manifest.seeds (missing={missing}, extra={extra})"
                )

            for skey, srec in mseeds.items():
                label = f"methods.{mname}.seeds.{skey}"
                if not isinstance(srec, Mapping):
                    errors.append(f"{label} must be an object")
                    continue
                mpath = srec.get("metrics_path")
                msha = srec.get("metrics_sha256")
                mpath_ok = isinstance(mpath, str) and _is_safe_rel_path(mpath)
                if not mpath_ok:
                    errors.append(f"{label}.metrics_path must be a safe relative path, got {mpath!r}")
                msha_ok = _check_hex64(msha, f"{label}.metrics_sha256", errors)

                if verify_files and base_path is not None and mpath_ok and msha_ok:
                    full_mpath = _verify_file_digest(base_path, mpath, msha, None, f"{label}.metrics_path", errors)
                    files_verified += 1
                    if full_mpath is not None and full_mpath.is_file():
                        try:
                            raw_m = load_json_strict(full_mpath)
                            if not isinstance(raw_m, Mapping):
                                errors.append(f"{label}: raw metrics file must be a JSON object")
                            else:
                                if _is_strict_int(raw_m.get("seed")) and str(raw_m["seed"]) != skey:
                                    errors.append(
                                        f"{label}: raw metrics seed ({raw_m['seed']}) != manifest key ({skey})"
                                    )
                                metrics_map = raw_m.get("metrics")
                                if not isinstance(metrics_map, Mapping):
                                    errors.append(f"{label}: raw metrics JSON missing 'metrics' object")
                                else:
                                    for pm in primary_metrics:
                                        if pm not in metrics_map or not _is_finite_real(metrics_map[pm]):
                                            errors.append(f"{label}: raw metrics missing finite primary metric {pm!r}")
                        except Exception as exc:  # noqa: BLE001
                            errors.append(f"{label}: failed to parse raw metrics JSON {mpath!r}: {exc}")

                arts = srec.get("artifacts", [])
                if not isinstance(arts, list):
                    errors.append(f"{label}.artifacts must be a list")
                else:
                    for idx, art in enumerate(arts):
                        files_verified += _validate_artifact_entry(
                            art, f"{label}.artifacts[{idx}]", base_path, verify_files, errors
                        )

        if proposed_count == 0:
            errors.append("methods must include at least one method with role='proposed'")

    # 9. Campaign-level raw artifacts (optional)
    campaign_arts = manifest.get("artifacts")
    if campaign_arts is not None:
        if not isinstance(campaign_arts, list):
            errors.append("artifacts must be a list when present")
        else:
            for idx, art in enumerate(campaign_arts):
                files_verified += _validate_artifact_entry(
                    art, f"artifacts[{idx}]", base_path, verify_files, errors
                )

    # 10. Optional X-Ray parity / zero-LUT summary checks
    xray = manifest.get("xray")
    if xray is not None:
        if not isinstance(xray, Mapping):
            errors.append("xray must be an object when present")
        else:
            max_err = xray.get("max_parity_abs_err")
            if max_err is not None:
                if not _is_finite_real(max_err) or float(max_err) < 0:
                    errors.append(f"xray.max_parity_abs_err must be finite >= 0, got {max_err!r}")
                elif float(max_err) >= DEFAULT_PARITY_MAX_ABS_ERR:
                    errors.append(
                        f"xray.max_parity_abs_err ({max_err}) violates parity threshold (< {DEFAULT_PARITY_MAX_ABS_ERR})"
                    )
            if xray.get("hidden_lut_detected") is True:
                errors.append("xray.hidden_lut_detected is true; zero-LUT ELF contract violated")

    # 11. Optional benchmark sweep check
    benchmark = manifest.get("benchmark")
    if benchmark is not None:
        if not isinstance(benchmark, Mapping):
            errors.append("benchmark must be an object when present")
        else:
            bs = benchmark.get("batch_sizes")
            if bs is not None and (not isinstance(bs, list) or not all(_is_strict_int(b) and b > 0 for b in bs)):
                errors.append("benchmark.batch_sizes must be a list of positive integers")

    return ValidationResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        files_verified=files_verified,
    )


# ---------------------------------------------------------------------------
# Aggregation Engine (Manifest-Driven or Raw Directory Scan)
# ---------------------------------------------------------------------------


def _load_records_from_manifest(
    runs_dir: Path,
    manifest: Mapping[str, Any],
) -> Tuple[Dict[str, Dict[int, Dict[str, Any]]], Dict[str, str], Dict[str, str], List[str], Optional[str]]:
    per_method_records: Dict[str, Dict[int, Dict[str, Any]]] = {}
    roles: Dict[str, str] = {}
    directions: Dict[str, str] = {
        k: v["direction"] for k, v in manifest["metrics_spec"].items()
    }
    primary_metrics = [k for k, v in manifest["metrics_spec"].items() if v.get("primary")]
    proposed_methods = [m for m, obj in manifest["methods"].items() if obj.get("role") == "proposed"]
    default_proposed = proposed_methods[0] if len(proposed_methods) == 1 else None

    for mname, mobj in manifest["methods"].items():
        roles[mname] = mobj["role"]
        per_method_records[mname] = {}
        for skey, srec in mobj["seeds"].items():
            seed_int = int(skey)
            rec = load_json_strict(runs_dir / srec["metrics_path"])
            if not isinstance(rec, Mapping) or not isinstance(rec.get("metrics"), Mapping):
                raise ValueError(f"Invalid raw metrics file for {mname} seed {seed_int}: {srec['metrics_path']}")
            per_method_records[mname][seed_int] = dict(rec)

    return per_method_records, roles, directions, primary_metrics, default_proposed


def _scan_records_without_manifest(
    runs_dir: Path,
) -> Tuple[Dict[str, Dict[int, Dict[str, Any]]], Dict[str, str]]:
    per_method_records: Dict[str, Dict[int, Dict[str, Any]]] = {}
    roles: Dict[str, str] = {}
    for top_name, default_role in (("seeds", "proposed"), ("baselines", "baseline")):
        top_dir = runs_dir / top_name
        if not top_dir.is_dir():
            continue
        for method_dir in sorted(p for p in top_dir.iterdir() if p.is_dir()):
            mname = method_dir.name
            seed_map: Dict[int, Dict[str, Any]] = {}
            for sdir in sorted(p for p in method_dir.iterdir() if p.is_dir() and p.name.startswith("seed_")):
                mpath = sdir / "metrics.json"
                if not mpath.is_file():
                    continue
                seed_int = int(sdir.name[len("seed_"):])
                rec = load_json_strict(mpath)
                if not isinstance(rec, Mapping) or not isinstance(rec.get("metrics"), Mapping):
                    raise ValueError(f"Invalid raw metrics JSON: {mpath}")
                seed_map[seed_int] = dict(rec)
            if seed_map:
                per_method_records[mname] = seed_map
                sample_role = next(iter(seed_map.values())).get("role", default_role)
                roles[mname] = sample_role if sample_role in ALLOWED_ROLES else default_role
    if not per_method_records:
        raise ValueError(f"No raw metrics.json files found under {runs_dir}/{{seeds,baselines}}/<method>/seed_<S>/")
    return per_method_records, roles


def aggregate_runs(
    runs_dir: Path | str,
    proposed: Optional[str] = None,
    direction_override: Optional[Mapping[str, str]] = None,
    verify_files: bool = True,
    max_exact_n: int = MAX_EXACT_PERM_N,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    mc_seed: int = DEFAULT_MC_SEED,
    max_cap_usd: float = DEFAULT_HARD_CAP_USD,
) -> Dict[str, Any]:
    """Aggregate per-seed raw metrics into unbiased stats and paired comparisons."""
    root = Path(runs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {root}")

    manifest_path = root / "run_manifest.json"
    manifest_verified = False
    warnings: List[str] = []
    directions: Dict[str, str] = {}
    primary_metrics: List[str] = []
    default_proposed: Optional[str] = None
    manifest_sha: Optional[str] = None

    if manifest_path.is_file():
        manifest = load_json_strict(manifest_path)
        manifest_sha = sha256_file(manifest_path)
        val = validate_manifest(
            manifest,
            base_dir=root,
            verify_files=verify_files,
            max_cap_usd=max_cap_usd,
        )
        if not val.ok:
            raise ValueError("Manifest validation failed:\n  - " + "\n  - ".join(val.errors))
        warnings.extend(val.warnings)
        manifest_verified = verify_files
        per_method_records, roles, directions, primary_metrics, default_proposed = _load_records_from_manifest(
            root, manifest
        )
    else:
        warnings.append("run_manifest.json not found; aggregated from raw directory scan without SHA-256 verification")
        per_method_records, roles = _scan_records_without_manifest(root)
        prop_candidates = [m for m, r in roles.items() if r == "proposed"]
        if len(prop_candidates) == 1:
            default_proposed = prop_candidates[0]

    if direction_override:
        for k, v in direction_override.items():
            if v not in ALLOWED_DIRECTIONS:
                raise ValueError(f"Invalid direction override {k!r}: {v!r}")
            directions[k] = v

    proposed_name = proposed or default_proposed

    # Extract finite numeric metrics per method.
    method_summaries: Dict[str, Any] = {}
    metric_tables: Dict[str, Dict[str, Dict[int, float]]] = {}
    all_metrics: set[str] = set()

    for mname in sorted(per_method_records.keys()):
        smap = per_method_records[mname]
        seeds_sorted = sorted(smap.keys())
        if len(seeds_sorted) < MIN_SEEDS:
            raise ValueError(f"Method {mname!r} has only {len(seeds_sorted)} seeds (< {MIN_SEEDS})")
        # Collect metrics present across every seed of this method.
        common_keys = set.intersection(*(set(smap[s]["metrics"].keys()) for s in seeds_sorted))
        m_stats: Dict[str, Any] = {}
        for key in sorted(common_keys):
            raw_vals = [smap[s]["metrics"][key] for s in seeds_sorted]
            if not all(_is_finite_real(v) for v in raw_vals):
                continue
            vals = [float(v) for v in raw_vals]
            m_stats[key] = compute_sample_stats(vals)
            m_stats[key]["per_seed"] = {str(s): float(smap[s]["metrics"][key]) for s in seeds_sorted}
            metric_tables.setdefault(key, {})[mname] = {s: float(smap[s]["metrics"][key]) for s in seeds_sorted}
            all_metrics.add(key)

        method_summaries[mname] = {
            "role": roles.get(mname, "baseline"),
            "seeds": seeds_sorted,
            "metrics": m_stats,
        }

    # Paired comparisons against the proposed method.
    paired_comparisons: Dict[str, Any] = {}
    if proposed_name is not None:
        if proposed_name not in per_method_records:
            raise ValueError(f"Proposed method {proposed_name!r} not found in {sorted(per_method_records.keys())}")
        competitors = [m for m in sorted(per_method_records.keys()) if m != proposed_name]
        for metric_name in sorted(all_metrics):
            if metric_name not in directions:
                warnings.append(
                    f"Skipping paired comparison for {metric_name!r}: direction unspecified (pass in metrics_spec or --direction-map)"
                )
                continue
            if proposed_name not in metric_tables.get(metric_name, {}):
                continue
            comp_results: Dict[str, Any] = {}
            perm_ps: List[float] = []
            t_ps: List[float] = []
            wilc_ps: List[float] = []
            comp_keys: List[str] = []
            for comp in competitors:
                if comp not in metric_tables[metric_name]:
                    continue
                res = compute_paired_comparison(
                    ours_by_seed=metric_tables[metric_name][proposed_name],
                    base_by_seed=metric_tables[metric_name][comp],
                    direction=directions[metric_name],
                    max_exact_n=max_exact_n,
                    mc_samples=mc_samples,
                    mc_seed=mc_seed,
                )
                comp_results[comp] = res
                comp_keys.append(comp)
                perm_ps.append(res["permutation_sign_flip"]["pvalue"])
                t_ps.append(res["paired_t"]["pvalue"])
                wilc_ps.append(res["wilcoxon_signed_rank"]["pvalue"])
            if comp_keys:
                perm_adj = holm_bonferroni(perm_ps)
                t_adj = holm_bonferroni(t_ps)
                wilc_adj = holm_bonferroni(wilc_ps)
                for idx, comp in enumerate(comp_keys):
                    comp_results[comp]["holm_bonferroni"] = {
                        "family_size": len(comp_keys),
                        "permutation_sign_flip_adj_p": perm_adj[idx],
                        "paired_t_adj_p": t_adj[idx],
                        "wilcoxon_signed_rank_adj_p": wilc_adj[idx],
                    }
                paired_comparisons[metric_name] = comp_results

    result = {
        "schema_version": SCHEMA_VERSION,
        "runs_dir": str(root),
        "manifest_present": manifest_path.is_file(),
        "manifest_verified": manifest_verified,
        "manifest_sha256": manifest_sha,
        "proposed_method": proposed_name,
        "primary_metrics": primary_metrics,
        "methods": method_summaries,
        "paired_comparisons": paired_comparisons,
        "warnings": warnings,
    }
    assert_no_nonfinite(result)
    return result


# ---------------------------------------------------------------------------
# Comprehensive Self-Test
# ---------------------------------------------------------------------------


def _write_test_metrics(path: Path, method: str, role: str, seed: int, metrics: Dict[str, float]) -> Tuple[str, int]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": "selftest_qec_v2",
        "method": method,
        "role": role,
        "seed": seed,
        "metrics": metrics,
        "nonfinite_detected": False,
    }
    dump_json_strict(payload, path)
    return sha256_file(path), path.stat().st_size


def _build_synthetic_campaign(root: Path, seeds: Sequence[int]) -> Dict[str, Any]:
    split_hashes: Dict[str, str] = {}
    for split_name in REQUIRED_SPLITS:
        sp = root / "splits" / f"{split_name}.bin"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(f"synthetic-{split_name}-data\n", encoding="utf-8")
        split_hashes[split_name] = sha256_file(sp)

    # Proposed beats baseline_a on every seed; baseline_b is slightly better than baseline_a.
    ours_vals = [0.010, 0.012, 0.009, 0.011, 0.008]
    base_a_vals = [0.025, 0.028, 0.021, 0.026, 0.020]
    base_b_vals = [0.015, 0.016, 0.014, 0.017, 0.013]

    methods_obj: Dict[str, Any] = {}
    for mname, role, vals, params, flops in (
        ("metriplectic_v2", "proposed", ours_vals, 12800, 42000),
        ("baseline_a", "baseline", base_a_vals, 13000, 45000),
        ("baseline_b", "baseline", base_b_vals, 15000, 52000),
    ):
        top = "seeds" if role == "proposed" else "baselines"
        seed_entries: Dict[str, Any] = {}
        for idx, s in enumerate(seeds):
            rel = f"{top}/{mname}/seed_{s}/metrics.json"
            msha, _ = _write_test_metrics(
                root / rel,
                mname,
                role,
                s,
                {"ler": vals[idx], "norm_drift_max": 1.2e-7},
            )
            art_rel = f"{top}/{mname}/seed_{s}/history.csv"
            art_path = root / art_rel
            art_path.write_text("epoch,val_ler\n1,0.02\n", encoding="utf-8")
            seed_entries[str(s)] = {
                "metrics_path": rel,
                "metrics_sha256": msha,
                "artifacts": [
                    {
                        "path": art_rel,
                        "sha256": sha256_file(art_path),
                        "bytes": art_path.stat().st_size,
                        "kind": "history_csv",
                    }
                ],
            }
        methods_obj[mname] = {
            "role": role,
            "param_count": params,
            "flops_per_sample": flops,
            "seeds": seed_entries,
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": "selftest_qec_v2",
        "domain": "qec",
        "created_utc": "2026-12-22T05:00:00Z",
        "status": "complete",
        "seeds": list(seeds),
        "code": {
            "git_commit": "0123456789abcdef0123456789abcdef01234567",
            "git_dirty": False,
            "code_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "split_manifest_sha256": "c" * 64,
        },
        "hardware": {
            "host": "orx-h100-test",
            "gpu_model": "NVIDIA H100 80GB HBM3",
            "gpu_count": 1,
            "cpu_model": "AMD EPYC 9654",
            "avx512_flags": ["avx512f", "avx512dq"],
            "cuda_version": "12.4",
            "driver_version": "550.54.15",
            "torch_version": "2.4.0",
            "python_version": "3.11.9",
            "os_kernel": "Linux 6.1.0",
        },
        "metrics_spec": {
            "ler": {"direction": "lower_is_better", "unit": "prob", "primary": True},
            "norm_drift_max": {"direction": "lower_is_better", "unit": "abs", "primary": False},
        },
        "splits": {
            k: {"sha256": v, "num_samples": 10000 if k == "train" else 2000}
            for k, v in split_hashes.items()
        },
        "budget": {
            "soft_warn_usd": 35.0,
            "hard_cap_usd": 50.0,
            "actual_usd": 12.4,
            "gpu_hours": 3.5,
        },
        "methods": methods_obj,
        "xray": {"max_parity_abs_err": 2.4e-6, "hidden_lut_detected": False},
        "benchmark": {"batch_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536]},
    }
    dump_json_strict(manifest, root / "run_manifest.json")
    return manifest


def _mutate(base: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(base))


def run_self_test() -> int:
    checks = 0

    # 1. Verify exact Student-t table for EVERY n in 5..30 against beta inversion.
    for n, ref in STUDENT_T_975_BY_N.items():
        computed = student_t_crit_95_exact(n - 1)
        assert abs(computed - ref) < 1e-6, f"t_crit mismatch at n={n} (df={n-1}): {computed} vs {ref}"
        checks += 1
    assert abs(student_t_crit_95_exact(100) - 1.983971518) < 1e-6
    checks += 1

    # 2. Verify unbiased sample stats on [2, 4, 4, 4, 5, 5, 7, 9] (mean=5, var_ddof1=32/7).
    st = compute_sample_stats([2, 4, 4, 4, 5, 5, 7, 9])
    assert abs(st["mean"] - 5.0) < 1e-12
    assert abs(st["var"] - 32.0 / 7.0) < 1e-12
    assert abs(st["std"] - math.sqrt(32.0 / 7.0)) < 1e-12
    assert abs(st["sem"] - math.sqrt(32.0 / 56.0)) < 1e-12
    assert abs(st["ci95_low"] - (5.0 - STUDENT_T_975_BY_N[8] * st["sem"])) < 1e-12
    assert abs(st["ci95_high"] - (5.0 + STUDENT_T_975_BY_N[8] * st["sem"])) < 1e-12
    checks += 1

    # 3. Verify exact sign-flip permutation & Wilcoxon p-values.
    p_all_pos = exact_paired_sign_flip_pvalue([1, 2, 3, 4, 5])
    assert p_all_pos["method"] == "exact"
    assert abs(p_all_pos["pvalue"] - 2.0 / 32.0) < 1e-12
    p_sym = exact_paired_sign_flip_pvalue([-2, -1, 0, 1, 2])
    assert abs(p_sym["pvalue"] - 1.0) < 1e-12
    w_all_pos = exact_wilcoxon_signed_rank_pvalue([1, 2, 3, 4, 5])
    assert w_all_pos["method"] == "exact_dp"
    assert abs(w_all_pos["pvalue"] - 2.0 / 32.0) < 1e-12
    w_tied = exact_wilcoxon_signed_rank_pvalue([1, 1, 2, 2, 3])
    assert w_tied["has_ties"] is True and w_tied["method"] == "exact_dp_tied"
    assert abs(w_tied["pvalue"] - 2.0 / 32.0) < 1e-12
    checks += 1

    # 4. Zero-variance degenerate paired differences serialize strictly without Inf/NaN.
    deg_eq = compute_paired_comparison(
        {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5},
        {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5},
        "lower_is_better",
    )
    assert deg_eq["paired_t"]["pvalue"] == 1.0 and deg_eq["effect_size"]["cohens_dz_ours_minus_base"] == 0.0
    _ = dump_json_strict(deg_eq)

    deg_const = compute_paired_comparison(
        {1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1, 5: 0.1},
        {1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2, 5: 0.2},
        "lower_is_better",
    )
    assert deg_const["paired_t"]["t_stat"] is None
    assert deg_const["paired_t"]["degenerate_zero_variance"] is True
    assert deg_const["paired_t"]["pvalue"] == 0.0
    assert abs(deg_const["permutation_sign_flip"]["pvalue"] - 0.0625) < 1e-12
    _ = dump_json_strict(deg_const)
    checks += 1

    # 5. Strict non-finite serialization & parsing rejection.
    for bad in (float("nan"), float("inf"), float("-inf")):
        try:
            dump_json_strict({"x": bad})
            raise AssertionError(f"dump_json_strict accepted {bad}")
        except ValueError:
            pass
    checks += 1

    # 6. Holm-Bonferroni check.
    adj = holm_bonferroni([0.04, 0.01, 0.03])
    assert [round(x, 6) for x in adj] == [0.06, 0.03, 0.06]
    checks += 1

    # 7. Full temp campaign: valid pass, negative schema/hash/leakage tests, and --aggregate.
    with tempfile.TemporaryDirectory(prefix="manifest_selftest_") as tmp:
        root = Path(tmp)
        seeds = [42, 137, 256, 512, 1024]
        valid = _build_synthetic_campaign(root, seeds)

        res_ok = validate_manifest(valid, base_dir=root, verify_files=True)
        assert res_ok.ok, f"Expected valid manifest to pass, got errors: {res_ok.errors}"
        assert res_ok.files_verified == len(seeds) * 3 * 2  # metrics + history per seed per method
        checks += 1

        # Reject < 5 seeds
        bad = _mutate(valid)
        bad["seeds"] = [42, 137, 256, 512]
        assert not validate_manifest(bad).ok

        # Reject duplicate seeds
        bad = _mutate(valid)
        bad["seeds"] = [42, 137, 256, 512, 42]
        assert not validate_manifest(bad).ok

        # Reject boolean masquerading as int seed
        bad = _mutate(valid)
        bad["seeds"] = [True, 137, 256, 512, 1024]
        assert not validate_manifest(bad).ok

        # Reject missing seed in baseline
        bad = _mutate(valid)
        del bad["methods"]["baseline_a"]["seeds"]["1024"]
        assert not validate_manifest(bad).ok

        # Reject extra unregistered seed in method
        bad = _mutate(valid)
        bad["methods"]["baseline_a"]["seeds"]["9999"] = bad["methods"]["baseline_a"]["seeds"]["42"]
        assert not validate_manifest(bad).ok

        # Reject split SHA-256 leakage
        bad = _mutate(valid)
        bad["splits"]["ood_test"]["sha256"] = bad["splits"]["train"]["sha256"]
        assert not validate_manifest(bad).ok

        # Reject path traversal
        bad = _mutate(valid)
        bad["methods"]["metriplectic_v2"]["seeds"]["42"]["metrics_path"] = "../escape.json"
        assert not validate_manifest(bad).ok

        # Reject SHA-256 mismatch when verifying files
        bad = _mutate(valid)
        bad["methods"]["metriplectic_v2"]["seeds"]["42"]["metrics_sha256"] = "0" * 64
        assert not validate_manifest(bad, base_dir=root, verify_files=True).ok

        # Reject budget > $50 hard cap policy
        bad = _mutate(valid)
        bad["budget"]["hard_cap_usd"] = 75.0
        assert not validate_manifest(bad).ok

        # Reject X-Ray parity >= 1e-5 or hidden LUT
        bad = _mutate(valid)
        bad["xray"]["max_parity_abs_err"] = 2.0e-5
        assert not validate_manifest(bad).ok
        bad = _mutate(valid)
        bad["xray"]["hidden_lut_detected"] = True
        assert not validate_manifest(bad).ok

        # Reject NaN token inside JSON file
        nan_file = root / "bad_nan.json"
        nan_file.write_text('{"x": NaN}\n', encoding="utf-8")
        try:
            load_json_strict(nan_file)
            raise AssertionError("load_json_strict accepted NaN")
        except ValueError:
            pass
        checks += 1

        # End-to-end manifest-driven --aggregate
        agg = aggregate_runs(root, verify_files=True)
        assert agg["manifest_verified"] is True
        assert agg["proposed_method"] == "metriplectic_v2"
        comp_a = agg["paired_comparisons"]["ler"]["baseline_a"]
        assert comp_a["wins_ties_losses"] == {"wins": 5, "ties": 0, "losses": 0}
        assert abs(comp_a["permutation_sign_flip"]["pvalue"] - 0.0625) < 1e-12
        assert comp_a["paired_t"]["pvalue"] < 0.01
        assert comp_a["effect_size"]["cohens_dz_improvement"] > 0.0
        assert "holm_bonferroni" in comp_a
        assert comp_a["holm_bonferroni"]["family_size"] == 2
        _ = dump_json_strict(agg, root / "aggregated" / "summary_tables.json")
        checks += 1

        # End-to-end raw directory-scan fallback (no manifest)
        (root / "run_manifest.json").unlink()
        agg_scan = aggregate_runs(root, direction_override={"ler": "lower_is_better"})
        assert agg_scan["manifest_present"] is False
        assert agg_scan["manifest_verified"] is False
        assert agg_scan["paired_comparisons"]["ler"]["baseline_b"]["wins_ties_losses"]["wins"] == 5
        checks += 1

    print(f"SELF-TEST PASS ({checks} check groups passed; t_crit verified for n=5..30).")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate campaign run_manifest.json and aggregate multi-seed raw metrics."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", metavar="MANIFEST_JSON", help="Validate a run_manifest.json file.")
    mode.add_argument("--aggregate", metavar="RUNS_DIR", help="Aggregate raw per-seed JSON records in RUNS_DIR.")
    mode.add_argument("--self-test", action="store_true", help="Run built-in verification self-test.")

    parser.add_argument("--base-dir", metavar="DIR", help="Base directory for relative artifact paths during --validate.")
    parser.add_argument("--verify-files", action="store_true", help="Verify SHA-256 checksums and parse raw metric files.")
    parser.add_argument("--no-verify-files", action="store_true", help="Skip SHA-256 file verification during --aggregate.")
    parser.add_argument("--proposed", metavar="METHOD", help="Proposed method name for paired comparisons.")
    parser.add_argument("--direction-map", metavar="JSON", help="Optional JSON mapping metric_name -> lower_is_better|higher_is_better.")
    parser.add_argument("--max-cap-usd", type=float, default=DEFAULT_HARD_CAP_USD, help="Policy hard budget cap in USD (default: 50.0).")
    parser.add_argument("--output", metavar="JSON_OUT", help="Write JSON output strictly (allow_nan=False) to file.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.validate:
        manifest_path = Path(args.validate)
        try:
            manifest = load_json_strict(manifest_path)
        except Exception as exc:  # noqa: BLE001
            out = {"ok": False, "error_count": 1, "errors": [f"Failed to parse manifest strictly: {exc}"], "warnings": []}
            text = dump_json_strict(out, args.output)
            if not args.output:
                sys.stdout.write(text)
            return 1

        base_dir = Path(args.base_dir) if args.base_dir else manifest_path.parent
        res = validate_manifest(
            manifest,
            base_dir=base_dir,
            verify_files=bool(args.verify_files),
            max_cap_usd=args.max_cap_usd,
        )
        text = dump_json_strict(res.to_dict(), args.output)
        if not args.output:
            sys.stdout.write(text)
        return 0 if res.ok else 1

    if args.aggregate:
        dir_override = None
        if args.direction_map:
            raw_map = load_json_strict(args.direction_map)
            if not isinstance(raw_map, Mapping):
                raise ValueError("--direction-map file must contain a JSON object")
            dir_override = dict(raw_map)
        try:
            agg = aggregate_runs(
                runs_dir=Path(args.aggregate),
                proposed=args.proposed,
                direction_override=dir_override,
                verify_files=not args.no_verify_files,
                max_cap_usd=args.max_cap_usd,
            )
        except Exception as exc:  # noqa: BLE001
            err_out = {"ok": False, "error": str(exc)}
            text = dump_json_strict(err_out, args.output)
            if not args.output:
                sys.stdout.write(text)
            return 1
        text = dump_json_strict(agg, args.output)
        if not args.output:
            sys.stdout.write(text)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
