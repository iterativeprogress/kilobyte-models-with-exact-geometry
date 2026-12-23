"""Audit-proof statistical and strict-JSON utilities for multi-seed experiments.

Pure Python standard library implementation (zero required third-party packages).
Optional scipy cross-checks are never required at runtime.
"""

from __future__ import annotations

import decimal
import hashlib
import json
import math
import numbers
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

PathLike = Union[str, Path]

# Exact two-sided normal critical value for alpha = 0.05 (df -> inf).
Z_95: float = 1.959963984540054


# ---------------------------------------------------------------------------
# Strict JSON Validation & Atomic Persistence
# ---------------------------------------------------------------------------


def _validate_finite_float(val: float, path: str) -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float {val!r} at JSON path {path}")
    # Canonicalize -0.0 to 0.0 for deterministic serialization.
    return 0.0 if val == 0.0 else val


def sanitize_and_validate_json(
    obj: Any,
    *,
    _path: str = "$",
    _seen: Optional[set[int]] = None,
) -> Any:
    """Recursively validate and normalize an object for strict RFC 8259 JSON.

    Raises ``ValueError`` on ANY ``NaN``, ``+Inf``, ``-Inf``, non-finite
    ``Decimal``, complex number, circular reference, non-string dict key, or
    unsupported value type.
    """
    if _seen is None:
        _seen = set()

    if obj is None or isinstance(obj, bool):
        return obj

    if isinstance(obj, str):
        return obj

    if isinstance(obj, numbers.Integral):
        return int(obj)

    if isinstance(obj, decimal.Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal {obj!r} at JSON path {_path}")
        fval = float(obj)
        return _validate_finite_float(fval, _path)

    if isinstance(obj, numbers.Real):
        return _validate_finite_float(float(obj), _path)

    if isinstance(obj, complex):
        raise ValueError(f"Unsupported complex value {obj!r} at JSON path {_path}")

    if isinstance(obj, dict):
        obj_id = id(obj)
        if obj_id in _seen:
            raise ValueError(f"Circular reference detected at JSON path {_path}")
        _seen.add(obj_id)
        try:
            out: Dict[str, Any] = {}
            for k, v in obj.items():
                if isinstance(k, bool) or not isinstance(k, str):
                    if isinstance(k, (float, decimal.Decimal)):
                        fv = float(k)
                        if not math.isfinite(fv):
                            raise ValueError(
                                f"Non-finite numeric dict key {k!r} at JSON path {_path}"
                            )
                    raise ValueError(
                        f"JSON dict key must be str, got {type(k).__name__} ({k!r}) at {_path}"
                    )
                child_path = f"{_path}.{k}"
                out[k] = sanitize_and_validate_json(v, _path=child_path, _seen=_seen)
            return out
        finally:
            _seen.remove(obj_id)

    if isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in _seen:
            raise ValueError(f"Circular reference detected at JSON path {_path}")
        _seen.add(obj_id)
        try:
            return [
                sanitize_and_validate_json(v, _path=f"{_path}[{i}]", _seen=_seen)
                for i, v in enumerate(obj)
            ]
        finally:
            _seen.remove(obj_id)

    raise ValueError(
        f"Unsupported type {type(obj).__name__} ({obj!r}) at JSON path {_path}"
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Disallowed non-finite JSON token: {token!r}")


def load_json_strict(path: PathLike) -> Any:
    """Load JSON strictly, rejecting NaN, Infinity, and -Infinity tokens."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh, parse_constant=_reject_json_constant)
    return sanitize_and_validate_json(data)


def sha256_file(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: PathLike, data: bytes) -> str:
    """Atomically write bytes via temp file + fsync + os.replace; return SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
        # Best-effort directory fsync for crash durability.
        try:
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return hashlib.sha256(data).hexdigest()


def dump_json_strict(path: PathLike, obj: Any) -> str:
    """Validate strictly, write JSON atomically (tmp -> fsync -> replace), return SHA-256."""
    clean = sanitize_and_validate_json(obj)
    text = json.dumps(clean, allow_nan=False, indent=2, sort_keys=True) + "\n"
    return atomic_write_bytes(path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Exact Pure-Python Student-t Distribution (Regularized Incomplete Beta)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the regularized incomplete beta."""
    max_iter = 300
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

    raise RuntimeError(f"betacf did not converge for a={a}, b={b}, x={x}")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for a, b > 0, x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if log_bt < -745.0:
        bt = 0.0
    else:
        bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided p-value for Student's t-distribution with df > 0."""
    if not math.isfinite(t_stat) or not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"Expected finite t_stat and df > 0, got t={t_stat}, df={df}")
    if t_stat == 0.0:
        return 1.0
    # Use exact closed forms for df=1 and df=2; incomplete beta otherwise.
    at = abs(t_stat)
    if df == 1.0:
        return max(0.0, min(1.0, 2.0 * math.atan2(1.0, at) / math.pi))
    if df == 2.0:
        return max(0.0, min(1.0, 1.0 - at / math.hypot(at, math.sqrt(2.0))))
    x = df / (df + t_stat * t_stat)
    return regularized_incomplete_beta(0.5 * df, 0.5, x)


def _solve_student_t_critical(df: int, alpha: float = 0.05) -> float:
    """Solve P(|T_df| >= t_crit) = alpha to ~1e-13 accuracy via bisection."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    # Exact closed forms for df=1 and df=2.
    if df == 1:
        return math.tan(0.5 * math.pi * (1.0 - alpha))
    if df == 2:
        q = 1.0 - alpha
        return q * math.sqrt(2.0 / (1.0 - q * q))
    # Bracket upper bound starting from normal approximation.
    lo = 0.0
    hi = max(4.0, Z_95 + 2.0)
    while student_t_two_sided_p(hi, float(df)) > alpha:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, float(df)) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-14 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


# Precomputed exact two-sided alpha=0.05 Student-t critical values for df=1..100.
_T95_TABLE: Dict[int, float] = {df: _solve_student_t_critical(df, 0.05) for df in range(1, 101)}


def student_t_critical_95(df: int) -> float:
    """Return exact two-sided 95% Student-t critical value (alpha=0.05) for integer df >= 1."""
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise ValueError(f"df must be a positive integer, got {df!r}")
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    return _solve_student_t_critical(df, 0.05)


# ---------------------------------------------------------------------------
# Seed Validation & Summary Statistics
# ---------------------------------------------------------------------------


def _as_finite_float_list(values: Sequence[float], name: str = "values") -> List[float]:
    out: List[float] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise ValueError(f"{name}[{i}] must be a real number, got {type(v).__name__} ({v!r})")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{i}] is non-finite: {fv!r}")
        out.append(0.0 if fv == 0.0 else fv)
    return out


def _percentile_linear(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated percentile (matching numpy.percentile default), q in [0, 100]."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _sample_mean(vals: List[float]) -> float:
    return math.fsum(vals) / len(vals)


def _sample_var_unbiased(vals: List[float], mean: float) -> float:
    # ddof = 1 unbiased sample variance (never ddof = 0).
    n = len(vals)
    if n < 2:
        raise ValueError("Sample variance (ddof=1) requires at least 2 values")
    return math.fsum((x - mean) ** 2 for x in vals) / (n - 1)


def summarize_seeds(values: Sequence[float]) -> Dict[str, Any]:
    """Compute audit-proof multi-seed summary statistics (strictly ddof=1).

    Returns a strictly JSON-safe dict with ``n``, ``mean``, ``std`` (ddof=1),
    ``ddof``, ``sem``, ``t_crit_95``, ``ci95_halfwidth``, ``ci95_low``,
    ``ci95_high``, ``median``, ``q25``, ``q75``, ``iqr``, ``min``, and ``max``.
    For ``n == 1``, dispersion/CI fields are ``None`` (never ``0.0`` or ``NaN``).
    """
    vals = _as_finite_float_list(values, "values")
    n = len(vals)
    if n == 0:
        raise ValueError("summarize_seeds requires at least 1 value")

    sorted_vals = sorted(vals)
    mean = _sample_mean(vals)
    q25 = _percentile_linear(sorted_vals, 25.0)
    median = _percentile_linear(sorted_vals, 50.0)
    q75 = _percentile_linear(sorted_vals, 75.0)
    iqr = q75 - q25

    if n >= 2:
        var = _sample_var_unbiased(vals, mean)
        std: Optional[float] = math.sqrt(var)
        sem: Optional[float] = std / math.sqrt(n)
        t_crit: Optional[float] = student_t_critical_95(n - 1)
        ci_hw: Optional[float] = t_crit * sem
        ci_lo: Optional[float] = mean - ci_hw
        ci_hi: Optional[float] = mean + ci_hw
    else:
        std = None
        sem = None
        t_crit = None
        ci_hw = None
        ci_lo = None
        ci_hi = None

    return sanitize_and_validate_json(
        {
            "n": n,
            "ddof": 1,
            "mean": mean,
            "std": std,
            "sem": sem,
            "t_crit_95": t_crit,
            "ci95_halfwidth": ci_hw,
            "ci95_low": ci_lo,
            "ci95_high": ci_hi,
            "median": median,
            "q25": q25,
            "q75": q75,
            "iqr": iqr,
            "min": sorted_vals[0],
            "max": sorted_vals[-1],
        }
    )


# ---------------------------------------------------------------------------
# Paired Comparisons, Effect Sizes, Exact Sign-Flip Permutation, Holm-Bonferroni
# ---------------------------------------------------------------------------


def _exact_sign_flip_pvalue(diffs: List[float]) -> Tuple[float, int]:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n flips.

    Exploits sign symmetry (fixing the first non-zero diff to +1 halves the tree)
    and ignores exact zeros (which double both numerator and denominator).
    """
    obs_abs = abs(math.fsum(diffs))
    if obs_abs == 0.0:
        return 1.0, 1 << len(diffs)

    nz = [abs(d) for d in diffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0, 1 << len(diffs)

    # Sort descending to maximize early branch pruning.
    nz.sort(reverse=True)
    suffix = [0.0] * (m + 1)
    for i in range(m - 1, -1, -1):
        suffix[i] = suffix[i + 1] + nz[i]

    tol = 1.0e-12 * max(1.0, suffix[0])
    threshold = obs_abs - tol

    # Fix s_0 = +1 (symmetric pairs (s, -s) share identical |sum|).
    total_half = 1 << (m - 1)
    exceed_half = 0

    def dfs(idx: int, acc: float) -> None:
        nonlocal exceed_half
        rem = suffix[idx]
        abs_acc = abs(acc)
        if abs_acc - rem >= threshold:
            exceed_half += 1 << (m - idx)
            return
        if abs_acc + rem < threshold:
            return
        val = nz[idx]
        dfs(idx + 1, acc + val)
        dfs(idx + 1, acc - val)

    dfs(1, nz[0])
    return exceed_half / total_half, 1 << len(diffs)


def _mc_sign_flip_pvalue(
    diffs: List[float],
    n_samples: int,
    seed: int,
) -> Tuple[float, int]:
    """Deterministic Monte Carlo two-sided sign-flip permutation p-value.

    Uses Phipson-Smyth (exceed + 1) / (n_samples + 1) so the estimate is strictly
    valid and never falsely reports 0.0.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    obs_abs = abs(math.fsum(diffs))
    if obs_abs == 0.0:
        return 1.0, n_samples
    nz = [abs(d) for d in diffs if d != 0.0]
    if not nz:
        return 1.0, n_samples
    tol = 1.0e-12 * max(1.0, math.fsum(nz))
    threshold = obs_abs - tol
    rng = random.Random(seed)
    exceed = 0
    for _ in range(n_samples):
        s = math.fsum(v if rng.getrandbits(1) else -v for v in nz)
        if abs(s) >= threshold:
            exceed += 1
    return (exceed + 1) / (n_samples + 1), n_samples


def _hedges_j(df: int) -> Optional[float]:
    """Exact Hedges' small-sample bias correction factor J(df) = Gamma(df/2)/(sqrt(df/2)*Gamma((df-1)/2))."""
    if df < 2:
        return None
    log_j = math.lgamma(0.5 * df) - 0.5 * math.log(0.5 * df) - math.lgamma(0.5 * (df - 1))
    return math.exp(log_j)


def compare_paired_seeds(
    ours: Sequence[float],
    baseline: Sequence[float],
    lower_is_better: bool = True,
    *,
    mc_samples: int = 20000,
    mc_seed: int = 0,
) -> Dict[str, Any]:
    """Compare paired multi-seed observations (``ours`` vs ``baseline``).

    Reports:
      - ``mean_diff`` = mean(ours - baseline)
      - ``mean_improvement`` = positive when ``ours`` beats ``baseline``
      - ``relative_improvement`` = mean_improvement / |mean_baseline| (if nonzero)
      - ``cohens_d_paired`` = mean_diff / std_diff (ddof=1)
      - ``hedges_g_paired`` = exact J(n-1) * cohens_d_paired (for n >= 3)
      - ``hedges_g_improvement`` = sign-aligned so positive means ``ours`` better
      - ``p_perm``: exact two-sided sign-flip permutation p-value over all 2^n flips
        for ``n <= 16``, deterministic Monte Carlo for ``n > 16``.
      - ``paired_t_stat``, ``paired_df``, ``paired_t_pvalue``
      - ``welch_t_stat``, ``welch_df``, ``welch_t_pvalue``
    """
    o_vals = _as_finite_float_list(ours, "ours")
    b_vals = _as_finite_float_list(baseline, "baseline")
    if len(o_vals) != len(b_vals):
        raise ValueError(
            f"Paired comparison requires equal lengths, got len(ours)={len(o_vals)} vs len(baseline)={len(b_vals)}"
        )
    n = len(o_vals)
    if n == 0:
        raise ValueError("compare_paired_seeds requires at least 1 paired observation")

    diffs = [o - b for o, b in zip(o_vals, b_vals)]
    improvements = [b - o if lower_is_better else o - b for o, b in zip(o_vals, b_vals)]

    ours_summary = summarize_seeds(o_vals)
    base_summary = summarize_seeds(b_vals)
    diff_summary = summarize_seeds(diffs)

    mean_o = ours_summary["mean"]
    mean_b = base_summary["mean"]
    mean_diff = diff_summary["mean"]
    mean_imp = _sample_mean(improvements)

    if abs(mean_b) > 0.0:
        rel_imp: Optional[float] = mean_imp / abs(mean_b)
        ratio_ob: Optional[float] = mean_o / mean_b
    else:
        rel_imp = None
        ratio_ob = None

    std_diff: Optional[float] = diff_summary["std"]
    zero_var_diffs = False
    cohens_d: Optional[float] = None
    hedges_g: Optional[float] = None
    hedges_g_imp: Optional[float] = None
    paired_t: Optional[float] = None
    paired_df: Optional[int] = n - 1 if n >= 2 else None
    paired_p: Optional[float] = None

    if n >= 2 and std_diff is not None:
        if std_diff == 0.0:
            zero_var_diffs = True
            if mean_diff == 0.0:
                cohens_d = 0.0
                j = _hedges_j(n - 1)
                hedges_g = 0.0 if j is not None else None
                hedges_g_imp = 0.0 if j is not None else None
                paired_t = 0.0
                paired_p = 1.0
            else:
                # Constant nonzero diffs: t and d diverge; emit None (never Inf/NaN).
                cohens_d = None
                hedges_g = None
                hedges_g_imp = None
                paired_t = None
                paired_p = None
        else:
            cohens_d = mean_diff / std_diff
            j = _hedges_j(n - 1)
            if j is not None:
                hedges_g = j * cohens_d
                hedges_g_imp = -hedges_g if lower_is_better else hedges_g
            paired_t = mean_diff / (std_diff / math.sqrt(n))
            paired_p = student_t_two_sided_p(paired_t, float(n - 1))

    # Welch's unequal-variance t-test (unpaired reference statistic).
    welch_t: Optional[float] = None
    welch_df: Optional[float] = None
    welch_p: Optional[float] = None
    if n >= 2:
        var_o = _sample_var_unbiased(o_vals, mean_o)
        var_b = _sample_var_unbiased(b_vals, mean_b)
        se_o2 = var_o / n
        se_b2 = var_b / n
        se2 = se_o2 + se_b2
        if se2 == 0.0:
            if mean_diff == 0.0:
                welch_t = 0.0
                welch_df = float(2 * n - 2)
                welch_p = 1.0
        else:
            welch_t = mean_diff / math.sqrt(se2)
            denom = (se_o2 * se_o2) / (n - 1) + (se_b2 * se_b2) / (n - 1)
            welch_df = (se2 * se2) / denom
            welch_p = student_t_two_sided_p(welch_t, welch_df)

    if n <= 16:
        p_perm, n_trials = _exact_sign_flip_pvalue(diffs)
        perm_method = "exact"
    else:
        p_perm, n_trials = _mc_sign_flip_pvalue(diffs, n_samples=mc_samples, seed=mc_seed)
        perm_method = "monte_carlo"

    n_wins = sum(1 for imp in improvements if imp > 0.0)
    n_ties = sum(1 for imp in improvements if imp == 0.0)
    n_losses = sum(1 for imp in improvements if imp < 0.0)

    return sanitize_and_validate_json(
        {
            "n": n,
            "lower_is_better": bool(lower_is_better),
            "mean_ours": mean_o,
            "mean_baseline": mean_b,
            "mean_diff": mean_diff,
            "mean_improvement": mean_imp,
            "std_diff": std_diff,
            "zero_variance_diffs": zero_var_diffs,
            "relative_improvement": rel_imp,
            "ratio_ours_over_baseline": ratio_ob,
            "cohens_d_paired": cohens_d,
            "hedges_g_paired": hedges_g,
            "hedges_g_improvement": hedges_g_imp,
            "p_perm": p_perm,
            "permutation_method": perm_method,
            "permutation_n_trials": n_trials,
            "paired_t_stat": paired_t,
            "paired_df": paired_df,
            "paired_t_pvalue": paired_p,
            "welch_t_stat": welch_t,
            "welch_df": welch_df,
            "welch_t_pvalue": welch_p,
            "n_wins": n_wins,
            "n_ties": n_ties,
            "n_losses": n_losses,
            "ours_summary": ours_summary,
            "baseline_summary": base_summary,
            "diff_summary": diff_summary,
        }
    )


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Return Holm-Bonferroni step-down adjusted p-values in original input order."""
    p_vals = _as_finite_float_list(p_values, "p_values")
    m = len(p_vals)
    if m == 0:
        return []
    for i, p in enumerate(p_vals):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p_values[{i}] must be in [0, 1], got {p!r}")

    order = sorted(range(m), key=lambda idx: p_vals[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * p_vals[orig_idx]
        if scaled > running_max:
            running_max = scaled
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted
