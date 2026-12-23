"""Two-level pre-registered statistical inference & falsification gate for 3D MHD LES.

Implements ARCHITECTURE_MATH_SPEC.md §7.2 verbatim:
  - Level 1: Trajectory-level paired exact 2^n sign-flip permutation (n <= 16)
    or deterministic Phipson-Smyth Monte Carlo (n > 16, 100,000 resamples) plus
    paired Wilcoxon signed-rank test on seed-averaged trajectory scores, with
    7-way Holm-Bonferroni correction across {B1, B2b, B3, B4, B5, B6, B7}.
  - Level 2: Deterministic 10,000-resample hierarchical (seed, trajectory)
    cluster bootstrap 95% CIs + descriptive multi-seed mean +/- ddof=1 SD and
    exact Student-t 95% CI, transparently reporting survived/diverged seeds.
  - Pre-registered 4-prong Central Falsification Criterion (a)-(d).
"""

from __future__ import annotations

import math
import numbers
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:
    from .stats_utils import (
        _exact_sign_flip_pvalue,
        _percentile_linear,
        compare_paired_seeds,
        sanitize_and_validate_json,
        student_t_critical_95,
        student_t_two_sided_p,
        summarize_seeds,
    )
except ImportError:
    from stats_utils import (  # type: ignore[no-redef]
        _exact_sign_flip_pvalue,
        _percentile_linear,
        compare_paired_seeds,
        sanitize_and_validate_json,
        student_t_critical_95,
        student_t_two_sided_p,
        summarize_seeds,
    )

PRIMARY_CLASSICAL_OPPONENTS: Tuple[str, ...] = ("B1", "B2b")
PRIMARY_NEURAL_OPPONENTS: Tuple[str, ...] = ("B3", "B4", "B5", "B6", "B7")
PRIMARY_OPPONENTS: Tuple[str, ...] = PRIMARY_CLASSICAL_OPPONENTS + PRIMARY_NEURAL_OPPONENTS

DEFAULT_FALSIFICATION_THRESHOLDS: Dict[str, Any] = {
    "min_rel_imp_classical": 0.25,
    "min_rel_imp_neural": 0.20,
    "alpha": 0.05,
    "max_ledger_drift_fp32": 1.0e-5,
    "min_baseline_blowups_exempt": 3,
    "min_total_seeds_for_exempt": 5,
    "lean_required_theorems": 111,
    "lean_required_kernels": 4,
    "max_tier_promotion_latency_us": 15.0,
}

SeedTrajInput = Union[
    Sequence[Sequence[Optional[float]]],
    Mapping[Any, Sequence[Optional[float]]],
    Mapping[Any, Mapping[Any, Optional[float]]],
]


# ---------------------------------------------------------------------------
# Input Normalization (Divergence-Safe: None / NaN = Diverged, +/-Inf Rejected)
# ---------------------------------------------------------------------------


def _parse_optional_score(val: Any, label: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{label} must be real or None, got {type(val).__name__} ({val!r})")
    fv = float(val)
    if math.isnan(fv):
        return None
    if math.isinf(fv):
        raise ValueError(f"{label} contains infinite value {fv!r}; encode blow-ups as None/NaN")
    return 0.0 if fv == 0.0 else fv


def _normalize_seed_traj(
    data: SeedTrajInput,
    name: str,
) -> Tuple[List[Any], List[Any], List[List[Optional[float]]]]:
    """Normalize (seed, trajectory) scores to ``(seed_ids, traj_ids, matrix)``."""
    if isinstance(data, Mapping):
        if not data:
            raise ValueError(f"{name} cannot be empty")
        seed_ids = sorted(data.keys(), key=lambda x: (str(type(x)), str(x)))
        first = data[seed_ids[0]]
        if isinstance(first, Mapping):
            traj_set = set()
            for sid in seed_ids:
                row = data[sid]
                if not isinstance(row, Mapping):
                    raise ValueError(f"{name}[{sid!r}] expected Mapping to match first row")
                traj_set.update(row.keys())
            traj_ids = sorted(traj_set, key=lambda x: (str(type(x)), str(x)))
            if not traj_ids:
                raise ValueError(f"{name} has zero trajectories")
            mat: List[List[Optional[float]]] = []
            for sid in seed_ids:
                row_map = data[sid]
                mat.append(
                    [
                        _parse_optional_score(row_map.get(tid, None), f"{name}[{sid!r}][{tid!r}]")
                        for tid in traj_ids
                    ]
                )
            return seed_ids, traj_ids, mat

        # Mapping[seed_id, Sequence[score]]
        n_traj: Optional[int] = None
        mat = []
        for sid in seed_ids:
            seq = data[sid]
            if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
                raise ValueError(f"{name}[{sid!r}] must be a sequence or mapping")
            if n_traj is None:
                n_traj = len(seq)
            elif len(seq) != n_traj:
                raise ValueError(
                    f"{name}[{sid!r}] has {len(seq)} trajectories, expected {n_traj}"
                )
            mat.append(
                [_parse_optional_score(v, f"{name}[{sid!r}][{j}]") for j, v in enumerate(seq)]
            )
        if not n_traj:
            raise ValueError(f"{name} has zero trajectories")
        return seed_ids, list(range(n_traj)), mat

    if isinstance(data, (str, bytes)) or not isinstance(data, Sequence) or len(data) == 0:
        raise ValueError(f"{name} must be a non-empty 2D sequence or mapping")
    n_traj = None
    mat = []
    for i, row in enumerate(data):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ValueError(f"{name}[{i}] must be a sequence")
        if n_traj is None:
            n_traj = len(row)
        elif len(row) != n_traj:
            raise ValueError(f"{name}[{i}] has {len(row)} trajectories, expected {n_traj}")
        mat.append([_parse_optional_score(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)])
    if not n_traj:
        raise ValueError(f"{name} has zero trajectories")
    return list(range(len(mat))), list(range(n_traj)), mat


def _seed_survival_summary(
    seed_ids: List[Any],
    mat: List[List[Optional[float]]],
) -> Dict[str, Any]:
    total_seeds = len(mat)
    n_traj = len(mat[0]) if mat else 0
    survived_seed_ids: List[str] = []
    diverged_seed_ids: List[str] = []
    seed_means_survived: List[float] = []
    blowup_cells = 0

    for sid, row in zip(seed_ids, mat):
        bad = sum(1 for v in row if v is None)
        blowup_cells += bad
        if bad == 0:
            survived_seed_ids.append(str(sid))
            seed_means_survived.append(math.fsum(float(v) for v in row) / n_traj)
        else:
            diverged_seed_ids.append(str(sid))

    summary = summarize_seeds(seed_means_survived) if seed_means_survived else None
    return {
        "total_seeds": total_seeds,
        "survived_seeds": len(survived_seed_ids),
        "diverged_seeds": len(diverged_seed_ids),
        "survived_seed_ids": survived_seed_ids,
        "diverged_seed_ids": diverged_seed_ids,
        "blowup_cells": blowup_cells,
        "total_cells": total_seeds * n_traj,
        "seed_means_survived": seed_means_survived,
        "seed_summary_ddof1": summary,
    }


# ---------------------------------------------------------------------------
# Fast Deterministic Monte Carlo Sign-Flip Permutation
# ---------------------------------------------------------------------------


def _fast_mc_sign_flip_pvalue(
    diffs: List[float],
    n_samples: int,
    seed: int,
) -> Tuple[float, int]:
    """Deterministic Phipson-Smyth (exceed + 1) / (n_samples + 1) two-sided sign-flip."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    obs_abs = abs(math.fsum(diffs))
    if obs_abs == 0.0:
        return 1.0, n_samples
    nz = [abs(d) for d in diffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0, n_samples
    total_abs = math.fsum(nz)
    threshold = obs_abs - 1.0e-12 * max(1.0, total_abs)
    # Using sum(v if bit else -v) == 2 * sum(v for bit==1) - total_abs cuts work in half.
    rng = random.Random(seed)
    getrandbits = rng.getrandbits
    nz_range = tuple(enumerate(nz))
    exceed = 0
    for _ in range(n_samples):
        bits = getrandbits(m)
        pos_sum = 0.0
        for idx, val in nz_range:
            if (bits >> idx) & 1:
                pos_sum += val
        if abs(2.0 * pos_sum - total_abs) >= threshold:
            exceed += 1
    return (exceed + 1) / (n_samples + 1), n_samples


# ---------------------------------------------------------------------------
# Exact Paired Wilcoxon Signed-Rank Test (Pure Python, Tie-Safe)
# ---------------------------------------------------------------------------


def _assign_average_ranks(abs_vals: List[float]) -> Tuple[List[float], List[int]]:
    """Assign 1-based average ranks to positive absolute values; return (ranks, tie_sizes)."""
    n = len(abs_vals)
    order = sorted(range(n), key=lambda i: abs_vals[i])
    ranks = [0.0] * n
    tie_sizes: List[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_vals[order[j]] == abs_vals[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def wilcoxon_signed_rank_two_sided(diffs: Sequence[float]) -> Dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test (exact DP for n_nz <= 16, tie-aware)."""
    nz = [float(d) for d in diffs if d != 0.0]
    n_nz = len(nz)
    if n_nz == 0:
        return {
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "statistic": 0.0,
            "method": "exact",
            "p_value": 1.0,
        }

    abs_vals = [abs(d) for d in nz]
    ranks, tie_sizes = _assign_average_ranks(abs_vals)
    w_plus = math.fsum(r for d, r in zip(nz, ranks) if d > 0.0)
    w_minus = math.fsum(r for d, r in zip(nz, ranks) if d < 0.0)
    w_obs = min(w_plus, w_minus)

    if n_nz <= 16:
        # Half-integer average ranks become exact integers after multiplying by 2.
        int_ranks = [int(round(2.0 * r)) for r in ranks]
        total_int = sum(int_ranks)
        obs_int = int(round(2.0 * w_obs))
        dp = [0] * (total_int + 1)
        dp[0] = 1
        running_max = 0
        for r in int_ranks:
            for s in range(running_max, -1, -1):
                cnt = dp[s]
                if cnt:
                    dp[s + r] += cnt
            running_max += r
        # Two-sided exact tail: P(W+ <= w_obs) + P(W+ >= total - w_obs), capped at 1.0.
        tail = sum(dp[s] for s in range(0, total_int + 1) if s <= obs_int or s >= total_int - obs_int)
        p_val = min(1.0, tail / (1 << n_nz))
        method = "exact"
    else:
        mean_w = 0.25 * n_nz * (n_nz + 1)
        tie_corr = sum(t * t * t - t for t in tie_sizes) / 48.0
        var_w = (n_nz * (n_nz + 1) * (2 * n_nz + 1)) / 24.0 - tie_corr
        if var_w <= 0.0:
            p_val = 1.0
        else:
            # Continuity-corrected two-sided normal approximation.
            diff_w = abs(w_plus - mean_w)
            z = max(0.0, diff_w - 0.5) / math.sqrt(var_w)
            p_val = min(1.0, math.erfc(z / math.sqrt(2.0)))
        method = "normal_approx"

    return {
        "n_nonzero": n_nz,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "statistic": w_obs,
        "method": method,
        "p_value": p_val,
    }


# ---------------------------------------------------------------------------
# Level 1: Trajectory-Level Paired Inference + 7-Way Holm-Bonferroni
# ---------------------------------------------------------------------------


def paired_trajectory_inference(
    ours_per_seed_traj: SeedTrajInput,
    base_per_seed_traj: SeedTrajInput,
    *,
    lower_is_better: bool = True,
    n_perm: int = 100000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Level-1 trajectory-level paired inference on seed-averaged ``J_bar(i)``.

    Averages over finite surviving seeds per trajectory, runs exact ``2^n`` sign-flip
    permutation for ``n_traj <= 16`` or deterministic Phipson-Smyth Monte Carlo
    (``n_perm=100000``) for ``n_traj > 16``, plus paired Wilcoxon signed-rank and
    descriptive 5-seed ``ddof=1`` Student-t 95% CIs.
    """
    o_sids, o_tids, o_mat = _normalize_seed_traj(ours_per_seed_traj, "ours")
    b_sids, b_tids, b_mat = _normalize_seed_traj(base_per_seed_traj, "baseline")
    if len(o_tids) != len(b_tids) or (
        isinstance(ours_per_seed_traj, Mapping)
        and isinstance(base_per_seed_traj, Mapping)
        and isinstance(next(iter(ours_per_seed_traj.values())), Mapping)
        and isinstance(next(iter(base_per_seed_traj.values())), Mapping)
        and o_tids != b_tids
    ):
        raise ValueError(
            f"Trajectory alignment mismatch: ours has {len(o_tids)} ({o_tids[:5]}...), "
            f"baseline has {len(b_tids)} ({b_tids[:5]}...)"
        )

    o_surv = _seed_survival_summary(o_sids, o_mat)
    b_surv = _seed_survival_summary(b_sids, b_mat)
    n_traj_total = len(o_tids)

    ours_traj_means: List[float] = []
    base_traj_means: List[float] = []
    paired_traj_ids: List[str] = []
    excluded_diverged_trajs: List[str] = []

    for j in range(n_traj_total):
        o_col = [row[j] for row in o_mat if row[j] is not None]
        b_col = [row[j] for row in b_mat if row[j] is not None]
        if not o_col or not b_col:
            excluded_diverged_trajs.append(str(o_tids[j]))
            continue
        ours_traj_means.append(math.fsum(o_col) / len(o_col))
        base_traj_means.append(math.fsum(b_col) / len(b_col))
        paired_traj_ids.append(str(o_tids[j]))

    if not ours_traj_means:
        return sanitize_and_validate_json(
            {
                "n_traj_total": n_traj_total,
                "n_traj": 0,
                "excluded_diverged_trajs": excluded_diverged_trajs,
                "lower_is_better": bool(lower_is_better),
                "mean_ours": None,
                "mean_baseline": None,
                "mean_diff": None,
                "mean_improvement": None,
                "relative_improvement": None,
                "relative_improvement_pct": None,
                "p_perm": None,
                "permutation_method": "unavailable_all_diverged",
                "permutation_n_trials": 0,
                "wilcoxon": None,
                "paired_t_stat": None,
                "paired_df": None,
                "paired_t_pvalue": None,
                "cohens_d_paired": None,
                "hedges_g_paired": None,
                "n_wins": 0,
                "n_ties": 0,
                "n_losses": 0,
                "ours_traj_summary": None,
                "baseline_traj_summary": None,
                "ours_seed_survival": o_surv,
                "baseline_seed_survival": b_surv,
                "baseline_survived_seeds": b_surv["survived_seeds"],
                "baseline_total_seeds": b_surv["total_seeds"],
                "ours_survived_seeds": o_surv["survived_seeds"],
                "ours_total_seeds": o_surv["total_seeds"],
            }
        )

    n_paired = len(ours_traj_means)
    diffs = [o - b for o, b in zip(ours_traj_means, base_traj_means)]
    paired_stats = compare_paired_seeds(
        ours_traj_means,
        base_traj_means,
        lower_is_better=lower_is_better,
        mc_samples=n_perm,
        mc_seed=seed,
    )
    if n_paired <= 16:
        p_perm, n_trials = _exact_sign_flip_pvalue(diffs)
        perm_method = "exact"
    else:
        p_perm, n_trials = _fast_mc_sign_flip_pvalue(diffs, n_samples=n_perm, seed=seed)
        perm_method = "monte_carlo"

    wilcoxon = wilcoxon_signed_rank_two_sided(diffs)
    rel_imp = paired_stats["relative_improvement"]
    rel_imp_pct = (100.0 * rel_imp) if rel_imp is not None else None

    return sanitize_and_validate_json(
        {
            "n_traj_total": n_traj_total,
            "n_traj": n_paired,
            "paired_traj_ids": paired_traj_ids,
            "excluded_diverged_trajs": excluded_diverged_trajs,
            "lower_is_better": bool(lower_is_better),
            "mean_ours": paired_stats["mean_ours"],
            "mean_baseline": paired_stats["mean_baseline"],
            "mean_diff": paired_stats["mean_diff"],
            "mean_improvement": paired_stats["mean_improvement"],
            "relative_improvement": rel_imp,
            "relative_improvement_pct": rel_imp_pct,
            "ratio_ours_over_baseline": paired_stats["ratio_ours_over_baseline"],
            "p_perm": p_perm,
            "permutation_method": perm_method,
            "permutation_n_trials": n_trials,
            "wilcoxon": wilcoxon,
            "paired_t_stat": paired_stats["paired_t_stat"],
            "paired_df": paired_stats["paired_df"],
            "paired_t_pvalue": paired_stats["paired_t_pvalue"],
            "cohens_d_paired": paired_stats["cohens_d_paired"],
            "hedges_g_paired": paired_stats["hedges_g_paired"],
            "hedges_g_improvement": paired_stats["hedges_g_improvement"],
            "n_wins": paired_stats["n_wins"],
            "n_ties": paired_stats["n_ties"],
            "n_losses": paired_stats["n_losses"],
            "ours_traj_summary": paired_stats["ours_summary"],
            "baseline_traj_summary": paired_stats["baseline_summary"],
            "diff_traj_summary": paired_stats["diff_summary"],
            "ours_seed_survival": o_surv,
            "baseline_seed_survival": b_surv,
            "baseline_survived_seeds": b_surv["survived_seeds"],
            "baseline_total_seeds": b_surv["total_seeds"],
            "ours_survived_seeds": o_surv["survived_seeds"],
            "ours_total_seeds": o_surv["total_seeds"],
        }
    )


def holm_bonferroni_7way(
    p_map: Mapping[str, Optional[float]],
    *,
    family_size: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Step-down Holm-Bonferroni correction across the 7 active opponents.

    Missing/``None`` p-values (e.g., all-diverged baselines) occupy conservative
    trailing slots so they never shrink the family multiplier ``m``.
    """
    if not p_map:
        return {}
    valid_items: List[Tuple[str, float]] = []
    null_keys: List[str] = []
    for k, v in p_map.items():
        if v is None:
            null_keys.append(k)
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise ValueError(f"p_map[{k!r}] must be real or None, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            raise ValueError(f"p_map[{k!r}] must lie in [0, 1], got {fv!r}")
        valid_items.append((k, fv))

    m = family_size if family_size is not None else len(p_map)
    if m < len(valid_items):
        raise ValueError(f"family_size={m} smaller than valid p-value count {len(valid_items)}")

    valid_items.sort(key=lambda kv: kv[1])
    out: Dict[str, Optional[float]] = {k: None for k in null_keys}
    running_max = 0.0
    for rank, (k, p) in enumerate(valid_items):
        scaled = (m - rank) * p
        if scaled > running_max:
            running_max = scaled
        out[k] = min(1.0, running_max)
    # Preserve deterministic input key order.
    return {k: out[k] for k in p_map.keys()}


# ---------------------------------------------------------------------------
# Level 2: Hierarchical (seed, trajectory) Cluster Bootstrap 95% CI
# ---------------------------------------------------------------------------


def hierarchical_cluster_bootstrap_ci(
    ours_seed_traj: SeedTrajInput,
    base_seed_traj: SeedTrajInput,
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Two-stage hierarchical ``(seed, trajectory)`` cluster bootstrap 95% CI.

    Resamples trajectories with replacement AND seeds with replacement
    ``n_boot`` times (deterministic ``random.Random(seed)``) and reports
    percentile CIs on ``mean(ours - baseline)``, paired with descriptive
    per-seed ``ddof=1`` SD and Student-t 95% CIs (``df = n_survived - 1``).
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    o_sids, o_tids, o_mat = _normalize_seed_traj(ours_seed_traj, "ours")
    b_sids, b_tids, b_mat = _normalize_seed_traj(base_seed_traj, "baseline")
    if len(o_tids) != len(b_tids):
        raise ValueError(
            f"Trajectory count mismatch: ours={len(o_tids)} vs baseline={len(b_tids)}"
        )

    o_surv = _seed_survival_summary(o_sids, o_mat)
    b_surv = _seed_survival_summary(b_sids, b_mat)
    n_traj = len(o_tids)
    n_o_seeds = len(o_mat)
    n_b_seeds = len(b_mat)
    paired_seeds = (o_sids == b_sids) and (n_o_seeds == n_b_seeds)

    # Compute point estimate over all finite observations per trajectory averaged cleanly.
    point_diffs: List[float] = []
    for j in range(n_traj):
        o_col = [row[j] for row in o_mat if row[j] is not None]
        b_col = [row[j] for row in b_mat if row[j] is not None]
        if o_col and b_col:
            point_diffs.append(
                (math.fsum(o_col) / len(o_col)) - (math.fsum(b_col) / len(b_col))
            )

    if not point_diffs:
        return sanitize_and_validate_json(
            {
                "n_boot": n_boot,
                "alpha": alpha,
                "lower_is_better": bool(lower_is_better),
                "resampling_mode": "unavailable_all_diverged",
                "mean_diff": None,
                "ci95_lo": None,
                "ci95_hi": None,
                "excludes_zero_favorable": False,
                "n_valid_boot": 0,
                "ours_seed_survival": o_surv,
                "baseline_seed_survival": b_surv,
            }
        )

    obs_mean_diff = math.fsum(point_diffs) / len(point_diffs)
    rng = random.Random(seed)
    randrange = rng.randrange

    boot_stats: List[float] = []
    if paired_seeds:
        mode = "paired_seed_and_traj"
        for _ in range(n_boot):
            t_idxs = [randrange(n_traj) for _ in range(n_traj)]
            s_idxs = [randrange(n_o_seeds) for _ in range(n_o_seeds)]
            total = 0.0
            cnt = 0
            for si in s_idxs:
                o_row = o_mat[si]
                b_row = b_mat[si]
                for ti in t_idxs:
                    ov = o_row[ti]
                    bv = b_row[ti]
                    if ov is not None and bv is not None:
                        total += ov - bv
                        cnt += 1
            if cnt > 0:
                boot_stats.append(total / cnt)
    else:
        mode = "independent_seed_paired_traj"
        for _ in range(n_boot):
            t_idxs = [randrange(n_traj) for _ in range(n_traj)]
            so_idxs = [randrange(n_o_seeds) for _ in range(n_o_seeds)]
            sb_idxs = [randrange(n_b_seeds) for _ in range(n_b_seeds)]
            traj_diff_sum = 0.0
            traj_cnt = 0
            for ti in t_idxs:
                o_sum = 0.0
                o_c = 0
                for si in so_idxs:
                    ov = o_mat[si][ti]
                    if ov is not None:
                        o_sum += ov
                        o_c += 1
                b_sum = 0.0
                b_c = 0
                for si in sb_idxs:
                    bv = b_mat[si][ti]
                    if bv is not None:
                        b_sum += bv
                        b_c += 1
                if o_c > 0 and b_c > 0:
                    traj_diff_sum += (o_sum / o_c) - (b_sum / b_c)
                    traj_cnt += 1
            if traj_cnt > 0:
                boot_stats.append(traj_diff_sum / traj_cnt)

    if not boot_stats:
        return sanitize_and_validate_json(
            {
                "n_boot": n_boot,
                "alpha": alpha,
                "lower_is_better": bool(lower_is_better),
                "resampling_mode": mode,
                "mean_diff": obs_mean_diff,
                "ci95_lo": None,
                "ci95_hi": None,
                "excludes_zero_favorable": False,
                "n_valid_boot": 0,
                "ours_seed_survival": o_surv,
                "baseline_seed_survival": b_surv,
            }
        )

    boot_stats.sort()
    lo_q = 100.0 * (0.5 * alpha)
    hi_q = 100.0 * (1.0 - 0.5 * alpha)
    ci_lo = _percentile_linear(boot_stats, lo_q)
    ci_hi = _percentile_linear(boot_stats, hi_q)
    boot_mean = math.fsum(boot_stats) / len(boot_stats)
    excludes_fav = (ci_hi < 0.0) if lower_is_better else (ci_lo > 0.0)

    return sanitize_and_validate_json(
        {
            "n_boot": n_boot,
            "n_valid_boot": len(boot_stats),
            "alpha": alpha,
            "lower_is_better": bool(lower_is_better),
            "resampling_mode": mode,
            "mean_diff": obs_mean_diff,
            "boot_mean_diff": boot_mean,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "excludes_zero_favorable": excludes_fav,
            "ours_seed_survival": o_surv,
            "baseline_seed_survival": b_surv,
            "ours_seed_summary_ddof1": o_surv["seed_summary_ddof1"],
            "baseline_seed_summary_ddof1": b_surv["seed_summary_ddof1"],
        }
    )


def build_two_level_comparison(
    ours_seed_traj: SeedTrajInput,
    base_seed_traj: SeedTrajInput,
    *,
    lower_is_better: bool = True,
    n_perm: int = 100000,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Convenience combiner returning Level-1 trajectory inference + Level-2 cluster CI."""
    lvl1 = paired_trajectory_inference(
        ours_seed_traj,
        base_seed_traj,
        lower_is_better=lower_is_better,
        n_perm=n_perm,
        seed=seed,
    )
    lvl2 = hierarchical_cluster_bootstrap_ci(
        ours_seed_traj,
        base_seed_traj,
        lower_is_better=lower_is_better,
        n_boot=n_boot,
        seed=seed,
    )
    merged = dict(lvl1)
    merged["cluster_ci95_lo"] = lvl2["ci95_lo"]
    merged["cluster_ci95_hi"] = lvl2["ci95_hi"]
    merged["excludes_zero_favorable"] = lvl2["excludes_zero_favorable"]
    merged["cluster_bootstrap"] = {
        "n_boot": lvl2["n_boot"],
        "n_valid_boot": lvl2["n_valid_boot"],
        "resampling_mode": lvl2["resampling_mode"],
        "boot_mean_diff": lvl2["boot_mean_diff"],
    }
    return sanitize_and_validate_json(merged)


# ---------------------------------------------------------------------------
# Pre-Registered 4-Prong Central Falsification Criterion (a)-(d)
# ---------------------------------------------------------------------------


def _check_domain_classical_prong(
    domain_name: str,
    comps: Mapping[str, Any],
    thr: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    reasons: List[str] = []
    present = [k for k in PRIMARY_CLASSICAL_OPPONENTS if k in comps and isinstance(comps[k], Mapping)]
    if len(present) < len(PRIMARY_CLASSICAL_OPPONENTS):
        missing = [k for k in PRIMARY_CLASSICAL_OPPONENTS if k not in present]
        reasons.append(f"prong (a) [{domain_name}]: missing classical opponents {missing}")
        return {"passed": False, "missing": missing}, reasons

    # Select best classical opponent: min(J_LES^{B1}, J_LES^{B2b}).
    candidates = []
    for k in PRIMARY_CLASSICAL_OPPONENTS:
        c = comps[k]
        mb = c.get("mean_baseline")
        if mb is None or not isinstance(mb, numbers.Real) or not math.isfinite(float(mb)):
            reasons.append(f"prong (a) [{domain_name}]: opponent {k} has no finite mean_baseline")
            return {"passed": False, "opponent": k}, reasons
        candidates.append((float(mb), k, c))
    _, best_name, best_comp = min(candidates, key=lambda x: x[0])

    rel_imp = best_comp.get("relative_improvement")
    p_holm = best_comp.get("p_perm_holm")
    ci_hi = best_comp.get("cluster_ci95_hi")
    ok_imp = isinstance(rel_imp, numbers.Real) and float(rel_imp) >= thr["min_rel_imp_classical"]
    ok_p = isinstance(p_holm, numbers.Real) and float(p_holm) < thr["alpha"]
    ok_ci = isinstance(ci_hi, numbers.Real) and float(ci_hi) < 0.0
    passed = bool(ok_imp and ok_p and ok_ci)

    if not ok_imp:
        reasons.append(
            f"prong (a) [{domain_name}] vs {best_name}: relative_improvement={rel_imp!r} < {thr['min_rel_imp_classical']}"
        )
    if not ok_p:
        reasons.append(
            f"prong (a) [{domain_name}] vs {best_name}: p_perm_holm={p_holm!r} >= {thr['alpha']}"
        )
    if not ok_ci:
        reasons.append(
            f"prong (a) [{domain_name}] vs {best_name}: cluster_ci95_hi={ci_hi!r} not < 0"
        )

    return {
        "passed": passed,
        "best_classical_opponent": best_name,
        "mean_ours": best_comp.get("mean_ours"),
        "mean_baseline": best_comp.get("mean_baseline"),
        "relative_improvement": rel_imp,
        "p_perm_holm": p_holm,
        "cluster_ci95_lo": best_comp.get("cluster_ci95_lo"),
        "cluster_ci95_hi": ci_hi,
    }, reasons


def _check_domain_neural_prong(
    domain_name: str,
    comps: Mapping[str, Any],
    v2_blowup_count: int,
    thr: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    reasons: List[str] = []
    per_model: Dict[str, Any] = {}
    all_ok = True

    for bname in PRIMARY_NEURAL_OPPONENTS:
        if bname not in comps or not isinstance(comps[bname], Mapping):
            all_ok = False
            per_model[bname] = {"passed": False, "status": "missing"}
            reasons.append(f"prong (b) [{domain_name}]: missing neural opponent {bname}")
            continue
        c = comps[bname]
        b_surv = int(c.get("baseline_survived_seeds", 0))
        b_tot = int(c.get("baseline_total_seeds", 0))
        b_blowups = max(0, b_tot - b_surv)
        exempt = (
            v2_blowup_count == 0
            and b_tot >= thr["min_total_seeds_for_exempt"]
            and b_blowups >= thr["min_baseline_blowups_exempt"]
        )
        if exempt:
            per_model[bname] = {
                "passed": True,
                "status": "exempt_by_baseline_divergence",
                "baseline_blowups": b_blowups,
                "baseline_total_seeds": b_tot,
            }
            continue

        rel_imp = c.get("relative_improvement")
        p_holm = c.get("p_perm_holm")
        ci_hi = c.get("cluster_ci95_hi")
        ok_imp = isinstance(rel_imp, numbers.Real) and float(rel_imp) >= thr["min_rel_imp_neural"]
        ok_p = isinstance(p_holm, numbers.Real) and float(p_holm) < thr["alpha"]
        ok_ci = isinstance(ci_hi, numbers.Real) and float(ci_hi) < 0.0
        ok = bool(ok_imp and ok_p and ok_ci)
        if not ok:
            all_ok = False
            if not ok_imp:
                reasons.append(
                    f"prong (b) [{domain_name}] vs {bname}: relative_improvement={rel_imp!r} < {thr['min_rel_imp_neural']}"
                )
            if not ok_p:
                reasons.append(
                    f"prong (b) [{domain_name}] vs {bname}: p_perm_holm={p_holm!r} >= {thr['alpha']}"
                )
            if not ok_ci:
                reasons.append(
                    f"prong (b) [{domain_name}] vs {bname}: cluster_ci95_hi={ci_hi!r} not < 0"
                )
        per_model[bname] = {
            "passed": ok,
            "status": "evaluated",
            "baseline_blowups": b_blowups,
            "baseline_total_seeds": b_tot,
            "relative_improvement": rel_imp,
            "p_perm_holm": p_holm,
            "cluster_ci95_lo": c.get("cluster_ci95_lo"),
            "cluster_ci95_hi": ci_hi,
        }

    return {"passed": all_ok, "opponents": per_model}, reasons


def evaluate_falsification_criterion(
    report: Mapping[str, Any],
    *,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all 4 canonical prongs (a)-(d) from ARCHITECTURE_MATH_SPEC.md §7.2."""
    thr = dict(DEFAULT_FALSIFICATION_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    reasons: List[str] = []
    primary_tier = str(report.get("primary_tier", "MHD-64K"))
    if primary_tier == "MHD-128K":
        lat_ok = (
            report.get("val_promoted_128k") is True
            and isinstance(report.get("sm90_32_latency_us"), numbers.Real)
            and float(report["sm90_32_latency_us"]) <= thr["max_tier_promotion_latency_us"]
        )
        if not lat_ok:
            reasons.append(
                f"invalid primary_tier='MHD-128K' without val promotion and sm90_32_latency_us <= {thr['max_tier_promotion_latency_us']}"
            )

    v2_blowups = int(report.get("v2_blowup_count", -1))
    v2_drift = report.get("v2_max_ledger_drift_fp32")

    id_comps = report.get("id_r1_r3")
    ood_comps = report.get("ood_1_2_64")
    if not isinstance(id_comps, Mapping) or not isinstance(ood_comps, Mapping):
        raise ValueError("report must contain mapping fields 'id_r1_r3' and 'ood_1_2_64'")

    a_id, r_ai = _check_domain_classical_prong("id_r1_r3", id_comps, thr)
    a_ood, r_ao = _check_domain_classical_prong("ood_1_2_64", ood_comps, thr)
    reasons.extend(r_ai + r_ao)
    prong_a = {"passed": bool(a_id["passed"] and a_ood["passed"]), "id_r1_r3": a_id, "ood_1_2_64": a_ood}

    b_id, r_bi = _check_domain_neural_prong("id_r1_r3", id_comps, v2_blowups, thr)
    b_ood, r_bo = _check_domain_neural_prong("ood_1_2_64", ood_comps, v2_blowups, thr)
    reasons.extend(r_bi + r_bo)
    prong_b = {"passed": bool(b_id["passed"] and b_ood["passed"]), "id_r1_r3": b_id, "ood_1_2_64": b_ood}

    ok_blowup = v2_blowups == 0
    ok_drift = (
        isinstance(v2_drift, numbers.Real)
        and not isinstance(v2_drift, bool)
        and math.isfinite(float(v2_drift))
        and 0.0 <= float(v2_drift) < thr["max_ledger_drift_fp32"]
    )
    if not ok_blowup:
        reasons.append(f"prong (c): v2_blowup_count={v2_blowups} != 0")
    if not ok_drift:
        reasons.append(
            f"prong (c): v2_max_ledger_drift_fp32={v2_drift!r} not in [0, {thr['max_ledger_drift_fp32']})"
        )
    prong_c = {
        "passed": bool(ok_blowup and ok_drift),
        "v2_blowup_count": v2_blowups,
        "v2_max_ledger_drift_fp32": v2_drift,
    }

    lean = report.get("lean_status")
    if isinstance(lean, Mapping):
        passed_thm = int(lean.get("passed_theorems", 0))
        total_thm = int(lean.get("total_theorems", 0))
        kernels_ok = int(lean.get("kernels_passed", 0))
        all_ok_flag = lean.get("all_passed") is True
        lean_ok = (
            all_ok_flag
            and passed_thm >= thr["lean_required_theorems"]
            and passed_thm == total_thm
            and kernels_ok >= thr["lean_required_kernels"]
        )
        if not lean_ok:
            reasons.append(
                f"prong (d): lean_status failed ({passed_thm}/{total_thm} theorems, "
                f"{kernels_ok}/{thr['lean_required_kernels']} kernels, all_passed={all_ok_flag})"
            )
    else:
        lean_ok = False
        passed_thm = 0
        total_thm = 0
        kernels_ok = 0
        reasons.append("prong (d): missing lean_status dict")

    prong_d = {
        "passed": lean_ok,
        "passed_theorems": passed_thm,
        "total_theorems": total_thm,
        "kernels_passed": kernels_ok,
        "required_theorems": thr["lean_required_theorems"],
        "required_kernels": thr["lean_required_kernels"],
    }

    all_passed = (
        prong_a["passed"]
        and prong_b["passed"]
        and prong_c["passed"]
        and prong_d["passed"]
        and len(reasons) == 0
    )

    return sanitize_and_validate_json(
        {
            "schema_version": 1,
            "primary_tier": primary_tier,
            "verdict": "PASS" if all_passed else "FALSIFIED",
            "falsified": not all_passed,
            "prongs": {
                "a_classical": prong_a,
                "b_neural": prong_b,
                "c_stability_conservation": prong_c,
                "d_quad_kernel_lean": prong_d,
            },
            "failure_reasons": reasons,
            "thresholds": thr,
        }
    )
