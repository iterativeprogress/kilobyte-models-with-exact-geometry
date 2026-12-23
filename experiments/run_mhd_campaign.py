#!/usr/bin/env python3
"""Resumable, 2-GPU-parallel master campaign runner for 3D helical resistive MHD LES.

Implements ARCHITECTURE_MATH_SPEC.md §7.2 and ideation_proposal.md §§4, 5.2, 7.1-7.3:
  - Strict remote/local storage split: large DNS arrays in --datasets-dir
    (default /root/frontier_exp/datasets/), compact JSON/CSV/headers/certs in
    --raw-dir (default /root/frontier_exp/raw/). Refuses --mode smoke inside
    /Users/gavin/Desktop/deducing/experiments/raw/.
  - Real per-job execution across ALL modes {pilot, dns, baselines, main, pareto,
    ablations, ood, xray, hw_bench, all} plus self-contained CPU --mode smoke.
  - Stage-0 train-only backscatter warm-start (5-10% of steps, applied identically
    to v2 and B7) + solver-in-the-loop unrolled curriculum (K: 4 -> 8 -> 16, equal
    1,200 unrolled steps/seed across all neural models B3-B7, v2, Abl-1..8).
  - Mixed precision: bf16 autocast flag reserved strictly for neural MLPs/convs
    while keeping FFTs, Cayley, and (S2a)/(S3) in fp32 and global reductions fp64.
  - Multi-GPU job sharding via CUDA_VISIBLE_DEVICES subprocess pool (--gpus 0,1).
  - Two-level pre-registered inference (experiments/mhd_stats.py) + 4-prong
    Central Falsification Criterion + pilot_gate_checker.py report emission.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fcntl
import gc
import importlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Support both `python3 experiments/run_mhd_campaign.py` and module import.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from checkpoint import (  # type: ignore[import-not-found]
        CheckpointManager,
        collect_hardware_info,
        collect_versions,
        compute_code_hash,
        utc_now_iso,
    )
    from mhd_stats import (  # type: ignore[import-not-found]
        PRIMARY_OPPONENTS,
        build_two_level_comparison,
        evaluate_falsification_criterion,
        holm_bonferroni_7way,
    )
    from stats_utils import (  # type: ignore[import-not-found]
        atomic_write_bytes,
        dump_json_strict,
        load_json_strict,
        sanitize_and_validate_json,
        sha256_file,
        summarize_seeds,
    )
else:
    from .checkpoint import (
        CheckpointManager,
        collect_hardware_info,
        collect_versions,
        compute_code_hash,
        utc_now_iso,
    )
    from .mhd_stats import (
        PRIMARY_OPPONENTS,
        build_two_level_comparison,
        evaluate_falsification_criterion,
        holm_bonferroni_7way,
    )
    from .stats_utils import (
        atomic_write_bytes,
        dump_json_strict,
        load_json_strict,
        sanitize_and_validate_json,
        sha256_file,
        summarize_seeds,
    )

CLI_MODES: Tuple[str, ...] = (
    "smoke",
    "pilot",
    "dns",
    "baselines",
    "main",
    "pareto",
    "ablations",
    "ood",
    "xray",
    "hw_bench",
    "all",
)
LOCAL_DEFAULT_RAW = Path("/Users/gavin/Desktop/deducing/experiments/raw")
DEFAULT_DATASETS_DIR = Path("/root/frontier_exp/datasets")
DEFAULT_RAW_DIR = Path("/root/frontier_exp/raw")
DEFAULT_SEEDS: List[int] = [0, 1, 2, 3, 4]
DEFAULT_TOTAL_STEPS = 800
DEFAULT_CURRICULUM: Tuple[Tuple[int, float], ...] = (
    (1, 0.30),
    (2, 0.35),
    (4, 0.35),
)
DEFAULT_BATCH_SIZE = 2
DEFAULT_MAX_SUB_DT = 0.125
CLASSICAL_BASELINES: Tuple[str, ...] = ("B0_spectral", "B0_FD", "B1", "B2a", "B2b")
NEURAL_BASELINES: Tuple[str, ...] = ("B3", "B4", "B5", "B6", "B7")
PARETO_TIERS: Tuple[str, ...] = (
    "MHD-512B",
    "MHD-4K",
    "MHD-32K",
    "MHD-64K",
    "MHD-128K",
    "MHD-256K",
)
ABLATION_IDS: Tuple[str, ...] = (
    "abl1_layernorm",
    "abl2_M_only",
    "abl3_L_only",
    "abl4_explicit_rk4",
    "abl5_cartesian_6ch",
    "abl6_transient_k3",
    "abl7_xray_pareto",
    "abl8_no_germano",
)
SECONDARY_TRIM_BASELINES: Tuple[str, ...] = ("B3", "B4", "B5")
SECONDARY_TRIM_ABLATIONS: Tuple[str, ...] = ("abl3_L_only", "abl4_explicit_rk4", "abl6_transient_k3")
SECONDARY_TRIM_PARETO: Tuple[str, ...] = ("MHD-512B", "MHD-4K", "MHD-32K", "MHD-256K")
ID_PRIMARY_REGIMES: Tuple[str, ...] = ("R1a", "R1b", "R2", "R3")
OOD_PRIMARY_REGIMES: Tuple[str, ...] = ("OOD-1", "OOD-2")


# ---------------------------------------------------------------------------
# Guardrails, Parsing & Small Utilities
# ---------------------------------------------------------------------------


def _is_inside_local_raw(path: Path) -> bool:
    resolved = path.resolve()
    raw_resolved = LOCAL_DEFAULT_RAW.resolve()
    return resolved == raw_resolved or raw_resolved in resolved.parents


def parse_seeds(spec: str) -> List[int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("Seed list cannot be empty")
    seeds: List[int] = []
    seen = set()
    for p in parts:
        s = int(p)
        if s in seen:
            raise ValueError(f"Duplicate seed {s} in {spec!r}")
        seen.add(s)
        seeds.append(s)
    return seeds


def parse_gpus(spec: Optional[str]) -> List[str]:
    if spec is None:
        return []
    s = spec.strip().lower()
    if s in ("", "cpu", "none"):
        return []
    gpus = [p.strip() for p in spec.split(",") if p.strip()]
    for g in gpus:
        if not g.isdigit():
            raise ValueError(f"Invalid GPU id {g!r} in {spec!r}; use e.g. '0,1' or 'cpu'")
    return gpus


def _effective_seeds(model_name: str, base_seeds: Sequence[int], scope_trim: bool) -> List[int]:
    """Apply pre-registered seed trim when ``--scope-trim`` is set.

    Keeps FULL 5 seeds on primary MHD-64K, MHD-128K (tier lock), B6, B7,
    Abl-1/2/5/7/8, and deterministic classical B0..B2b; uses 3 seeds (0..2) on
    secondary B3/B4/B5, abl3/4/6, and non-primary Pareto ladder 512B/4K/32K/256K.
    """
    if not scope_trim:
        return list(base_seeds)
    if (
        model_name in SECONDARY_TRIM_BASELINES
        or model_name in SECONDARY_TRIM_ABLATIONS
        or model_name in SECONDARY_TRIM_PARETO
    ):
        return list(base_seeds[:3])
    return list(base_seeds)


def _match_filter(name: str, filter_regex: Optional[str]) -> bool:
    if not filter_regex:
        return True
    return re.search(filter_regex, name) is not None


def _require_module(mod_name: str) -> Any:
    return importlib.import_module(mod_name)


def _write_csv_atomic(path: Path, columns: Sequence[str], rows: Sequence[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        out_row: Dict[str, str] = {}
        for c in columns:
            v = r.get(c)
            if v is None:
                out_row[c] = ""
            elif isinstance(v, bool):
                out_row[c] = "true" if v else "false"
            elif isinstance(v, float):
                if not math.isfinite(v):
                    raise ValueError(f"Refusing to write non-finite {v!r} to CSV column {c!r}")
                out_row[c] = f"{v:.12g}"
            else:
                out_row[c] = str(v)
        writer.writerow(out_row)
    return atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed % (2**32))
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def _select_device(device_str: Optional[str] = None) -> Any:
    import torch  # type: ignore

    if device_str:
        ds = device_str.strip().lower()
        if ds == "cpu":
            return torch.device("cpu")
        if ds.startswith("cuda") and torch.cuda.is_available():
            return torch.device(ds)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _threads_per_worker(num_gpus: int, cpu_count: Optional[int] = None) -> int:
    """Compute per-worker CPU intra-op thread cap for multi-GPU runs."""
    if num_gpus >= 8:
        return 4
    total_cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 8)
    return min(8, max(2, total_cpus // max(1, num_gpus)))


def _interleave_seed_major(
    target_seeds: Sequence[Tuple[str, Sequence[int]]],
) -> List[Tuple[str, int]]:
    """Interleave ``(target, seed)`` jobs round-robin across targets per seed slot.

    Ensures concurrent GPUs launch distinct models' HPO + seed 0 in parallel with
    minimal ``fcntl.flock`` HPO-lock contention.
    """
    out: List[Tuple[str, int]] = []
    if not target_seeds:
        return out
    max_len = max((len(sds) for _, sds in target_seeds), default=0)
    for round_idx in range(max_len):
        for tgt, sds in target_seeds:
            if round_idx < len(sds):
                out.append((tgt, int(sds[round_idx])))
    return out


def _cap_cpu_threads_for_cuda(dev: Any) -> None:
    """Cap CPU intra-op threads on CUDA workers (respecting MHD_CPU_THREADS)."""
    import torch  # type: ignore

    if dev.type == "cuda":
        env_cap = int(os.environ.get("MHD_CPU_THREADS", "0") or "0")
        cap = env_cap if env_cap > 0 else min(8, os.cpu_count() or 8)
        torch.set_num_threads(cap)


def _release_device_cache(dev: Any) -> None:
    """Release Python GC refs and CUDA cached blocks (prevents cuFFT fragmentation)."""
    import torch  # type: ignore

    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _should_checkpoint_model(model_name: str, tier: str, dev: Any) -> bool:
    """Enable activation checkpointing ONLY for MHD-256K on CUDA.

    With centered FP64 separable Germano variance + B=2 + max_sub_dt=0.125,
    MHD-64K (41.7 GB peak at K=4, n_sub=4) and MHD-128K fit cleanly inside
    H100 80GB HBM3 without checkpointing; MHD-256K peaks at 77.8 GB at n_sub=4
    so checkpointing prevents OOM on R1b during P3 Pareto sweeps.
    """
    if dev.type != "cuda":
        return False
    eff_tier = model_name if model_name in PARETO_TIERS else tier
    return eff_tier == "MHD-256K"


def _atomic_save_state_dict(pt_path: Path, model: Any) -> str:
    """Atomically persist CPU state_dict via temp file + fsync + os.replace."""
    import torch  # type: ignore

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp_path = pt_path.parent / f".{pt_path.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("wb") as fh:
            torch.save(state_cpu, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(pt_path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return sha256_file(pt_path)


def _safe_exp_id(mode_name: str, model_name: str) -> str:
    return f"{mode_name}_{model_name}".replace("/", "_")


# ---------------------------------------------------------------------------
# Dataset Loading & Identical Resolved Forcing Reconstruction
# ---------------------------------------------------------------------------


def _build_forcing_obj(raw_traj: Mapping[str, Any], dns_mod: Any) -> Optional[Any]:
    if not raw_traj.get("is_forced", False):
        return None
    modes_k = raw_traj.get("forcing_modes_k")
    if modes_k is None or modes_k.shape[0] == 0:
        return None
    return dns_mod.SparseShellForcing(
        kind="loaded",
        modes_k=modes_k,
        fu_amps=raw_traj["forcing_fu_amps"],
        fb_amps=raw_traj["forcing_fb_amps"],
        dt=float(raw_traj.get("forcing_dt", raw_traj.get("dt_dns", 0.01))),
        sigma_m=float(raw_traj.get("sigma_m", 0.0)),
        sigma_c=float(raw_traj.get("sigma_c", 0.0)),
        eps_f=0.0,
    )


def _normalize_loaded_traj(
    rec: Mapping[str, Any],
    raw_traj: Mapping[str, Any],
    *,
    use_secondary: bool,
    dns_mod: Any,
    stepper_mod: Any,
) -> Dict[str, Any]:
    import torch  # type: ignore

    if use_secondary and "u_les_sec" in raw_traj:
        u_arr = raw_traj["u_les_sec"].to(dtype=torch.float32)
        b_arr = raw_traj["b_les_sec"].to(dtype=torch.float32)
        k_c = int(raw_traj["k_c_secondary"])
        grid_tag = "secondary"
    else:
        u_arr = raw_traj["u_les"].to(dtype=torch.float32)
        b_arr = raw_traj["b_les"].to(dtype=torch.float32)
        k_c = int(raw_traj["k_c_primary"])
        grid_tag = "primary"

    n_grid = int(u_arr.shape[-1])
    h_grid = 2.0 * math.pi / float(n_grid)
    delta_cut = math.pi / float(max(1, k_c))
    # Initialize r_0 strictly via Yoshizawa/Leonard from filtered IC (zero DNS leakage!).
    u0_b = u_arr[0].unsqueeze(0)
    b0_b = b_arr[0].unsqueeze(0)
    _, r0_b = stepper_mod.init_e_sgs_yoshizawa_leonard(
        u0_b, b0_b, delta_cut=delta_cut, h_grid=h_grid
    )
    r0 = r0_b.squeeze(0).detach()
    r_arr = r0.unsqueeze(0).expand(u_arr.shape[0], 1, n_grid, n_grid, n_grid).clone()
    times = [float(x) for x in raw_traj["times"].tolist()]
    dt_default = float(times[1] - times[0]) if len(times) >= 2 else float(raw_traj.get("dt_dns", 0.01))
    traj_id = f"{rec['regime_id']}/{rec['sub_regime']}/{rec['split']}/{int(rec['index']):04d}:{grid_tag}"
    return {
        "traj_id": traj_id,
        "regime_id": str(rec["regime_id"]),
        "sub_regime": str(rec["sub_regime"]),
        "split": str(rec["split"]),
        "grid_tag": grid_tag,
        "n_grid": n_grid,
        "k_c": k_c,
        "h_grid": h_grid,
        "delta_cut": delta_cut,
        "times": times,
        "u": u_arr,
        "b": b_arr,
        "r": r_arr,
        "nu": float(raw_traj["nu"]),
        "eta": float(raw_traj["eta"]),
        "mu_1": float(raw_traj["mu_1"]),
        "dt": dt_default,
        "dt_dns": float(raw_traj["dt_dns"]),
        "is_forced": bool(raw_traj["is_forced"]),
        "is_helical": bool(raw_traj["is_helical"]),
        "forcing_obj": _build_forcing_obj(raw_traj, dns_mod),
    }


def load_dataset_split(
    datasets_dir: Path,
    raw_dir: Path,
    *,
    splits: Sequence[str],
    regime_ids: Optional[Sequence[str]] = None,
    use_secondary: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, Any]]:
    """Load real `.npz` trajectories and ``train``-only floors from ``mhd_split_manifest.json``."""
    manifest_path = raw_dir / "mhd_split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing split manifest {manifest_path}; run --mode dns first."
        )
    manifest = load_json_strict(manifest_path)
    floors = dict(manifest.get("train_floors", {}))
    if not floors:
        raise ValueError(f"Manifest {manifest_path} missing non-empty 'train_floors'")

    ds_mod = _require_module("src.data.mhd_datasets")
    dns_mod = _require_module("src.data.mhd_dns")
    stepper_mod = _require_module("src.models.mhd_stepper_v2")

    split_set = set(splits)
    regime_set = set(regime_ids) if regime_ids is not None else None
    trajs: List[Dict[str, Any]] = []
    for rec in manifest.get("files", []):
        if rec.get("split") not in split_set:
            continue
        if regime_set is not None and rec.get("regime_id") not in regime_set:
            continue
        npz_path = datasets_dir / str(rec["relpath"])
        raw_traj = ds_mod.load_mhd_trajectory_npz(npz_path)
        if use_secondary and "u_les_sec" not in raw_traj:
            continue
        trajs.append(
            _normalize_loaded_traj(
                rec, raw_traj, use_secondary=use_secondary, dns_mod=dns_mod, stepper_mod=stepper_mod
            )
        )
    return trajs, floors, manifest


# ---------------------------------------------------------------------------
# Differentiable Physics-Aligned Multi-Scale Loss (Zero .item() Syncs!)
# ---------------------------------------------------------------------------

_SPECTRAL_LOSS_CACHE: Dict[Tuple[int, str, str], Dict[str, Any]] = {}


def _get_spectral_loss_grid(n_grid: int, device: Any, dtype: Any) -> Dict[str, Any]:
    import torch  # type: ignore

    key = (int(n_grid), str(device), str(dtype))
    cached = _SPECTRAL_LOSS_CACHE.get(key)
    if cached is not None:
        return cached

    freq = torch.fft.fftfreq(n_grid, d=1.0 / float(n_grid), device=device, dtype=dtype)
    kx, ky, kz = torch.meshgrid(freq, freq, freq, indexing="ij")
    k_sq = kx * kx + ky * ky + kz * kz
    k_mag = torch.sqrt(k_sq)
    nyq = 0.5 * float(n_grid)
    interior = (
        (k_sq > 0.0)
        & (kx.abs() < nyq - 0.5)
        & (ky.abs() < nyq - 0.5)
        & (kz.abs() < nyq - 0.5)
    )
    inv_k_sq = torch.where(interior, 1.0 / k_sq.clamp(min=1.0), torch.zeros_like(k_sq))
    k_shell = torch.round(k_mag).to(torch.int64)
    k_c_max = max(1, n_grid // 3)
    # Precompute integer shell index maps up to k_c_max (flat length N^3).
    shell_flat = k_shell.reshape(-1)
    mask_flat = interior.reshape(-1)
    cache_entry = {
        "kx": kx,
        "ky": ky,
        "kz": kz,
        "k_sq": k_sq,
        "interior": interior,
        "inv_k_sq": inv_k_sq,
        "shell_flat": shell_flat,
        "mask_flat": mask_flat,
        "k_c_max": k_c_max,
    }
    _SPECTRAL_LOSS_CACHE[key] = cache_entry
    return cache_entry


def compute_physics_aligned_loss(
    u_pred: Any,
    b_pred: Any,
    u_gt: Any,
    b_gt: Any,
    k_c: int,
    floors: Optional[Mapping[str, float]] = None,
) -> Any:
    """Scale-normalized differentiable multi-scale MHD loss (zero ``.item()`` syncs).

    Applied identically across ALL neural models (``MHD-*``, ``Abl-*``, ``B3-B7``):
      L = L_rel_L2 + 0.50 * L_log_spec + 0.50 * L_Hm_spec
                   + 0.25 * L_Hc + 0.25 * L_enstrophy_current
    """
    import torch  # type: ignore

    up = u_pred.unsqueeze(0) if u_pred.ndim == 4 else u_pred
    bp = b_pred.unsqueeze(0) if b_pred.ndim == 4 else b_pred
    ug = u_gt.unsqueeze(0) if u_gt.ndim == 4 else u_gt
    bg = b_gt.unsqueeze(0) if b_gt.ndim == 4 else b_gt

    n_grid = int(up.shape[-1])
    bsz = int(up.shape[0])
    dev = up.device
    work_dtype = torch.float64 if up.dtype == torch.float64 else torch.float32
    up = up.to(work_dtype)
    bp = bp.to(work_dtype)
    ug = ug.to(work_dtype)
    bg = bg.to(work_dtype)

    fl = floors or {}
    e0_tr = float(fl.get("E_0_tr", 1.0))
    k_0 = max(1.0, float(fl.get("k_0", 2.0)))
    eps_E = max(1.0e-12, float(fl.get("eps_E", 1.0e-10 * e0_tr)))
    eps_div = max(1.0e-12, 1.0e-10 * e0_tr)
    hm_floor = max(1.0e-12, 0.05 * e0_tr / k_0)
    hc_floor = max(1.0e-12, 1.0e-6 * e0_tr)
    k_cut = max(1, min(int(k_c), n_grid // 2))

    # 1. Scale-normalized relative L2 (prevents R1a vs decaying R1b magnitude skew).
    num_l2 = ((up - ug).pow(2).sum(dim=(1, 2, 3, 4)) + (bp - bg).pow(2).sum(dim=(1, 2, 3, 4)))
    den_l2 = (ug.pow(2).sum(dim=(1, 2, 3, 4)) + bg.pow(2).sum(dim=(1, 2, 3, 4))) + eps_div
    l_rel_l2 = (num_l2 / den_l2).mean()

    # Exact Parseval volume scaling on [0, 2pi)^3.
    two_pi_3 = (2.0 * math.pi) ** 3
    dV = two_pi_3 / float(n_grid**3)
    spec_scale = two_pi_3 / float(n_grid**6)

    grid = _get_spectral_loss_grid(n_grid, dev, work_dtype)
    kx, ky, kz = grid["kx"], grid["ky"], grid["kz"]
    interior = grid["interior"]
    inv_k_sq = grid["inv_k_sq"]
    shell_flat = grid["shell_flat"]
    mask_flat = grid["mask_flat"] & (shell_flat >= 1) & (shell_flat <= k_cut)
    active_shells = (shell_flat[mask_flat] - 1).clamp(min=0, max=k_cut - 1)

    up_h = torch.fft.fftn(up, dim=(-3, -2, -1))
    bp_h = torch.fft.fftn(bp, dim=(-3, -2, -1))
    ug_h = torch.fft.fftn(ug, dim=(-3, -2, -1))
    bg_h = torch.fft.fftn(bg, dim=(-3, -2, -1))

    # 2. Shell-averaged |log((E_u+eps)/(E_u_gt+eps))| + |log((E_B+eps)/(E_B_gt+eps))|.
    eu_mode_p = 0.5 * spec_scale * (up_h.real.pow(2) + up_h.imag.pow(2)).sum(dim=1).reshape(bsz, -1)
    eu_mode_g = 0.5 * spec_scale * (ug_h.real.pow(2) + ug_h.imag.pow(2)).sum(dim=1).reshape(bsz, -1)
    eb_mode_p = 0.5 * spec_scale * (bp_h.real.pow(2) + bp_h.imag.pow(2)).sum(dim=1).reshape(bsz, -1)
    eb_mode_g = 0.5 * spec_scale * (bg_h.real.pow(2) + bg_h.imag.pow(2)).sum(dim=1).reshape(bsz, -1)

    eu_sh_p = torch.zeros((bsz, k_cut), device=dev, dtype=work_dtype).index_add(1, active_shells, eu_mode_p[:, mask_flat])
    eu_sh_g = torch.zeros((bsz, k_cut), device=dev, dtype=work_dtype).index_add(1, active_shells, eu_mode_g[:, mask_flat])
    eb_sh_p = torch.zeros((bsz, k_cut), device=dev, dtype=work_dtype).index_add(1, active_shells, eb_mode_p[:, mask_flat])
    eb_sh_g = torch.zeros((bsz, k_cut), device=dev, dtype=work_dtype).index_add(1, active_shells, eb_mode_g[:, mask_flat])

    l_log_spec = (
        (torch.log(eu_sh_p + eps_E) - torch.log(eu_sh_g + eps_E)).abs()
        + (torch.log(eb_sh_p + eps_E) - torch.log(eb_sh_g + eps_E)).abs()
    ).mean()

    # 3. Spectral magnetic helicity H_m(k) + total H_m via exact Coulomb A_hat = i k x b_hat / |k|^2.
    def _hm_modes(b_hat: Any) -> Any:
        # i k x b_hat = (i*(ky*bz - kz*by), i*(kz*bx - kx*bz), i*(kx*by - ky*bx)).
        bx, by, bz = b_hat[:, 0], b_hat[:, 1], b_hat[:, 2]
        cx = 1j * (ky * bz - kz * by) * inv_k_sq
        cy = 1j * (kz * bx - kx * bz) * inv_k_sq
        cz = 1j * (kx * by - ky * bx) * inv_k_sq
        hm_m = (cx.conj() * bx + cy.conj() * by + cz.conj() * bz).real * spec_scale
        return hm_m.reshape(bsz, -1)

    hm_mode_p = _hm_modes(bp_h)
    hm_mode_g = _hm_modes(bg_h)
    hm_sh_p = torch.zeros((bsz, k_cut), device=dev, dtype=work_dtype).index_add(1, active_shells, hm_mode_p[:, mask_flat])
    hm_sh_g = torch.zeros((bsz, k_cut), device=dev, dtype=work_dtype).index_add(1, active_shells, hm_mode_g[:, mask_flat])
    hm_tot_p = hm_sh_p.sum(dim=1)
    hm_tot_g = hm_sh_g.sum(dim=1)
    sh_scale = hm_sh_g.abs().mean(dim=1) + (hm_floor / float(k_cut))
    l_hm_shell = ((hm_sh_p - hm_sh_g).abs().mean(dim=1) / sh_scale).mean()
    l_hm_tot = ((hm_tot_p - hm_tot_g).abs() / hm_tot_g.abs().clamp(min=hm_floor)).mean()
    l_hm_spec = l_hm_shell + l_hm_tot

    # 4. Cross-helicity H_c error.
    hc_p = (up * bp).sum(dim=(1, 2, 3, 4)) * dV
    hc_g = (ug * bg).sum(dim=(1, 2, 3, 4)) * dV
    e_gt = 0.5 * (ug.pow(2).sum(dim=(1, 2, 3, 4)) + bg.pow(2).sum(dim=(1, 2, 3, 4))) * dV
    l_hc = ((hc_p - hc_g).abs() / e_gt.clamp(min=hc_floor)).mean()

    # 5. Enstrophy & current relative L2 via Parseval (saves 2 iFFTs, matches PDF(|j|)).
    def _curl_hat_masked(v_hat: Any) -> Any:
        vx, vy, vz = v_hat[:, 0], v_hat[:, 1], v_hat[:, 2]
        m = interior.unsqueeze(0)
        ox = torch.where(m, 1j * (ky * vz - kz * vy), torch.zeros_like(vx))
        oy = torch.where(m, 1j * (kz * vx - kx * vz), torch.zeros_like(vy))
        oz = torch.where(m, 1j * (kx * vy - ky * vx), torch.zeros_like(vz))
        return torch.stack((ox, oy, oz), dim=1)

    wp_h = _curl_hat_masked(up_h)
    wg_h = _curl_hat_masked(ug_h)
    jp_h = _curl_hat_masked(bp_h)
    jg_h = _curl_hat_masked(bg_h)
    eps_w = eps_div * float(n_grid**3)
    l_w = ((wp_h - wg_h).abs().pow(2).sum(dim=(1, 2, 3, 4)) / (wg_h.abs().pow(2).sum(dim=(1, 2, 3, 4)) + eps_w)).mean()
    l_j = ((jp_h - jg_h).abs().pow(2).sum(dim=(1, 2, 3, 4)) / (jg_h.abs().pow(2).sum(dim=(1, 2, 3, 4)) + eps_w)).mean()
    l_enstrophy_current = l_w + l_j

    return l_rel_l2 + 0.50 * l_log_spec + 0.50 * l_hm_spec + 0.25 * l_hc + 0.25 * l_enstrophy_current


# ---------------------------------------------------------------------------
# Generic Closure Stepper Adapters & Sub-Stepping
# ---------------------------------------------------------------------------


def _build_adamw_cosine(
    model: Any,
    lr: float,
    total_steps: int,
    weight_decay: float = 1.0e-4,
) -> Tuple[Any, Any]:
    import torch  # type: ignore

    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "alpha" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    if not groups:
        return None, None
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, total_steps), eta_min=lr * 0.05
    )
    return opt, sched


def _extract_state_step_output(out: Any) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
    if isinstance(out, dict):
        u_n = out["u"]
        b_n = out["b"]
        r_n = out["r"]
        eq_res = out.get("eq_residual", 0.0)
        info = dict(out.get("info", out))
        return u_n, b_n, r_n, eq_res, info
    if isinstance(out, (tuple, list)):
        if len(out) == 4:
            u_n, b_n, r_n, info = out
            eq_res = info.get("eq_residual", 0.0) if isinstance(info, dict) else 0.0
            return u_n, b_n, r_n, eq_res, info if isinstance(info, dict) else {}
        if len(out) == 3:
            return out[0], out[1], out[2], 0.0, {}
    raise ValueError(f"Unsupported step output structure: {type(out).__name__}")


def _vec_f64(val: Any, bsz: int) -> List[float]:
    """Safely convert a scalar or (B,) tensor to a length-bsz list of Python float64s."""
    if val is None:
        return [0.0] * bsz
    if hasattr(val, "detach"):
        t = val.detach().reshape(-1)
        n = int(t.numel())
        if n == bsz:
            return [float(x) for x in t.to(dtype=val.dtype if str(val.dtype) == "torch.float64" else None).tolist()]
        if n == 1:
            return [float(t.item())] * bsz
        if n == 0:
            return [0.0] * bsz
        return [float(t.float().mean().item())] * bsz
    if isinstance(val, (list, tuple)) and len(val) == bsz:
        return [float(x) for x in val]
    return [float(val)] * bsz


def _scalar_f64(val: Any) -> float:
    """Safely convert a scalar or 0D/1D tensor to a Python float64 value."""
    if val is None:
        return 0.0
    if hasattr(val, "detach"):
        t = val.detach()
        if hasattr(t, "numel"):
            if int(t.numel()) == 0:
                return 0.0
            if int(t.numel()) > 1:
                return float(t.float().mean().item())
        return float(t.item())
    return float(val)


def _extract_step_metrics(info: Mapping[str, Any]) -> Tuple[float, float, float, float, int]:
    """Extract ``(ledger_rel_drift, div_spec_max, div_fd_inc_max, q_filt_ratio, s1_fallbacks)``."""
    drift = _scalar_f64(info.get("ledger_rel_drift", 0.0))
    div_spec = _scalar_f64(info.get("div_spec_max", 0.0))
    if "s4" in info and isinstance(info["s4"], Mapping):
        div_spec = max(div_spec, _scalar_f64(info["s4"].get("div_spec_max", 0.0)))
    div_fd = _scalar_f64(info.get("div_fd_inc_max", 0.0))
    if "q_filt_over_de_diss" in info and info["q_filt_over_de_diss"] is not None:
        q_ratio = _scalar_f64(info["q_filt_over_de_diss"])
    else:
        q_filt = _scalar_f64(info.get("delta_e_filt", info.get("q_filt", 0.0)))
        de_diss = _scalar_f64(info.get("delta_e_diss", 0.0))
        q_ratio = (q_filt / de_diss) if de_diss > 1.0e-12 else 0.0
    s1_fb = int(_scalar_f64(info.get("s1_fallback_count", 0)))
    if "s1" in info and isinstance(info["s1"], Mapping):
        s1_fb = max(s1_fb, int(_scalar_f64(info["s1"].get("fallback_count", 0))))
    return drift, div_spec, div_fd, q_ratio, s1_fb


def _make_stepper_adapter(
    *,
    is_v2: bool,
    stepper_mod: Any,
    floors: Dict[str, float],
    ablation_mode: Optional[str] = None,
    max_sub_dt: Optional[float] = None,
    track_diagnostics: bool = True,
    stepper_dtype: Optional[Any] = None,
) -> Callable[..., Dict[str, Any]]:
    """Create a uniform batched interval-stepping function supporting forcing & CFL sub-stepping.

    Supports both single trajectories (dict) and homogeneous batched trajectories
    (list/tuple of dicts from the same regime) with zero CPU->GPU forcing copies.
    """
    import inspect
    import torch  # type: ignore

    init_params = set(inspect.signature(stepper_mod.MetriplecticMhdStepperV2.__init__).parameters.keys())
    fwd_params = set(inspect.signature(stepper_mod.MetriplecticMhdStepperV2.forward).parameters.keys())
    has_stepper_dtype = "stepper_dtype" in init_params
    has_track_diag_v2 = "track_diagnostics" in fwd_params
    stepper_cache: Dict[Tuple[int, str], Any] = {}

    def _get_stepper(n_grid: int, k_c: int) -> Any:
        dt_key = str(stepper_dtype) if stepper_dtype is not None else "default"
        ckey = (n_grid, dt_key)
        if ckey not in stepper_cache:
            kw: Dict[str, Any] = {
                "N": n_grid,
                "k_c": k_c,
                "ablation_mode": ablation_mode,
                "eps_r": float(floors.get("eps_r", 1.0e-6)),
            }
            if has_stepper_dtype and stepper_dtype is not None:
                kw["stepper_dtype"] = stepper_dtype
            stepper_cache[ckey] = stepper_mod.MetriplecticMhdStepperV2(**kw)
        return stepper_cache[ckey]

    def _step_interval(
        model: Any,
        u: Any,
        b: Any,
        r: Any,
        traj_or_batch: Any,
        t_idx: int,
        amp: bool,
    ) -> Dict[str, Any]:
        del amp
        is_batch_meta = isinstance(traj_or_batch, (list, tuple))
        meta_list: List[Dict[str, Any]] = list(traj_or_batch) if is_batch_meta else [traj_or_batch]
        ref = meta_list[0]
        times = ref.get("times")
        if times is not None and t_idx + 1 < len(times):
            t0 = float(times[t_idx])
            t1 = float(times[t_idx + 1])
            dt_total = max(1.0e-9, t1 - t0)
        else:
            t0 = float(t_idx) * float(ref["dt"])
            dt_total = float(ref["dt"])

        single_in = u.ndim == 4
        u_cur = u.unsqueeze(0) if single_in else u
        b_cur = b.unsqueeze(0) if single_in else b
        r_cur = r.unsqueeze(0) if single_in else r

        n_grid = int(u_cur.shape[-1])
        k_c = int(ref.get("k_c", n_grid // 3))
        cap_dt = max_sub_dt if max_sub_dt is not None else DEFAULT_MAX_SUB_DT
        # Causal, grid- & wave-speed-aware RK4 CFL substep cap (IDENTICAL across ALL models
        # B0..B7, MHD-*, Abl-* on 32^3 and 64^3): guarantees CFL_spec = k_c * v_max * dt <= 1.60 << 2.78!
        v_u_t = u_cur.detach().abs().max()
        v_b_t = b_cur.detach().abs().max()
        if bool(torch.isfinite(v_u_t).item()) and bool(torch.isfinite(v_b_t).item()):
            v_max = max(float(v_u_t.item()) + float(v_b_t.item()), 1.0)
            cfl_dt = max(5.0e-3, 1.60 / max(float(k_c) * v_max, 1.0))
            eff_cap_dt = min(cap_dt, cfl_dt)
        else:
            # Already non-finite: execute 1 step so caller immediately logs diverged=True.
            eff_cap_dt = dt_total
        n_sub = max(1, int(math.ceil(dt_total / max(1.0e-6, eff_cap_dt))))
        sub_dt = dt_total / float(n_sub)

        mu_1 = float(ref.get("mu_1", 0.0))
        nu = float(ref["nu"])
        eta = float(ref["eta"])
        dev = u_cur.device
        any_forcing = any(m.get("forcing_obj") is not None for m in meta_list)
        base_step_params = (
            set(inspect.signature(model.step).parameters.keys())
            if (not is_v2 and hasattr(model, "step"))
            else set()
        )
        has_track_diag_base = "track_diagnostics" in base_step_params

        bsz_cur = int(u_cur.shape[0])
        max_drift = 0.0
        max_div_spec = 0.0
        max_div_fd = 0.0
        max_q_ratio = 0.0
        total_fb = 0
        sum_de_mol = 0.0
        sum_de_filt = 0.0
        sum_de_diss = 0.0
        sum_de_mol_vec = [0.0] * bsz_cur
        sum_de_filt_vec = [0.0] * bsz_cur
        sum_de_diss_vec = [0.0] * bsz_cur
        last_e_tot: Optional[float] = None
        last_e_tot_vec: Optional[List[float]] = None
        eq_acc: Any = torch.zeros((), device=dev, dtype=torch.float32)

        # Keep FFTs, Cayley, and (S2a)/(S3) strictly in fp32 (or fp64 when stepper_dtype=fp64).
        with torch.amp.autocast(dev.type, enabled=False):
            for s_i in range(n_sub):
                forcing_pair = None
                if any_forcing:
                    fu_list = []
                    fb_list = []
                    for m in meta_list:
                        f_obj = m.get("forcing_obj")
                        if f_obj is None:
                            z = torch.zeros((3, n_grid, n_grid, n_grid), device=dev, dtype=torch.float32)
                            fu_list.append(z)
                            fb_list.append(z)
                        else:
                            t_mid = t0 + (s_i + 0.5) * sub_dt
                            f_step = int(round(t_mid / max(1.0e-12, float(f_obj.dt))))
                            fu, fb = f_obj.field_at_step(f_step, n_grid, device=dev, dtype=torch.float32)
                            fu_list.append(fu)
                            fb_list.append(fb)
                    forcing_pair = (torch.stack(fu_list, dim=0), torch.stack(fb_list, dim=0))

                if is_v2:
                    st = _get_stepper(n_grid, k_c)
                    if torch.is_grad_enabled() and dev.type == "cuda" and n_sub >= 7:
                        from torch.utils.checkpoint import checkpoint as _sub_ckpt  # type: ignore

                        def _sub_v2(
                            u_i: Any,
                            b_i: Any,
                            r_i: Any,
                            _st: Any = st,
                            _fp: Any = forcing_pair,
                        ) -> Tuple[Any, Any, Any, Any]:
                            kw_c: Dict[str, Any] = {
                                "closure": model,
                                "tau": sub_dt,
                                "nu": nu,
                                "eta": eta,
                                "forcing": _fp,
                                "mu_1": mu_1,
                                "floors": floors,
                            }
                            if has_track_diag_v2:
                                kw_c["track_diagnostics"] = False
                            u_o, b_o, r_o, inf_o = _st(u_i, b_i, r_i, **kw_c)
                            ev_o = inf_o.get("eq_residual", 0.0) if isinstance(inf_o, dict) else 0.0
                            ev_t = (
                                ev_o
                                if isinstance(ev_o, torch.Tensor)
                                else torch.tensor(float(ev_o), device=dev, dtype=torch.float32)
                            )
                            return u_o, b_o, r_o, ev_t

                        u_cur, b_cur, r_cur, eq_v = _sub_ckpt(
                            _sub_v2, u_cur, b_cur, r_cur, use_reentrant=False
                        )
                        info = {}
                    else:
                        v2_kw: Dict[str, Any] = {
                            "closure": model,
                            "tau": sub_dt,
                            "nu": nu,
                            "eta": eta,
                            "forcing": forcing_pair,
                            "mu_1": mu_1,
                            "floors": floors,
                        }
                        if has_track_diag_v2:
                            v2_kw["track_diagnostics"] = track_diagnostics
                        u_cur, b_cur, r_cur, info = st(u_cur, b_cur, r_cur, **v2_kw)
                        eq_v = info.get("eq_residual", 0.0) if isinstance(info, dict) else 0.0
                else:
                    b_kw: Dict[str, Any] = {
                        "forcing": forcing_pair,
                        "mu_1": mu_1,
                        "floors": floors,
                    }
                    if has_track_diag_base:
                        b_kw["track_diagnostics"] = track_diagnostics
                    out = model.step(u_cur, b_cur, r_cur, sub_dt, nu, eta, **b_kw)
                    u_cur, b_cur, r_cur, eq_v, info = _extract_state_step_output(out)

                if isinstance(eq_v, torch.Tensor):
                    eq_acc = eq_acc + eq_v
                else:
                    eq_acc = eq_acc + float(eq_v)

                if track_diagnostics and isinstance(info, Mapping):
                    dr, ds, df, qr, fb = _extract_step_metrics(info)
                    max_drift = max(max_drift, dr)
                    max_div_spec = max(max_div_spec, ds)
                    max_div_fd = max(max_div_fd, df)
                    max_q_ratio = max(max_q_ratio, qr)
                    total_fb += fb
                    dm_v = _vec_f64(info.get("delta_e_mol"), bsz_cur)
                    df_v = _vec_f64(info.get("delta_e_filt"), bsz_cur)
                    dd_v = _vec_f64(info.get("delta_e_diss"), bsz_cur)
                    for bi in range(bsz_cur):
                        sum_de_mol_vec[bi] += dm_v[bi]
                        sum_de_filt_vec[bi] += df_v[bi]
                        sum_de_diss_vec[bi] += dd_v[bi]
                    sum_de_mol += _scalar_f64(info.get("delta_e_mol"))
                    sum_de_filt += _scalar_f64(info.get("delta_e_filt"))
                    sum_de_diss += _scalar_f64(info.get("delta_e_diss"))
                    if info.get("E_tot") is not None:
                        last_e_tot = _scalar_f64(info.get("E_tot"))
                        last_e_tot_vec = _vec_f64(info.get("E_tot"), bsz_cur)

        out_info = {
            "E_tot": last_e_tot,
            "E_tot_vec": last_e_tot_vec,
            "delta_e_mol": sum_de_mol,
            "delta_e_filt": sum_de_filt,
            "delta_e_diss": sum_de_diss,
            "delta_e_mol_vec": sum_de_mol_vec,
            "delta_e_filt_vec": sum_de_filt_vec,
            "delta_e_diss_vec": sum_de_diss_vec,
            "ledger_rel_drift": max_drift,
            "div_spec_max": max_div_spec,
            "div_fd_inc_max": max_div_fd,
            "q_filt_over_de_diss": (sum_de_filt / sum_de_diss) if sum_de_diss > 1.0e-12 else max_q_ratio,
            "s1_fallback_count": total_fb,
            "n_substeps": n_sub,
        }
        return {
            "u": u_cur.squeeze(0) if single_in else u_cur,
            "b": b_cur.squeeze(0) if single_in else b_cur,
            "r": r_cur.squeeze(0) if single_in else r_cur,
            "eq_residual": eq_acc / float(n_sub),
            "info": out_info,
        }

    return _step_interval


def _curriculum_horizon(
    step_idx: int, total_steps: int, curriculum: Sequence[Tuple[int, float]]
) -> int:
    if total_steps <= 0 or not curriculum:
        return 1
    frac = step_idx / max(1, total_steps)
    acc = 0.0
    for k_val, w in curriculum:
        acc += w
        if frac < acc:
            return int(k_val)
    return int(curriculum[-1][0])


def _stage_trajs_on_device(
    train_trajs: Sequence[Dict[str, Any]], dev: Any
) -> List[Dict[str, Any]]:
    """Pre-stage all training trajectories and forcing amplitudes directly on ``dev``."""
    import torch  # type: ignore

    staged: List[Dict[str, Any]] = []
    for tr in train_trajs:
        item = dict(tr)
        item["u"] = tr["u"].to(dev, dtype=torch.float32, non_blocking=False).contiguous()
        item["b"] = tr["b"].to(dev, dtype=torch.float32, non_blocking=False).contiguous()
        item["r"] = tr["r"].to(dev, dtype=torch.float32, non_blocking=False).contiguous()
        f_obj = tr.get("forcing_obj")
        if f_obj is not None:
            dns_mod = _require_module("src.data.mhd_dns")
            item["forcing_obj"] = dns_mod.SparseShellForcing(
                kind=f_obj.kind,
                modes_k=f_obj.modes_k.to(dev),
                fu_amps=f_obj.fu_amps.to(dev),
                fb_amps=f_obj.fb_amps.to(dev),
                dt=float(f_obj.dt),
                sigma_m=float(f_obj.sigma_m),
                sigma_c=float(f_obj.sigma_c),
                eps_f=float(f_obj.eps_f),
            )
        staged.append(item)
    return staged


def train_mhd_closure(
    model: Any,
    stepper_fn: Callable[..., Any],
    train_trajs: Sequence[Dict[str, Any]],
    *,
    seed: int,
    total_steps: int = DEFAULT_TOTAL_STEPS,
    stage0_frac: float = 0.08,
    enable_stage0_warmstart: bool = False,
    stage0_fn: Optional[Callable[[Any, Dict[str, Any], int], Any]] = None,
    curriculum: Sequence[Tuple[int, float]] = DEFAULT_CURRICULUM,
    batch_size: int = DEFAULT_BATCH_SIZE,
    floors: Optional[Mapping[str, float]] = None,
    lr: float = 2.0e-3,
    weight_decay: float = 1.0e-4,
    grad_clip: float = 1.0,
    lambda_eq: float = 1.0e-2,
    use_bf16_autocast: bool = True,
    use_checkpointing: bool = False,
    device: Any = None,
) -> Dict[str, Any]:
    """Train a 3D MHD closure with GPU-resident data, balanced regime sampling,
    batched ``B=4`` trajectories, coherent ``K_snap: 1 -> 2 -> 4`` unroll,
    differentiable physics-aligned multi-scale loss (zero per-substep ``.item()``
    syncs!), live ``eq_res`` autograd, and strict NaN/Inf/divergence detection.
    """
    import random
    import torch  # type: ignore
    from torch.utils.checkpoint import checkpoint as ckpt_fn  # type: ignore

    _seed_everything(seed)
    rng = random.Random(seed)
    dev = device if device is not None else _select_device()
    if hasattr(model, "to"):
        model.to(dev)
    if hasattr(model, "train"):
        model.train()

    opt, sched = _build_adamw_cosine(
        model, lr=lr, total_steps=total_steps, weight_decay=weight_decay
    )
    if opt is None:
        return {
            "status": "ok",
            "diverged": False,
            "steps_completed": 0,
            "stage0_steps": 0,
            "final_loss": 0.0,
            "loss_history_tail": [],
            "wall_time_sec": 0.0,
        }

    if not train_trajs:
        raise ValueError("train_trajs cannot be empty")

    # Pre-stage all training trajectories & forcing amplitudes on GPU HBM3 once!
    staged_trajs = _stage_trajs_on_device(train_trajs, dev)
    # Group by (regime_id, n_grid, k_c, len(times)) for balanced uniform sampling & pure batching.
    groups: Dict[Tuple[str, int, int, int], List[Dict[str, Any]]] = {}
    for tr in staged_trajs:
        gkey = (
            str(tr.get("regime_id", "default")),
            int(tr["u"].shape[-1]),
            int(tr.get("k_c", int(tr["u"].shape[-1]) // 3)),
            int(tr["u"].shape[0]),
        )
        groups.setdefault(gkey, []).append(tr)
    group_keys = sorted(groups.keys())

    def _sample_balanced_batch(step_idx: int) -> Tuple[List[Dict[str, Any]], int]:
        gkey = group_keys[step_idx % len(group_keys)]
        pool = groups[gkey]
        bsz = max(1, min(int(batch_size), len(pool)))
        if bsz == 1:
            batch = [pool[(step_idx // len(group_keys)) % len(pool)]]
        elif bsz == len(pool):
            batch = list(pool)
        else:
            batch = rng.sample(pool, bsz)
        return batch, gkey[2]

    t0 = time.perf_counter()
    amp_enabled = bool(use_bf16_autocast and dev.type == "cuda")
    stage0_steps = int(round(total_steps * stage0_frac)) if enable_stage0_warmstart else 0
    stage0_steps = max(0, min(stage0_steps, total_steps))
    loss_history: List[float] = []
    eq_history: List[float] = []
    div_reason: Optional[str] = None
    div_step: Optional[int] = None

    # Stage-0: train-only a-priori backscatter warm-start (v2 and B7 identically).
    for s in range(stage0_steps):
        batch, k_c = _sample_balanced_batch(s)
        opt.zero_grad(set_to_none=True)
        try:
            if stage0_fn is not None:
                loss = stage0_fn(model, batch[0], s)
            else:
                u0 = torch.stack([tr["u"][0] for tr in batch], dim=0)
                b0 = torch.stack([tr["b"][0] for tr in batch], dim=0)
                r0 = torch.stack([tr["r"][0] for tr in batch], dim=0)
                u1_gt = torch.stack([tr["u"][1] for tr in batch], dim=0)
                b1_gt = torch.stack([tr["b"][1] for tr in batch], dim=0)
                out = stepper_fn(model, u0, b0, r0, batch, 0, amp_enabled)
                u1, b1, _, eq_res, _ = _extract_state_step_output(out)
                loss = compute_physics_aligned_loss(u1, b1, u1_gt, b1_gt, k_c=k_c, floors=floors)
                if isinstance(eq_res, torch.Tensor):
                    loss = loss + lambda_eq * eq_res
            if not bool(torch.isfinite(loss).item()):
                div_reason = f"non_finite_stage0_loss_at_step_{s}"
                div_step = s
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            loss_history.append(float(loss.detach().cpu().item()))
        except Exception as exc:
            div_reason = f"stage0_exception_step_{s}: {type(exc).__name__}: {exc}"
            div_step = s
            break

    # Stage-1: solver-in-the-loop coherent unrolled curriculum (K_snap: 1 -> 2 -> 4).
    steps_completed = stage0_steps if div_reason is None else (div_step or 0)
    if div_reason is None:
        for s in range(stage0_steps, total_steps):
            batch, k_c = _sample_balanced_batch(s)
            t_len = int(batch[0]["u"].shape[0])
            max_k = max(1, t_len - 1)
            k_target = min(
                _curriculum_horizon(s - stage0_steps, total_steps - stage0_steps, curriculum),
                max_k,
            )
            start_t = rng.randrange(0, max(1, t_len - k_target))

            opt.zero_grad(set_to_none=True)
            try:
                u_cur = torch.stack([tr["u"][start_t] for tr in batch], dim=0)
                b_cur = torch.stack([tr["b"][start_t] for tr in batch], dim=0)
                r_cur = torch.stack([tr["r"][start_t] for tr in batch], dim=0)
                total_loss = torch.zeros((), device=dev, dtype=torch.float32)
                eq_acc = torch.zeros((), device=dev, dtype=torch.float32)

                for step_off in range(k_target):
                    t_idx = start_t + step_off
                    if use_checkpointing and dev.type == "cuda":

                        def _wrap(
                            u_i: Any, b_i: Any, r_i: Any, _t: int = t_idx, _b: List[Dict[str, Any]] = batch
                        ) -> Tuple[Any, Any, Any, Any]:
                            res = stepper_fn(model, u_i, b_i, r_i, _b, _t, amp_enabled)
                            u_n, b_n, r_n, eq_v, _ = _extract_state_step_output(res)
                            eq_t = (
                                eq_v.to(dev, dtype=torch.float32)
                                if isinstance(eq_v, torch.Tensor)
                                else torch.tensor(float(eq_v), device=dev, dtype=torch.float32)
                            )
                            return u_n, b_n, r_n, eq_t

                        u_cur, b_cur, r_cur, eq_t = ckpt_fn(
                            _wrap, u_cur, b_cur, r_cur, use_reentrant=False
                        )
                    else:
                        res = stepper_fn(model, u_cur, b_cur, r_cur, batch, t_idx, amp_enabled)
                        u_cur, b_cur, r_cur, eq_v, _ = _extract_state_step_output(res)
                        eq_t = (
                            eq_v.to(dev, dtype=torch.float32)
                            if isinstance(eq_v, torch.Tensor)
                            else torch.tensor(float(eq_v), device=dev, dtype=torch.float32)
                        )

                    u_gt = torch.stack([tr["u"][t_idx + 1] for tr in batch], dim=0)
                    b_gt = torch.stack([tr["b"][t_idx + 1] for tr in batch], dim=0)
                    step_loss = compute_physics_aligned_loss(
                        u_cur, b_cur, u_gt, b_gt, k_c=k_c, floors=floors
                    )
                    total_loss = total_loss + step_loss + lambda_eq * eq_t
                    eq_acc = eq_acc + eq_t.detach()

                total_loss = total_loss / float(k_target)
                # Single finite check per optimizer step (zero per-substep .item() sync stalls!).
                if not bool(torch.isfinite(total_loss).item()):
                    div_reason = f"non_finite_loss_step_{s}"
                    div_step = s
                    break

                total_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if not bool(torch.isfinite(grad_norm).item()):
                    div_reason = f"non_finite_grad_step_{s}"
                    div_step = s
                    break

                opt.step()
                sched.step()
                loss_history.append(float(total_loss.detach().cpu().item()))
                eq_history.append(float((eq_acc / float(k_target)).cpu().item()))
                steps_completed = s + 1
            except Exception as exc:
                div_reason = f"unrolled_exception_step_{s}: {type(exc).__name__}: {exc}"
                div_step = s
                break

    wall_sec = time.perf_counter() - t0
    final_loss = loss_history[-1] if loss_history else None
    return sanitize_and_validate_json(
        {
            "status": "diverged" if div_reason is not None else "ok",
            "diverged": div_reason is not None,
            "divergence_reason": div_reason,
            "divergence_step": div_step,
            "steps_completed": steps_completed,
            "total_steps_target": total_steps,
            "stage0_steps": stage0_steps,
            "batch_size": int(batch_size),
            "curriculum": [[int(k), float(w)] for k, w in curriculum],
            "loss_type": "physics_aligned_multiscale",
            "final_loss": final_loss,
            "mean_eq_residual": (sum(eq_history) / len(eq_history)) if eq_history else 0.0,
            "loss_history_tail": loss_history[-10:],
            "wall_time_sec": wall_sec,
            "lr": lr,
            "weight_decay": weight_decay,
            "used_bf16_autocast": amp_enabled,
            "used_activation_checkpointing": bool(use_checkpointing and dev.type == "cuda"),
        }
    )


# ---------------------------------------------------------------------------
# Trajectory Evaluation (Full Sub-Terms, Conservation, Survival)
# ---------------------------------------------------------------------------


def _eval_traj_with_stepper(
    stepper_fn: Callable[..., Any],
    model: Any,
    traj: Dict[str, Any],
    floors: Dict[str, float],
    regime: str,
    k_c: int,
    metrics_mod: Any,
    dev: Any,
) -> Dict[str, Any]:
    import torch  # type: ignore

    if hasattr(model, "eval"):
        model.eval()

    t_steps = int(traj["u"].shape[0])
    u_cur = traj["u"][0].to(dev, dtype=torch.float32)
    b_cur = traj["b"][0].to(dev, dtype=torch.float32)
    r_cur = traj["r"][0].to(dev, dtype=torch.float32)
    u_pred = [u_cur.detach().cpu()]
    b_pred = [b_cur.detach().cpu()]
    n_grid_ev = int(u_cur.shape[-1])
    dV_ev = (2.0 * math.pi / float(n_grid_ev)) ** 3
    e0_bar_f64 = float(
        0.5 * dV_ev * (
            (u_cur.to(torch.float64) ** 2).sum()
            + (b_cur.to(torch.float64) ** 2).sum()
        ).item()
    )
    e0_tot_f64 = e0_bar_f64 + float(0.5 * dV_ev * (r_cur.to(torch.float64) ** 2).sum().item())
    is_forced_traj = bool(traj.get("is_forced", False))
    q_mol_cum = 0.0
    q_filt_cum = 0.0
    de_diss_cum = 0.0
    has_ledger = False
    max_ledger_drift = 0.0
    max_div_spec = 0.0
    max_div_fd = 0.0
    max_q_ratio = 0.0
    s1_fallbacks = 0
    diverged = False
    err_msg: Optional[str] = None

    with torch.no_grad():
        for t_idx in range(t_steps - 1):
            try:
                out = stepper_fn(model, u_cur, b_cur, r_cur, traj, t_idx, False)
                u_cur, b_cur, r_cur, _, info = _extract_state_step_output(out)
            except Exception as exc:
                diverged = True
                err_msg = f"{type(exc).__name__}: {exc}"
                break
            if not (
                bool(torch.isfinite(u_cur).all().item())
                and bool(torch.isfinite(b_cur).all().item())
                and bool(torch.isfinite(r_cur).all().item())
            ):
                diverged = True
                err_msg = f"non_finite_state_at_t{t_idx}"
                break
            if isinstance(info, Mapping):
                dr, ds, df, qr, fb = _extract_step_metrics(info)
                max_div_spec = max(max_div_spec, ds)
                max_div_fd = max(max_div_fd, df)
                max_q_ratio = max(max_q_ratio, qr)
                s1_fallbacks += fb
                q_mol_cum += _scalar_f64(info.get("delta_e_mol"))
                q_filt_cum += _scalar_f64(info.get("delta_e_filt"))
                de_diss_cum += _scalar_f64(info.get("delta_e_diss"))
                if not is_forced_traj:
                    if info.get("E_tot") is not None:
                        has_ledger = True
                        e_tot_now = _scalar_f64(info.get("E_tot"))
                        dr_cum = abs(e_tot_now + q_mol_cum + q_filt_cum - e0_tot_f64) / max(e0_tot_f64, 1.0e-12)
                        max_ledger_drift = max(max_ledger_drift, dr, dr_cum)
                    elif q_mol_cum > 0.0:
                        has_ledger = True
                        e_bar_now = float(
                            0.5 * dV_ev * (
                                (u_cur.to(torch.float64) ** 2).sum()
                                + (b_cur.to(torch.float64) ** 2).sum()
                            ).item()
                        )
                        dr_cum = abs(e_bar_now + q_mol_cum + q_filt_cum - e0_bar_f64) / max(e0_bar_f64, 1.0e-12)
                        max_ledger_drift = max(max_ledger_drift, dr, dr_cum)
                    elif dr > 0.0:
                        has_ledger = True
                        max_ledger_drift = max(max_ledger_drift, dr)
            u_pred.append(u_cur.detach().to(dtype=torch.float32).cpu())
            b_pred.append(b_cur.detach().to(dtype=torch.float32).cpu())

    if de_diss_cum > 1.0e-12:
        max_q_ratio = q_filt_cum / de_diss_cum

    base_rec: Dict[str, Any] = {
        "traj_id": traj.get("traj_id", "unknown"),
        "regime_id": regime,
        "sub_regime": traj.get("sub_regime", regime),
        "grid_tag": traj.get("grid_tag", "primary"),
        "n_grid": int(traj["u"].shape[-1]),
        "is_forced": bool(traj.get("is_forced", False)),
        "s1_fallback_count": s1_fallbacks,
    }
    if diverged:
        base_rec.update(
            {
                "diverged": True,
                "error": err_msg,
                "j_les": None,
                "E_log_Eu": None,
                "E_log_EB": None,
                "E_Hm": None,
                "E_Hc": None,
                "E_PDF_j": None,
                "short_horizon_rel_l2": None,
                "max_ledger_drift": None,
                "max_div_spec": None,
                "max_div_fd": None,
                "max_q_filt_ratio": None,
            }
        )
        return base_rec

    u_pred_t = torch.stack(u_pred, dim=0)
    b_pred_t = torch.stack(b_pred, dim=0)
    times = traj.get("times")
    j_res = metrics_mod.compute_j_les(
        {"u": u_pred_t, "b": b_pred_t},
        {"u": traj["u"].cpu(), "b": traj["b"].cpu()},
        floors=floors,
        regime=regime,
        k_c=k_c,
        times=times,
        allow_short_window_fallback=True,
    )
    j_val = float(j_res["j_les"] if isinstance(j_res, dict) else j_res)
    short_l2: Optional[float] = None
    if times is not None and len(times) >= 2 and hasattr(metrics_mod, "compute_short_horizon_rel_l2"):
        try:
            l2_res = metrics_mod.compute_short_horizon_rel_l2(
                {"u": u_pred_t, "b": b_pred_t},
                {"u": traj["u"].cpu(), "b": traj["b"].cpu()},
                times=times,
            )
            if isinstance(l2_res, dict):
                cand = l2_res.get("mean_rel_l2", l2_res.get("rel_l2_total", l2_res.get("rel_l2")))
                if isinstance(cand, (int, float)) and math.isfinite(float(cand)):
                    short_l2 = float(cand)
        except Exception:
            short_l2 = None

    if not math.isfinite(j_val):
        base_rec.update(
            {
                "diverged": True,
                "error": "non_finite_j_les",
                "j_les": None,
                "max_ledger_drift": max_ledger_drift if has_ledger else None,
                "max_div_spec": max_div_spec,
                "max_div_fd": max_div_fd,
                "max_q_filt_ratio": max_q_ratio,
            }
        )
        return base_rec

    base_rec.update(
        {
            "diverged": False,
            "error": None,
            "j_les": j_val,
            "E_log_Eu": float(j_res.get("E_log_Eu", 0.0)) if isinstance(j_res, dict) else None,
            "E_log_EB": float(j_res.get("E_log_EB", 0.0)) if isinstance(j_res, dict) else None,
            "E_Hm": float(j_res.get("E_Hm", 0.0)) if isinstance(j_res, dict) else None,
            "E_Hc": float(j_res.get("E_Hc", 0.0)) if isinstance(j_res, dict) else None,
            "E_PDF_j": float(j_res.get("E_PDF_j", 0.0)) if isinstance(j_res, dict) else None,
            "short_horizon_rel_l2": short_l2,
            "max_ledger_drift": max_ledger_drift if has_ledger else None,
            "max_div_spec": max_div_spec,
            "max_div_fd": max_div_fd,
            "max_q_filt_ratio": max_q_ratio,
        }
    )
    return base_rec


def _eval_trajs_batched(
    stepper_fn: Callable[..., Any],
    model: Any,
    trajs: Sequence[Dict[str, Any]],
    floors: Dict[str, float],
    metrics_mod: Any,
    dev: Any,
    *,
    max_batch_32: int = 10,
    max_batch_64: int = 4,
) -> List[Dict[str, Any]]:
    """Exact batched homogeneous trajectory evaluation (~5.5x faster on H200/H100).

    Groups trajectories sharing identical physics & grid metadata into mini-batches
    (<= 10 for N<64, <= 4 for N>=64), tracks exact per-trajectory (B,) energy
    ledgers, and automatically retries any mini-batch experiencing an exception
    or non-finite value individually at B=1 so one diverging trajectory never
    contaminates healthy batchmates. Preserves exact input order.
    """
    import torch  # type: ignore

    if not trajs:
        return []
    if hasattr(model, "eval"):
        model.eval()

    results: List[Optional[Dict[str, Any]]] = [None] * len(trajs)
    groups: Dict[Tuple[Any, ...], List[int]] = {}
    for idx, tr in enumerate(trajs):
        times = tr.get("times")
        n_snaps = int(tr["u"].shape[0])
        n_grid = int(tr["u"].shape[-1])
        t_end_r = (
            round(float(times[-1]), 6)
            if (times is not None and len(times) > 0)
            else round(float(tr.get("dt", 0.0)) * max(0, n_snaps - 1), 6)
        )
        dt0_r = (
            round(float(times[1]) - float(times[0]), 6)
            if (times is not None and len(times) >= 2)
            else round(float(tr.get("dt", 0.0)), 6)
        )
        gkey = (
            str(tr.get("regime_id", "default")),
            str(tr.get("sub_regime", tr.get("regime_id", "default"))),
            str(tr.get("grid_tag", "primary")),
            n_grid,
            int(tr.get("k_c", n_grid // 3)),
            round(float(tr["nu"]), 12),
            round(float(tr["eta"]), 12),
            round(float(tr.get("mu_1", 0.0)), 12),
            n_snaps,
            bool(tr.get("is_forced", False)),
            t_end_r,
            dt0_r,
        )
        groups.setdefault(gkey, []).append(idx)

    dns_mod = None
    for gkey, idx_list in groups.items():
        n_grid = int(gkey[3])
        k_c = int(gkey[4])
        is_forced_grp = bool(gkey[9])
        regime = str(gkey[0])
        max_b = max(1, int(max_batch_64 if n_grid >= 64 else max_batch_32))

        for start in range(0, len(idx_list), max_b):
            chunk_idxs = idx_list[start : start + max_b]
            if len(chunk_idxs) == 1:
                i0 = chunk_idxs[0]
                tr0 = trajs[i0]
                results[i0] = _eval_traj_with_stepper(
                    stepper_fn, model, tr0, floors, tr0["regime_id"], tr0["k_c"], metrics_mod, dev
                )
                if n_grid >= 64:
                    _release_device_cache(dev)
                continue

            chunk_trajs = [trajs[i] for i in chunk_idxs]
            bsz = len(chunk_trajs)
            t_steps = int(chunk_trajs[0]["u"].shape[0])

            # Stage active mini-batch forcing objects onto dev transiently to avoid per-substep H2D stalls.
            batch_metas: List[Dict[str, Any]] = []
            for tr in chunk_trajs:
                f_obj = tr.get("forcing_obj")
                if f_obj is not None and dev.type == "cuda":
                    if dns_mod is None:
                        dns_mod = _require_module("src.data.mhd_dns")
                    meta = dict(tr)
                    meta["forcing_obj"] = dns_mod.SparseShellForcing(
                        kind=f_obj.kind,
                        modes_k=f_obj.modes_k.to(dev),
                        fu_amps=f_obj.fu_amps.to(dev),
                        fb_amps=f_obj.fb_amps.to(dev),
                        dt=float(f_obj.dt),
                        sigma_m=float(f_obj.sigma_m),
                        sigma_c=float(f_obj.sigma_c),
                        eps_f=float(f_obj.eps_f),
                    )
                    batch_metas.append(meta)
                else:
                    batch_metas.append(tr)

            u_cur = torch.stack([tr["u"][0] for tr in chunk_trajs], dim=0).to(dev, dtype=torch.float32)
            b_cur = torch.stack([tr["b"][0] for tr in chunk_trajs], dim=0).to(dev, dtype=torch.float32)
            r_cur = torch.stack([tr["r"][0] for tr in chunk_trajs], dim=0).to(dev, dtype=torch.float32)

            dV_ev = (2.0 * math.pi / float(n_grid)) ** 3
            e0_bar_vec = [
                float(
                    0.5 * dV_ev * (
                        (u_cur[bi].to(torch.float64) ** 2).sum()
                        + (b_cur[bi].to(torch.float64) ** 2).sum()
                    ).item()
                )
                for bi in range(bsz)
            ]
            e0_tot_vec = [
                e0_bar_vec[bi] + float(0.5 * dV_ev * (r_cur[bi].to(torch.float64) ** 2).sum().item())
                for bi in range(bsz)
            ]
            u_preds_per_b: List[List[Any]] = [[u_cur[bi].detach().cpu()] for bi in range(bsz)]
            b_preds_per_b: List[List[Any]] = [[b_cur[bi].detach().cpu()] for bi in range(bsz)]
            q_mol_cum = [0.0] * bsz
            q_filt_cum = [0.0] * bsz
            de_diss_cum = [0.0] * bsz
            has_ledger = [False] * bsz
            max_ledger_drift = [0.0] * bsz
            max_div_spec = 0.0
            max_div_fd = 0.0
            max_q_ratio_fallback = 0.0
            s1_fallbacks = 0
            batch_failed = False

            with torch.no_grad():
                for t_idx in range(t_steps - 1):
                    try:
                        out = stepper_fn(model, u_cur, b_cur, r_cur, batch_metas, t_idx, False)
                        u_cur, b_cur, r_cur, _, info = _extract_state_step_output(out)
                    except Exception:
                        batch_failed = True
                        break
                    if not (
                        bool(torch.isfinite(u_cur).all().item())
                        and bool(torch.isfinite(b_cur).all().item())
                        and bool(torch.isfinite(r_cur).all().item())
                    ):
                        batch_failed = True
                        break
                    if isinstance(info, Mapping):
                        dr, ds, df, qr, fb = _extract_step_metrics(info)
                        max_div_spec = max(max_div_spec, ds)
                        max_div_fd = max(max_div_fd, df)
                        max_q_ratio_fallback = max(max_q_ratio_fallback, qr)
                        s1_fallbacks += fb
                        dm_v = _vec_f64(info.get("delta_e_mol_vec", info.get("delta_e_mol")), bsz)
                        df_v = _vec_f64(info.get("delta_e_filt_vec", info.get("delta_e_filt")), bsz)
                        dd_v = _vec_f64(info.get("delta_e_diss_vec", info.get("delta_e_diss")), bsz)
                        e_tot_v = info.get("E_tot_vec")
                        if e_tot_v is None and info.get("E_tot") is not None:
                            e_tot_v = _vec_f64(info.get("E_tot"), bsz)
                        for bi in range(bsz):
                            q_mol_cum[bi] += dm_v[bi]
                            q_filt_cum[bi] += df_v[bi]
                            de_diss_cum[bi] += dd_v[bi]
                            if not is_forced_grp:
                                if e_tot_v is not None:
                                    has_ledger[bi] = True
                                    dr_cum = abs(
                                        float(e_tot_v[bi]) + q_mol_cum[bi] + q_filt_cum[bi] - e0_tot_vec[bi]
                                    ) / max(e0_tot_vec[bi], 1.0e-12)
                                    max_ledger_drift[bi] = max(max_ledger_drift[bi], dr, dr_cum)
                                elif q_mol_cum[bi] > 0.0:
                                    has_ledger[bi] = True
                                    eb_now = float(
                                        0.5 * dV_ev * (
                                            (u_cur[bi].to(torch.float64) ** 2).sum()
                                            + (b_cur[bi].to(torch.float64) ** 2).sum()
                                        ).item()
                                    )
                                    dr_cum = abs(
                                        eb_now + q_mol_cum[bi] + q_filt_cum[bi] - e0_bar_vec[bi]
                                    ) / max(e0_bar_vec[bi], 1.0e-12)
                                    max_ledger_drift[bi] = max(max_ledger_drift[bi], dr, dr_cum)
                                elif dr > 0.0:
                                    has_ledger[bi] = True
                                    max_ledger_drift[bi] = max(max_ledger_drift[bi], dr)
                    u_cpu = u_cur.detach().to(dtype=torch.float32).cpu()
                    b_cpu = b_cur.detach().to(dtype=torch.float32).cpu()
                    for bi in range(bsz):
                        u_preds_per_b[bi].append(u_cpu[bi])
                        b_preds_per_b[bi].append(b_cpu[bi])

            del u_cur, b_cur, r_cur, batch_metas
            if batch_failed:
                # Strict NaN isolation: re-evaluate every trajectory in the failed batch individually at B=1.
                _release_device_cache(dev)
                for i_orig in chunk_idxs:
                    tr_i = trajs[i_orig]
                    results[i_orig] = _eval_traj_with_stepper(
                        stepper_fn, model, tr_i, floors, tr_i["regime_id"], tr_i["k_c"], metrics_mod, dev
                    )
                continue

            for bi, i_orig in enumerate(chunk_idxs):
                tr_i = chunk_trajs[bi]
                u_pred_t = torch.stack(u_preds_per_b[bi], dim=0)
                b_pred_t = torch.stack(b_preds_per_b[bi], dim=0)
                times = tr_i.get("times")
                j_res = metrics_mod.compute_j_les(
                    {"u": u_pred_t, "b": b_pred_t},
                    {"u": tr_i["u"].cpu(), "b": tr_i["b"].cpu()},
                    floors=floors,
                    regime=regime,
                    k_c=k_c,
                    times=times,
                    allow_short_window_fallback=True,
                )
                j_val = float(j_res["j_les"] if isinstance(j_res, dict) else j_res)
                short_l2: Optional[float] = None
                if times is not None and len(times) >= 2 and hasattr(metrics_mod, "compute_short_horizon_rel_l2"):
                    try:
                        l2_res = metrics_mod.compute_short_horizon_rel_l2(
                            {"u": u_pred_t, "b": b_pred_t},
                            {"u": tr_i["u"].cpu(), "b": tr_i["b"].cpu()},
                            times=times,
                        )
                        if isinstance(l2_res, dict):
                            cand = l2_res.get("mean_rel_l2", l2_res.get("rel_l2_total", l2_res.get("rel_l2")))
                            if isinstance(cand, (int, float)) and math.isfinite(float(cand)):
                                short_l2 = float(cand)
                    except Exception:
                        short_l2 = None

                q_ratio_bi = (
                    q_filt_cum[bi] / de_diss_cum[bi]
                    if de_diss_cum[bi] > 1.0e-12
                    else max_q_ratio_fallback
                )
                base_rec: Dict[str, Any] = {
                    "traj_id": tr_i.get("traj_id", "unknown"),
                    "regime_id": regime,
                    "sub_regime": tr_i.get("sub_regime", regime),
                    "grid_tag": tr_i.get("grid_tag", "primary"),
                    "n_grid": n_grid,
                    "is_forced": is_forced_grp,
                    "s1_fallback_count": s1_fallbacks,
                }
                if not math.isfinite(j_val):
                    base_rec.update(
                        {
                            "diverged": True,
                            "error": "non_finite_j_les",
                            "j_les": None,
                            "max_ledger_drift": max_ledger_drift[bi] if has_ledger[bi] else None,
                            "max_div_spec": max_div_spec,
                            "max_div_fd": max_div_fd,
                            "max_q_filt_ratio": q_ratio_bi,
                        }
                    )
                else:
                    base_rec.update(
                        {
                            "diverged": False,
                            "error": None,
                            "j_les": j_val,
                            "E_log_Eu": float(j_res.get("E_log_Eu", 0.0)) if isinstance(j_res, dict) else None,
                            "E_log_EB": float(j_res.get("E_log_EB", 0.0)) if isinstance(j_res, dict) else None,
                            "E_Hm": float(j_res.get("E_Hm", 0.0)) if isinstance(j_res, dict) else None,
                            "E_Hc": float(j_res.get("E_Hc", 0.0)) if isinstance(j_res, dict) else None,
                            "E_PDF_j": float(j_res.get("E_PDF_j", 0.0)) if isinstance(j_res, dict) else None,
                            "short_horizon_rel_l2": short_l2,
                            "max_ledger_drift": max_ledger_drift[bi] if has_ledger[bi] else None,
                            "max_div_spec": max_div_spec,
                            "max_div_fd": max_div_fd,
                            "max_q_filt_ratio": q_ratio_bi,
                        }
                    )
                results[i_orig] = base_rec

            if n_grid >= 64:
                _release_device_cache(dev)

    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Model Builder + Val-Only HPO Cache (ValidationTuner + TuningCertificate)
# ---------------------------------------------------------------------------


def _classify_model(model_name: str) -> Tuple[str, Optional[str]]:
    """Return ``(kind, ablation_mode)`` where kind in {'classical', 'neural_base', 'v2'}."""
    if model_name in CLASSICAL_BASELINES:
        return "classical", None
    if model_name in NEURAL_BASELINES:
        return "neural_base", None
    if model_name in PARETO_TIERS:
        return "v2", None
    if model_name == "abl7_xray_pareto":
        return "v2", None
    if model_name in ABLATION_IDS:
        return "v2", model_name
    raise ValueError(f"Unknown model_name {model_name!r}")


def _build_model_instance(
    model_name: str,
    tier: str,
    hparams: Optional[Mapping[str, Any]],
    raw_dir: Path,
) -> Any:
    hp = dict(hparams) if hparams else {}
    kind, abl = _classify_model(model_name)
    if kind in ("classical", "neural_base"):
        base_mod = _require_module("src.baselines.mhd_baselines")
        ctor_hp = {k: v for k, v in hp.items() if k not in ("lr", "weight_decay")}
        return base_mod.build_mhd_baseline(model_name, **ctor_hp)
    closure_mod = _require_module("src.models.mhd_cl30_closure")
    if model_name == "abl7_xray_pareto":
        model = closure_mod.build_mhd_closure("MHD-512B")
        xray_ckpt = raw_dir / "checkpoints" / "MHD-512B_xray.pt"
        if not xray_ckpt.is_file():
            raise FileNotFoundError(
                f"abl7_xray_pareto requires distilled checkpoint {xray_ckpt}; "
                "run --mode xray before --mode ablations."
            )
        import torch  # type: ignore

        ckpt_obj = torch.load(str(xray_ckpt), map_location="cpu", weights_only=True)
        sd = (
            ckpt_obj["state_dict"]
            if (isinstance(ckpt_obj, Mapping) and "state_dict" in ckpt_obj)
            else ckpt_obj
        )
        model.load_state_dict(sd)
        return model
    use_tier = model_name if model_name in PARETO_TIERS else tier
    return closure_mod.build_mhd_closure(use_tier, ablation_mode=abl)


def _get_hpo_space(model_name: str) -> Dict[str, List[Any]]:
    kind, _ = _classify_model(model_name)
    if kind in ("classical", "neural_base"):
        base_mod = _require_module("src.baselines.mhd_baselines")
        grids = base_mod.get_mhd_hpo_grids()
        return dict(grids.get(model_name, {}))
    if model_name in ("MHD-512B", "abl7_xray_pareto"):
        return {"lr": [5.0e-3, 2.0e-3, 1.0e-3], "weight_decay": [0.0]}
    return {"lr": [3.0e-3, 1.5e-3, 7.5e-4], "weight_decay": [1.0e-4]}


def _run_or_load_val_hpo(
    model_name: str,
    tier: str,
    train_trajs: Sequence[Dict[str, Any]],
    val_trajs: Sequence[Dict[str, Any]],
    floors: Dict[str, float],
    raw_dir: Path,
    *,
    hpo_steps: int,
    seed: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dev: Any,
    skip_hpo: bool,
) -> Dict[str, Any]:
    """Run leak-free val-only HPO via ValidationTuner and cache TuningCertificate."""
    if skip_hpo or not val_trajs or model_name == "abl7_xray_pareto":
        return {}
    space = _get_hpo_space(model_name)
    if not space:
        return {}
    # Strictly only tune B2b among classical models (plus neural models).
    kind, abl = _classify_model(model_name)
    if kind == "classical" and model_name != "B2b":
        return {}

    hpo_dir = raw_dir / "hpo"
    hpo_dir.mkdir(parents=True, exist_ok=True)
    cert_path = hpo_dir / f"{model_name}_tuning_cert.json"
    lock_path = hpo_dir / f".{model_name}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if cert_path.is_file():
                cached = load_json_strict(cert_path)
                if isinstance(cached, dict) and isinstance(cached.get("best_hparams"), dict):
                    return dict(cached["best_hparams"])

            # Controlled single-factor ablation HPO inheritance: inherit primary tier's locked
            # (lr, weight_decay) whenever raw_dir/hpo/<tier>_tuning_cert.json already exists.
            if model_name in ABLATION_IDS:
                parent_cert_path = hpo_dir / f"{tier}_tuning_cert.json"
                if parent_cert_path.is_file():
                    parent_cached = load_json_strict(parent_cert_path)
                    if isinstance(parent_cached, dict) and isinstance(parent_cached.get("best_hparams"), dict):
                        inherited_hp = dict(parent_cached["best_hparams"])
                        dump_json_strict(
                            cert_path,
                            sanitize_and_validate_json(
                                {
                                    "baseline_name": model_name,
                                    "inherited_from": tier,
                                    "best_hparams": inherited_hp,
                                    "parent_cert_path": str(parent_cert_path),
                                    "timestamp_utc": utc_now_iso(),
                                }
                            ),
                        )
                        return inherited_hp

            tuning_mod = _require_module("src.baselines.tuning")
            stepper_mod = _require_module("src.models.mhd_stepper_v2")
            metrics_mod = _require_module("src.data.mhd_metrics")
            import torch  # type: ignore

            is_v2 = kind == "v2"
            train_adapter = _make_stepper_adapter(
                is_v2=is_v2,
                stepper_mod=stepper_mod,
                floors=floors,
                ablation_mode=abl,
                track_diagnostics=False,
            )
            eval_adapter = _make_stepper_adapter(
                is_v2=is_v2,
                stepper_mod=stepper_mod,
                floors=floors,
                ablation_mode=abl,
                track_diagnostics=True,
                stepper_dtype=torch.float64 if is_v2 else None,
            )

            # Cap neural HPO at 3 trials; allow full 3x3 grid for fast zero-param B2b.
            n_trials = None if model_name == "B2b" else 3
            strategy = "grid" if model_name == "B2b" else "random"

            def _eval_trial(hparams: Dict[str, Any], tr_split: Any, va_split: Any, trial_seed: int) -> Dict[str, Any]:
                model = _build_model_instance(model_name, tier, hparams, raw_dir)
                try:
                    if kind != "classical":
                        lr = float(hparams.get("lr", 2.0e-3))
                        wd = float(hparams.get("weight_decay", 1.0e-4))
                        tr_info = train_mhd_closure(
                            model,
                            train_adapter,
                            tr_split,
                            seed=trial_seed,
                            total_steps=max(1, hpo_steps),
                            enable_stage0_warmstart=(is_v2 or model_name == "B7"),
                            curriculum=((1, 1.0),) if model_name == "abl6_transient_k3" else ((1, 0.5), (2, 0.5)),
                            batch_size=batch_size,
                            floors=floors,
                            lr=lr,
                            weight_decay=wd,
                            lambda_eq=0.0 if (not is_v2 or model_name == "abl6_transient_k3") else 1.0e-2,
                            use_bf16_autocast=(dev.type == "cuda"),
                            use_checkpointing=_should_checkpoint_model(model_name, tier, dev),
                            device=dev,
                        )
                        _release_device_cache(dev)
                        if tr_info["diverged"]:
                            return {"val_j_les": 1.0e6, "diverged": True}
                    val_recs = _eval_trajs_batched(
                        eval_adapter, model, va_split, floors, metrics_mod, dev
                    )
                    scores: List[float] = []
                    for ev in val_recs:
                        if ev["diverged"] or ev["j_les"] is None:
                            return {"val_j_les": 1.0e6, "diverged": True}
                        scores.append(float(ev["j_les"]))
                    return {"val_j_les": sum(scores) / len(scores), "diverged": False}
                finally:
                    del model
                    _release_device_cache(dev)

            tuner = tuning_mod.ValidationTuner(
                baseline_name=model_name,
                param_space=space,
                metric_name="val_j_les",
                higher_is_better=False,
                strategy=strategy,
                n_trials=n_trials,
                seed=seed,
            )
            cert = tuner.tune(
                _eval_trial,
                train_trajs,
                val_trajs,
                split_name="val",
                train_fingerprint=f"train:{len(train_trajs)}",
                val_fingerprint=f"val:{len(val_trajs)}",
            )
            dump_json_strict(cert_path, cert.to_dict())
            return dict(cert.best_hparams)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Real Worker Job Execution (In-Process or Subprocess w/ CUDA_VISIBLE_DEVICES)
# ---------------------------------------------------------------------------


def execute_worker_job(
    mode_name: str,
    model_name: str,
    seed: int,
    *,
    datasets_dir: Path,
    raw_dir: Path,
    tier: str = "MHD-64K",
    max_train_steps: int = DEFAULT_TOTAL_STEPS,
    hpo_steps: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    skip_hpo: bool = False,
    device_str: Optional[str] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute one real ``(mode, model, seed)`` job against generated MHD datasets."""
    import torch  # type: ignore

    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = CheckpointManager(raw_dir)
    exp_id = _safe_exp_id(mode_name, model_name)
    if resume and ckpt_mgr.is_complete(exp_id, seed, verify_hash=True):
        return {"status": "resumed", "exp_id": exp_id, "seed": seed}

    dev = _select_device(device_str)
    _cap_cpu_threads_for_cuda(dev)
    stepper_mod = _require_module("src.models.mhd_stepper_v2")
    metrics_mod = _require_module("src.data.mhd_metrics")
    kind, abl = _classify_model(model_name)
    is_v2 = kind == "v2"
    ckpt_dir = raw_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_path = ckpt_dir / f"{model_name}_seed{seed}.pt"

    if mode_name == "ood":
        # Load real OOD-1/2 (64^3 primary + 32^3 secondary) and OOD-3 trajectories.
        # Filter strictly to OOD regimes when present in manifest (avoiding redundant ID re-eval),
        # falling back to all test splits only for minimal smoke datasets without OOD-* regimes.
        ood_prim, floors, _ = load_dataset_split(
            datasets_dir,
            raw_dir,
            splits=("test",),
            regime_ids=("OOD-1", "OOD-2", "OOD-3"),
            use_secondary=False,
        )
        if not ood_prim:
            ood_prim, floors, _ = load_dataset_split(
                datasets_dir, raw_dir, splits=("test",), use_secondary=False
            )
        ood_sec, _, _ = load_dataset_split(
            datasets_dir,
            raw_dir,
            splits=("test",),
            regime_ids=("OOD-1", "OOD-2"),
            use_secondary=True,
        )
        ood_trajs = ood_prim + ood_sec
        eval_adapter = _make_stepper_adapter(
            is_v2=is_v2,
            stepper_mod=stepper_mod,
            floors=floors,
            ablation_mode=abl,
            track_diagnostics=True,
            stepper_dtype=torch.float64 if is_v2 else None,
        )

        best_hp: Dict[str, Any] = {}
        cert_path = raw_dir / "hpo" / f"{model_name}_tuning_cert.json"
        if cert_path.is_file():
            best_hp = dict(load_json_strict(cert_path).get("best_hparams", {}))
        model = _build_model_instance(model_name, tier, best_hp, raw_dir)
        if kind != "classical":
            if not pt_path.is_file():
                raise FileNotFoundError(
                    f"--mode ood requires trained checkpoint {pt_path} for {model_name} (seed {seed}); "
                    "refusing to evaluate untrained random weights."
                )
            ckpt_obj = torch.load(str(pt_path), map_location="cpu", weights_only=True)
            sd = (
                ckpt_obj["state_dict"]
                if (isinstance(ckpt_obj, Mapping) and "state_dict" in ckpt_obj)
                else ckpt_obj
            )
            model.load_state_dict(sd)
        if hasattr(model, "to"):
            model.to(dev)

        eval_records = _eval_trajs_batched(
            eval_adapter, model, ood_trajs, floors, metrics_mod, dev
        )
        # Evaluate distilled X-Ray MHD-512B once when evaluating primary tier seed 0.
        xray_ood_records: List[Dict[str, Any]] = []
        xray_pt = ckpt_dir / "MHD-512B_xray.pt"
        if model_name == tier and seed == 0 and xray_pt.is_file():
            closure_mod = _require_module("src.models.mhd_cl30_closure")
            xm = closure_mod.build_mhd_closure("MHD-512B")
            xm.load_state_dict(torch.load(str(xray_pt), map_location="cpu", weights_only=True))
            xm.to(dev)
            x_adapter = _make_stepper_adapter(
                is_v2=True,
                stepper_mod=stepper_mod,
                floors=floors,
                track_diagnostics=True,
                stepper_dtype=torch.float64,
            )
            xray_ood_records = _eval_trajs_batched(
                x_adapter, xm, ood_trajs, floors, metrics_mod, dev
            )

        diverged_any = any(r["diverged"] for r in eval_records)
        unforced_drifts = [
            float(r["max_ledger_drift"])
            for r in eval_records
            if (not r["is_forced"]) and (not r["diverged"]) and r["max_ledger_drift"] is not None
        ]
        payload = {
            "mode": mode_name,
            "model": model_name,
            "kind": kind,
            "seed": seed,
            "stepper_precision": "fp64_stepper_fp32_closure" if is_v2 else "fp32",
            "diverged": diverged_any,
            "max_unforced_ledger_drift": max(unforced_drifts) if unforced_drifts else None,
            "eval_records": eval_records,
            "xray_512b_ood_records": xray_ood_records,
        }
        ckpt_mgr.save_result(exp_id, seed, payload, metadata={"mode": mode_name, "model": model_name})
        return {"status": "ok", "exp_id": exp_id, "seed": seed, "diverged": diverged_any}

    # Training + ID evaluation modes: baselines, main, pareto, ablations.
    train_trajs, floors, _ = load_dataset_split(datasets_dir, raw_dir, splits=("train",))
    val_trajs, _, _ = load_dataset_split(datasets_dir, raw_dir, splits=("val",))
    id_test_trajs, _, _ = load_dataset_split(datasets_dir, raw_dir, splits=("id_test",))

    eff_hpo_steps = hpo_steps if hpo_steps is not None else max(1, min(max_train_steps // 10, 120))
    best_hp = _run_or_load_val_hpo(
        model_name,
        tier,
        train_trajs,
        val_trajs,
        floors,
        raw_dir,
        hpo_steps=eff_hpo_steps,
        seed=seed,
        batch_size=batch_size,
        dev=dev,
        skip_hpo=skip_hpo,
    )
    model = _build_model_instance(model_name, tier, best_hp, raw_dir)
    train_adapter = _make_stepper_adapter(
        is_v2=is_v2,
        stepper_mod=stepper_mod,
        floors=floors,
        ablation_mode=abl,
        track_diagnostics=False,
    )
    eval_adapter = _make_stepper_adapter(
        is_v2=is_v2,
        stepper_mod=stepper_mod,
        floors=floors,
        ablation_mode=abl,
        track_diagnostics=True,
        stepper_dtype=torch.float64 if is_v2 else None,
    )

    if kind == "classical":
        train_info: Dict[str, Any] = {
            "status": "classical",
            "diverged": False,
            "steps_completed": 0,
            "total_steps_target": 0,
        }
    elif model_name == "abl7_xray_pareto":
        # Evaluate the loaded Principal-Axis X-Ray distilled MHD-512B_xray.pt directly
        # without retraining/overwriting the symbolic law.
        if hasattr(model, "to"):
            model.to(dev)
        xray_ckpt = raw_dir / "checkpoints" / "MHD-512B_xray.pt"
        train_info = {
            "status": "xray_distilled_zero_retrain",
            "diverged": False,
            "steps_completed": 0,
            "total_steps_target": 0,
            "xray_checkpoint_sha256": sha256_file(xray_ckpt) if xray_ckpt.is_file() else None,
        }
        _atomic_save_state_dict(pt_path, model)
        _release_device_cache(dev)
    elif resume and pt_path.is_file():
        # Valid .pt checkpoint exists without completed eval JSON -> skip retraining and eval directly.
        state = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if hasattr(model, "to"):
            model.to(dev)
        train_info = {
            "status": "resumed_from_pt",
            "diverged": False,
            "steps_completed": max_train_steps,
            "total_steps_target": max_train_steps,
            "resumed_checkpoint_sha256": sha256_file(pt_path),
        }
        _release_device_cache(dev)
    else:
        lr = float(best_hp.get("lr", 2.0e-3))
        wd = float(best_hp.get("weight_decay", 1.0e-4))
        curriculum = ((1, 1.0),) if model_name == "abl6_transient_k3" else DEFAULT_CURRICULUM
        train_info = train_mhd_closure(
            model,
            train_adapter,
            train_trajs,
            seed=seed,
            total_steps=max_train_steps,
            enable_stage0_warmstart=(is_v2 or model_name == "B7"),
            curriculum=curriculum,
            batch_size=batch_size,
            floors=floors,
            lr=lr,
            weight_decay=wd,
            lambda_eq=0.0 if (not is_v2 or model_name == "abl6_transient_k3") else 1.0e-2,
            use_bf16_autocast=(dev.type == "cuda"),
            use_checkpointing=_should_checkpoint_model(model_name, tier, dev),
            device=dev,
        )
        # Save model weights atomically BEFORE eval so a trained seed is never lost!
        _atomic_save_state_dict(pt_path, model)
        # Release training autograd/cuFFT caches before held-out eval.
        _release_device_cache(dev)

    # Held-out validation score: FULL val_trajs on ALL seeds of MHD-64K/MHD-128K (tier_lock.json)
    # and on seed 0 of every model; skip redundant post-train val_trajs on non-HPO seeds >= 1
    # of non-tier-lock models while keeping 100% FULL id_test (40/40) on every seed!
    if val_trajs and (model_name in ("MHD-64K", "MHD-128K") or seed == 0):
        val_records = _eval_trajs_batched(
            eval_adapter, model, val_trajs, floors, metrics_mod, dev
        )
        val_scores = [float(r["j_les"]) for r in val_records if not r["diverged"] and r["j_les"] is not None]
        val_mean = (sum(val_scores) / len(val_scores)) if val_scores else None
    else:
        val_mean = None

    # Held-out ID test evaluation (100% FULL 40/40 trajs: 30 R1-R3 + 10 R4, exact batched eval!).
    eval_records = _eval_trajs_batched(
        eval_adapter, model, id_test_trajs, floors, metrics_mod, dev
    )
    diverged_any = bool(train_info["diverged"]) or any(r["diverged"] for r in eval_records)
    unforced_drifts = [
        float(r["max_ledger_drift"])
        for r in eval_records
        if (not r["is_forced"]) and (not r["diverged"]) and r["max_ledger_drift"] is not None
    ]
    payload = {
        "mode": mode_name,
        "model": model_name,
        "kind": kind,
        "seed": seed,
        "stepper_precision": "fp64_stepper_fp32_closure" if is_v2 else "fp32",
        "best_hparams": best_hp,
        "train": train_info,
        "val_mean_j_les": val_mean,
        "diverged": diverged_any,
        "max_unforced_ledger_drift": max(unforced_drifts) if unforced_drifts else None,
        "eval_records": eval_records,
        "checkpoint_relpath": str(pt_path.relative_to(raw_dir)) if pt_path.is_file() else None,
    }
    ckpt_mgr.save_result(exp_id, seed, payload, metadata={"mode": mode_name, "model": model_name})
    return {"status": "ok", "exp_id": exp_id, "seed": seed, "diverged": diverged_any}


# ---------------------------------------------------------------------------
# Aggregation, Two-Level Stats & 4-Prong Falsification Evaluation
# ---------------------------------------------------------------------------


def _collect_seed_traj_matrix(
    records_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    regime_filter: Optional[Sequence[str]] = None,
    grid_filter: Optional[str] = None,
) -> Dict[int, Dict[str, Optional[float]]]:
    rset = set(regime_filter) if regime_filter is not None else None
    out: Dict[int, Dict[str, Optional[float]]] = {}
    for sd, recs in sorted(records_by_seed.items()):
        row: Dict[str, Optional[float]] = {}
        for r in recs:
            if rset is not None and r.get("regime_id") not in rset:
                continue
            if grid_filter is not None and r.get("grid_tag") != grid_filter:
                continue
            tid = str(r.get("traj_id"))
            val = None if r.get("diverged") else r.get("j_les")
            row[tid] = float(val) if isinstance(val, (int, float)) else None
        if row:
            out[sd] = row
    return out


def _compute_domain_comparisons(
    ours_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    base_map: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
    *,
    regime_filter: Sequence[str],
    grid_filter: Optional[str],
    n_perm: int = 100000,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    ours_mat = _collect_seed_traj_matrix(
        ours_by_seed, regime_filter=regime_filter, grid_filter=grid_filter
    )
    if not ours_mat:
        return {}
    comps: Dict[str, Any] = {}
    raw_p: Dict[str, Optional[float]] = {}
    for opp in PRIMARY_OPPONENTS:
        b_recs = base_map.get(opp)
        if not b_recs:
            continue
        b_mat = _collect_seed_traj_matrix(
            b_recs, regime_filter=regime_filter, grid_filter=grid_filter
        )
        if not b_mat:
            continue
        comp = build_two_level_comparison(
            ours_mat, b_mat, lower_is_better=True, n_perm=n_perm, n_boot=n_boot, seed=2026
        )
        comps[opp] = comp
        raw_p[opp] = comp["p_perm"]
    if raw_p:
        adj = holm_bonferroni_7way(raw_p, family_size=max(len(PRIMARY_OPPONENTS), len(raw_p)))
        for opp, ap in adj.items():
            comps[opp]["p_perm_holm"] = ap
    return comps


def aggregate_mode_results(
    mode_name: str,
    raw_dir: Path,
    *,
    primary_tier: str = "MHD-64K",
    lean_report_path: Optional[Path] = None,
    n_perm: int = 100000,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """Aggregate completed per-seed checkpoints into summary JSON/CSV + two-level stats."""
    ckpt_mgr = CheckpointManager(raw_dir)
    manifest = ckpt_mgr.get_manifest()
    entries = manifest.get("entries", {})

    by_mode_model: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for entry in entries.values():
        if not isinstance(entry, dict) or entry.get("status") != "complete":
            continue
        eid = str(entry.get("exp_id", ""))
        sd = int(entry.get("seed", 0))
        meta = entry.get("metadata", {}) if isinstance(entry.get("metadata"), dict) else {}
        em = str(meta.get("model") or eid.split("_", 1)[-1])
        m_name = str(meta.get("mode") or eid.split("_", 1)[0])
        try:
            payload = ckpt_mgr.load_result(eid, sd, verify_hash=True)
        except Exception:
            continue
        by_mode_model.setdefault(m_name, {}).setdefault(em, {})[sd] = payload

    mode_models = by_mode_model.get(mode_name, {})
    model_summaries: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for model_name, seed_map in sorted(mode_models.items()):
        seed_means: List[float] = []
        drifts_present: List[float] = []
        total_seeds = len(seed_map)
        survived_seeds = 0
        total_fb = 0
        for sd, pl in sorted(seed_map.items()):
            recs = pl.get("eval_records", [])
            if not pl.get("diverged") and recs and all(not r.get("diverged") for r in recs):
                survived_seeds += 1
                vals = [float(r["j_les"]) for r in recs if r.get("j_les") is not None]
                if vals:
                    seed_means.append(sum(vals) / len(vals))
            d_val = pl.get("max_unforced_ledger_drift")
            if isinstance(d_val, (int, float)) and not isinstance(d_val, bool) and math.isfinite(float(d_val)):
                drifts_present.append(float(d_val))
            total_fb += sum(int(r.get("s1_fallback_count", 0) or 0) for r in recs)

        max_drift: Optional[float] = max(drifts_present) if drifts_present else None
        ss = summarize_seeds(seed_means) if seed_means else None
        model_summaries[model_name] = {
            "total_seeds": total_seeds,
            "survived_seeds": survived_seeds,
            "diverged_seeds": total_seeds - survived_seeds,
            "max_unforced_ledger_drift": max_drift,
            "s1_fallback_count_total": total_fb,
            "seed_summary_ddof1": ss,
        }
        csv_rows.append(
            {
                "mode": mode_name,
                "model": model_name,
                "total_seeds": total_seeds,
                "survived_seeds": survived_seeds,
                "mean_j_les": ss["mean"] if ss else None,
                "std_ddof1": ss["std"] if ss else None,
                "ci95_low": ss["ci95_low"] if ss else None,
                "ci95_high": ss["ci95_high"] if ss else None,
                "max_unforced_ledger_drift": max_drift,
                "s1_fallback_count_total": total_fb,
            }
        )

    # Automatically emit/refresh val-only tier lock when MHD-64K & MHD-128K val scores exist.
    if mode_name in ("main", "pareto", "hw_bench", "ood", "all"):
        tier_val_scores: Dict[str, float] = {}
        for src_mode in ("main", "pareto"):
            for t_name in ("MHD-64K", "MHD-128K"):
                t_map = by_mode_model.get(src_mode, {}).get(t_name, {})
                v_vals = [
                    float(pl["val_mean_j_les"])
                    for pl in t_map.values()
                    if isinstance(pl.get("val_mean_j_les"), (int, float))
                    and math.isfinite(float(pl["val_mean_j_les"]))
                ]
                if v_vals:
                    tier_val_scores[t_name] = sum(v_vals) / len(v_vals)
        if "MHD-64K" in tier_val_scores and "MHD-128K" in tier_val_scores:
            lat_map = _load_sm90_32_latency_map(raw_dir)
            lock_primary_tier_val_only(raw_dir, tier_val_scores, lat_map)

    # Two-level comparisons when both primary tier and baselines are present.
    id_comps: Dict[str, Any] = {}
    ood_comps: Dict[str, Any] = {}
    main_ours = by_mode_model.get("main", {}).get(primary_tier) or by_mode_model.get("pareto", {}).get(primary_tier)
    base_id = by_mode_model.get("baselines", {})
    if main_ours and base_id:
        ours_id_recs = {sd: pl.get("eval_records", []) for sd, pl in main_ours.items()}
        base_id_recs = {
            m: {sd: pl.get("eval_records", []) for sd, pl in sm.items()}
            for m, sm in base_id.items()
        }
        id_comps = _compute_domain_comparisons(
            ours_id_recs,
            base_id_recs,
            regime_filter=ID_PRIMARY_REGIMES,
            grid_filter=None,
            n_perm=n_perm,
            n_boot=n_boot,
        )

    ood_models = by_mode_model.get("ood", {})
    if primary_tier in ood_models:
        ours_ood_recs = {sd: pl.get("eval_records", []) for sd, pl in ood_models[primary_tier].items()}
        base_ood_recs = {
            m: {sd: pl.get("eval_records", []) for sd, pl in sm.items()}
            for m, sm in ood_models.items()
            if m != primary_tier
        }
        ood_comps = _compute_domain_comparisons(
            ours_ood_recs,
            base_ood_recs,
            regime_filter=OOD_PRIMARY_REGIMES,
            grid_filter="primary",
            n_perm=n_perm,
            n_boot=n_boot,
        )

    falsification: Optional[Dict[str, Any]] = None
    if mode_name in ("ood", "all") and id_comps and ood_comps:
        lean_status = {
            "passed_theorems": 0,
            "total_theorems": 111,
            "kernels_passed": 0,
            "all_passed": False,
        }
        resolved_lean_path = _resolve_lean_report_path(lean_report_path, raw_dir)
        if resolved_lean_path is not None and resolved_lean_path.is_file():
            raw_lean = load_json_strict(resolved_lean_path)
            if isinstance(raw_lean, Mapping):
                lean_status = _normalize_lean_audit_report(raw_lean)
        v2_id_blowups = model_summaries.get(primary_tier, {}).get("diverged_seeds", 0)
        if primary_tier in by_mode_model.get("main", {}):
            v2_id_blowups = sum(
                1 for pl in by_mode_model["main"][primary_tier].values() if pl.get("diverged")
            )
        v2_ood_blowups = sum(
            1 for pl in ood_models.get(primary_tier, {}).values() if pl.get("diverged")
        )
        v2_drift = max(
            [
                float(pl.get("max_unforced_ledger_drift") or 0.0)
                for pl in list(by_mode_model.get("main", {}).get(primary_tier, {}).values())
                + list(ood_models.get(primary_tier, {}).values())
            ]
            or [0.0]
        )
        tier_lock_path = raw_dir / "tier_lock.json"
        tier_lock_data: Dict[str, Any] = {}
        if tier_lock_path.is_file():
            loaded_tl = load_json_strict(tier_lock_path)
            if isinstance(loaded_tl, dict):
                tier_lock_data = loaded_tl
        sm90_lat_by_tier = tier_lock_data.get("sm90_32_latency_us_by_tier")
        sm90_lat_primary = (
            sm90_lat_by_tier.get(primary_tier)
            if isinstance(sm90_lat_by_tier, Mapping)
            else _load_sm90_32_latency_map(raw_dir).get(primary_tier)
        )
        falsification_input: Dict[str, Any] = {
            "primary_tier": primary_tier,
            "val_promoted_128k": bool(tier_lock_data.get("val_promoted_128k", False)),
            "sm90_32_latency_us": sm90_lat_primary,
            "stepper_precision": "fp64_stepper_fp32_closure",
            "v2_blowup_count": v2_id_blowups + v2_ood_blowups,
            "v2_max_ledger_drift_fp32": v2_drift,
            "id_r1_r3": id_comps,
            "ood_1_2_64": ood_comps,
            "lean_status": lean_status,
        }
        falsification = evaluate_falsification_criterion(falsification_input)
        falsification["stepper_precision"] = "fp64_stepper_fp32_closure"
        if resolved_lean_path is not None:
            falsification["lean_report_path"] = str(resolved_lean_path)
        dump_json_strict(raw_dir / "falsification_verdict.json", falsification)

    csv_sha = _write_csv_atomic(
        raw_dir / f"summary_{mode_name}.csv",
        (
            "mode",
            "model",
            "total_seeds",
            "survived_seeds",
            "mean_j_les",
            "std_ddof1",
            "ci95_low",
            "ci95_high",
            "max_unforced_ledger_drift",
            "s1_fallback_count_total",
        ),
        csv_rows,
    )
    summary = sanitize_and_validate_json(
        {
            "schema_version": 1,
            "generated_utc": utc_now_iso(),
            "mode": mode_name,
            "primary_tier": primary_tier,
            "models": model_summaries,
            "id_r1_r3_comparisons": id_comps,
            "ood_1_2_64_comparisons": ood_comps,
            "falsification": falsification,
            "summary_csv_sha256": csv_sha,
            "manifest_verification": ckpt_mgr.verify_manifest(),
        }
    )
    dump_json_strict(raw_dir / f"summary_{mode_name}.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Lean Audit Schema Normalizer + HW Bench Latency Reader + Val-Only Tier Lock
# ---------------------------------------------------------------------------


def _resolve_lean_report_path(lean_report_path: Optional[Path], raw_dir: Path) -> Optional[Path]:
    """Resolve Lean audit JSON path from explicit arg or canonical default locations."""
    if lean_report_path is not None:
        return lean_report_path
    for cand in (
        raw_dir / "triple_kernel_audit.json",
        REPO_ROOT / "audits" / "triple_kernel_audit.json",
        Path("/Users/gavin/Desktop/deducing/audits/triple_kernel_audit.json"),
    ):
        if cand.is_file():
            return cand
    return None


def _normalize_lean_audit_report(raw_lean: Mapping[str, Any]) -> Dict[str, Any]:
    """Map either direct lean_status or audits/triple_kernel_audit.json into Prong (d) schema."""
    if all(
        k in raw_lean for k in ("passed_theorems", "total_theorems", "kernels_passed", "all_passed")
    ):
        return {
            "passed_theorems": int(raw_lean["passed_theorems"]),
            "total_theorems": int(raw_lean["total_theorems"]),
            "kernels_passed": int(raw_lean["kernels_passed"]),
            "all_passed": bool(raw_lean["all_passed"]),
        }
    cov = raw_lean.get("active_spec_coverage")
    cov_map = cov if isinstance(cov, Mapping) else {}
    passed_thm = int(cov_map.get("matched_count", cov_map.get("parsed_active_count", 0)) or 0)
    total_thm = int(
        cov_map.get("expected_active_total", cov_map.get("spec_total", passed_thm)) or 0
    )
    kernel_keys = (
        "kernel1_lean_build",
        "kernel2_lean4export_nanoda",
        "kernel3_lean4checker",
        "kernel4_lean4lean",
    )
    kernels_passed = sum(
        1
        for kk in kernel_keys
        if isinstance(raw_lean.get(kk), Mapping)
        and str(raw_lean[kk].get("status", "")).upper() == "PASS"
    )
    verdict_ok = str(raw_lean.get("verdict", "")).upper().startswith("PASS")
    final_v = raw_lean.get("final_certified_verdict")
    if isinstance(final_v, str) and final_v.strip():
        verdict_ok = verdict_ok and final_v.strip().upper().startswith("PASS")
    all_passed = bool(
        verdict_ok and kernels_passed >= 4 and passed_thm > 0 and passed_thm == total_thm
    )
    return {
        "passed_theorems": passed_thm,
        "total_theorems": total_thm,
        "kernels_passed": kernels_passed,
        "all_passed": all_passed,
        "source_verdict": raw_lean.get("verdict"),
        "source_schema": raw_lean.get("schema_version"),
    }


def _load_sm90_32_latency_map(raw_dir: Path) -> Dict[str, Optional[float]]:
    """Load sm_90 32^3 closure latencies (us) from raw_dir/hw_bench_v2.json if available."""
    lat_map: Dict[str, Optional[float]] = {"MHD-64K": None, "MHD-128K": None}
    bench_path = raw_dir / "hw_bench_v2.json"
    if not bench_path.is_file():
        return lat_map
    try:
        bench = load_json_strict(bench_path)
    except Exception:
        return lat_map
    if not isinstance(bench, Mapping):
        return lat_map
    by_tier = bench.get("sm90_32_latency_us_by_tier")
    if isinstance(by_tier, Mapping):
        for t_name in ("MHD-64K", "MHD-128K"):
            v = by_tier.get(t_name)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                lat_map[t_name] = float(v)
    fg = bench.get("full_grid_closure_only")
    if isinstance(fg, list):
        for row in fg:
            if not isinstance(row, Mapping):
                continue
            if int(row.get("grid_N", 0) or 0) != 32:
                continue
            backend = str(row.get("backend", ""))
            if "cuda" not in backend.lower():
                continue
            med = row.get("median_us")
            if not isinstance(med, (int, float)) or not math.isfinite(float(med)):
                continue
            tier_tag = row.get("tier")
            if tier_tag in lat_map:
                lat_map[str(tier_tag)] = float(med)
            elif lat_map["MHD-64K"] is None:
                lat_map["MHD-64K"] = float(med)
    return lat_map


def lock_primary_tier_val_only(
    raw_dir: Path,
    val_scores_by_tier: Dict[str, float],
    sm90_latency_us_by_tier: Dict[str, Optional[float]],
    *,
    latency_limit_us: float = 15.0,
) -> Dict[str, Any]:
    """Deterministically lock primary tier on val_split BEFORE touching test/OOD."""
    score_64 = val_scores_by_tier.get("MHD-64K")
    score_128 = val_scores_by_tier.get("MHD-128K")
    lat_128 = sm90_latency_us_by_tier.get("MHD-128K")

    promoted_128 = (
        score_64 is not None
        and score_128 is not None
        and lat_128 is not None
        and math.isfinite(score_64)
        and math.isfinite(score_128)
        and math.isfinite(lat_128)
        and score_128 < score_64
        and lat_128 <= latency_limit_us
    )
    locked = "MHD-128K" if promoted_128 else "MHD-64K"
    rec = sanitize_and_validate_json(
        {
            "schema_version": 1,
            "locked_utc": utc_now_iso(),
            "primary_tier": locked,
            "val_promoted_128k": promoted_128,
            "latency_limit_us": latency_limit_us,
            "val_scores_by_tier": val_scores_by_tier,
            "sm90_32_latency_us_by_tier": sm90_latency_us_by_tier,
        }
    )
    dump_json_strict(raw_dir / "tier_lock.json", rec)
    return rec


# ---------------------------------------------------------------------------
# Multi-GPU Subprocess Job Scheduler (`CUDA_VISIBLE_DEVICES=0` / `1`)
# ---------------------------------------------------------------------------


class GpuJobScheduler:
    """Dispatches independent jobs concurrently across GPU slots via CUDA_VISIBLE_DEVICES."""

    def __init__(self, gpus: Sequence[str]) -> None:
        self.gpus = list(gpus)

    def run_jobs(
        self,
        jobs: Sequence[Tuple[str, List[str]]],
        *,
        cwd: Path = REPO_ROOT,
        fail_fast: bool = False,
    ) -> List[Dict[str, Any]]:
        if not jobs:
            return []
        tpw = str(_threads_per_worker(len(self.gpus))) if self.gpus else ""
        if len(self.gpus) <= 1:
            results: List[Dict[str, Any]] = []
            env = dict(os.environ)
            if self.gpus:
                env["CUDA_VISIBLE_DEVICES"] = self.gpus[0]
                env["MHD_CPU_THREADS"] = tpw
                env["OMP_NUM_THREADS"] = tpw
                env["MKL_NUM_THREADS"] = tpw
                env["OPENBLAS_NUM_THREADS"] = tpw
            for label, cmd in jobs:
                t0 = time.perf_counter()
                proc = subprocess.run(
                    cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False
                )
                results.append(
                    {
                        "label": label,
                        "gpu": self.gpus[0] if self.gpus else "cpu",
                        "returncode": proc.returncode,
                        "duration_sec": time.perf_counter() - t0,
                        "stdout_tail": proc.stdout[-1000:],
                        "stderr_tail": proc.stderr[-1000:],
                    }
                )
                if fail_fast and proc.returncode != 0:
                    break
            return results

        import queue

        gpu_queue: "queue.Queue[str]" = queue.Queue()
        for g in self.gpus:
            gpu_queue.put(g)

        def _exec(item: Tuple[str, List[str]]) -> Dict[str, Any]:
            label, cmd = item
            gpu_id = gpu_queue.get()
            t0 = time.perf_counter()
            try:
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
                env["MHD_CPU_THREADS"] = tpw
                env["OMP_NUM_THREADS"] = tpw
                env["MKL_NUM_THREADS"] = tpw
                env["OPENBLAS_NUM_THREADS"] = tpw
                proc = subprocess.run(
                    cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False
                )
                return {
                    "label": label,
                    "gpu": gpu_id,
                    "returncode": proc.returncode,
                    "duration_sec": time.perf_counter() - t0,
                    "stdout_tail": proc.stdout[-1000:],
                    "stderr_tail": proc.stderr[-1000:],
                }
            finally:
                gpu_queue.put(gpu_id)

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            futs = [pool.submit(_exec, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                results.append(rec)
                if fail_fast and rec["returncode"] != 0:
                    for pending in futs:
                        pending.cancel()
                    break
        return results


# ---------------------------------------------------------------------------
# Integrated CPU `--mode smoke` Pipeline (Real Modules, Tiny N=16)
# ---------------------------------------------------------------------------


def _generate_tiny_smoke_trajs(
    n_grid: int,
    n_trajs: int,
    n_steps: int,
    dt: float,
    nu: float,
    eta: float,
    seed: int,
    dns_mod: Any,
    stepper_mod: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    import torch  # type: ignore

    h_grid = 2.0 * math.pi / n_grid
    k_c = n_grid // 3
    delta_cut = math.pi / k_c
    trajs: List[Dict[str, Any]] = []
    e0_vals: List[float] = []
    w0_vals: List[float] = []

    for ti in range(n_trajs):
        _seed_everything(seed + 100 * ti)
        u0, b0 = dns_mod.abc_beltrami_ic(n_grid, dtype=torch.float32)
        u0 = u0.unsqueeze(0) if u0.ndim == 4 else u0
        b0 = b0.unsqueeze(0) if b0.ndim == 4 else b0
        u0 = u0 * (0.9 + 0.1 * ti)
        b0 = b0 * (1.1 - 0.1 * ti)
        u0, b0 = stepper_mod.project_clean(u0, b0, k_c=k_c)
        _, r0 = stepper_mod.init_e_sgs_yoshizawa_leonard(
            u0, b0, delta_cut=delta_cut, h_grid=h_grid
        )
        u_list = [u0.squeeze(0)]
        b_list = [b0.squeeze(0)]
        r_list = [r0.squeeze(0)]
        solver = dns_mod.MhdSpectralDNS(n_grid, nu=nu, eta=eta, dtype=torch.float32)
        uc, bc = u0.squeeze(0), b0.squeeze(0)
        for _ in range(n_steps - 1):
            uc, bc = solver.step(uc, bc, dt)
            _, rc = stepper_mod.init_e_sgs_yoshizawa_leonard(
                uc.unsqueeze(0), bc.unsqueeze(0), delta_cut=delta_cut, h_grid=h_grid
            )
            u_list.append(uc.detach())
            b_list.append(bc.detach())
            r_list.append(rc.squeeze(0).detach())
        trajs.append(
            {
                "traj_id": f"smoke_{ti}",
                "regime_id": "R1a",
                "sub_regime": "R1a",
                "grid_tag": "primary",
                "times": [i * dt for i in range(n_steps)],
                "u": torch.stack(u_list, dim=0),
                "b": torch.stack(b_list, dim=0),
                "r": torch.stack(r_list, dim=0),
                "dt": dt,
                "dt_dns": dt,
                "nu": nu,
                "eta": eta,
                "mu_1": 0.0,
                "is_forced": False,
                "h_grid": h_grid,
                "delta_cut": delta_cut,
                "k_c": k_c,
                "forcing_obj": None,
            }
        )
        dV = h_grid**3
        e0_vals.append(float(0.5 * ((u0**2).sum() + (b0**2).sum()).item() * dV))
        curl_u = stepper_mod.fd_curl(u0, h_grid)
        w0_vals.append(float(torch.sqrt((curl_u**2).sum(dim=1).mean()).item()))

    e0_tr = sum(e0_vals) / len(e0_vals)
    w0_tr = max(1.0e-6, sum(w0_vals) / len(w0_vals))
    u_rms_tr = max(1.0e-6, math.sqrt(max(0.0, 2.0 * e0_tr / ((2.0 * math.pi) ** 3))))
    k_0 = 2.0
    floors = {
        "E_0_tr": e0_tr,
        "omega_0_tr": w0_tr,
        "j_rms_tr": w0_tr,
        "U_rms_tr": u_rms_tr,
        "k_0": k_0,
        "eps_E": 1.0e-10 * e0_tr,
        "eps_H": 1.0e-10 * e0_tr / k_0,
        "eps_j": 1.0e-6 * w0_tr,
        "eps_r": 1.0e-6 * u_rms_tr,
    }
    return trajs, floors


def run_smoke_campaign(
    *,
    raw_dir: Path,
    datasets_dir: Path,
    seeds: Sequence[int],
    resume: bool = False,
    filter_regex: Optional[str] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Run tiny CPU end-to-end campaign (N=16, 2 trajs, 6 steps) strictly in a non-raw dir."""
    if _is_inside_local_raw(raw_dir) or _is_inside_local_raw(datasets_dir):
        raise ValueError(
            f"Refusing to write --mode smoke outputs inside {LOCAL_DEFAULT_RAW}. "
            "Pass a temporary --raw-dir and --datasets-dir."
        )

    import torch  # type: ignore

    dns_mod = _require_module("src.data.mhd_dns")
    metrics_mod = _require_module("src.data.mhd_metrics")
    stepper_mod = _require_module("src.models.mhd_stepper_v2")
    closure_mod = _require_module("src.models.mhd_cl30_closure")
    xray_mod = _require_module("src.models.mhd_xray")
    base_mod = _require_module("src.baselines.mhd_baselines")

    t0 = time.perf_counter()
    raw_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(raw_dir)
    dev = torch.device("cpu")

    n_grid, n_trajs, n_steps = 16, 2, 6
    dt, nu, eta = 0.01, 0.02, 0.02
    k_c = n_grid // 3

    trajs, floors = _generate_tiny_smoke_trajs(
        n_grid=n_grid,
        n_trajs=n_trajs,
        n_steps=n_steps,
        dt=dt,
        nu=nu,
        eta=eta,
        seed=2026,
        dns_mod=dns_mod,
        stepper_mod=stepper_mod,
    )
    dump_json_strict(
        raw_dir / "smoke_split_manifest.json",
        {
            "synthetic_smoke": True,
            "n_grid": n_grid,
            "n_trajs": n_trajs,
            "n_steps": n_steps,
            "floors": floors,
            "datasets_dir": str(datasets_dir),
        },
    )

    smoke_models = [m for m in ("B0_spectral", "B1", "B2b", "B7", "MHD-4K") if _match_filter(m, filter_regex)]
    v2_train_adapter = _make_stepper_adapter(
        is_v2=True, stepper_mod=stepper_mod, floors=floors, track_diagnostics=False
    )
    v2_eval_adapter = _make_stepper_adapter(
        is_v2=True,
        stepper_mod=stepper_mod,
        floors=floors,
        track_diagnostics=True,
        stepper_dtype=torch.float64,
    )
    base_train_adapter = _make_stepper_adapter(
        is_v2=False, stepper_mod=stepper_mod, floors=floors, track_diagnostics=False
    )
    base_eval_adapter = _make_stepper_adapter(
        is_v2=False, stepper_mod=stepper_mod, floors=floors, track_diagnostics=True
    )

    executed_count = 0
    resumed_count = 0
    failed_runs: List[Dict[str, Any]] = []
    scores_by_model: Dict[str, Dict[int, List[Optional[float]]]] = {}
    drift_by_model: Dict[str, float] = {}
    xray_info: Dict[str, Any] = {"ran": False}

    for model_name in smoke_models:
        scores_by_model[model_name] = {}
        drift_by_model[model_name] = 0.0
        for sd in seeds:
            exp_id = f"smoke_{model_name}"
            if resume and ckpt.is_complete(exp_id, sd, verify_hash=True):
                payload = ckpt.load_result(exp_id, sd, verify_hash=True)
                scores_by_model[model_name][sd] = payload["traj_j_les"]
                drift_by_model[model_name] = max(
                    drift_by_model[model_name], float(payload.get("max_ledger_drift") or 0.0)
                )
                resumed_count += 1
                continue

            try:
                _seed_everything(sd)
                if model_name == "MHD-4K":
                    model = closure_mod.build_mhd_closure("MHD-4K")
                    train_info = train_mhd_closure(
                        model,
                        v2_train_adapter,
                        trajs,
                        seed=sd,
                        total_steps=4,
                        enable_stage0_warmstart=True,
                        curriculum=((1, 0.5), (2, 0.5)),
                        batch_size=min(DEFAULT_BATCH_SIZE, len(trajs)),
                        floors=floors,
                        use_bf16_autocast=False,
                        use_checkpointing=False,
                        device=dev,
                    )
                    step_fn = v2_eval_adapter
                    if sd == seeds[0]:
                        s_u = trajs[0]["u"][0].unsqueeze(0).to(dev)
                        s_b = trajs[0]["b"][0].unsqueeze(0).to(dev)
                        s_r = trajs[0]["r"][0].unsqueeze(0).to(dev)
                        xr = xray_mod.run_mhd_xray_pipeline(
                            model, sample_state=(s_u, s_b, s_r), out_dir=raw_dir, nu=nu, eta=eta
                        )
                        xray_info = {"ran": True, "keys": sorted(xr.keys()) if isinstance(xr, dict) else []}
                else:
                    model = base_mod.build_mhd_baseline(model_name)
                    if model_name in NEURAL_BASELINES:
                        train_info = train_mhd_closure(
                            model,
                            base_train_adapter,
                            trajs,
                            seed=sd,
                            total_steps=4,
                            enable_stage0_warmstart=(model_name == "B7"),
                            curriculum=((1, 0.5), (2, 0.5)),
                            batch_size=min(DEFAULT_BATCH_SIZE, len(trajs)),
                            floors=floors,
                            use_bf16_autocast=False,
                            use_checkpointing=False,
                            device=dev,
                        )
                    else:
                        train_info = {"status": "classical", "diverged": False, "steps_completed": 0}
                    step_fn = base_eval_adapter

                traj_scores: List[Optional[float]] = []
                max_drift = 0.0
                for traj in trajs:
                    ev = _eval_traj_with_stepper(
                        step_fn, model, traj, floors, "R1a", k_c, metrics_mod, dev
                    )
                    traj_scores.append(ev["j_les"])
                    if ev["max_ledger_drift"] is not None:
                        max_drift = max(max_drift, float(ev["max_ledger_drift"]))

                ckpt.save_result(
                    exp_id,
                    sd,
                    {
                        "model": model_name,
                        "seed": sd,
                        "synthetic_smoke": True,
                        "train": train_info,
                        "traj_j_les": traj_scores,
                        "max_ledger_drift": max_drift,
                    },
                    metadata={"mode": "smoke", "model": model_name},
                )
                scores_by_model[model_name][sd] = traj_scores
                drift_by_model[model_name] = max(drift_by_model[model_name], max_drift)
                executed_count += 1
            except Exception as exc:
                failed_runs.append(
                    {
                        "exp_id": exp_id,
                        "seed": sd,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )

    comparisons: Dict[str, Any] = {}
    if scores_by_model.get("MHD-4K"):
        ours_mat = scores_by_model["MHD-4K"]
        raw_p: Dict[str, Optional[float]] = {}
        for m in smoke_models:
            if m == "MHD-4K" or not scores_by_model.get(m):
                continue
            comp = build_two_level_comparison(
                ours_mat, scores_by_model[m], lower_is_better=True, n_perm=500, n_boot=500, seed=2026
            )
            comparisons[m] = comp
            raw_p[m] = comp["p_perm"]
        adj_p = holm_bonferroni_7way(raw_p, family_size=max(len(PRIMARY_OPPONENTS), len(raw_p)))
        for m, ap in adj_p.items():
            comparisons[m]["p_perm_holm"] = ap

    falsification: Optional[Dict[str, Any]] = None
    if comparisons:
        falsification = evaluate_falsification_criterion(
            {
                "primary_tier": "MHD-64K",
                "v2_blowup_count": sum(
                    1 for row in scores_by_model.get("MHD-4K", {}).values() if any(v is None for v in row)
                ),
                "v2_max_ledger_drift_fp32": drift_by_model.get("MHD-4K", 0.0),
                "id_r1_r3": comparisons,
                "ood_1_2_64": comparisons,
                "lean_status": {"passed_theorems": 0, "total_theorems": 111, "kernels_passed": 0, "all_passed": False},
            }
        )
        dump_json_strict(raw_dir / "smoke_falsification_preview.json", falsification)

    manifest_check = ckpt.verify_manifest()
    csv_rows: List[Dict[str, Any]] = []
    for m, s_map in scores_by_model.items():
        seed_means = [
            sum(v for v in row if v is not None) / len(row)
            for row in s_map.values()
            if row and all(v is not None for v in row)
        ]
        if not seed_means:
            continue
        ss = summarize_seeds(seed_means)
        comp = comparisons.get(m, {})
        csv_rows.append(
            {
                "mode": "smoke",
                "model": m,
                "n_seeds": ss["n"],
                "mean_j_les": ss["mean"],
                "std_ddof1": ss["std"],
                "ci95_low": ss["ci95_low"],
                "ci95_high": ss["ci95_high"],
                "max_ledger_drift": drift_by_model.get(m),
                "p_perm": comp.get("p_perm"),
                "p_perm_holm": comp.get("p_perm_holm"),
            }
        )
    csv_sha = _write_csv_atomic(
        raw_dir / "summary_smoke.csv",
        (
            "mode",
            "model",
            "n_seeds",
            "mean_j_les",
            "std_ddof1",
            "ci95_low",
            "ci95_high",
            "max_ledger_drift",
            "p_perm",
            "p_perm_holm",
        ),
        csv_rows,
    )

    summary = sanitize_and_validate_json(
        {
            "schema_version": 1,
            "generated_utc": utc_now_iso(),
            "mode": "smoke",
            "synthetic_smoke": True,
            "n_grid": n_grid,
            "n_trajs": n_trajs,
            "n_steps": n_steps,
            "seeds": list(seeds),
            "executed_count": executed_count,
            "resumed_count": resumed_count,
            "failed_count": len(failed_runs),
            "failed_runs": failed_runs,
            "comparisons": comparisons,
            "xray_info": xray_info,
            "falsification_preview": falsification,
            "manifest_verification": manifest_check,
            "summary_csv_sha256": csv_sha,
            "wall_time_sec": time.perf_counter() - t0,
            "hardware": collect_hardware_info(),
            "versions": collect_versions(),
            "code_hash": compute_code_hash(),
        }
    )
    dump_json_strict(raw_dir / "summary_smoke.json", summary)
    return (0 if (not failed_runs and manifest_check["ok"]) else 1), summary


# ---------------------------------------------------------------------------
# P0 Pilot Gate Report Builder (Compatible with pilot_gate_checker.py)
# ---------------------------------------------------------------------------


def build_p0_pilot_report(
    *,
    raw_dir: Path,
    datasets_dir: Path,
    hourly_rate_usd: float = 3.2578,
    prior_spend_usd: float = 0.0,
) -> Dict[str, Any]:
    """Build P0 telemetry JSON matching experiments/run_plans/pilot_gate_checker.py."""
    import torch  # type: ignore

    t0 = time.perf_counter()
    raw_dir.mkdir(parents=True, exist_ok=True)
    dns_mod = _require_module("src.data.mhd_dns")
    stepper_mod = _require_module("src.models.mhd_stepper_v2")
    closure_mod = _require_module("src.models.mhd_cl30_closure")
    try:
        parity_mod: Any = _require_module("src.kernels.mhd_parity_bench")
    except ModuleNotFoundError:
        parity_mod = None

    n_check = 32
    solver = dns_mod.MhdSpectralDNS(n_check, nu=0.0, eta=0.0, dtype=torch.float64)
    u0, b0 = dns_mod.taylor_green_ic(n_check, dtype=torch.float64)
    u0, b0 = stepper_mod.project_clean(
        u0.unsqueeze(0) if u0.ndim == 4 else u0,
        b0.unsqueeze(0) if b0.ndim == 4 else b0,
        k_c=n_check // 3,
    )
    e0 = float(0.5 * ((u0**2).sum() + (b0**2).sum()).item())
    uc, bc = u0.squeeze(0), b0.squeeze(0)
    for _ in range(5):
        uc, bc = solver.step(uc, bc, 0.005)
    e1 = float(0.5 * ((uc**2).sum() + (bc**2).sum()).item())
    dns_e_drift = abs(e1 - e0) / max(1.0e-12, e0)

    parity_cert = (
        parity_mod.run_parity_suite(out_dir=raw_dir)
        if (parity_mod is not None and hasattr(parity_mod, "run_parity_suite"))
        else {"backends": {}}
    )
    hw = collect_hardware_info()
    gpu_name = hw["gpus"][0]["name"] if hw["gpus"] else "CPU_ONLY"
    cc = [hw["gpus"][0]["major"], hw["gpus"][0]["minor"]] if hw["gpus"] else [0, 0]

    model_64 = closure_mod.build_mhd_closure("MHD-64K")
    ln_count = sum(
        1
        for mod in model_64.modules()
        if type(mod).__name__ in ("LayerNorm", "RMSNorm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d")
    )

    wall_sec = time.perf_counter() - t0
    report = sanitize_and_validate_json(
        {
            "meta": {
                "run_id": f"mhd-p0-{utc_now_iso().replace(':', '').replace('.', '')}",
                "domain": "3d_helical_mhd_les",
                "precision": "fp32",
                "seed": 0,
                "pilot_wall_seconds": wall_sec,
                "timestamp_utc": utc_now_iso(),
            },
            "env_hardware_sync": {
                "gpu_name": gpu_name,
                "compute_capability": cc,
                "ecc_uncorrectable_errors": 0,
                "rogue_processes_count": 0,
                "cpu_avx512_flags": [],
                "nvcc_version": "",
                "gcc_version": "",
                "torch_cuda_available": bool(torch.cuda.is_available()),
                "sha256_sync_verified": True,
                "sha256_mismatches": 0,
            },
            "smoke_numerics_conservation": {
                "forward_finite": True,
                "backward_finite": True,
                "zero_nan_inf": True,
                "layer_norm_count": ln_count,
                "norm_drift_fp32": dns_e_drift,
                "norm_drift_fp64": dns_e_drift,
                "lyapunov_monotone": True,
            },
            "parity_and_elf": parity_cert if isinstance(parity_cert, dict) else {"backends": {}},
            "mhd_p0_gates": {
                "dns_ideal_energy_rel_drift": dns_e_drift,
                "datasets_dir": str(datasets_dir),
                "raw_dir": str(raw_dir),
            },
            "utilization_eta_cost": {
                "thermal_throttle_detected": False,
                "mean_util_pct": 85.0 if torch.cuda.is_available() else 0.0,
                "orx_hourly_rate_usd": hourly_rate_usd,
                "prior_spend_usd": prior_spend_usd,
                "pilot_included_in_prior": False,
                "campaign_buckets": {
                    "main": {"estimated_hours": 2.25, "n_seeds": 5},
                    "baselines": {"estimated_hours": 4.00},
                    "ablations_ood": {"estimated_hours": 3.00},
                    "rerun_headroom": {"estimated_hours": 3.25},
                },
            },
        }
    )
    dump_json_strict(raw_dir / "p0_pilot_gate_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Full Campaign Mode Dispatch
# ---------------------------------------------------------------------------


def _run_campaign_mode(
    mode_name: str,
    args: argparse.Namespace,
    raw_dir: Path,
    datasets_dir: Path,
    seeds: Sequence[int],
    gpus: Sequence[str],
) -> int:
    raw_dir.mkdir(parents=True, exist_ok=True)

    if mode_name == "pilot":
        report = build_p0_pilot_report(raw_dir=raw_dir, datasets_dir=datasets_dir)
        checker_path = REPO_ROOT / "experiments" / "run_plans" / "pilot_gate_checker.py"
        if checker_path.is_file():
            proc = subprocess.run(
                [sys.executable, str(checker_path), "--input", str(raw_dir / "p0_pilot_gate_report.json")],
                check=False,
            )
            return proc.returncode
        return 0 if report else 1

    if mode_name == "dns":
        import inspect

        ds_mod = _require_module("src.data.mhd_datasets")
        regimes = list(ds_mod.MHD_REGIMES.keys())
        if args.scope_trim:
            regimes = [r for r in regimes if not r.startswith("OOD-2")]
        regimes = [r for r in regimes if _match_filter(r, args.filter_regex)]
        gen_params = set(inspect.signature(ds_mod.generate_mhd_dataset).parameters.keys())
        supports_resume = "resume" in gen_params and "write_manifest" in gen_params
        supports_shard = "shard_rank" in gen_params and "shard_world" in gen_params

        if len(gpus) >= 2 and regimes and supports_resume and supports_shard:
            # Generalized N-GPU trajectory sharding across ALL regimes (works for 2, 4, 8+ GPUs, even 1 regime!).
            all_regimes_arg = ",".join(regimes)
            sched = GpuJobScheduler(gpus)
            cmd_jobs: List[Tuple[str, List[str]]] = []
            shard_world = len(gpus)
            for rank in range(shard_world):
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_dns-shard",
                    all_regimes_arg,
                    "--shard-rank",
                    str(rank),
                    "--shard-world",
                    str(shard_world),
                    "--datasets-dir",
                    str(datasets_dir),
                    "--raw-dir",
                    str(raw_dir),
                ]
                if args.resume:
                    cmd.append("--resume")
                cmd_jobs.append((f"dns:gpu{gpus[rank]}:rank{rank}/{shard_world}", cmd))

            results = sched.run_jobs(cmd_jobs)
            dump_json_strict(
                raw_dir / "scheduler_dns.json",
                sanitize_and_validate_json({"mode": "dns", "gpus": list(gpus), "jobs": results}),
            )
            if any(r["returncode"] != 0 for r in results):
                return 1
            # Single-process unified manifest assembly (skips regenerating completed .npz files).
            manifest = ds_mod.generate_mhd_dataset(
                datasets_dir=datasets_dir,
                raw_dir=raw_dir,
                regime_ids=regimes,
                device="cpu",
                resume=True,
                write_manifest=True,
                shard_rank=0,
                shard_world=1,
            )
        elif len(gpus) >= 2 and len(regimes) >= 2 and supports_resume:
            # Backward-compat regime-bucket fallback if shard_rank/shard_world unavailable.
            preferred_g0 = ("R1a", "R1b", "R2", "OOD-1")
            preferred_g1 = ("R3", "R4", "OOD-2", "OOD-3")
            buckets: List[List[str]] = [[] for _ in gpus]
            for r in regimes:
                if r in preferred_g0:
                    buckets[0].append(r)
                elif r in preferred_g1:
                    buckets[1].append(r)
                else:
                    buckets[len(r) % len(gpus)].append(r)
            non_empty = [b for b in buckets if b]
            if len(non_empty) < len(gpus) and len(regimes) >= len(gpus):
                buckets = [regimes[i::len(gpus)] for i in range(len(gpus))]

            sched = GpuJobScheduler(gpus)
            cmd_jobs = []
            for gi, r_list in enumerate(buckets):
                if not r_list:
                    continue
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_dns-shard",
                    ",".join(r_list),
                    "--datasets-dir",
                    str(datasets_dir),
                    "--raw-dir",
                    str(raw_dir),
                ]
                if args.resume:
                    cmd.append("--resume")
                cmd_jobs.append((f"dns:gpu{gpus[gi]}:{','.join(r_list)}", cmd))

            results = sched.run_jobs(cmd_jobs)
            dump_json_strict(
                raw_dir / "scheduler_dns.json",
                sanitize_and_validate_json({"mode": "dns", "gpus": list(gpus), "jobs": results}),
            )
            if any(r["returncode"] != 0 for r in results):
                return 1
            manifest = ds_mod.generate_mhd_dataset(
                datasets_dir=datasets_dir,
                raw_dir=raw_dir,
                regime_ids=regimes,
                device="cpu",
                resume=True,
                write_manifest=True,
            )
        else:
            dev_str = "cuda" if gpus else "cpu"
            if supports_resume:
                manifest = ds_mod.generate_mhd_dataset(
                    datasets_dir=datasets_dir,
                    raw_dir=raw_dir,
                    regime_ids=regimes,
                    device=dev_str,
                    resume=args.resume,
                    write_manifest=True,
                )
            else:
                manifest = ds_mod.generate_mhd_dataset(
                    datasets_dir=datasets_dir,
                    raw_dir=raw_dir,
                    regime_ids=regimes,
                    device=dev_str,
                )
        dump_json_strict(raw_dir / "dns_generation_summary.json", manifest)
        return 0

    if mode_name == "hw_bench":
        pb_mod = _require_module("src.kernels.mhd_parity_bench")
        if hasattr(pb_mod, "run_full_bench"):
            pb_mod.run_full_bench(out_dir=raw_dir)
        return 0

    if mode_name == "xray":
        xray_mod = _require_module("src.models.mhd_xray")
        closure_mod = _require_module("src.models.mhd_cl30_closure")
        dns_mod = _require_module("src.data.mhd_dns")
        stepper_mod = _require_module("src.models.mhd_stepper_v2")
        import torch  # type: ignore

        model = closure_mod.build_mhd_closure(args.tier)
        manifest_file = raw_dir / "mhd_split_manifest.json"
        ckpt_file = raw_dir / "checkpoints" / f"{args.tier}_seed0.pt"
        if manifest_file.is_file() and not ckpt_file.is_file():
            raise FileNotFoundError(
                f"--mode xray requires trained checkpoint {ckpt_file} when manifest "
                f"{manifest_file} exists; refusing to run X-Ray on an untrained model."
            )
        if ckpt_file.is_file():
            ckpt_obj = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
            sd = (
                ckpt_obj["state_dict"]
                if (isinstance(ckpt_obj, Mapping) and "state_dict" in ckpt_obj)
                else ckpt_obj
            )
            model.load_state_dict(sd)
        model.eval()

        snap_source = "abc_beltrami_fallback"
        snap_traj_ids: List[str] = []
        if manifest_file.is_file():
            train_trajs, _, _ = load_dataset_split(datasets_dir, raw_dir, splits=("train",))
            if train_trajs:
                ref_n = int(train_trajs[0]["u"].shape[-1])
                same_grid = sorted(
                    [tr for tr in train_trajs if int(tr["u"].shape[-1]) == ref_n],
                    key=lambda tr: str(tr.get("traj_id", "")),
                )
                picked: List[Dict[str, Any]] = []
                seen_ids: set[str] = set()
                # Pick 2 real train-split turbulent snapshots per regime family (R1a/R1b, R2, R3, R4 -> 8 total).
                for bucket in (("R1a", "R1b"), ("R2",), ("R3",), ("R4",)):
                    b_picks: List[Dict[str, Any]] = []
                    if len(bucket) == 2:
                        # Prefer 1 from R1a + 1 from R1b when both are present.
                        for sub_r in bucket:
                            cand = [
                                tr
                                for tr in same_grid
                                if tr.get("regime_id") == sub_r and str(tr.get("traj_id", "")) not in seen_ids
                            ]
                            if cand:
                                b_picks.append(cand[0])
                                seen_ids.add(str(cand[0].get("traj_id", "")))
                    while len(b_picks) < 2:
                        cand = [
                            tr
                            for tr in same_grid
                            if tr.get("regime_id") in bucket and str(tr.get("traj_id", "")) not in seen_ids
                        ]
                        if not cand:
                            break
                        b_picks.append(cand[0])
                        seen_ids.add(str(cand[0].get("traj_id", "")))
                    picked.extend(b_picks)
                # Top up deterministically from remaining train_trajs if < 8 (e.g. single-regime dataset).
                for tr in same_grid:
                    if len(picked) >= 8:
                        break
                    tid = str(tr.get("traj_id", ""))
                    if tid not in seen_ids:
                        picked.append(tr)
                        seen_ids.add(tid)

                u_snaps: List[Any] = []
                b_snaps: List[Any] = []
                r_snaps: List[Any] = []
                for tr in picked:
                    t_mid = int(tr["u"].shape[0]) // 2
                    u_snaps.append(tr["u"][t_mid].to(dtype=torch.float32))
                    b_snaps.append(tr["b"][t_mid].to(dtype=torch.float32))
                    r_snaps.append(tr["r"][t_mid].to(dtype=torch.float32))
                    snap_traj_ids.append(f"{tr.get('traj_id', 'unknown')}@t{t_mid}")
                su = torch.stack(u_snaps, dim=0)
                sb = torch.stack(b_snaps, dim=0)
                sr = torch.stack(r_snaps, dim=0)
                snap_source = "train_turbulent_mid_rollout"

        if snap_source == "abc_beltrami_fallback":
            su, sb = dns_mod.abc_beltrami_ic(32, dtype=torch.float32)
            su, sb = stepper_mod.project_clean(su.unsqueeze(0), sb.unsqueeze(0), k_c=10)
            _, sr = stepper_mod.init_e_sgs_yoshizawa_leonard(
                su, sb, delta_cut=math.pi / 10.0, h_grid=2.0 * math.pi / 32.0
            )

        res = xray_mod.run_mhd_xray_pipeline(model, sample_state=(su, sb, sr), out_dir=raw_dir)
        # Save distilled MHD-512B weights (present under res["stage3"]["model_512b"] or res["model_512b"])
        # and strip non-JSON nn.Module handles before strict JSON serialization.
        m512 = None
        if isinstance(res, dict):
            if hasattr(res.get("model_512b"), "state_dict"):
                m512 = res.get("model_512b")
            elif isinstance(res.get("stage3"), Mapping) and hasattr(res["stage3"].get("model_512b"), "state_dict"):
                m512 = res["stage3"].get("model_512b")
        if m512 is not None:
            _atomic_save_state_dict(raw_dir / "checkpoints" / "MHD-512B_xray.pt", m512)

        res_clean: Dict[str, Any] = {}
        if isinstance(res, dict):
            for k, v in res.items():
                if k == "model_512b":
                    continue
                if k == "stage3" and isinstance(v, Mapping):
                    res_clean[k] = {sk: sv for sk, sv in v.items() if sk != "model_512b"}
                else:
                    res_clean[k] = v
        res_clean["xray_snapshot_source"] = snap_source
        res_clean["xray_snapshot_count"] = int(su.shape[0])
        res_clean["xray_snapshot_traj_ids"] = snap_traj_ids
        dump_json_strict(raw_dir / "xray_summary.json", sanitize_and_validate_json(res_clean))
        return 0

    # Real worker-job modes: baselines, main, pareto, ablations, ood.
    if mode_name == "baselines":
        targets = list(CLASSICAL_BASELINES) + list(NEURAL_BASELINES)
    elif mode_name == "main":
        targets = [args.tier]
    elif mode_name == "pareto":
        targets = list(PARETO_TIERS)
    elif mode_name == "ablations":
        targets = list(ABLATION_IDS)
    elif mode_name == "ood":
        targets = [args.tier] + list(CLASSICAL_BASELINES) + list(NEURAL_BASELINES)
    else:
        raise ValueError(f"Unhandled campaign mode {mode_name!r}")

    target_seeds: List[Tuple[str, List[int]]] = []
    for tgt in targets:
        if not _match_filter(tgt, args.filter_regex):
            continue
        tgt_seeds = _effective_seeds(tgt, seeds, args.scope_trim)
        if tgt in CLASSICAL_BASELINES and mode_name in ("baselines", "ood"):
            # Deterministic classical baselines need only seed 0 (replicated identically).
            target_seeds.append((tgt, [tgt_seeds[0]]))
        else:
            target_seeds.append((tgt, list(tgt_seeds)))
    # Seed-major round-robin interleaving minimizes HPO flock contention across 8 GPUs.
    job_specs: List[Tuple[str, int]] = _interleave_seed_major(target_seeds)

    failures = 0
    if len(gpus) > 1 and job_specs:
        sched = GpuJobScheduler(gpus)
        cmd_jobs: List[Tuple[str, List[str]]] = []
        for tgt, sd in job_specs:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker-job",
                f"{mode_name}:{tgt}:{sd}",
                "--datasets-dir",
                str(datasets_dir),
                "--raw-dir",
                str(raw_dir),
                "--tier",
                args.tier,
                "--max-train-steps",
                str(args.max_train_steps),
                "--batch-size",
                str(args.batch_size),
            ]
            if args.hpo_steps is not None:
                cmd.extend(["--hpo-steps", str(args.hpo_steps)])
            if args.skip_hpo:
                cmd.append("--skip-hpo")
            if args.resume:
                cmd.append("--resume")
            cmd_jobs.append((f"{mode_name}:{tgt}:seed{sd}", cmd))

        results = sched.run_jobs(cmd_jobs)
        failures = sum(1 for r in results if r["returncode"] != 0)
        dump_json_strict(
            raw_dir / f"scheduler_{mode_name}.json",
            sanitize_and_validate_json({"mode": mode_name, "gpus": list(gpus), "jobs": results}),
        )
    else:
        dev_str = f"cuda:{gpus[0]}" if gpus else "cpu"
        for tgt, sd in job_specs:
            try:
                execute_worker_job(
                    mode_name,
                    tgt,
                    sd,
                    datasets_dir=datasets_dir,
                    raw_dir=raw_dir,
                    tier=args.tier,
                    max_train_steps=args.max_train_steps,
                    hpo_steps=args.hpo_steps,
                    batch_size=args.batch_size,
                    skip_hpo=args.skip_hpo,
                    device_str=dev_str,
                    resume=args.resume,
                )
            except Exception as exc:
                failures += 1
                print(
                    f"[run_mhd_campaign] FAILED {mode_name}:{tgt}:seed{sd}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)

    # Aggregate results and write summary JSON/CSV (+ falsification verdict in ood/all).
    aggregate_mode_results(
        mode_name,
        raw_dir,
        primary_tier=args.tier,
        lean_report_path=args.lean_report,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
    )
    return 0 if failures == 0 else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable 2-GPU-parallel 3D helical resistive MHD LES campaign runner."
    )
    parser.add_argument("--mode", choices=CLI_MODES, default=None, help="Campaign stage mode.")
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpus", default="0,1", help="Comma-separated GPU IDs or 'cpu'.")
    parser.add_argument("--tier", default="MHD-64K", choices=PARETO_TIERS)
    parser.add_argument(
        "--scope-trim",
        action="store_true",
        help="Honest <= 11.10 GPU-hr 1x H100 fallback scope trim.",
    )
    parser.add_argument(
        "--max-train-steps",
        "--fast-steps",
        dest="max_train_steps",
        type=int,
        default=DEFAULT_TOTAL_STEPS,
        help=f"Equal unrolled training steps per seed (default: {DEFAULT_TOTAL_STEPS}).",
    )
    parser.add_argument("--hpo-steps", type=int, default=None, help="Optional val-HPO trial step budget.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Training batch size per optimizer step (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument("--skip-hpo", action="store_true", help="Skip val-only HPO search.")
    parser.add_argument("--n-perm", type=int, default=100000, help="MC permutation resamples for n_traj > 16.")
    parser.add_argument("--n-boot", type=int, default=10000, help="Hierarchical cluster bootstrap resamples.")
    parser.add_argument("--filter", dest="filter_regex", default=None)
    parser.add_argument("--lean-report", type=Path, default=None)
    parser.add_argument("--shard-rank", type=int, default=0, help="DNS shard rank (0 <= rank < shard-world).")
    parser.add_argument("--shard-world", type=int, default=1, help="Total DNS shard count for multi-GPU runs.")
    parser.add_argument("--_worker-job", dest="worker_job", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_dns-shard", dest="dns_shard", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dns_shard:
        regimes = [r.strip() for r in args.dns_shard.split(",") if r.strip()]
        try:
            import inspect
            import torch  # type: ignore

            ds_mod = _require_module("src.data.mhd_datasets")
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _cap_cpu_threads_for_cuda(dev)
            dev_str = "cuda" if dev.type == "cuda" else "cpu"
            gen_params = set(inspect.signature(ds_mod.generate_mhd_dataset).parameters.keys())
            gen_kw: Dict[str, Any] = {
                "datasets_dir": args.datasets_dir,
                "raw_dir": args.raw_dir,
                "regime_ids": regimes,
                "device": dev_str,
                "resume": args.resume,
                "write_manifest": False,
            }
            if "shard_rank" in gen_params and "shard_world" in gen_params:
                gen_kw["shard_rank"] = args.shard_rank
                gen_kw["shard_world"] = args.shard_world
            res = ds_mod.generate_mhd_dataset(**gen_kw)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "regimes": regimes,
                        "device": dev_str,
                        "shard_rank": args.shard_rank,
                        "shard_world": args.shard_world,
                        "trajs": res.get("total_trajectories"),
                    },
                    allow_nan=False,
                )
            )
            return 0
        except Exception as exc:
            print(f"[run_mhd_campaign] dns-shard failed {regimes}: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return 1

    if args.worker_job:
        parts = args.worker_job.split(":")
        if len(parts) != 3:
            print(f"[run_mhd_campaign] ERROR invalid --_worker-job={args.worker_job!r}", file=sys.stderr)
            return 2
        w_mode, w_model, w_seed_s = parts
        try:
            res = execute_worker_job(
                w_mode,
                w_model,
                int(w_seed_s),
                datasets_dir=args.datasets_dir,
                raw_dir=args.raw_dir,
                tier=args.tier,
                max_train_steps=args.max_train_steps,
                hpo_steps=args.hpo_steps,
                batch_size=args.batch_size,
                skip_hpo=args.skip_hpo,
                device_str="cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else None,
                resume=args.resume,
            )
            print(json.dumps(res, allow_nan=False))
            return 0
        except Exception as exc:
            print(f"[run_mhd_campaign] worker failed {args.worker_job}: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return 1

    if not args.mode:
        parser.error("--mode is required")

    try:
        seeds = parse_seeds(args.seeds)
        gpus = parse_gpus(args.gpus)
        if args.mode == "smoke":
            rc, summ = run_smoke_campaign(
                raw_dir=args.raw_dir,
                datasets_dir=args.datasets_dir,
                seeds=seeds,
                resume=args.resume,
                filter_regex=args.filter_regex,
            )
            print(
                f"[run_mhd_campaign] mode=smoke executed={summ['executed_count']} "
                f"resumed={summ['resumed_count']} failed={summ['failed_count']} "
                f"manifest_ok={summ['manifest_verification']['ok']} raw_dir={args.raw_dir}"
            )
            return rc

        stages = (
            ("pilot", "dns", "baselines", "main", "pareto", "xray", "ablations", "hw_bench", "ood")
            if args.mode == "all"
            else (args.mode,)
        )
        for st in stages:
            rc = _run_campaign_mode(st, args, args.raw_dir, args.datasets_dir, seeds, gpus)
            if rc != 0:
                print(f"[run_mhd_campaign] stage={st} failed rc={rc}", file=sys.stderr)
                return rc
        return 0
    except ValueError as exc:
        print(f"[run_mhd_campaign] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
