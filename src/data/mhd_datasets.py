"""Calibrated 3D MHD regime registry and leak-free dataset generation pipeline.

Strict zero-leakage storage split (``ARCHITECTURE_MATH_SPEC.md`` §7.1–7.2):
- Large float32 snapshot arrays (``<= 30 GB`` full campaign) are written strictly
  to ``datasets_dir`` (default ``/root/frontier_exp/datasets/``, excluded from
  local Mac pulls).
- Compact SHA-256 split manifests, zero-leakage certificates, and ``train``-only
  normalization floors are written strictly to ``raw_dir`` (default
  ``/root/frontier_exp/raw/``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .mhd_dns import (
    TWO_PI,
    MhdSpectralDNS,
    compute_invariants,
    compute_resolution_metrics,
    generate_ou_forcing,
    sample_regime_ic,
)
from .seeding import derive_split_seed
from .splits import (
    DisjointSplitManifest,
    RegimeSpec,
    _write_json_strict_atomic,
    assert_zero_leakage,
    fingerprint_sample,
)


@dataclasses.dataclass(frozen=True)
class MhdSubRegime:
    """One calibrated ``(nu, eta)`` parameter point inside a regime family."""

    name: str
    nu: float
    eta: float
    forcing_kind: str
    n_train: int
    n_val: int
    n_test: int
    sigma_m: float = 0.0
    sigma_c: float = 0.0
    eps_f: float = 0.20
    tau_f: float = 0.1
    mu_1: float = 0.0
    is_forced: bool = True
    is_helical: bool = True
    active_window: Tuple[float, float] = (2.0, 20.0)
    t_end: float = 20.0
    spinup_tau0: float = 5.0
    note: str = ""

    @property
    def pm(self) -> float:
        return self.nu / self.eta

    @property
    def total(self) -> int:
        return self.n_train + self.n_val + self.n_test


@dataclasses.dataclass(frozen=True)
class MhdRegimeConfig:
    """Complete calibrated regime specification matching ``ARCHITECTURE_MATH_SPEC.md`` §7.1."""

    regime_id: str
    split_kind: str  # "id" or "ood"
    n_dns: int
    n_les_primary: int
    n_les_secondary: Optional[int]
    n_snapshots: int
    sub_regimes: Tuple[MhdSubRegime, ...]
    ood_axes: Tuple[str, ...] = ()
    description: str = ""

    @property
    def k_c_primary(self) -> int:
        return self.n_les_primary // 3

    @property
    def k_c_secondary(self) -> Optional[int]:
        return None if self.n_les_secondary is None else self.n_les_secondary // 3

    @property
    def counts(self) -> Tuple[int, int, int]:
        return (
            sum(s.n_train for s in self.sub_regimes),
            sum(s.n_val for s in self.sub_regimes),
            sum(s.n_test for s in self.sub_regimes),
        )

    @property
    def total_trajectories(self) -> int:
        return sum(self.counts)

    def to_split_regime(self) -> RegimeSpec:
        nu_vals = [s.nu for s in self.sub_regimes]
        eta_vals = [s.eta for s in self.sub_regimes]
        pm_vals = [s.pm for s in self.sub_regimes]
        t_vals = [s.t_end for s in self.sub_regimes]
        params: Dict[str, Any] = {
            "regime_id": self.regime_id,
            "n_dns": self.n_dns,
            "n_les_primary": self.n_les_primary,
            "n_les_secondary": self.n_les_secondary,
            "nu_range": [min(nu_vals), max(nu_vals)],
            "eta_range": [min(eta_vals), max(eta_vals)],
            "pm_range": [min(pm_vals), max(pm_vals)],
            "horizon_range": [min(t_vals), max(t_vals)],
            "sub_regimes": [s.name for s in self.sub_regimes],
        }
        return RegimeSpec(
            name=self.regime_id,
            split_kind=self.split_kind,
            parameters=params,
            description=self.description,
            ood_axes=list(self.ood_axes),
        )


def _build_mhd_regimes() -> Dict[str, MhdRegimeConfig]:
    """Build exact calibrated MHD regime catalog verbatim from ``ARCHITECTURE_MATH_SPEC.md`` §7.1."""
    return {
        "R1a": MhdRegimeConfig(
            regime_id="R1a",
            split_kind="id",
            n_dns=128,
            n_les_primary=32,
            n_les_secondary=None,
            n_snapshots=32,
            description="Forced steady helical inverse H_m cascade (k_f in [6,8], sigma_m=+-0.95, B8b)",
            sub_regimes=(
                MhdSubRegime(
                    name="R1a_pos", nu=5.0e-3, eta=5.0e-3, forcing_kind="r1a",
                    n_train=16, n_val=4, n_test=3, sigma_m=+0.95,
                    eps_f=0.20, tau_f=0.1, mu_1=0.05, is_forced=True, is_helical=True,
                    active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                ),
                MhdSubRegime(
                    name="R1a_neg", nu=5.0e-3, eta=5.0e-3, forcing_kind="r1a",
                    n_train=16, n_val=4, n_test=3, sigma_m=-0.95,
                    eps_f=0.20, tau_f=0.1, mu_1=0.05, is_forced=True, is_helical=True,
                    active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                ),
            ),
        ),
        "R1b": MhdRegimeConfig(
            regime_id="R1b",
            split_kind="id",
            n_dns=128,
            n_les_primary=32,
            n_les_secondary=None,
            n_snapshots=32,
            description="Unforced spun-up helical inverse H_m cascade (k_0 in [7,12], f==0, exact B8)",
            sub_regimes=(
                MhdSubRegime(
                    name="R1b_pos", nu=5.0e-3, eta=5.0e-3, forcing_kind="r1b",
                    n_train=4, n_val=1, n_test=2, sigma_m=+0.95,
                    eps_f=0.0, mu_1=0.0, is_forced=False, is_helical=True,
                    active_window=(1.0, 20.0), t_end=20.0, spinup_tau0=1.0,
                ),
                MhdSubRegime(
                    name="R1b_neg", nu=5.0e-3, eta=5.0e-3, forcing_kind="r1b",
                    n_train=4, n_val=1, n_test=2, sigma_m=-0.95,
                    eps_f=0.0, mu_1=0.0, is_forced=False, is_helical=True,
                    active_window=(1.0, 20.0), t_end=20.0, spinup_tau0=1.0,
                ),
            ),
        ),
        "R2": MhdRegimeConfig(
            regime_id="R2",
            split_kind="id",
            n_dns=128,
            n_les_primary=32,
            n_les_secondary=None,
            n_snapshots=32,
            description="Imbalanced cross-helicity Alfvenic Elsasser turbulence (k_0 in [2,3], sigma_c in [0.55,0.90])",
            sub_regimes=(
                MhdSubRegime(
                    name="R2_imbal", nu=4.8e-3, eta=4.8e-3, forcing_kind="r2",
                    n_train=40, n_val=10, n_test=10, sigma_c=0.725,
                    eps_f=0.20, tau_f=0.1, mu_1=0.0, is_forced=True, is_helical=True,
                    active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                ),
            ),
        ),
        "R3": MhdRegimeConfig(
            regime_id="R3",
            split_kind="id",
            n_dns=128,
            n_les_primary=32,
            n_les_secondary=None,
            n_snapshots=32,
            description="Current sheets & multi-Pm (R3a Pm=0.25, R3b Pm=1.0, R3c high-Rm/low-Re Batchelor Pm=4.0)",
            sub_regimes=(
                MhdSubRegime(
                    name="R3a", nu=4.6e-3, eta=1.84e-2, forcing_kind="r3",
                    n_train=14, n_val=3, n_test=3, eps_f=0.20, tau_f=0.1,
                    is_forced=True, is_helical=True, active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                    note="Pm=0.25",
                ),
                MhdSubRegime(
                    name="R3b", nu=4.6e-3, eta=4.6e-3, forcing_kind="r3",
                    n_train=13, n_val=4, n_test=3, eps_f=0.20, tau_f=0.1,
                    is_forced=True, is_helical=True, active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                    note="Pm=1.0",
                ),
                MhdSubRegime(
                    name="R3c", nu=1.84e-2, eta=4.6e-3, forcing_kind="r3",
                    n_train=13, n_val=3, n_test=4, eps_f=0.20, tau_f=0.1,
                    is_forced=True, is_helical=True, active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                    note="Pm=4.0 high-Rm/low-Re Batchelor",
                ),
            ),
        ),
        "R4": MhdRegimeConfig(
            regime_id="R4",
            split_kind="id",
            n_dns=128,
            n_les_primary=32,
            n_les_secondary=None,
            n_snapshots=32,
            description="Non-helical isotropic decaying control (H_m~H_c~0, f==0, active window E(t)/E(0)>=0.05)",
            sub_regimes=(
                MhdSubRegime(
                    name="R4_ctrl", nu=6.0e-3, eta=6.0e-3, forcing_kind="r4",
                    n_train=40, n_val=10, n_test=10, eps_f=0.0,
                    is_forced=False, is_helical=False, active_window=(1.0, 20.0), t_end=20.0, spinup_tau0=0.0,
                ),
            ),
        ),
        "OOD-1": MhdRegimeConfig(
            regime_id="OOD-1",
            split_kind="ood",
            n_dns=256,
            n_les_primary=64,
            n_les_secondary=32,
            n_snapshots=32,
            ood_axes=("n_dns", "nu_range", "eta_range"),
            description="256^3 high-Re zero-shot (64^3 primary, 32^3 secondary; 2.6x-3.3x matched-Pm=1 ID Re_box)",
            sub_regimes=(
                MhdSubRegime(
                    name="OOD1_R1a", nu=1.8e-3, eta=1.8e-3, forcing_kind="r1a",
                    n_train=0, n_val=0, n_test=2, sigma_m=+0.95,
                    eps_f=0.20, tau_f=0.1, mu_1=0.05, is_forced=True, is_helical=True,
                    active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                ),
                MhdSubRegime(
                    name="OOD1_R1b", nu=1.8e-3, eta=1.8e-3, forcing_kind="r1b",
                    n_train=0, n_val=0, n_test=2, sigma_m=-0.95,
                    eps_f=0.0, is_forced=False, is_helical=True,
                    active_window=(1.0, 20.0), t_end=20.0, spinup_tau0=1.0,
                ),
                MhdSubRegime(
                    name="OOD1_R2", nu=1.8e-3, eta=1.8e-3, forcing_kind="r2",
                    n_train=0, n_val=0, n_test=4, sigma_c=0.725,
                    eps_f=0.20, tau_f=0.1, is_forced=True, is_helical=True,
                    active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                ),
                MhdSubRegime(
                    name="OOD1_R3", nu=1.8e-3, eta=1.8e-3, forcing_kind="r3",
                    n_train=0, n_val=0, n_test=4,
                    eps_f=0.20, tau_f=0.1, is_forced=True, is_helical=True,
                    active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                ),
                MhdSubRegime(
                    name="OOD1_R4", nu=1.8e-3, eta=1.8e-3, forcing_kind="r4",
                    n_train=0, n_val=0, n_test=4, eps_f=0.0,
                    is_forced=False, is_helical=False, active_window=(1.0, 20.0), t_end=20.0, spinup_tau0=0.0,
                ),
            ),
        ),
        "OOD-2": MhdRegimeConfig(
            regime_id="OOD-2",
            split_kind="ood",
            n_dns=256,
            n_les_primary=64,
            n_les_secondary=32,
            n_snapshots=32,
            ood_axes=("n_dns",),
            description="256^3 extreme Pm (OOD-2a Pm=0.125, OOD-2b Pm=8.0 high-Rm/low-Re Batchelor)",
            sub_regimes=(
                MhdSubRegime(
                    name="OOD2a", nu=1.8e-3, eta=1.44e-2, forcing_kind="r3",
                    n_train=0, n_val=0, n_test=4, eps_f=0.20, tau_f=0.1,
                    is_forced=True, is_helical=True, active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                    note="Pm=0.125 high-Re/low-Rm",
                ),
                MhdSubRegime(
                    name="OOD2b", nu=1.44e-2, eta=1.8e-3, forcing_kind="r3",
                    n_train=0, n_val=0, n_test=4, eps_f=0.20, tau_f=0.1,
                    is_forced=True, is_helical=True, active_window=(2.0, 20.0), t_end=20.0, spinup_tau0=5.0,
                    note="Pm=8.0 high-Rm/low-Re Batchelor",
                ),
            ),
        ),
        "OOD-3": MhdRegimeConfig(
            regime_id="OOD-3",
            split_kind="ood",
            n_dns=128,
            n_les_primary=32,
            n_les_secondary=None,
            n_snapshots=50,
            ood_axes=("horizon_range",),
            description="Forced statistically steady long-horizon 50-100 tau_0 (Lean B8b linear budget)",
            sub_regimes=(
                MhdSubRegime(
                    name="OOD3_R1a", nu=5.0e-3, eta=5.0e-3, forcing_kind="r1a",
                    n_train=0, n_val=0, n_test=4, sigma_m=+0.95,
                    eps_f=0.20, tau_f=0.1, mu_1=0.05, is_forced=True, is_helical=True,
                    active_window=(10.0, 100.0), t_end=100.0, spinup_tau0=5.0,
                ),
                MhdSubRegime(
                    name="OOD3_R2", nu=4.8e-3, eta=4.8e-3, forcing_kind="r2",
                    n_train=0, n_val=0, n_test=4, sigma_c=0.725,
                    eps_f=0.20, tau_f=0.1, is_forced=True, is_helical=True,
                    active_window=(10.0, 100.0), t_end=100.0, spinup_tau0=5.0,
                ),
                MhdSubRegime(
                    name="OOD3_R3b", nu=4.6e-3, eta=4.6e-3, forcing_kind="r3",
                    n_train=0, n_val=0, n_test=4,
                    eps_f=0.20, tau_f=0.1, is_forced=True, is_helical=True,
                    active_window=(10.0, 100.0), t_end=100.0, spinup_tau0=5.0,
                ),
            ),
        ),
    }


MHD_REGIMES: Dict[str, MhdRegimeConfig] = _build_mhd_regimes()


def verify_regime_resolution_table(
    eps_tot: float = 0.30,
    u_rms: float = 1.0,
) -> Dict[str, Any]:
    """Analytically verify ``k_max * min(eta_K, eta_ohmic) >= 1.00`` on all 9 regime points."""
    points = [
        ("R1a", 128, 5.0e-3, 5.0e-3),
        ("R1b", 128, 5.0e-3, 5.0e-3),
        ("R2", 128, 4.8e-3, 4.8e-3),
        ("R3a", 128, 4.6e-3, 1.84e-2),
        ("R3b", 128, 4.6e-3, 4.6e-3),
        ("R3c", 128, 1.84e-2, 4.6e-3),
        ("R4", 128, 6.0e-3, 6.0e-3),
        ("OOD-1", 256, 1.8e-3, 1.8e-3),
        ("OOD-2a", 256, 1.8e-3, 1.44e-2),
        ("OOD-2b", 256, 1.44e-2, 1.8e-3),
    ]
    rows: List[Dict[str, Any]] = []
    all_pass = True
    for name, n_dns, nu, eta in points:
        k_max = float(n_dns // 3)
        eta_k = (nu ** 3 / eps_tot) ** 0.25
        eta_o = (eta ** 3 / eps_tot) ** 0.25
        eta_b = (nu * (eta ** 2) / eps_tot) ** 0.25
        k_min = k_max * min(eta_k, eta_o)
        k_bat = k_max * eta_b
        re_box = u_rms * TWO_PI / nu
        rm_box = u_rms * TWO_PI / eta
        re_lam_lo = ((u_rms ** 2) / 3.0) * math.sqrt(15.0 / (nu * 0.15))
        re_lam_hi = ((u_rms ** 2) / 3.0) * math.sqrt(15.0 / (nu * 0.08))
        ok = (k_min >= 1.0) and (k_bat >= 1.0)
        if not ok:
            all_pass = False
        rows.append(
            {
                "name": name,
                "n_dns": n_dns,
                "k_max": k_max,
                "nu": nu,
                "eta": eta,
                "Pm": nu / eta,
                "Re_box": re_box,
                "Rm_box": rm_box,
                "Re_lambda_1d_range": [re_lam_lo, re_lam_hi],
                "k_max_eta_K": k_max * eta_k,
                "k_max_eta_ohmic": k_max * eta_o,
                "k_max_eta_min": k_min,
                "k_max_eta_B": k_bat,
                "passed": ok,
            }
        )
    return {"eps_tot": float(eps_tot), "u_rms": float(u_rms), "all_pass": all_pass, "rows": rows}


def compute_train_floors(
    train_samples: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    k_0: int = 2,
) -> Dict[str, float]:
    """Compute strictly ``train``-split-only normalization floors logged in the manifest."""
    if not train_samples:
        raise ValueError("train_samples must be non-empty to compute train-only normalization floors")
    e0_vals: List[float] = []
    om0_vals: List[float] = []
    j0_vals: List[float] = []
    urms_vals: List[float] = []
    for u0, b0 in train_samples:
        inv = compute_invariants(u0.to(torch.float64), b0.to(torch.float64))
        e0_vals.append(float(inv["E_tot"]))
        om0_vals.append(float(inv["omega_rms"]))
        j0_vals.append(float(inv["j_rms"]))
        urms_vals.append(float(inv["u_rms"]))

    e_0_tr = sum(e0_vals) / len(e0_vals)
    omega_0_tr = sum(om0_vals) / len(om0_vals)
    j_rms_tr = sum(j0_vals) / len(j0_vals)
    u_rms_tr = sum(urms_vals) / len(urms_vals)
    return {
        "k_0": float(k_0),
        "E_0_tr": e_0_tr,
        "omega_0_tr": omega_0_tr,
        "j_rms_tr": j_rms_tr,
        "U_rms_tr": u_rms_tr,
        "eps_E": 1e-10 * e_0_tr,
        "eps_H": 1e-10 * e_0_tr / float(k_0),
        "eps_j": 1e-6 * omega_0_tr,
        "eps_r": 1e-6 * u_rms_tr,
        "eps_delta": 1e-6,
        "eps_nu": 1e-10,
        "eps_eta": 1e-10,
        "floor_Hm_denom": 0.05 * e_0_tr / float(k_0),
        "floor_Hc_denom": 1e-6 * e_0_tr,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_snapshot_steps(n_steps: int, n_snapshots: int) -> List[int]:
    if n_snapshots <= 1:
        return [0]
    if n_snapshots >= n_steps + 1:
        return list(range(n_steps + 1))
    return sorted({int(round(i * n_steps / float(n_snapshots - 1))) for i in range(n_snapshots)})


def _subsample_forcing_sigma_c(seed: int, base: float) -> float:
    if base <= 0.0:
        return 0.0
    # Deterministic uniform draw inside [0.55, 0.90] for R2 diversity.
    h = hashlib.sha256(f"sigma_c:{seed}".encode("ascii")).digest()
    u = int.from_bytes(h[:4], "big") / float(0xFFFFFFFF)
    return 0.55 + 0.35 * u


def _save_npz_atomic(npz_path: Path, save_dict: Mapping[str, Any]) -> None:
    """Atomically write an `.npz` archive via temp file + fsync + os.replace."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = npz_path.with_name(f".{npz_path.name}.{os.getpid()}.tmp.npz")
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **save_dict)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, npz_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _try_load_valid_npz_ic(
    npz_path: Path,
    *,
    expected_n_les: int,
    expected_n_snaps: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Validate an existing `.npz` trajectory and return its `(u_les[0], b_les[0])` IC."""
    try:
        with np.load(npz_path, allow_pickle=False) as npz:
            keys = set(npz.files)
            if not {"u_les", "b_les", "times"}.issubset(keys):
                return None
            times = npz["times"]
            u_les = npz["u_les"]
            b_les = npz["b_les"]
            if times.ndim != 1 or times.shape[0] != expected_n_snaps:
                return None
            if u_les.ndim != 5 or u_les.shape != b_les.shape:
                return None
            if u_les.shape[0] != expected_n_snaps or u_les.shape[1] != 3:
                return None
            if u_les.shape[-3:] != (expected_n_les, expected_n_les, expected_n_les):
                return None
            if not np.isfinite(times).all():
                return None
            u0 = u_les[0]
            b0 = b_les[0]
            if not (np.isfinite(u0).all() and np.isfinite(b0).all()):
                return None
            if not (np.isfinite(u_les[-1]).all() and np.isfinite(b_les[-1]).all()):
                return None
            return torch.from_numpy(u0.copy()), torch.from_numpy(b0.copy())
    except Exception:
        return None


def generate_mhd_dataset(
    datasets_dir: Union[str, Path],
    raw_dir: Union[str, Path],
    *,
    master_seed: int = 2026,
    regime_ids: Optional[Sequence[str]] = None,
    scale_override: Optional[Mapping[str, Any]] = None,
    device: str = "cpu",
    dtype: str = "float64",
    save_dtype: str = "float32",
    resume: bool = True,
    write_manifest: bool = True,
    batch_size_128: int = 8,
    batch_size_256: int = 2,
    shard_rank: int = 0,
    shard_world: int = 1,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Generate disjoint, SHA-256 audited MHD DNS->LES datasets with strict storage split.

    Large `.npz` trajectories are written atomically strictly under ``datasets_dir``,
    while manifests, zero-leakage certificate, and ``train``-only floors are written
    strictly under ``raw_dir``.

    When ``resume=True``, existing valid `.npz` files are skipped and reused.
    When ``write_manifest=False``, manifest/certificate emission is skipped so
    parallel GPU shards can run concurrently before a final single-process
    ``resume=True, write_manifest=True`` assembly pass.
    ``shard_rank`` / ``shard_world`` partition trajectories round-robin inside
    each ``(n_dns, round(t_end))`` cost bucket for balanced multi-GPU DNS.
    """
    if isinstance(shard_world, bool) or not isinstance(shard_world, int) or shard_world < 1:
        raise ValueError(f"shard_world must be an int >= 1, got {shard_world!r}")
    if isinstance(shard_rank, bool) or not isinstance(shard_rank, int) or not (0 <= shard_rank < shard_world):
        raise ValueError(f"shard_rank must satisfy 0 <= shard_rank < {shard_world}, got {shard_rank!r}")
    if shard_world > 1 and write_manifest:
        raise ValueError("write_manifest must be False when shard_world > 1")

    ds_root = Path(datasets_dir)
    raw_root = Path(raw_dir)
    ds_root.mkdir(parents=True, exist_ok=True)
    if write_manifest:
        raw_root.mkdir(parents=True, exist_ok=True)

    torch_dtype = torch.float64 if dtype == "float64" else torch.float32
    np_save_dtype = np.float32 if save_dtype == "float32" else np.float64

    selected = list(regime_ids) if regime_ids is not None else list(MHD_REGIMES.keys())
    ovr = dict(scale_override) if scale_override is not None else {}

    manifest = DisjointSplitManifest(
        name="mhd_v2_disjoint_dataset",
        master_seed=master_seed,
        metadata={
            "datasets_dir": str(ds_root),
            "raw_dir": str(raw_root),
            "scale_override": ovr,
            "compute_dtype": dtype,
            "save_dtype": save_dtype,
        },
    )

    train_u0_b0: List[Tuple[torch.Tensor, torch.Tensor]] = []
    file_records: List[Dict[str, Any]] = []
    split_fps: Dict[str, Tuple[List[str], int, RegimeSpec]] = {}
    total_bytes = 0
    total_trajs = 0
    skipped_existing = 0
    generated_count = 0
    min_k_max_eta_all = float("inf")
    bucket_counters: Dict[Tuple[int, int], int] = {}

    for rid in selected:
        if rid not in MHD_REGIMES:
            raise ValueError(f"Unknown regime_id {rid!r}; valid: {sorted(MHD_REGIMES)}")
        cfg = MHD_REGIMES[rid]
        n_dns = int(ovr.get("n_dns", cfg.n_dns))
        n_les_p = int(ovr.get("n_les_primary", cfg.n_les_primary))
        n_les_s = ovr.get("n_les_secondary", cfg.n_les_secondary)
        if n_les_s is not None:
            n_les_s = int(n_les_s)
            if n_les_s > n_dns:
                n_les_s = None
        if n_les_p > n_dns:
            n_les_p = n_dns
        n_snaps_ovr = ovr.get("n_snapshots")
        n_snaps = int(n_snaps_ovr) if n_snaps_ovr is not None else cfg.n_snapshots
        dt_dns_ovr = ovr.get("dt_dns")
        t_end_ovr = ovr.get("t_end")
        spinup_ovr = ovr.get("spinup_tau0")

        # Keep split naming compatible with DisjointSplitManifest ("ood_*" for OOD).
        split_prefix = f"ood_{rid.lower().replace('-', '_')}" if cfg.split_kind == "ood" else rid.lower()

        for sub in cfg.sub_regimes:
            if "n_per_split" in ovr:
                # Smoke override: compact per-split counts.
                if cfg.split_kind == "ood":
                    counts = {"test": int(ovr["n_per_split"])}
                else:
                    counts = {
                        "train": int(ovr["n_per_split"]),
                        "val": max(1, int(ovr.get("n_val", 1))),
                        "id_test": max(1, int(ovr.get("n_test", 1))),
                    }
            else:
                counts = {
                    "train": sub.n_train,
                    "val": sub.n_val,
                    "id_test" if cfg.split_kind == "id" else "test": sub.n_test,
                }

            t_end = float(t_end_ovr) if t_end_ovr is not None else sub.t_end
            spinup_t = float(spinup_ovr) if spinup_ovr is not None else sub.spinup_tau0
            default_dt = min(0.02, 0.35 * (TWO_PI / float(n_dns)) / 2.5)
            dt_dns = float(dt_dns_ovr) if dt_dns_ovr is not None else default_dt
            n_steps = max(1, int(round(t_end / dt_dns)))
            dt_actual = t_end / float(n_steps)
            n_spin = max(0, int(round(spinup_t / dt_actual))) if spinup_t > 0.0 else 0
            snap_steps = _select_snapshot_steps(n_steps, n_snaps)
            cost_key = (n_dns, int(round(t_end)))
            solver: Optional[MhdSpectralDNS] = None

            split_batch_size = int(batch_size_256 if n_dns >= 256 else batch_size_128)
            if split_batch_size < 1:
                raise ValueError(f"batch size must be >= 1, got {split_batch_size}")

            for split_name, n_traj in counts.items():
                if n_traj <= 0:
                    continue
                if cfg.split_kind == "ood":
                    m_split = f"{split_prefix}_{sub.name.lower()}"
                else:
                    m_split = f"{split_prefix}_{sub.name.lower()}_{split_name}"

                derived = derive_split_seed(master_seed, m_split, index=0)
                out_dir = ds_root / rid / split_name
                out_dir.mkdir(parents=True, exist_ok=True)

                idx_to_fp: Dict[int, str] = {}
                idx_to_record: Dict[int, Dict[str, Any]] = {}
                idx_to_train_ic: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                pending: List[Tuple[int, int, Path, float]] = []

                for idx in range(n_traj):
                    slot = bucket_counters.get(cost_key, 0)
                    bucket_counters[cost_key] = slot + 1
                    if shard_world > 1 and (slot % shard_world) != shard_rank:
                        continue

                    traj_seed = derive_split_seed(master_seed, m_split, index=idx)
                    npz_path = out_dir / f"{sub.name.lower()}_traj_{idx:04d}.npz"

                    if resume and npz_path.is_file():
                        reused = _try_load_valid_npz_ic(
                            npz_path,
                            expected_n_les=n_les_p,
                            expected_n_snaps=len(snap_steps),
                        )
                        if reused is not None:
                            u_les_t0, b_les_t0 = reused
                            if split_name == "train":
                                idx_to_train_ic[idx] = (u_les_t0, b_les_t0)
                            ic_fp = fingerprint_sample(
                                {
                                    "u0": u_les_t0.numpy().astype(np_save_dtype),
                                    "b0": b_les_t0.numpy().astype(np_save_dtype),
                                }
                            )
                            idx_to_fp[idx] = ic_fp
                            fsize = npz_path.stat().st_size
                            total_bytes += fsize
                            total_trajs += 1
                            skipped_existing += 1
                            idx_to_record[idx] = {
                                "relpath": str(npz_path.relative_to(ds_root)),
                                "regime_id": rid,
                                "sub_regime": sub.name,
                                "split": split_name,
                                "index": idx,
                                "seed": traj_seed,
                                "size_bytes": fsize,
                                "sha256": _file_sha256(npz_path),
                                "ic_fingerprint": ic_fp,
                            }
                            if verbose:
                                print(f"[mhd_datasets] resumed {npz_path.name} ({fsize/1e6:.2f} MB)")
                            continue
                        if verbose:
                            print(f"[mhd_datasets] regenerating corrupt/mismatched {npz_path.name}")

                    sc = _subsample_forcing_sigma_c(traj_seed, sub.sigma_c) if sub.forcing_kind == "r2" else 0.0
                    pending.append((idx, traj_seed, npz_path, sc))

                # Execute pending uncached trajectories in batched GPU/CPU rollouts.
                if pending and solver is None:
                    solver = MhdSpectralDNS(
                        n=n_dns,
                        nu=sub.nu,
                        eta=sub.eta,
                        mu_1=sub.mu_1,
                        device=device,
                        dtype=torch_dtype,
                    )
                for start in range(0, len(pending), split_batch_size):
                    chunk = pending[start : start + split_batch_size]
                    u0_list: List[torch.Tensor] = []
                    b0_list: List[torch.Tensor] = []
                    f_spin_list: List[Any] = []
                    f_main_list: List[Any] = []
                    for idx, traj_seed, _, sc in chunk:
                        u0_i, b0_i = sample_regime_ic(
                            sub.forcing_kind if sub.forcing_kind in ("r1a", "r1b", "r2", "r3", "r4") else "r3",
                            seed=traj_seed,
                            n=n_dns,
                            sigma_m=sub.sigma_m,
                            sigma_c=sc,
                            device=device,
                            dtype=torch_dtype,
                        )
                        u0_list.append(u0_i)
                        b0_list.append(b0_i)
                        if n_spin > 0:
                            f_spin_list.append(
                                generate_ou_forcing(
                                    sub.forcing_kind if sub.is_forced else "none",
                                    n_steps=n_spin,
                                    dt=dt_actual,
                                    seed=derive_split_seed(master_seed, f"{m_split}_spin", index=idx),
                                    k_c_cap=max(1, n_les_p // 3),
                                    eps_f=sub.eps_f if sub.is_forced else 0.0,
                                    tau_f=sub.tau_f,
                                    sigma_m=sub.sigma_m,
                                    sigma_c=sc,
                                    dtype=torch_dtype,
                                )
                                if sub.is_forced
                                else None
                            )
                        f_main_list.append(
                            generate_ou_forcing(
                                sub.forcing_kind if sub.is_forced else "none",
                                n_steps=n_steps,
                                dt=dt_actual,
                                seed=derive_split_seed(master_seed, f"{m_split}_force", index=idx),
                                k_c_cap=max(1, n_les_p // 3),
                                eps_f=sub.eps_f if sub.is_forced else 0.0,
                                tau_f=sub.tau_f,
                                sigma_m=sub.sigma_m,
                                sigma_c=sc,
                                dtype=torch_dtype,
                            )
                        )

                    u0_batch = torch.stack(u0_list, dim=0)
                    b0_batch = torch.stack(b0_list, dim=0)

                    # Spin-up phase (zero DNS leakage; t=0 snapshot is taken post spin-up).
                    if n_spin > 0:
                        spin_res = solver.rollout(
                            u0_batch,
                            b0_batch,
                            n_steps=n_spin,
                            dt=dt_actual,
                            forcing_list=f_spin_list if sub.is_forced else None,
                            snapshot_steps=[n_spin],
                            method="if_rk4",
                            compute_resolution_hist=False,
                        )
                        u0_batch = spin_res["u"][-1]
                        b0_batch = spin_res["b"][-1]

                    roll = solver.rollout(
                        u0_batch,
                        b0_batch,
                        n_steps=n_steps,
                        dt=dt_actual,
                        forcing_list=f_main_list if sub.is_forced else None,
                        snapshot_steps=snap_steps,
                        method="if_rk4",
                        les_size_primary=n_les_p,
                        les_size_secondary=n_les_s,
                    )

                    if roll["k_max_eta_min_hist"]:
                        min_k_max_eta_all = min(min_k_max_eta_all, min(roll["k_max_eta_min_hist"]))

                    times_np = roll["times"].cpu().numpy().astype(np.float64)
                    u_batch_np = roll["u"].detach().cpu().numpy().astype(np_save_dtype)      # (T, B_c, 3, N, N, N)
                    b_batch_np = roll["b"].detach().cpu().numpy().astype(np_save_dtype)
                    es_batch_np = (
                        roll["e_sgs_true"].detach().cpu().numpy().astype(np_save_dtype)
                        if "e_sgs_true" in roll
                        else None
                    )
                    us_batch_np = (
                        roll["u_sec"].detach().cpu().numpy().astype(np_save_dtype)
                        if "u_sec" in roll
                        else None
                    )
                    bs_batch_np = (
                        roll["b_sec"].detach().cpu().numpy().astype(np_save_dtype)
                        if "b_sec" in roll
                        else None
                    )

                    for bi, (idx, traj_seed, npz_path, sc) in enumerate(chunk):
                        u_t0_np = u_batch_np[0, bi]
                        b_t0_np = b_batch_np[0, bi]
                        if split_name == "train":
                            idx_to_train_ic[idx] = (
                                torch.from_numpy(u_t0_np.copy()),
                                torch.from_numpy(b_t0_np.copy()),
                            )
                        ic_fp = fingerprint_sample({"u0": u_t0_np, "b0": b_t0_np})
                        idx_to_fp[idx] = ic_fp

                        forcing_i = f_main_list[bi]
                        save_dict: Dict[str, Any] = {
                            "times": times_np,
                            "u_les": u_batch_np[:, bi],
                            "b_les": b_batch_np[:, bi],
                            "nu": np.array(sub.nu, dtype=np.float64),
                            "eta": np.array(sub.eta, dtype=np.float64),
                            "mu_1": np.array(sub.mu_1, dtype=np.float64),
                            "dt_dns": np.array(dt_actual, dtype=np.float64),
                            "n_steps": np.array(n_steps, dtype=np.int64),
                            "k_c_primary": np.array(n_les_p // 3, dtype=np.int64),
                            "is_forced": np.array(sub.is_forced, dtype=np.bool_),
                            "is_helical": np.array(sub.is_helical, dtype=np.bool_),
                            "sigma_m": np.array(sub.sigma_m, dtype=np.float64),
                            "sigma_c": np.array(sc, dtype=np.float64),
                            **forcing_i.to_numpy_dict(),
                        }
                        if es_batch_np is not None:
                            save_dict["e_sgs_true"] = es_batch_np[:, bi]
                        if us_batch_np is not None and bs_batch_np is not None:
                            save_dict["u_les_sec"] = us_batch_np[:, bi]
                            save_dict["b_les_sec"] = bs_batch_np[:, bi]
                            save_dict["k_c_secondary"] = np.array(int(n_les_s) // 3, dtype=np.int64)

                        _save_npz_atomic(npz_path, save_dict)
                        fsize = npz_path.stat().st_size
                        total_bytes += fsize
                        total_trajs += 1
                        generated_count += 1
                        idx_to_record[idx] = {
                            "relpath": str(npz_path.relative_to(ds_root)),
                            "regime_id": rid,
                            "sub_regime": sub.name,
                            "split": split_name,
                            "index": idx,
                            "seed": traj_seed,
                            "size_bytes": fsize,
                            "sha256": _file_sha256(npz_path),
                            "ic_fingerprint": ic_fp,
                        }
                        if verbose:
                            print(f"[mhd_datasets] saved {npz_path.name} ({fsize/1e6:.2f} MB)")

                if write_manifest:
                    fps = [idx_to_fp[i] for i in range(n_traj)]
                    for i in range(n_traj):
                        file_records.append(idx_to_record[i])
                        if i in idx_to_train_ic:
                            train_u0_b0.append(idx_to_train_ic[i])

                    reg_spec = cfg.to_split_regime()
                    # If overridden in smoke mode, reflect actual n_dns/t_end in manifest metadata.
                    if ovr:
                        reg_params = dict(reg_spec.parameters)
                        reg_params["n_dns"] = n_dns
                        reg_params["horizon_range"] = [t_end, t_end]
                        reg_spec = RegimeSpec(
                            name=reg_spec.name,
                            split_kind=reg_spec.split_kind,
                            parameters=reg_params,
                            description=reg_spec.description,
                            ood_axes=reg_spec.ood_axes,
                        )
                    split_fps[m_split] = (fps, derived, reg_spec)
                else:
                    for i in sorted(idx_to_record):
                        file_records.append(idx_to_record[i])
                        if i in idx_to_train_ic:
                            train_u0_b0.append(idx_to_train_ic[i])

    if not write_manifest:
        return {
            "write_manifest": False,
            "resume": bool(resume),
            "shard_rank": shard_rank,
            "shard_world": shard_world,
            "regime_ids": selected,
            "total_trajectories": total_trajs,
            "generated_count": generated_count,
            "skipped_existing": skipped_existing,
            "total_bytes_datasets": total_bytes,
        }

    # Register all splits and enforce strict zero leakage.
    for m_split, (fps, derived, reg_spec) in split_fps.items():
        manifest.add_split_fingerprints(
            name=m_split,
            fingerprints=fps,
            derived_seed=derived,
            regime=reg_spec,
        )

    cert_path = raw_root / "mhd_zero_leakage_cert.json"
    require_ood_sep = not bool(ovr)  # smoke overrides may collapse grids/horizons
    leakage_cert = assert_zero_leakage(
        manifest,
        require_ood_regime_separation=require_ood_sep,
        check_intra_split_duplicates=True,
        certificate_path=cert_path,
    )

    floors = compute_train_floors(train_u0_b0) if train_u0_b0 else {}
    manifest_payload = manifest.to_dict(include_fingerprints=True)
    manifest_payload["train_floors"] = floors
    manifest_payload["total_trajectories"] = total_trajs
    manifest_payload["generated_count"] = generated_count
    manifest_payload["skipped_existing"] = skipped_existing
    manifest_payload["total_bytes_datasets"] = total_bytes
    if math.isfinite(min_k_max_eta_all):
        manifest_payload["min_k_max_eta_min_observed"] = min_k_max_eta_all
    manifest_payload["files"] = file_records

    manifest_path = raw_root / "mhd_split_manifest.json"
    manifest_sha = _write_json_strict_atomic(manifest_path, manifest_payload)

    sha_index_path = raw_root / "mhd_dataset_sha256.json"
    _write_json_strict_atomic(
        sha_index_path,
        {
            "total_trajectories": total_trajs,
            "total_bytes": total_bytes,
            "manifest_sha256": manifest_sha,
            "files": [{"relpath": r["relpath"], "size_bytes": r["size_bytes"], "sha256": r["sha256"]} for r in file_records],
        },
    )

    return {
        "write_manifest": True,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "leakage_cert_path": str(cert_path),
        "leakage_status": leakage_cert["status"],
        "sha_index_path": str(sha_index_path),
        "train_floors": floors,
        "total_trajectories": total_trajs,
        "generated_count": generated_count,
        "skipped_existing": skipped_existing,
        "total_bytes_datasets": total_bytes,
        "split_count": len(manifest.splits),
    }


def load_mhd_trajectory_npz(path: Union[str, Path]) -> Dict[str, Any]:
    """Load one saved `.npz` trajectory into PyTorch tensors + scalar metadata."""
    with np.load(path, allow_pickle=False) as npz:
        out: Dict[str, Any] = {
            "times": torch.from_numpy(npz["times"].astype(np.float64)),
            "u_les": torch.from_numpy(npz["u_les"].copy()),
            "b_les": torch.from_numpy(npz["b_les"].copy()),
            "nu": float(npz["nu"]),
            "eta": float(npz["eta"]),
            "mu_1": float(npz["mu_1"]),
            "dt_dns": float(npz["dt_dns"]),
            "n_steps": int(npz["n_steps"]),
            "k_c_primary": int(npz["k_c_primary"]),
            "is_forced": bool(npz["is_forced"]),
            "is_helical": bool(npz["is_helical"]),
            "sigma_m": float(npz["sigma_m"]),
            "sigma_c": float(npz["sigma_c"]),
            "forcing_modes_k": torch.from_numpy(npz["forcing_modes_k"].astype(np.int64)),
            "forcing_fu_amps": torch.from_numpy(npz["forcing_fu_amps"].copy()),
            "forcing_fb_amps": torch.from_numpy(npz["forcing_fb_amps"].copy()),
            "forcing_dt": float(npz["forcing_dt"]),
        }
        if "e_sgs_true" in npz:
            out["e_sgs_true"] = torch.from_numpy(npz["e_sgs_true"].copy())
        if "u_les_sec" in npz:
            out["u_les_sec"] = torch.from_numpy(npz["u_les_sec"].copy())
            out["b_les_sec"] = torch.from_numpy(npz["b_les_sec"].copy())
            out["k_c_secondary"] = int(npz["k_c_secondary"])
    return out
