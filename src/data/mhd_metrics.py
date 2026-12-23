"""Exact canonical ``J_LES`` metrics, secondary diagnostics, and MHD conservation verifier.

Verbatim implementation of ``ARCHITECTURE_MATH_SPEC.md`` §7.2(2) and
``audits/ideation_proposal.md`` §5.2:
- ``J_LES = 0.20*E_log_Eu + 0.20*E_log_EB + 0.25*E_Hm + 0.20*E_Hc + 0.15*E_PDF_j``
- Non-helical control ``R4`` renormalized weights: ``(0.35, 0.35, 0.0, 0.10, 0.20)``
- Strictly ``log10`` with ``train``-split-fixed floors ``(eps_E, eps_H, eps_j)``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .mhd_dns import (
    _coulomb_A_hat,
    _cross_vec,
    _curl_hat,
    compute_invariants,
    get_spectral_grid,
)
from .verifier_base import (
    ExactVerifier,
    VerificationCertificate,
    VerificationCheck,
    check_finite_no_nan,
)

J_LES_WEIGHTS_DEFAULT: Tuple[float, float, float, float, float] = (0.20, 0.20, 0.25, 0.20, 0.15)
J_LES_WEIGHTS_R4: Tuple[float, float, float, float, float] = (0.35, 0.35, 0.0, 0.10, 0.20)


def compute_isotropic_spectra(
    u: torch.Tensor,
    b: torch.Tensor,
    *,
    k_c: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Compute exact Parseval-normalized isotropic shell spectra for ``k in [1..k_c]``.

    Input ``u, b``: shape ``(3, N, N, N)`` on periodic ``[0, 2*pi)^3``.
    Normalization matches box integrals ``dV * sum_x``:
    ``sum_k E_u(k) == 0.5 * dV * sum_x |u|^2``,
    ``sum_k H_m(k) == dV * sum_x A.b``,
    ``sum_k H_c(k) == dV * sum_x u.b``.
    """
    if u.ndim != 4 or u.shape[0] != 3 or b.shape != u.shape:
        raise ValueError(f"Expected matching (3, N, N, N) tensors, got {tuple(u.shape)} and {tuple(b.shape)}")
    n = u.shape[-1]
    u64 = u.to(torch.float64)
    b64 = b.to(torch.float64)
    grid = get_spectral_grid(n, device=u64.device, dtype=torch.float64)
    kc = int(grid.k_c if k_c is None else k_c)
    if kc < 1:
        raise ValueError(f"k_c must be >= 1, got {kc}")

    u_hat = torch.fft.fftn(u64, dim=(-3, -2, -1))
    b_hat = torch.fft.fftn(b64, dim=(-3, -2, -1))
    a_hat = _coulomb_A_hat(b_hat, grid)
    om_hat = _curl_hat(u_hat, grid)

    # Parseval factor converting sum_k |f_hat|^2 to box integral dV * sum_x |f|^2:
    # dV = (2*pi)^3 / N^3, and sum_x |f|^2 = (1/N^3) sum_k |f_hat|^2.
    pf = grid.dv / (float(n) ** 3)
    eu_mode = 0.5 * pf * (u_hat.abs() ** 2).sum(dim=0)
    eb_mode = 0.5 * pf * (b_hat.abs() ** 2).sum(dim=0)
    hm_mode = pf * (a_hat.conj() * b_hat).sum(dim=0).real
    hc_mode = pf * (u_hat.conj() * b_hat).sum(dim=0).real
    hk_mode = pf * (u_hat.conj() * om_hat).sum(dim=0).real

    shell = grid.k_shell.reshape(-1)
    active = (shell >= 1) & (shell <= kc)
    s_idx = shell[active] - 1

    eu_k = torch.zeros(kc, dtype=torch.float64, device=u64.device)
    eb_k = torch.zeros(kc, dtype=torch.float64, device=u64.device)
    hm_k = torch.zeros(kc, dtype=torch.float64, device=u64.device)
    hc_k = torch.zeros(kc, dtype=torch.float64, device=u64.device)
    hk_k = torch.zeros(kc, dtype=torch.float64, device=u64.device)

    eu_k.scatter_add_(0, s_idx, eu_mode.reshape(-1)[active])
    eb_k.scatter_add_(0, s_idx, eb_mode.reshape(-1)[active])
    hm_k.scatter_add_(0, s_idx, hm_mode.reshape(-1)[active])
    hc_k.scatter_add_(0, s_idx, hc_mode.reshape(-1)[active])
    hk_k.scatter_add_(0, s_idx, hk_mode.reshape(-1)[active])

    k_bins = torch.arange(1, kc + 1, dtype=torch.float64, device=u64.device)
    return {
        "k": k_bins,
        "E_u": eu_k,
        "E_b": eb_k,
        "H_m": hm_k,
        "H_c": hc_k,
        "H_k": hk_k,
    }


def compute_spectral_hm_flux(
    u: torch.Tensor,
    b: torch.Tensor,
    *,
    k_c: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact shell magnetic helicity transfer ``T_{H_m}(k)`` and upscale flux ``Pi_{H_m}(k)``.

    Ideal magnetic helicity equation: ``dH_m/dt = 2 <b, u x b>``, so mode-wise
    transfer is ``2 * Re(b_hat^*(k) . P_{2/3}(u x b)_hat(k))``.
    """
    if u.ndim != 4 or u.shape[0] != 3 or b.shape != u.shape:
        raise ValueError(f"Expected matching (3, N, N, N) tensors, got {tuple(u.shape)} and {tuple(b.shape)}")
    n = u.shape[-1]
    u64 = u.to(torch.float64)
    b64 = b.to(torch.float64)
    grid = get_spectral_grid(n, device=u64.device, dtype=torch.float64)
    kc = int(grid.k_c if k_c is None else k_c)

    b_hat = _project_clean_hat_local(torch.fft.fftn(b64, dim=(-3, -2, -1)), grid)
    emf_hat = torch.fft.fftn(_cross_vec(u64, b64), dim=(-3, -2, -1)) * grid.dealias_mask
    pf = grid.dv / (float(n) ** 3)
    t_mode = 2.0 * pf * (b_hat.conj() * emf_hat).sum(dim=0).real

    shell = grid.k_shell.reshape(-1)
    active = (shell >= 1) & (shell <= kc)
    s_idx = shell[active] - 1
    t_hm_k = torch.zeros(kc, dtype=torch.float64, device=u64.device)
    t_hm_k.scatter_add_(0, s_idx, t_mode.reshape(-1)[active])

    # Cumulative flux from high k (> K) into low k (<= K): positive means upscale cascade into <= K.
    pi_hm_k = torch.flip(torch.cumsum(torch.flip(t_hm_k, dims=[0]), dim=0), dims=[0])
    lo = 1
    hi = min(5, kc)
    t_k2_5 = float(t_hm_k[lo:hi].sum().item()) if hi > lo else 0.0
    return {
        "k": list(range(1, kc + 1)),
        "T_Hm_k": [float(x) for x in t_hm_k.tolist()],
        "Pi_Hm_k": [float(x) for x in pi_hm_k.tolist()],
        "T_Hm_sum": float(t_hm_k.sum().item()),
        "T_Hm_k2_5": t_k2_5,
    }


def _project_clean_hat_local(f_hat: torch.Tensor, grid: Any) -> torch.Tensor:
    masked = f_hat * grid.dealias_mask
    k_dot_f = (grid.k * masked).sum(dim=-4, keepdim=True)
    return (masked - k_dot_f * grid.inv_k2 * grid.k) * grid.dealias_mask


def compute_wasserstein_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    """Exact empirical 1D Wasserstein-1 distance (zero external deps)."""
    xs = torch.sort(x.reshape(-1).to(torch.float64))[0]
    ys = torch.sort(y.reshape(-1).to(torch.float64))[0]
    nx = xs.shape[0]
    ny = ys.shape[0]
    if nx == 0 or ny == 0:
        raise ValueError("Wasserstein-1 inputs must be non-empty")
    if nx == ny:
        return float((xs - ys).abs().mean().item())

    # Exact CDF integral for unequal sample sizes (e.g. 32^3 vs 64^3).
    all_vals = torch.sort(torch.cat((xs, ys), dim=0))[0]
    deltas = all_vals[1:] - all_vals[:-1]
    if deltas.numel() == 0:
        return 0.0
    mid = all_vals[:-1]
    cdf_x = torch.searchsorted(xs, mid, right=True).to(torch.float64) / float(nx)
    cdf_y = torch.searchsorted(ys, mid, right=True).to(torch.float64) / float(ny)
    return float(((cdf_x - cdf_y).abs() * deltas).sum().item())


def compute_kurtosis(x: torch.Tensor) -> float:
    """Exact Pearson kurtosis ``E[x^4] / (E[x^2])^2`` for non-negative ``|j|`` or signed field."""
    flat = x.reshape(-1).to(torch.float64)
    m2 = float((flat * flat).mean().item())
    if m2 <= 1e-30:
        return 0.0
    m4 = float((flat.pow(4)).mean().item())
    return m4 / (m2 * m2)


def _current_magnitude(b: torch.Tensor) -> torch.Tensor:
    b64 = b.to(torch.float64)
    grid = get_spectral_grid(b64.shape[-1], device=b64.device, dtype=torch.float64)
    j_hat = _curl_hat(torch.fft.fftn(b64, dim=(-3, -2, -1)), grid)
    j = torch.fft.ifftn(j_hat, dim=(-3, -2, -1)).real
    return torch.sqrt((j * j).sum(dim=0))


def _resolve_active_indices(
    regime: str,
    times: Sequence[float],
    dns_energies: Sequence[float],
    *,
    active_window: Optional[Tuple[float, float]] = None,
    allow_short_window_fallback: bool = False,
) -> Tuple[List[int], bool]:
    r_up = regime.upper().strip()
    if active_window is not None:
        t_lo, t_hi = float(active_window[0]), float(active_window[1])
        idx = [i for i, t in enumerate(times) if t_lo - 1e-12 <= t <= t_hi + 1e-12]
        return idx, False

    if r_up.startswith("OOD-3") or r_up.startswith("OOD3"):
        idx = [i for i, t in enumerate(times) if 10.0 - 1e-12 <= t <= 100.0 + 1e-12]
    elif r_up in ("R1B", "R4") or "R1B" in r_up or r_up.endswith("_R4"):
        e0 = max(float(dns_energies[0]), 1e-30)
        idx = [
            i for i, (t, e) in enumerate(zip(times, dns_energies))
            if t >= 1.0 - 1e-12 and (e / e0) >= 0.05
        ]
    else:
        idx = [i for i, t in enumerate(times) if 2.0 - 1e-12 <= t <= 20.0 + 1e-12]

    if idx:
        return idx, False
    if allow_short_window_fallback:
        fallback = list(range(1, len(times))) if len(times) > 1 else [0]
        return fallback, True
    raise ValueError(
        f"No snapshots fall inside the canonical active window for regime={regime!r} "
        f"(times range [{min(times)}, {max(times)}]); pass active_window or allow_short_window_fallback=True"
    )


def compute_j_les(
    les_traj: Mapping[str, torch.Tensor],
    dns_traj: Mapping[str, torch.Tensor],
    floors: Mapping[str, float],
    regime: str,
    *,
    k_c: Optional[int] = None,
    times: Optional[Sequence[float]] = None,
    active_window: Optional[Tuple[float, float]] = None,
    allow_short_window_fallback: bool = False,
) -> Dict[str, Any]:
    """Compute exact verbatim ``J_LES`` (lower is better) per ``ARCHITECTURE_MATH_SPEC.md`` §7.2(2).

    ``les_traj`` and ``dns_traj`` are dicts containing ``"u"`` and ``"b"`` tensors of shape
    ``(T, 3, N, N, N)``. If ``les_traj`` contains any non-finite value, returns
    ``{"diverged": True, "j_les": None, ...}`` (strictly JSON-finite).
    """
    u_les, b_les = les_traj["u"], les_traj["b"]
    u_dns, b_dns = dns_traj["u"], dns_traj["b"]
    if u_les.shape != u_dns.shape or b_les.shape != b_dns.shape:
        raise ValueError(
            f"Trajectory shape mismatch: LES {tuple(u_les.shape)} vs DNS {tuple(u_dns.shape)}"
        )
    if u_les.ndim != 5 or u_les.shape[1] != 3:
        raise ValueError(f"Expected (T, 3, N, N, N) trajectories, got {tuple(u_les.shape)}")

    if not (torch.isfinite(u_les).all().item() and torch.isfinite(b_les).all().item()):
        return {
            "diverged": True,
            "j_les": None,
            "regime": regime,
            "reason": "non-finite values in LES trajectory",
        }

    t_len = u_les.shape[0]
    n = u_les.shape[-1]
    kc = int(n // 3 if k_c is None else k_c)
    t_seq = [float(x) for x in times] if times is not None else [float(x) for x in dns_traj.get("times", range(t_len))]
    if len(t_seq) != t_len:
        raise ValueError(f"times length ({len(t_seq)}) != trajectory length ({t_len})")

    dns_energies: List[float] = []
    for i in range(t_len):
        inv = compute_invariants(u_dns[i].to(torch.float64), b_dns[i].to(torch.float64))
        dns_energies.append(float(inv["E_tot"]))

    active_idx, used_fallback = _resolve_active_indices(
        regime,
        t_seq,
        dns_energies,
        active_window=active_window,
        allow_short_window_fallback=allow_short_window_fallback,
    )

    e_0_tr = float(floors["E_0_tr"])
    k_0 = float(floors.get("k_0", 2.0))
    eps_e = float(floors.get("eps_E", 1e-10 * e_0_tr))
    eps_h = float(floors.get("eps_H", 1e-10 * e_0_tr / k_0))
    eps_j = float(floors.get("eps_j", 1e-6 * float(floors["omega_0_tr"])))
    hm_floor = 0.05 * e_0_tr / k_0
    hc_floor = 1e-6 * e_0_tr

    e_log_eu_sum = 0.0
    e_log_eb_sum = 0.0
    e_hm_sum = 0.0
    e_hc_sum = 0.0
    e_pdf_j_sum = 0.0

    k_bins = torch.arange(1, kc + 1, dtype=torch.float64, device=u_les.device)
    for idx in active_idx:
        sp_les = compute_isotropic_spectra(u_les[idx], b_les[idx], k_c=kc)
        sp_dns = compute_isotropic_spectra(u_dns[idx], b_dns[idx], k_c=kc)

        e_log_eu_sum += float(
            torch.log10((sp_les["E_u"] + eps_e) / (sp_dns["E_u"] + eps_e)).abs().mean().item()
        )
        e_log_eb_sum += float(
            torch.log10((sp_les["E_b"] + eps_e) / (sp_dns["E_b"] + eps_e)).abs().mean().item()
        )

        hm_les_tot = float(sp_les["H_m"].sum().item())
        hm_dns_tot = float(sp_dns["H_m"].sum().item())
        abs_hm_les = sp_les["H_m"].abs()
        abs_hm_dns = sp_dns["H_m"].abs()
        kp_les = float(((k_bins * abs_hm_les).sum().item() + k_0 * eps_h) / (abs_hm_les.sum().item() + eps_h))
        kp_dns = float(((k_bins * abs_hm_dns).sum().item() + k_0 * eps_h) / (abs_hm_dns.sum().item() + eps_h))
        e_hm_sum += abs(hm_les_tot - hm_dns_tot) / max(abs(hm_dns_tot), hm_floor) + abs(
            math.log2(kp_les / kp_dns)
        )

        hc_les_tot = float(sp_les["H_c"].sum().item())
        hc_dns_tot = float(sp_dns["H_c"].sum().item())
        e_hc_sum += abs(hc_les_tot - hc_dns_tot) / max(dns_energies[idx], hc_floor)

        j_les = _current_magnitude(b_les[idx])
        j_dns = _current_magnitude(b_dns[idx])
        w1 = compute_wasserstein_1d(torch.log10(j_les + eps_j), torch.log10(j_dns + eps_j))
        kj_les = compute_kurtosis(j_les)
        kj_dns = compute_kurtosis(j_dns)
        e_pdf_j_sum += w1 + abs(kj_les - kj_dns) / max(kj_dns, 3.0)

    n_t = float(len(active_idx))
    e_log_eu = e_log_eu_sum / n_t
    e_log_eb = e_log_eb_sum / n_t
    e_hm = e_hm_sum / n_t
    e_hc = e_hc_sum / n_t
    e_pdf_j = e_pdf_j_sum / n_t

    r_up = regime.upper().strip()
    is_r4 = (r_up == "R4") or r_up.endswith("_R4")
    weights = J_LES_WEIGHTS_R4 if is_r4 else J_LES_WEIGHTS_DEFAULT
    w_eu, w_eb, w_hm, w_hc, w_j = weights
    j_les_val = w_eu * e_log_eu + w_eb * e_log_eb + w_hm * e_hm + w_hc * e_hc + w_j * e_pdf_j

    return {
        "diverged": False,
        "regime": regime,
        "k_c": kc,
        "weights": list(weights),
        "active_count": len(active_idx),
        "window_fallback": used_fallback,
        "E_log_Eu": e_log_eu,
        "E_log_EB": e_log_eb,
        "E_Hm": e_hm,
        "E_Hc": e_hc,
        "E_PDF_j": e_pdf_j,
        "j_les": j_les_val,
    }


def compute_short_horizon_rel_l2(
    les_traj: Mapping[str, torch.Tensor],
    dns_traj: Mapping[str, torch.Tensor],
    times: Sequence[float],
    *,
    t_range: Tuple[float, float] = (1.0, 5.0),
) -> Dict[str, Any]:
    """Secondary endpoint: phase-resolved relative L2 error on ``(u, b)`` over ``t_range``."""
    u_les, b_les = les_traj["u"], les_traj["b"]
    u_dns, b_dns = dns_traj["u"], dns_traj["b"]
    idx = [i for i, t in enumerate(times) if t_range[0] - 1e-12 <= float(t) <= t_range[1] + 1e-12]
    if not idx:
        idx = list(range(1, len(times))) if len(times) > 1 else [0]
    errs_u: List[float] = []
    errs_b: List[float] = []
    for i in idx:
        du = (u_les[i] - u_dns[i]).to(torch.float64)
        db = (b_les[i] - b_dns[i]).to(torch.float64)
        nu = torch.linalg.norm(u_dns[i].to(torch.float64)).clamp_min(1e-30)
        nb = torch.linalg.norm(b_dns[i].to(torch.float64)).clamp_min(1e-30)
        errs_u.append(float((torch.linalg.norm(du) / nu).item()))
        errs_b.append(float((torch.linalg.norm(db) / nb).item()))
    return {
        "t_range": [float(t_range[0]), float(t_range[1])],
        "count": len(idx),
        "rel_l2_u": sum(errs_u) / len(errs_u),
        "rel_l2_b": sum(errs_b) / len(errs_b),
        "rel_l2_mean": 0.5 * (sum(errs_u) + sum(errs_b)) / len(errs_u),
    }


class MhdConservationVerifier(ExactVerifier):
    """Exact verifier for hybrid 4-stage MHD LES trajectories and ledger invariants."""

    def verify(
        self,
        prediction: Any,
        reference: Any = None,
        *,
        subject_id: str = "mhd_rollout",
        forced: bool = False,
        ledger_tol: float = 1e-6,
        div_tol: float = 1e-6,
        e_sgs_tol: float = 1e-7,
        q_filt_ratio_tol: float = 0.01,
        require_zero_s1_fallback: bool = True,
        **kwargs: Any,
    ) -> VerificationCertificate:
        """Verify MHD conservation ledger, forced B8b bound, divergence, reservoir & Q_filt."""
        del reference, kwargs
        checks: List[VerificationCheck] = []

        e_tot = [float(x) for x in prediction["E_tot"]]
        q_mol = [float(x) for x in prediction.get("Q_mol", [0.0] * len(e_tot))]
        q_filt = [float(x) for x in prediction.get("Q_filt", [0.0] * len(e_tot))]
        checks.append(check_finite_no_nan(e_tot, name="e_tot_finite"))
        checks.append(check_finite_no_nan(q_mol, name="q_mol_finite"))
        checks.append(check_finite_no_nan(q_filt, name="q_filt_finite"))

        if all(math.isfinite(x) for x in e_tot + q_mol + q_filt) and e_tot:
            e0 = e_tot[0]
            if not forced:
                ledger = [et + qm + qf for et, qm, qf in zip(e_tot, q_mol, q_filt)]
                denom = max(abs(e0), 1e-12)
                max_rel = max(abs(val - e0) / denom for val in ledger)
                checks.append(
                    VerificationCheck(
                        name="unforced_ledger_conservation",
                        passed=(max_rel <= ledger_tol),
                        metric_value=max_rel,
                        threshold=ledger_tol,
                        details={"E_0": e0, "final_ledger": ledger[-1]},
                    )
                )
            else:
                cum_pin = [float(x) for x in prediction.get("cumulative_pin", [0.0] * len(e_tot))]
                if len(cum_pin) != len(e_tot):
                    raise ValueError("cumulative_pin length must match E_tot length")
                excess = [
                    et - (e0 + pin) for et, pin in zip(e_tot, cum_pin)
                ]
                max_excess = max(excess)
                bound_tol = ledger_tol * max(abs(e0), 1.0)
                checks.append(
                    VerificationCheck(
                        name="forced_b8b_energy_bound",
                        passed=(max_excess <= bound_tol),
                        metric_value=max_excess,
                        threshold=bound_tol,
                        details={"E_0": e0, "E_final": e_tot[-1], "cum_pin_final": cum_pin[-1]},
                    )
                )

        if "div_spec_max" in prediction:
            div_spec = [float(x) for x in prediction["div_spec_max"]]
            checks.append(check_finite_no_nan(div_spec, name="div_spec_finite"))
            if all(math.isfinite(x) for x in div_spec) and div_spec:
                mx = max(div_spec)
                checks.append(
                    VerificationCheck(
                        name="div_spec_solenoidal",
                        passed=(mx <= div_tol),
                        metric_value=mx,
                        threshold=div_tol,
                    )
                )

        if "div_fd_inc_max" in prediction:
            div_fd = [float(x) for x in prediction["div_fd_inc_max"]]
            checks.append(check_finite_no_nan(div_fd, name="div_fd_inc_finite"))
            if all(math.isfinite(x) for x in div_fd) and div_fd:
                mx = max(div_fd)
                checks.append(
                    VerificationCheck(
                        name="div_fd_inc_solenoidal",
                        passed=(mx <= div_tol),
                        metric_value=mx,
                        threshold=div_tol,
                    )
                )

        if "e_sgs_min" in prediction:
            emin_seq = [float(x) for x in prediction["e_sgs_min"]]
            checks.append(check_finite_no_nan(emin_seq, name="e_sgs_min_finite"))
            if all(math.isfinite(x) for x in emin_seq) and emin_seq:
                emin = min(emin_seq)
                checks.append(
                    VerificationCheck(
                        name="e_sgs_nonnegative",
                        passed=(emin >= -e_sgs_tol),
                        metric_value=emin,
                        threshold=-e_sgs_tol,
                    )
                )

        if "delta_e_diss_total" in prediction and q_filt:
            d_diss = float(prediction["delta_e_diss_total"])
            qf_tot = float(q_filt[-1])
            ratio = qf_tot / max(d_diss, 1e-12) if d_diss > 0.0 else (0.0 if qf_tot == 0.0 else 1.0)
            checks.append(
                VerificationCheck(
                    name="q_filt_ratio_gate",
                    passed=(math.isfinite(ratio) and ratio <= q_filt_ratio_tol),
                    metric_value=ratio if math.isfinite(ratio) else None,
                    threshold=q_filt_ratio_tol,
                    details={"Q_filt_total": qf_tot, "Delta_E_diss_total": d_diss},
                )
            )

        if "s1_fallback_count" in prediction:
            fb = int(prediction["s1_fallback_count"])
            passed = (fb == 0) if require_zero_s1_fallback else True
            checks.append(
                VerificationCheck(
                    name="s1_fallback_zero",
                    passed=passed,
                    metric_value=float(fb),
                    threshold=0.0,
                    details={"require_zero": bool(require_zero_s1_fallback)},
                )
            )

        return self.build_certificate(checks, subject_id=subject_id, metadata={"forced": bool(forced)})
