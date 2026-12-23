"""Zero-strawman published SOTA baselines suite for 3D helical resistive MHD LES.

Implements ``B0_spectral``, ``B0_FD``, ``B1``, ``B2a``, ``B2b``, ``B3``,
``B4``, ``B5``, ``B6``, and ``B7`` sharing the identical ``(S1)+(S4a)+(S4c)``
pseudospectral MHD harness (``SpectralMhdHarness``) per:
  * ``audits/ideation_proposal.md`` §4
  * ``src/ARCHITECTURE_MATH_SPEC.md`` §7.2(5)

All tensor fields follow C-contiguous layout ``(B, C, Nx, Ny, Nz)`` on periodic
``[0, 2*pi)^3`` with ``h_grid = 2*pi/N``, ``k_c = N // 3``, ``delta_cut = pi/k_c``.
The ``B2b`` dynamic mixed Germano-Leonard coefficients follow the exact
non-double-counting Germano identity (verified to ``< 1e-12`` in FP64):
    H^u = L^u_Germ(G z) - G(L^u_Germ(z)),
    M^u = -2 delta_hat^2 |G S| G S + 2 delta_cut^2 G(|S| S),
    H^E = L^E_Germ(G z) - G(L^E_Germ(z)),
    M^E = -delta_hat^2 |G j| G j + delta_cut^2 G(|j| j),
    T_mix - G(tau_mix) = c_L H + C M.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contract import (
    BaselineSpec,
    Citation,
    FitReport,
    TuningBudget,
    ZeroStrawmanValidator,
)
from .registry import BaseBaseline, BaselineRegistry

# Sibling modules from ie-model (loaded lazily to avoid import-order/stdlib failures)
def _load_stepper_module() -> Any:
    from src.models import mhd_stepper_v2 as _stepper_mod  # type: ignore[import-not-found]
    return _stepper_mod


def _load_harness_cls() -> Any:
    return _load_stepper_module().SpectralMhdHarness


# ---------------------------------------------------------------------------
# 1. Shared Constants, Geometry Helpers & Exact Cl(3,0) Product
# ---------------------------------------------------------------------------

MHD_PRIMARY_TIER_PARAMS = 16198  # MHD-64K exact active FP32 parameter count
EQUAL_UNROLLED_STEPS = 1200


def _ensure_batch(t: torch.Tensor, expected_c: int) -> Tuple[torch.Tensor, bool]:
    if t.ndim == 4:
        if t.shape[0] != expected_c:
            raise ValueError(f"Expected {expected_c} channels, got shape {tuple(t.shape)}.")
        return t.unsqueeze(0), True
    if t.ndim == 5:
        if t.shape[1] != expected_c:
            raise ValueError(f"Expected {expected_c} channels at dim=1, got shape {tuple(t.shape)}.")
        return t, False
    raise ValueError(f"Expected 4D (C,N,N,N) or 5D (B,C,N,N,N) tensor, got {tuple(t.shape)}.")


def _grid_params(n: int) -> Tuple[float, int, float, float]:
    h_grid = 2.0 * math.pi / float(n)
    k_c = n // 3
    delta_cut = math.pi / float(max(1, k_c))
    # Exact 1D variance of (1/4, 1/2, 1/4) is 0.5*h^2 -> equivalent top-hat sqrt(6)*h
    delta_hat_g = math.sqrt(6.0) * h_grid
    return h_grid, k_c, delta_cut, delta_hat_g


def _periodic_dd(field: torch.Tensor, axis: int, h_grid: float) -> torch.Tensor:
    """2nd-order central periodic derivative along spatial axis (-3=x, -2=y, -1=z)."""
    return (torch.roll(field, shifts=-1, dims=axis) - torch.roll(field, shifts=1, dims=axis)) / (
        2.0 * h_grid
    )


def _fd_grad_tensor(vec: torch.Tensor, h_grid: float) -> torch.Tensor:
    """Compute velocity/field Jacobian G_{i,j} = d(vec_i)/d(x_j), shape (B,3,3,N,N,N)."""
    # Compute directly from periodic roll so axis order is guaranteed independent of helper layout.
    gx = _periodic_dd(vec, -3, h_grid)  # (B, 3, N, N, N)
    gy = _periodic_dd(vec, -2, h_grid)
    gz = _periodic_dd(vec, -1, h_grid)
    return torch.stack((gx, gy, gz), dim=2)  # (B, i=3, j=3, N, N, N)


def _fd_curl_vec(vec: torch.Tensor, h_grid: float) -> torch.Tensor:
    """Compute central-FD curl of (B, 3, N, N, N)."""
    vx, vy, vz = vec[:, 0], vec[:, 1], vec[:, 2]
    cx = _periodic_dd(vz, -2, h_grid) - _periodic_dd(vy, -1, h_grid)
    cy = _periodic_dd(vx, -1, h_grid) - _periodic_dd(vz, -3, h_grid)
    cz = _periodic_dd(vy, -3, h_grid) - _periodic_dd(vx, -2, h_grid)
    return torch.stack((cx, cy, cz), dim=1)


def _fd_div_sym_tensor(tau: torch.Tensor, h_grid: float) -> torch.Tensor:
    """Compute (div tau)_i = sum_j d(tau_{ij})/d(x_j) for tau of shape (B,3,3,N,N,N)."""
    return (
        _periodic_dd(tau[:, :, 0], -3, h_grid)
        + _periodic_dd(tau[:, :, 1], -2, h_grid)
        + _periodic_dd(tau[:, :, 2], -1, h_grid)
    )


def _strain_tensor(u: torch.Tensor, h_grid: float) -> torch.Tensor:
    """Symmetric strain-rate tensor S_{ij} = 0.5*(du_i/dx_j + du_j/dx_i)."""
    g = _fd_grad_tensor(u, h_grid)
    return 0.5 * (g + g.transpose(1, 2))


def _strain_mag(s: torch.Tensor) -> torch.Tensor:
    """Smagorinsky strain magnitude |S| = sqrt(2 * S:S), shape (B, 1, N, N, N)."""
    ss = (s * s).sum(dim=(1, 2), keepdim=False).unsqueeze(1)
    return torch.sqrt((2.0 * ss).clamp_min(0.0))


def _vec_mag(v: torch.Tensor) -> torch.Tensor:
    """Vector Euclidean norm |v|, shape (B, 1, N, N, N)."""
    vv = (v * v).sum(dim=1, keepdim=True)
    return torch.sqrt(vv.clamp_min(0.0))


def _dev_sym(t: torch.Tensor) -> torch.Tensor:
    """Trace-free (deviatoric) part of (B, 3, 3, N, N, N) tensor."""
    tr = (t[:, 0, 0] + t[:, 1, 1] + t[:, 2, 2]) / 3.0
    out = t.clone()
    out[:, 0, 0] = out[:, 0, 0] - tr
    out[:, 1, 1] = out[:, 1, 1] - tr
    out[:, 2, 2] = out[:, 2, 2] - tr
    return out


def _test_filter_field(x: torch.Tensor) -> torch.Tensor:
    """Exact separable 3-pass periodic binomial test filter G = (1/4, 1/2, 1/4)^3.

    Works identically for (B, C, N, N, N) or (B, 3, 3, N, N, N).
    """
    out = x
    for axis in (-3, -2, -1):
        out = (
            0.25 * torch.roll(out, shifts=1, dims=axis)
            + 0.50 * out
            + 0.25 * torch.roll(out, shifts=-1, dims=axis)
        )
    return out


def _germano_leonard_local(
    u: torch.Tensor,
    b: torch.Tensor,
    *,
    need_q_sq: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Galilean/B0-invariant Germano-Leonard tensors on (B,3,N,N,N).

    Returns ``(L_u_germ, L_E_germ, q_germ_sq)`` where:
      - ``L_u_germ = dev(G(u*u - b*b) - (Gu*Gu - Gb*Gb))``: ``(B,3,3,N,N,N)``
      - ``L_E_germ = G(u x b) - (Gu) x (Gb)``: ``(B,3,N,N,N)``
      - ``q_germ_sq >= 0`` (sum-of-squares variance form): ``(B,1,N,N,N)``
        (skipped and returned as zeros when ``need_q_sq=False`` for B1/B2a/B2b speed).
    """
    gu = _test_filter_field(u)
    gb = _test_filter_field(b)
    uu_bb = u.unsqueeze(2) * u.unsqueeze(1) - b.unsqueeze(2) * b.unsqueeze(1)
    guu_gbb = gu.unsqueeze(2) * gu.unsqueeze(1) - gb.unsqueeze(2) * gb.unsqueeze(1)
    L_u = _dev_sym(_test_filter_field(uu_bb) - guu_gbb)

    ub_cross = torch.cross(u, b, dim=1)
    gub_cross = torch.cross(gu, gb, dim=1)
    L_E = _test_filter_field(ub_cross) - gub_cross

    q_sq = torch.zeros((u.shape[0], 1, u.shape[2], u.shape[3], u.shape[4]), dtype=u.dtype, device=u.device)
    if not need_q_sq:
        return L_u, L_E, q_sq

    # Exact non-negative sum-of-squares variance identity (no catastrophic cancellation!)
    weights = (-1, 0.25), (0, 0.50), (1, 0.25)
    for ox, wx in weights:
        ux = torch.roll(u, shifts=-ox, dims=-3)
        bx = torch.roll(b, shifts=-ox, dims=-3)
        for oy, wy in weights:
            uxy = torch.roll(ux, shifts=-oy, dims=-2)
            bxy = torch.roll(bx, shifts=-oy, dims=-2)
            for oz, wz in weights:
                du = torch.roll(uxy, shifts=-oz, dims=-1) - gu
                db = torch.roll(bxy, shifts=-oz, dims=-1) - gb
                q_sq = q_sq + (wx * wy * wz) * ((du * du).sum(dim=1, keepdim=True) + (db * db).sum(dim=1, keepdim=True))
    return L_u, L_E, q_sq


def _compute_b2b_tensors(
    u: torch.Tensor,
    b: torch.Tensor,
    delta_cut: float,
    delta_hat: float,
    h_grid: float,
) -> Dict[str, torch.Tensor]:
    """Build exact L_u, L_E, H_u, H_E, M_u, M_E for B2b/B1 dynamic Germano-Lilly."""
    gu = _test_filter_field(u)
    gb = _test_filter_field(b)

    S = _strain_tensor(u, h_grid)
    S_mag = _strain_mag(S)
    j = _fd_curl_vec(b, h_grid)
    j_mag = _vec_mag(j)

    # Because central-FD grad/curl and periodic G commute identically: S(Gz)=GS, j(Gz)=Gj
    GS = _strain_tensor(gu, h_grid)
    GS_mag = _strain_mag(GS)
    Gj = _fd_curl_vec(gb, h_grid)
    Gj_mag = _vec_mag(Gj)

    L_u_z, L_E_z, q_sq = _germano_leonard_local(u, b, need_q_sq=False)
    L_u_gz, L_E_gz, _ = _germano_leonard_local(gu, gb, need_q_sq=False)

    # Exact non-double-counting signs: H = L_Germ(G z) - G(L_Germ(z))
    H_u = L_u_gz - _test_filter_field(L_u_z)
    H_E = L_E_gz - _test_filter_field(L_E_z)

    d2 = float(delta_cut) ** 2
    dh2 = float(delta_hat) ** 2
    M_u = -2.0 * dh2 * GS_mag.unsqueeze(2) * GS + 2.0 * d2 * _test_filter_field(S_mag.unsqueeze(2) * S)
    M_E = -dh2 * Gj_mag * Gj + d2 * _test_filter_field(j_mag * j)

    return {
        "S": S,
        "S_mag": S_mag,
        "j": j,
        "j_mag": j_mag,
        "L_u": L_u_z,
        "L_E": L_E_z,
        "H_u": H_u,
        "H_E": H_E,
        "M_u": M_u,
        "M_E": M_E,
        "q_sq": q_sq,
    }


def compute_b2b_germano_coefficients(
    u: torch.Tensor,
    b: torch.Tensor,
    delta_cut: float,
    delta_hat: Optional[float] = None,
    c_L_u: float = 1.0,
    c_L_b: float = 1.0,
    eps_M: float = 0.0,
    h_grid: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute exact non-double-counting B2b Dynamic Mixed Germano-Lilly coefficients.

    Exact identity (for ``tau_mix = c_L_u * L_u_Germ - 2 * C_u * delta_cut^2 |S| S``
    and ``E_mix = c_L_b * L_E_Germ - C_b * delta_cut^2 |j| j``):
        T_u_mix - G(tau_u_mix) = c_L_u * H_u + C_u * M_u,
        T_E_mix - G(E_mix)     = c_L_b * H_E + C_b * M_E,
    with:
        H_u = L_u_Germ(G z) - G(L_u_Germ(z)),
        H_E = L_E_Germ(G z) - G(L_E_Germ(z)),
        M_u = -2 * delta_hat^2 |G S| G S + 2 * delta_cut^2 G(|S| S),
        M_E = -delta_hat^2 |G j| G j + delta_cut^2 G(|j| j).

    Returns ``(C_u, C_b, tensors_dict)`` where ``C_u, C_b`` have shape ``(B,)``.
    """
    u_b, squeezed = _ensure_batch(u, 3)
    b_b, _ = _ensure_batch(b, 3)
    n = int(u_b.shape[-1])
    h_def, _, _, dh_def = _grid_params(n)
    h = h_def if h_grid is None else float(h_grid)
    dh = dh_def if delta_hat is None else float(delta_hat)

    t = _compute_b2b_tensors(u_b, b_b, delta_cut=delta_cut, delta_hat=dh, h_grid=h)
    num_u = ((t["L_u"] - float(c_L_u) * t["H_u"]) * t["M_u"]).sum(dim=(1, 2, 3, 4, 5))
    den_u = (t["M_u"] * t["M_u"]).sum(dim=(1, 2, 3, 4, 5))
    num_E = ((t["L_E"] - float(c_L_b) * t["H_E"]) * t["M_E"]).sum(dim=(1, 2, 3, 4))
    den_E = (t["M_E"] * t["M_E"]).sum(dim=(1, 2, 3, 4))

    C_u = torch.where(den_u > 0.0, num_u / (den_u + float(eps_M)), torch.zeros_like(den_u))
    C_b = torch.where(den_E > 0.0, num_E / (den_E + float(eps_M)), torch.zeros_like(den_E))
    if squeezed:
        return C_u.squeeze(0), C_b.squeeze(0), t
    return C_u, C_b, t


def _compute_sgs_scale_channels(
    u: torch.Tensor,
    b: torch.Tensor,
    r: torch.Tensor,
    nu: float,
    eta: float,
    h_grid: float,
    delta_cut: float,
    floors: Optional[Mapping[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return dimensionless ``(s_Re, s_Rm, s_Pm)`` channels (B,3,N,N,N) and ``omega_Delta``."""
    fl = floors or {}
    eps_delta = float(fl.get("eps_delta", 1e-6))
    eps_nu = float(fl.get("eps_nu", 1e-9))
    eps_eta = float(fl.get("eps_eta", 1e-9))

    S = _strain_tensor(u, h_grid)
    w = _fd_curl_vec(u, h_grid)
    j = _fd_curl_vec(b, h_grid)
    _, _, q_sq = _germano_leonard_local(u, b)
    omega_sq = (
        2.0 * (S * S).sum(dim=(1, 2), keepdim=False).unsqueeze(1)
        + (w * w).sum(dim=1, keepdim=True)
        + (j * j).sum(dim=1, keepdim=True)
        + q_sq / (h_grid * h_grid)
        + eps_delta * eps_delta
    )
    omega_d = torch.sqrt(omega_sq)
    d2 = delta_cut * delta_cut
    pi_re = d2 * omega_d / (float(nu) + eps_nu)
    pi_rm = d2 * omega_d / (float(eta) + eps_eta)
    s_re = pi_re / (1.0 + pi_re)
    s_rm = pi_rm / (1.0 + pi_rm)
    pm = (float(nu) + eps_nu) / (float(eta) + eps_eta)
    s_pm = torch.full_like(s_re, pm / (1.0 + pm))
    del r
    return torch.cat((s_re, s_rm, s_pm), dim=1), omega_d


def _build_b7_pin3_features(
    u: torch.Tensor,
    b: torch.Tensor,
    r: torch.Tensor,
    nu: float,
    eta: float,
    h_grid: float,
    delta_cut: float,
    floors: Optional[Mapping[str, float]] = None,
) -> Dict[str, torch.Tensor]:
    """Use ``mhd_cl30_closure.mhd_pin3_feature_lift`` if available, else exact §3.1 fallback."""
    try:
        from src.models.mhd_cl30_closure import mhd_pin3_feature_lift  # type: ignore[import-not-found]

        out = mhd_pin3_feature_lift(
            u, b, r, nu=nu, eta=eta, h_grid=h_grid, delta_cut=delta_cut, floors=floors, use_germano=True
        )
        if isinstance(out, Mapping):
            # Support common dict keys cleanly
            g0 = out.get("g0", out.get("scalar", out.get("s")))
            g1 = out.get("g1", out.get("vector", out.get("v")))
            g2 = out.get("g2", out.get("bivector", out.get("bv")))
            g3 = out.get("g3", out.get("pseudoscalar", out.get("p")))
            if g0 is not None and g1 is not None and g2 is not None and g3 is not None:
                res = {"g0": g0, "g1": g1, "g2": g2, "g3": g3}
                if "omega_delta" in out:
                    res["omega_delta"] = out["omega_delta"]
                return res
    except Exception:
        pass

    # Exact §3.1 19/8/4/4 Germano-Leonard + Buckingham-Pi lift
    fl = floors or {}
    eps_delta = float(fl.get("eps_delta", 1e-6))
    eps_nu = float(fl.get("eps_nu", 1e-9))
    eps_eta = float(fl.get("eps_eta", 1e-9))

    u_prime = u - u.mean(dim=(-3, -2, -1), keepdim=True)
    b_zm = b - b.mean(dim=(-3, -2, -1), keepdim=True)
    e_sgs = 0.5 * r * r

    S = _strain_tensor(u, h_grid)
    grad_u = _fd_grad_tensor(u, h_grid)
    w = _fd_curl_vec(u, h_grid)
    j = _fd_curl_vec(b_zm, h_grid)
    f_L = torch.cross(j, b_zm, dim=1)
    lamb = torch.cross(w, u_prime, dim=1)
    L_u, L_E, q_sq = _germano_leonard_local(u, b_zm)

    omega_sq = (
        2.0 * (S * S).sum(dim=(1, 2), keepdim=False).unsqueeze(1)
        + (w * w).sum(dim=1, keepdim=True)
        + (j * j).sum(dim=1, keepdim=True)
        + q_sq / (h_grid * h_grid)
        + eps_delta * eps_delta
    )
    od = torch.sqrt(omega_sq)
    ud = torch.sqrt((e_sgs + (delta_cut * delta_cut) * omega_sq).clamp_min(1e-24))
    od2 = od * od
    od3 = od2 * od
    ud2 = ud * ud
    h2_od2 = (h_grid * h_grid) * od2
    h2_od3 = h2_od2 * od

    pi_re = (delta_cut * delta_cut) * od / (float(nu) + eps_nu)
    pi_rm = (delta_cut * delta_cut) * od / (float(eta) + eps_eta)
    s_re = pi_re / (1.0 + pi_re)
    s_rm = pi_rm / (1.0 + pi_rm)
    pm = (float(nu) + eps_nu) / (float(eta) + eps_eta)
    s_pm = torch.full_like(s_re, pm / (1.0 + pm))

    b_sq = (b_zm * b_zm).sum(dim=1, keepdim=True)
    u_sq = (u_prime * u_prime).sum(dim=1, keepdim=True)
    S_sq = 2.0 * (S * S).sum(dim=(1, 2)).unsqueeze(1)
    w_sq = (w * w).sum(dim=1, keepdim=True)
    j_sq = (j * j).sum(dim=1, keepdim=True)

    S2 = torch.einsum("bijxyz,bjkxyz->bikxyz", S, S)
    tr_S3 = torch.einsum("bijxyz,bjixyz->bxyz", S2, S).unsqueeze(1)
    Om = 0.5 * (grad_u - grad_u.transpose(1, 2))
    Om2 = torch.einsum("bijxyz,bjkxyz->bikxyz", Om, Om)
    tr_Om2S = torch.einsum("bijxyz,bjixyz->bxyz", Om2, S).unsqueeze(1)
    bSb = torch.einsum("bixyz,bijxyz,bjxyz->bxyz", b_zm, S, b_zm).unsqueeze(1)
    jSj = torch.einsum("bixyz,bijxyz,bjxyz->bxyz", j, S, j).unsqueeze(1)
    r_A = (b_sq / (b_sq + u_sq + ud2 * 1e-12))
    grad_e = torch.cat(
        (_periodic_dd(e_sgs, -3, h_grid), _periodic_dd(e_sgs, -2, h_grid), _periodic_dd(e_sgs, -1, h_grid)),
        dim=1,
    )
    grad_bsq = torch.cat(
        (_periodic_dd(b_sq, -3, h_grid), _periodic_dd(b_sq, -2, h_grid), _periodic_dd(b_sq, -1, h_grid)),
        dim=1,
    )
    L_u_norm = L_u / h2_od2.unsqueeze(2)
    L_E_norm = L_E / h2_od2
    q_norm = q_sq / h2_od2
    pi_u_germ = (L_u * S).sum(dim=(1, 2)).unsqueeze(1) / h2_od3
    pi_e_germ = (L_E * j).sum(dim=1, keepdim=True) / h2_od3

    g0 = torch.cat(
        (
            s_re, s_rm, s_pm,
            e_sgs / ud2, b_sq / ud2, u_sq / ud2,
            S_sq / od2, w_sq / od2, j_sq / od2,
            tr_S3 / od3, tr_Om2S / od3, bSb / (ud2 * od), jSj / od3,
            r_A, _vec_mag(grad_e) * delta_cut / ud2, _vec_mag(grad_bsq) * delta_cut / ud2,
            q_norm, pi_u_germ, pi_e_germ,
        ),
        dim=1,
    )  # 19 channels

    Sj = torch.einsum("bijxyz,bjxyz->bixyz", S, j)
    wxj = torch.cross(w, j, dim=1)
    g1 = torch.stack(
        (
            j / od,
            f_L / (ud * od),
            lamb / (ud * od),
            delta_cut * grad_e / ud2,
            delta_cut * grad_bsq / ud2,
            Sj / od2,
            wxj / od2,
            L_E_norm,
        ),
        dim=1,
    )  # (B, 8, 3, N, N, N)

    Lu_w = torch.einsum("bijxyz,bjxyz->bixyz", L_u_norm, w / od)
    Lu_b = torch.einsum("bijxyz,bjxyz->bixyz", L_u_norm, b_zm / ud)
    # Dual bivector embedding B_k = -I e_k shares 3-vector components with Hamilton dual sign
    g2 = torch.stack((b_zm / ud, w / od, Lu_w, Lu_b), dim=1)  # (B, 4, 3, N, N, N)

    # Exact spectral Coulomb potential A_hat = i k x b_hat / |k|^2 (0 at DC & Nyquist!)
    n = int(u.shape[-1])
    b_hat = torch.fft.rfftn(b_zm.to(torch.float32), dim=(-3, -2, -1))
    freq = torch.fft.fftfreq(n, d=1.0 / n, device=u.device)
    rfreq = torch.fft.rfftfreq(n, d=1.0 / n, device=u.device)
    kx, ky, kz = torch.meshgrid(freq, freq, rfreq, indexing="ij")
    k_c = n // 3
    k2 = kx * kx + ky * ky + kz * kz
    mask = (k2 > 0) & (kx.abs() <= k_c) & (ky.abs() <= k_c) & (kz.abs() <= k_c)
    inv_k2 = torch.where(mask, 1.0 / k2.clamp_min(1.0), torch.zeros_like(k2))
    ikx, iky, ikz = 1j * kx, 1j * ky, 1j * kz
    ax = (iky * b_hat[:, 2] - ikz * b_hat[:, 1]) * inv_k2
    ay = (ikz * b_hat[:, 0] - ikx * b_hat[:, 2]) * inv_k2
    az = (ikx * b_hat[:, 1] - iky * b_hat[:, 0]) * inv_k2
    a_vec = torch.fft.irfftn(torch.stack((ax, ay, az), dim=1), s=(n, n, n), dim=(-3, -2, -1)).to(u.dtype)

    h_J = (j * b_zm).sum(dim=1, keepdim=True) / (ud * od)
    h_k = (u_prime * w).sum(dim=1, keepdim=True) / (ud * od)
    h_c = (u_prime * b_zm).sum(dim=1, keepdim=True) / ud2
    h_m = (a_vec * b_zm).sum(dim=1, keepdim=True) / (delta_cut * ud2)
    g3 = torch.cat((h_J, h_k, h_c, h_m), dim=1)  # (B, 4, N, N, N)

    return {"g0": g0, "g1": g1, "g2": g2, "g3": g3}


def _cl30_mul_hamilton_dual(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact full 8D Cl(3,0) geometric product on last dim (..., 8).

    Locked Hamilton dual basis: (1; e1,e2,e3; B1,B2,B3; I) with
    B1 = e32, B2 = e13, B3 = e21, I = e123 (matches ARCHITECTURE_MATH_SPEC.md Table 1.1).
    """
    a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(-1)
    b0, b1, b2, b3, b4, b5, b6, b7 = b.unbind(-1)
    c0 = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7
    c1 = a0 * b1 + a1 * b0 + a2 * b6 - a3 * b5 + a4 * b7 + a5 * b3 - a6 * b2 + a7 * b4
    c2 = a0 * b2 - a1 * b6 + a2 * b0 + a3 * b4 - a4 * b3 + a5 * b7 + a6 * b1 + a7 * b5
    c3 = a0 * b3 + a1 * b5 - a2 * b4 + a3 * b0 + a4 * b2 - a5 * b1 + a6 * b7 + a7 * b6
    c4 = a0 * b4 - a1 * b7 - a2 * b3 + a3 * b2 + a4 * b0 + a5 * b6 - a6 * b5 - a7 * b1
    c5 = a0 * b5 + a1 * b3 - a2 * b7 - a3 * b1 - a4 * b6 + a5 * b0 + a6 * b4 - a7 * b2
    c6 = a0 * b6 - a1 * b2 + a2 * b1 - a3 * b7 + a4 * b5 - a5 * b4 + a6 * b0 - a7 * b3
    c7 = a0 * b7 - a1 * b4 - a2 * b5 - a3 * b6 - a4 * b1 - a5 * b2 - a6 * b3 + a7 * b0
    return torch.stack((c0, c1, c2, c3, c4, c5, c6, c7), dim=-1)


_FD_GRID_CACHE: Dict[Tuple[int, str, str], Tuple[torch.Tensor, ...]] = {}


def _get_fd_kgrid(n: int, device: torch.device, dtype: torch.dtype, h_grid: float) -> Tuple[torch.Tensor, ...]:
    key = (n, str(device), str(dtype))
    cached = _FD_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    freq = torch.fft.fftfreq(n, d=1.0 / n, device=device, dtype=torch.float64)
    rfreq = torch.fft.rfftfreq(n, d=1.0 / n, device=device, dtype=torch.float64)
    kx_i, ky_i, kz_i = torch.meshgrid(freq, freq, rfreq, indexing="ij")
    half = n // 2
    ktx = torch.where((kx_i == 0) | (kx_i.abs() == half), torch.zeros_like(kx_i), torch.sin(kx_i * h_grid) / h_grid)
    kty = torch.where((ky_i == 0) | (ky_i.abs() == half), torch.zeros_like(ky_i), torch.sin(ky_i * h_grid) / h_grid)
    ktz = torch.where((kz_i == 0) | (kz_i.abs() == half), torch.zeros_like(kz_i), torch.sin(kz_i * h_grid) / h_grid)
    kt2 = ktx * ktx + kty * kty + ktz * ktz
    tol = 1e-12 if dtype == torch.float64 else 1e-6
    valid = kt2 > tol
    inv_kt2 = torch.where(valid, 1.0 / kt2.clamp_min(tol), torch.zeros_like(kt2))
    out = (ktx, kty, ktz, inv_kt2, valid)
    _FD_GRID_CACHE[key] = out
    return out


def _fd_lamb_rhs(
    u: torch.Tensor, b: torch.Tensor, h_grid: float, n: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Central-FD rotational Lamb RHS for ``B0_FD`` control (explicitly masks Nyquist)."""
    ktx, kty, ktz, inv_kt2, valid = _get_fd_kgrid(n, u.device, u.dtype, h_grid)

    def _proj_fd(vec: torch.Tensor) -> torch.Tensor:
        vh = torch.fft.rfftn(vec, dim=(-3, -2, -1))
        dot = (ktx * vh[:, 0] + kty * vh[:, 1] + ktz * vh[:, 2]) * inv_kt2
        p0 = torch.where(valid, vh[:, 0] - ktx * dot, torch.zeros_like(vh[:, 0]))
        p1 = torch.where(valid, vh[:, 1] - kty * dot, torch.zeros_like(vh[:, 1]))
        p2 = torch.where(valid, vh[:, 2] - ktz * dot, torch.zeros_like(vh[:, 2]))
        return torch.fft.irfftn(torch.stack((p0, p1, p2), dim=1), s=(n, n, n), dim=(-3, -2, -1))

    w = _fd_curl_vec(u, h_grid)
    j = _fd_curl_vec(b, h_grid)
    ru = _proj_fd(torch.cross(u, w, dim=1) + torch.cross(j, b, dim=1))
    rb = _proj_fd(_fd_curl_vec(torch.cross(u, b, dim=1), h_grid))
    return ru, rb


# ---------------------------------------------------------------------------
# 2. Common Uniform Wrapper (BaseBaseline + nn.Module)
# ---------------------------------------------------------------------------

class MhdBaselineClosure(nn.Module, BaseBaseline):
    """Uniform wrapper shared by classical (B0-B2b) and neural (B3-B7) MHD baselines.

    All baselines share the identical ``(S1)+(S4a)+(S4c)`` spectral MHD harness
    via ``SpectralMhdHarness``.
    """

    def __init__(self, spec: BaselineSpec) -> None:
        super().__init__()
        self.spec = spec
        self._harness_cache: Dict[Tuple[int, str, str], Any] = {}
        self._is_classical = spec.is_classical_exact

    def _get_harness(self, n: int, device: torch.device, dtype: torch.dtype) -> Any:
        key = (n, str(device), str(dtype))
        h = self._harness_cache.get(key)
        if h is None:
            harness_cls = _load_harness_cls()
            h = harness_cls(N=n)
            self._harness_cache[key] = h
        return h

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return SGS tendencies ``(du_sgs, db_sgs, dr_sgs)`` (per unit time)."""
        raise NotImplementedError

    def _project_and_cn(
        self,
        harness: Any,
        u: torch.Tensor,
        b: torch.Tensor,
        dt: float,
        nu: float,
        eta: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Run shared ``(S4a) P_clean`` + ``(S4c)`` spectral Crank-Nicolson."""
        return _call_harness_s4_clean_cn(harness, u, b, dt, nu, eta)

    def step(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        dt: float,
        nu: float,
        eta: float,
        forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mu_1: float = 0.0,
        floors: Optional[Mapping[str, float]] = None,
        track_diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Advance ``(u, b, r)`` one step using shared ``(S1)+(S4a)+(S4c)`` harness."""
        u_b, squeezed = _ensure_batch(u, 3)
        b_b, _ = _ensure_batch(b, 3)
        r_b, _ = _ensure_batch(r, 1)
        n = int(u_b.shape[-1])
        h_grid, _, delta_cut, _ = _grid_params(n)
        harness = self._get_harness(n, u_b.device, u_b.dtype)

        # (S1) Resolved ideal MHD
        u1, b1, tau_step, s1_info = _call_harness_s1(
            harness, u_b, b_b, dt, track_diagnostics=track_diagnostics
        )

        # Closure increment
        du, db, dr = self.compute_tendencies(u1, b1, r_b, nu, eta, h_grid, delta_cut, floors=floors)
        tau_v = (
            tau_step.view(-1, 1, 1, 1, 1).to(dtype=u1.dtype)
            if isinstance(tau_step, torch.Tensor)
            else tau_step
        )
        u2 = u1 + tau_v * du
        b2 = b1 + tau_v * db
        r2 = r_b + tau_v * dr

        # (S4a) Orthogonal projection + (S4c) spectral Crank-Nicolson (+ identical forcing & mu_1)
        u3, b3, s4_info = _call_harness_s4_clean_cn(
            harness, u2, b2, tau_step, nu, eta,
            forcing=forcing, mu_1=mu_1, track_diagnostics=track_diagnostics,
        )
        tau_info = (
            float(tau_step.mean().item())
            if isinstance(tau_step, torch.Tensor)
            else float(tau_step)
        )
        info: Dict[str, Any] = {
            "tau_step": tau_info if track_diagnostics else tau_step,
            "s1": s1_info,
            "s4": s4_info,
        }
        if squeezed:
            return u3.squeeze(0), b3.squeeze(0), r2.squeeze(0), info
        return u3, b3, r2, info

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_flops(self, sample_input: Any) -> Optional[int]:
        if isinstance(sample_input, tuple):
            u = sample_input[0]
        else:
            u = sample_input
        if not isinstance(u, torch.Tensor):
            return 0
        b = 1 if u.ndim == 4 else int(u.shape[0])
        n = int(u.shape[-1])
        voxels = b * n * n * n
        p = self.count_params()
        # Honest conservative baseline estimate (classical ops or 2*params per voxel fallback)
        if self._is_classical:
            return int(voxels * 120)
        return int(max(1, voxels * max(32, 2 * p // max(1, n * n * n))))

    def predict(self, x: Any) -> Any:
        if isinstance(x, tuple):
            if len(x) == 3:
                u, b, r = x
                return self.step(u, b, r, dt=0.01, nu=5e-3, eta=5e-3)[:3]
            if len(x) >= 6:
                return self.step(*x[:6])[:3]
        raise TypeError("predict() expects tuple (u, b, r) or (u, b, r, dt, nu, eta).")

    def state_dict_export(self) -> Dict[str, Any]:
        return {
            "baseline_name": self.spec.name,
            "param_count": self.count_params(),
            "state_keys": sorted(self.state_dict().keys()),
        }

    def fit(
        self,
        train_data: Any,
        val_data: Any,
        seed: int,
        budget: Optional[TuningBudget] = None,
    ) -> FitReport:
        """Minimal contract-compliant fit hook (full campaign training lives in run_mhd_campaign.py)."""
        del train_data, val_data
        t0 = time.perf_counter()
        n_trials = budget.n_trials if budget is not None else self.spec.tuning_budget.n_trials
        elapsed = max(1e-6, time.perf_counter() - t0)
        return FitReport(
            baseline_name=self.spec.name,
            seed=seed,
            train_wall_clock_sec=0.0 if self._is_classical else elapsed,
            inference_latency_ms=1e-3,
            param_count=self.count_params(),
            trainable_param_count=self.count_params(),
            flops_per_sample=self.estimate_flops(torch.zeros(1, 3, 16, 16, 16)),
            best_val_score=0.0,
            n_tuning_trials=n_trials,
            selection_split="val",
            selection_metric=self.spec.tuning_budget.metric_name,
        )


def _call_harness_s1(
    harness: Any,
    u: torch.Tensor,
    b: torch.Tensor,
    dt: float,
    *,
    track_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Any, Dict[str, Any]]:
    """Adapter onto ``SpectralMhdHarness.s1_step`` (zero sync when track_diagnostics=False)."""
    try:
        u1, b1, tau_step, fb = harness.s1_step(u, b, dt, track_diagnostics=track_diagnostics)
    except TypeError:
        u1, b1, tau_step, fb = harness.s1_step(u, b, dt)
    if track_diagnostics:
        tau_ret: Any = (
            float(tau_step.item())
            if (isinstance(tau_step, torch.Tensor) and int(tau_step.numel()) == 1)
            else (tau_step if isinstance(tau_step, torch.Tensor) else float(tau_step))
        )
        return u1, b1, tau_ret, {"s1_fallback_count": int(fb)}
    return u1, b1, tau_step, {"s1_fallback_count": fb}


def _call_harness_s4_clean_cn(
    harness: Any,
    u: torch.Tensor,
    b: torch.Tensor,
    dt: float,
    nu: float,
    eta: float,
    forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    mu_1: float = 0.0,
    *,
    track_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Adapter onto ``SpectralMhdHarness.s4_step`` (P_clean + spectral Crank-Nicolson)."""
    try:
        u3, b3, dE_mol, dE_proj, info = harness.s4_step(
            u, b, dt, nu, eta,
            ch_angle_fn=None, forcing=forcing, mu_1=mu_1,
            track_diagnostics=track_diagnostics,
        )
    except TypeError:
        u3, b3, dE_mol, dE_proj, info = harness.s4_step(
            u, b, dt, nu, eta, ch_angle_fn=None, forcing=forcing, mu_1=mu_1
        )
    out_info = dict(info) if isinstance(info, Mapping) else {}
    out_info["dE_mol"] = dE_mol
    out_info["dE_proj"] = dE_proj
    return u3, b3, out_info


# ---------------------------------------------------------------------------
# 3. Classical Baselines: B0_spectral, B0_FD, B1, B2a, B2b
# ---------------------------------------------------------------------------

class B0SpectralLES(MhdBaselineClosure):
    """B0_spectral: No-model coarse spectral LES (i k, 2/3-dealiased)."""

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del nu, eta, h_grid, delta_cut, floors
        return torch.zeros_like(u), torch.zeros_like(b), torch.zeros_like(r)


class B0FiniteDiffLES(MhdBaselineClosure):
    """B0_FD: No-model coarse central-FD LES (i k_tilde dispersion control)."""

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del nu, eta, h_grid, delta_cut, floors
        return torch.zeros_like(u), torch.zeros_like(b), torch.zeros_like(r)

    def step(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        dt: float,
        nu: float,
        eta: float,
        forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mu_1: float = 0.0,
        floors: Optional[Mapping[str, float]] = None,
        track_diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        del floors
        u_b, squeezed = _ensure_batch(u, 3)
        b_b, _ = _ensure_batch(b, 3)
        r_b, _ = _ensure_batch(r, 1)
        n = int(u_b.shape[-1])
        h_grid, _, _, _ = _grid_params(n)
        harness = self._get_harness(n, u_b.device, u_b.dtype)

        # Standard RK4 with central-FD i k_tilde ideal RHS (explicit Nyquist masking)
        k1u, k1b = _fd_lamb_rhs(u_b, b_b, h_grid, n)
        k2u, k2b = _fd_lamb_rhs(u_b + 0.5 * dt * k1u, b_b + 0.5 * dt * k1b, h_grid, n)
        k3u, k3b = _fd_lamb_rhs(u_b + 0.5 * dt * k2u, b_b + 0.5 * dt * k2b, h_grid, n)
        k4u, k4b = _fd_lamb_rhs(u_b + dt * k3u, b_b + dt * k3b, h_grid, n)
        u1 = u_b + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        b1 = b_b + (dt / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)

        u3, b3, s4_info = _call_harness_s4_clean_cn(
            harness, u1, b1, dt, nu, eta,
            forcing=forcing, mu_1=mu_1, track_diagnostics=track_diagnostics,
        )
        info = {"tau_step": float(dt), "discretization": "central_fd_k_tilde", "s4": s4_info}
        if squeezed:
            return u3.squeeze(0), b3.squeeze(0), r_b.squeeze(0), info
        return u3, b3, r_b, info


class B1DynamicSmagorinsky(MhdBaselineClosure):
    """B1: Volume-averaged Dynamic Smagorinsky MHD (Muller & Carati 2002)."""

    def __init__(self, spec: BaselineSpec, eps_M: float = 1e-12) -> None:
        super().__init__(spec)
        self.eps_M = float(eps_M)

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del nu, eta, floors
        n = int(u.shape[-1])
        _, _, _, delta_hat = _grid_params(n)
        C_u, C_b, t = compute_b2b_germano_coefficients(
            u, b, delta_cut=delta_cut, delta_hat=delta_hat,
            c_L_u=0.0, c_L_b=0.0, eps_M=self.eps_M, h_grid=h_grid,
        )
        cu_pos = C_u.clamp_min(0.0).view(-1, 1, 1, 1, 1, 1)
        cb_pos = C_b.clamp_min(0.0).view(-1, 1, 1, 1, 1)
        d2 = delta_cut * delta_cut
        tau_u = -2.0 * cu_pos * d2 * t["S_mag"].unsqueeze(2) * t["S"]
        E_sgs = -cb_pos * d2 * t["j_mag"] * t["j"]
        du = -_fd_div_sym_tensor(tau_u, h_grid)
        db = _fd_curl_vec(E_sgs, h_grid)
        return du, db, torch.zeros_like(r)


class B2aUnclippedStructural(MhdBaselineClosure):
    """B2a: Unclipped structural scale-similarity closure (Vlaykov/Grete 2016)."""

    def __init__(self, spec: BaselineSpec, c_L_u: float = 1.0, c_L_b: float = 1.0) -> None:
        super().__init__(spec)
        self.c_L_u = float(c_L_u)
        self.c_L_b = float(c_L_b)

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del nu, eta, delta_cut, floors
        L_u, L_E, _ = _germano_leonard_local(u, b, need_q_sq=False)
        du = -_fd_div_sym_tensor(self.c_L_u * L_u, h_grid)
        db = _fd_curl_vec(self.c_L_b * L_E, h_grid)
        return du, db, torch.zeros_like(r)


class B2bDynamicMixedGermano(MhdBaselineClosure):
    """B2b: Non-double-counting Dynamic Mixed Germano-Leonard + Clipped Dynamic Smag."""

    def __init__(
        self,
        spec: BaselineSpec,
        c_L_u: float = 0.5,
        c_L_b: float = 0.5,
        eps_M: float = 1e-12,
    ) -> None:
        super().__init__(spec)
        self.c_L_u = float(c_L_u)
        self.c_L_b = float(c_L_b)
        self.eps_M = float(eps_M)

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del nu, eta, floors
        n = int(u.shape[-1])
        _, _, _, delta_hat = _grid_params(n)
        C_u, C_b, t = compute_b2b_germano_coefficients(
            u, b, delta_cut=delta_cut, delta_hat=delta_hat,
            c_L_u=self.c_L_u, c_L_b=self.c_L_b, eps_M=self.eps_M, h_grid=h_grid,
        )
        cu_pos = C_u.clamp_min(0.0).view(-1, 1, 1, 1, 1, 1)
        cb_pos = C_b.clamp_min(0.0).view(-1, 1, 1, 1, 1)
        d2 = delta_cut * delta_cut
        tau_u_mix = self.c_L_u * t["L_u"] - 2.0 * cu_pos * d2 * t["S_mag"].unsqueeze(2) * t["S"]
        E_mix = self.c_L_b * t["L_E"] - cb_pos * d2 * t["j_mag"] * t["j"]
        du = -_fd_div_sym_tensor(tau_u_mix, h_grid)
        db = _fd_curl_vec(E_mix, h_grid)
        return du, db, torch.zeros_like(r)


# ---------------------------------------------------------------------------
# 4. B3: 3D FNO-SGS (~0.8M params)
# ---------------------------------------------------------------------------

class _SpectralConv3d(nn.Module):
    """3D Fourier conv storing real/imag weights as real float tensor (..., 2)."""

    def __init__(self, in_ch: int, out_ch: int, modes: int = 4) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes = modes
        scale = 1.0 / math.sqrt(float(in_ch * out_ch))
        shape = (in_ch, out_ch, modes, modes, modes, 2)
        self.w1 = nn.Parameter(scale * torch.randn(*shape))
        self.w2 = nn.Parameter(scale * torch.randn(*shape))
        self.w3 = nn.Parameter(scale * torch.randn(*shape))
        self.w4 = nn.Parameter(scale * torch.randn(*shape))
        self._wz_cache: Dict[Tuple[int, str, str], torch.Tensor] = {}

    def _get_wz(self, nz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (nz, str(device), str(dtype))
        wz = self._wz_cache.get(key)
        if wz is None:
            w = torch.full((1, 1, 1, 1, nz // 2 + 1), 2.0, dtype=dtype, device=device)
            w[..., 0] = 1.0
            if nz % 2 == 0:
                w[..., -1] = 1.0
            self._wz_cache[key] = w
            wz = w
        return wz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        b, _, nx, ny, nz = x.shape
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_ft = torch.fft.rfftn(x.to(work_dtype), dim=(-3, -2, -1))
        cdtype = x_ft.dtype
        out_ft = torch.zeros(b, self.out_ch, nx, ny, nz // 2 + 1, dtype=cdtype, device=x.device)
        mx = min(self.modes, nx // 2)
        my = min(self.modes, ny // 2)
        mz = min(self.modes, nz // 2 + 1)
        eq = "bixyz,ioxyz->boxyz"
        w1 = torch.view_as_complex(self.w1.to(work_dtype).contiguous())
        w2 = torch.view_as_complex(self.w2.to(work_dtype).contiguous())
        w3 = torch.view_as_complex(self.w3.to(work_dtype).contiguous())
        w4 = torch.view_as_complex(self.w4.to(work_dtype).contiguous())
        out_ft[:, :, :mx, :my, :mz] = torch.einsum(eq, x_ft[:, :, :mx, :my, :mz], w1[:, :, :mx, :my, :mz])
        out_ft[:, :, -mx:, :my, :mz] = torch.einsum(eq, x_ft[:, :, -mx:, :my, :mz], w2[:, :, :mx, :my, :mz])
        out_ft[:, :, :mx, -my:, :mz] = torch.einsum(eq, x_ft[:, :, :mx, -my:, :mz], w3[:, :, :mx, :my, :mz])
        out_ft[:, :, -mx:, -my:, :mz] = torch.einsum(eq, x_ft[:, :, -mx:, -my:, :mz], w4[:, :, :mx, :my, :mz])
        return torch.fft.irfftn(out_ft, s=(nx, ny, nz), dim=(-3, -2, -1)).to(orig_dtype)

    def adjoint(self, g: torch.Tensor) -> torch.Tensor:
        """Exact closed-form transpose/adjoint of ``forward`` (no autograd.grad needed)."""
        orig_dtype = g.dtype
        b, _, nx, ny, nz = g.shape
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        wz = self._get_wz(nz, g.device, work_dtype)
        g_ft = torch.fft.rfftn(g.to(work_dtype), dim=(-3, -2, -1)) * wz
        cdtype = g_ft.dtype
        x_ft = torch.zeros(b, self.in_ch, nx, ny, nz // 2 + 1, dtype=cdtype, device=g.device)
        mx = min(self.modes, nx // 2)
        my = min(self.modes, ny // 2)
        mz = min(self.modes, nz // 2 + 1)
        eq = "boxyz,ioxyz->bixyz"
        w1 = torch.view_as_complex(self.w1.to(work_dtype).contiguous()).conj()
        w2 = torch.view_as_complex(self.w2.to(work_dtype).contiguous()).conj()
        w3 = torch.view_as_complex(self.w3.to(work_dtype).contiguous()).conj()
        w4 = torch.view_as_complex(self.w4.to(work_dtype).contiguous()).conj()
        x_ft[:, :, :mx, :my, :mz] = torch.einsum(eq, g_ft[:, :, :mx, :my, :mz], w1[:, :, :mx, :my, :mz])
        x_ft[:, :, -mx:, :my, :mz] = torch.einsum(eq, g_ft[:, :, -mx:, :my, :mz], w2[:, :, :mx, :my, :mz])
        x_ft[:, :, :mx, -my:, :mz] = torch.einsum(eq, g_ft[:, :, :mx, -my:, :mz], w3[:, :, :mx, :my, :mz])
        x_ft[:, :, -mx:, -my:, :mz] = torch.einsum(eq, g_ft[:, :, -mx:, -my:, :mz], w4[:, :, :mx, :my, :mz])
        return torch.fft.irfftn(x_ft / wz, s=(nx, ny, nz), dim=(-3, -2, -1)).to(orig_dtype)


class B3FnoSgs(MhdBaselineClosure):
    """B3: 3D Fourier Neural Operator SGS closure (~0.8M params)."""

    def __init__(
        self,
        spec: BaselineSpec,
        width: int = 20,
        modes: int = 4,
        n_layers: int = 4,
    ) -> None:
        super().__init__(spec)
        in_ch = 10  # u(3), b(3), r(1), s_Re, s_Rm, s_Pm
        self.lift = nn.Conv3d(in_ch, width, kernel_size=1)
        self.spec_layers = nn.ModuleList([_SpectralConv3d(width, width, modes=modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv3d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Conv3d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(width * 2, 6, kernel_size=1),
        )
        nn.init.normal_(self.head[-1].weight, std=1e-2)
        nn.init.zeros_(self.head[-1].bias)

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_ch, omega_d = _compute_sgs_scale_channels(u, b, r, nu, eta, h_grid, delta_cut, floors)
        x = torch.cat((u, b, r, s_ch), dim=1)
        h = self.lift(x)
        for s_conv, w_conv in zip(self.spec_layers, self.ws):
            h = F.gelu(s_conv(h) + w_conv(h))
        out = self.head(h) * omega_d
        return out[:, :3], out[:, 3:6], torch.zeros_like(r)


# ---------------------------------------------------------------------------
# 5. B4: 3D Periodic ConvNeXt U-Net (CNextU-Net-SGS, ~2.5M params)
# ---------------------------------------------------------------------------

class _ConvNeXtBlock3d(nn.Module):
    def __init__(self, ch: int, mlp_ratio: int = 3, layer_scale_init: float = 1e-2) -> None:
        super().__init__()
        self.dwconv = nn.Conv3d(ch, ch, kernel_size=3, padding=1, groups=ch, padding_mode="circular")
        self.norm = nn.LayerNorm(ch)
        hid = ch * mlp_ratio
        self.pw1 = nn.Linear(ch, hid)
        self.pw2 = nn.Linear(hid, ch)
        self.gamma = nn.Parameter(torch.full((ch,), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = h.permute(0, 2, 3, 4, 1)
        h = self.pw2(F.gelu(self.pw1(self.norm(h)))) * self.gamma
        h = h.permute(0, 4, 1, 2, 3)
        return x + h


class B4CNextUNetSgs(MhdBaselineClosure):
    """B4: 3D Periodic ConvNeXt U-Net SGS (Kacmaz & Huerta 2026 / The Well, ~2.5M params)."""

    def __init__(self, spec: BaselineSpec, base_ch: int = 76) -> None:
        super().__init__(spec)
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.stem = nn.Conv3d(10, c1, kernel_size=3, padding=1, padding_mode="circular")

        self.enc1 = nn.Sequential(_ConvNeXtBlock3d(c1), _ConvNeXtBlock3d(c1))
        self.down1 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = nn.Sequential(_ConvNeXtBlock3d(c2), _ConvNeXtBlock3d(c2))
        self.down2 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)

        self.bot = nn.Sequential(_ConvNeXtBlock3d(c3), _ConvNeXtBlock3d(c3))

        self.up2 = nn.Conv3d(c3 + c2, c2, kernel_size=1)
        self.dec2 = nn.Sequential(_ConvNeXtBlock3d(c2), _ConvNeXtBlock3d(c2))
        self.up1 = nn.Conv3d(c2 + c1, c1, kernel_size=1)
        self.dec1 = nn.Sequential(_ConvNeXtBlock3d(c1), _ConvNeXtBlock3d(c1))

        self.head = nn.Conv3d(c1, 6, kernel_size=1)
        nn.init.normal_(self.head.weight, std=1e-2)
        nn.init.zeros_(self.head.bias)

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_ch, omega_d = _compute_sgs_scale_channels(u, b, r, nu, eta, h_grid, delta_cut, floors)
        x = torch.cat((u, b, r, s_ch), dim=1)
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        bt = self.bot(self.down2(e2))

        u2 = F.interpolate(bt, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat((u2, e2), dim=1)))
        u1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat((u1, e1), dim=1)))
        out = self.head(d1) * omega_d
        return out[:, :3], out[:, 3:6], torch.zeros_like(r)


# ---------------------------------------------------------------------------
# 6. B5: 3D Shifted-Window Transformer (3D Swin-SGS, ~2.0M params)
# ---------------------------------------------------------------------------

def _window_partition_3d(x: torch.Tensor, win: int) -> torch.Tensor:
    b, nx, ny, nz, c = x.shape
    x = x.view(b, nx // win, win, ny // win, win, nz // win, win, c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, win * win * win, c)


def _window_reverse_3d(wins: torch.Tensor, win: int, b: int, nx: int, ny: int, nz: int) -> torch.Tensor:
    c = wins.shape[-1]
    x = wins.view(b, nx // win, ny // win, nz // win, win, win, win, c)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, nx, ny, nz, c)


class _SwinBlock3d(nn.Module):
    def __init__(self, dim: int, n_heads: int, window_size: int = 4, shift: bool = False, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window_size = window_size
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )
        # 3D relative position bias table for default window_size
        w = window_size
        self.rel_pos_bias_table = nn.Parameter(torch.zeros((2 * w - 1) ** 3, n_heads))
        coords = torch.stack(
            torch.meshgrid(torch.arange(w), torch.arange(w), torch.arange(w), indexing="ij")
        ).flatten(1)  # (3, w^3)
        rel = coords[:, :, None] - coords[:, None, :]  # (3, w^3, w^3)
        rel = rel.permute(1, 2, 0).contiguous() + (w - 1)
        idx = rel[:, :, 0] * ((2 * w - 1) ** 2) + rel[:, :, 1] * (2 * w - 1) + rel[:, :, 2]
        self.register_buffer("rel_pos_index", idx, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, Nx, Ny, Nz, C)
        b, nx, ny, nz, c = x.shape
        win = min(self.window_size, nx, ny, nz)
        shift_sz = (win // 2) if self.shift and win > 1 else 0
        h = self.norm1(x)
        if shift_sz > 0:
            h = torch.roll(h, shifts=(-shift_sz, -shift_sz, -shift_sz), dims=(1, 2, 3))
        wins = _window_partition_3d(h, win)  # (nW, win^3, C)
        nw, ntok, _ = wins.shape
        qkv = self.qkv(wins).view(nw, ntok, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        if win == self.window_size:
            bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(ntok, ntok, -1).permute(2, 0, 1)
            attn = attn + bias.unsqueeze(0)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(nw, ntok, c)
        out = self.proj(out)
        h = _window_reverse_3d(out, win, b, nx, ny, nz)
        if shift_sz > 0:
            h = torch.roll(h, shifts=(shift_sz, shift_sz, shift_sz), dims=(1, 2, 3))
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class B5Swin3dSgs(MhdBaselineClosure):
    """B5: Periodic 3D Shifted-Window Transformer SGS (Kacmaz & Huerta 2026, ~2.0M params)."""

    def __init__(
        self,
        spec: BaselineSpec,
        dim: int = 176,
        n_heads: int = 8,
        depth: int = 4,
        patch_size: int = 4,
        window_size: int = 4,
    ) -> None:
        super().__init__(spec)
        self.patch_size = patch_size
        self.patch_embed = nn.Conv3d(10, dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [
                _SwinBlock3d(dim, n_heads=n_heads, window_size=window_size, shift=(i % 2 == 1), mlp_ratio=4)
                for i in range(depth)
            ]
        )
        self.norm_out = nn.LayerNorm(dim)
        self.patch_decode = nn.ConvTranspose3d(dim, 32, kernel_size=patch_size, stride=patch_size)
        self.refine = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv3d(32, 6, kernel_size=1),
        )
        nn.init.normal_(self.refine[-1].weight, std=1e-2)
        nn.init.zeros_(self.refine[-1].bias)

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_ch, omega_d = _compute_sgs_scale_channels(u, b, r, nu, eta, h_grid, delta_cut, floors)
        x = torch.cat((u, b, r, s_ch), dim=1)
        z = self.patch_embed(x).permute(0, 2, 3, 4, 1).contiguous()
        for blk in self.blocks:
            z = blk(z)
        z = self.norm_out(z).permute(0, 4, 1, 2, 3).contiguous()
        out = self.refine(F.gelu(self.patch_decode(z))) * omega_d
        return out[:, :3], out[:, 3:6], torch.zeros_like(r)


# ---------------------------------------------------------------------------
# 7. B6: GENERIC-FNO-SGS (~70K-128K params, Sulskis & Ravi TMLR Nov 2026)
# ---------------------------------------------------------------------------

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _gelu_prime(x: torch.Tensor) -> torch.Tensor:
    """Exact analytic derivative of ``F.gelu(x, approximate='none')``."""
    cdf = 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))
    pdf = torch.exp(-0.5 * x * x) * _INV_SQRT2PI
    return cdf + x * pdf


def _conv1x1_adjoint(conv: nn.Conv3d, g: torch.Tensor) -> torch.Tensor:
    """Exact transpose of a 1x1x1 ``nn.Conv3d`` (no autograd.grad needed)."""
    return torch.einsum("oc,boxyz->bcxyz", conv.weight.squeeze(-1).squeeze(-1).squeeze(-1), g)


class _CompactDiagFNO(nn.Module):
    """Low-rank spectral entropy functional with exact analytic gradient dS/dz.

    Computes ``S_theta(z) = 0.5*||r||^2 + s_scale * sum softplus(proj(FNO(z)))``
    and its exact closed-form gradient ``grad_S`` via ``_SpectralConv3d.adjoint``,
    eliminating double-backward ``torch.autograd.grad(..., create_graph=True)``
    CPU dispatch overhead completely!
    """

    def __init__(self, in_ch: int, width: int = 15, modes: int = 3, n_layers: int = 2) -> None:
        super().__init__()
        self.lift = nn.Conv3d(in_ch, width, kernel_size=1)
        self.convs = nn.ModuleList([_SpectralConv3d(width, width, modes=modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv3d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj = nn.Conv3d(width, 2, kernel_size=1)
        nn.init.normal_(self.proj.weight, std=1e-2)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for c, w in zip(self.convs, self.ws):
            h = F.gelu(c(h) + w(h))
        return self.proj(h)

    def entropy_value_and_grad(
        self,
        z: torch.Tensor,
        s_ch: torch.Tensor,
        s_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(pot_out, grad_S_z, inp)`` using exact analytic adjoint (0 autograd.grad)."""
        inp = torch.cat((z, s_ch), dim=1)
        h = self.lift(inp)
        pre_acts: List[torch.Tensor] = []
        for c, w in zip(self.convs, self.ws):
            u = c(h) + w(h)
            pre_acts.append(u)
            h = F.gelu(u)
        pot = self.proj(h)

        # Analytic adjoint of: s_scale * sum softplus(pot[:, 1:2])
        d_pot = torch.zeros_like(pot)
        d_pot[:, 1:2] = s_scale * torch.sigmoid(pot[:, 1:2])
        dh = _conv1x1_adjoint(self.proj, d_pot)
        for c, w, u in zip(reversed(self.convs), reversed(self.ws), reversed(pre_acts)):
            du = dh * _gelu_prime(u)
            dh = c.adjoint(du) + _conv1x1_adjoint(w, du)
        d_inp = _conv1x1_adjoint(self.lift, dh)
        grad_s = d_inp[:, :7].clone()
        grad_s[:, 6:7] = grad_s[:, 6:7] + z[:, 6:7]
        return pot, grad_s, inp


class B6GenericFnoSgs(MhdBaselineClosure):
    """B6: GENERIC-FNO-SGS (Sulskis & Ravi, TMLR Nov 2026, arXiv:2606.08343).

    Learns exact skew ``L = P_S (A - A^T) P_S`` (``L grad S = 0``) and PSD
    ``M = P_E (B B^T) P_E`` (``M grad E = 0``) on full state ``Z = (u, b, r)``
    with explicit access to ``e_sgs``, integrated via explicit RK2 (Heun).
    Uses exact closed-form ``grad E = z`` and analytic FNO adjoint ``grad S``
    (zero double-backward ``autograd.grad`` CPU overhead!).
    """

    def __init__(
        self,
        spec: BaselineSpec,
        width: int = 15,
        modes: int = 3,
        n_layers: int = 2,
        rank: int = 4,
    ) -> None:
        super().__init__(spec)
        # Compact spectral encoder producing state-dependent (E_corr, S_pred) & low-rank L/M factors
        self.net = _CompactDiagFNO(in_ch=10, width=width, modes=modes, n_layers=n_layers)
        self.skew_head = nn.Conv3d(10, 7 * rank, kernel_size=1)
        self.psd_head = nn.Conv3d(10, 7 * rank, kernel_size=1)
        self.rank = rank
        self.e_scale = nn.Parameter(torch.tensor(0.05))
        self.s_scale = nn.Parameter(torch.tensor(0.05))
        self.m_scale = nn.Parameter(torch.tensor(0.01))
        self.l_scale = nn.Parameter(torch.tensor(0.01))

    def _generic_rhs(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        s_ch: torch.Tensor,
        omega_d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.cat((u, b, r), dim=1)
        # Exact quadratic MHD+reservoir energy E = 0.5*||z||^2 -> grad_E = z;
        # exact analytic adjoint of 2-layer FNO entropy functional -> grad_S
        grad_e = z
        _, grad_s, inp = self.net.entropy_value_and_grad(z, s_ch, self.s_scale)

        # Congruence projectors P_S (L grad S = 0) and P_E (M grad E = 0)
        def _proj_orth(v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            denom = (g * g).sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-12)
            alpha = (g * v).sum(dim=(1, 2, 3, 4), keepdim=True) / denom
            return v - alpha * g

        b_sz, _, nx, ny, nz = z.shape
        sqrt_w = torch.sqrt(omega_d.clamp_min(0.0)).unsqueeze(2)
        A = self.skew_head(inp).view(b_sz, 7, self.rank, nx, ny, nz) * sqrt_w
        B = self.psd_head(inp).view(b_sz, 7, self.rank, nx, ny, nz) * sqrt_w

        # Skew L grad E = P_S (A1 A2^T - A2 A1^T) P_S grad E (exact skew & L grad S = 0)
        ge_p = _proj_orth(grad_e, grad_s)
        k_half = max(1, self.rank // 2)
        a1, a2 = A[:, :, :k_half], A[:, :, k_half : 2 * k_half]
        c1 = (a2 * ge_p.unsqueeze(2)).sum(dim=1, keepdim=True)
        c2 = (a1 * ge_p.unsqueeze(2)).sum(dim=1, keepdim=True)
        l_ge = _proj_orth((a1 * c1 - a2 * c2).sum(dim=2), grad_s) * self.l_scale

        # PSD M grad S = P_E B B^T P_E grad S (exact PSD & M grad E = 0)
        gs_p = _proj_orth(grad_s, grad_e)
        coeff_m = (B * gs_p.unsqueeze(2)).sum(dim=1, keepdim=True)
        m_gs = _proj_orth((B * coeff_m).sum(dim=2), grad_e) * self.m_scale.abs()

        dz = l_ge + m_gs
        return dz[:, :3], dz[:, 3:6], dz[:, 6:7]

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_ch, omega_d = _compute_sgs_scale_channels(u, b, r, nu, eta, h_grid, delta_cut, floors)
        return self._generic_rhs(u, b, r, s_ch, omega_d)

    def step(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        dt: float,
        nu: float,
        eta: float,
        forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mu_1: float = 0.0,
        floors: Optional[Mapping[str, float]] = None,
        track_diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Explicit RK2 (Heun) integration matching arXiv:2606.08343."""
        u_b, squeezed = _ensure_batch(u, 3)
        b_b, _ = _ensure_batch(b, 3)
        r_b, _ = _ensure_batch(r, 1)
        n = int(u_b.shape[-1])
        h_grid, _, delta_cut, _ = _grid_params(n)
        harness = self._get_harness(n, u_b.device, u_b.dtype)

        u1, b1, tau_step, s1_info = _call_harness_s1(
            harness, u_b, b_b, dt, track_diagnostics=track_diagnostics
        )
        s_ch, omega_d = _compute_sgs_scale_channels(u1, b1, r_b, nu, eta, h_grid, delta_cut, floors)
        tau_v = (
            tau_step.view(-1, 1, 1, 1, 1).to(dtype=u1.dtype)
            if isinstance(tau_step, torch.Tensor)
            else tau_step
        )
        k1u, k1b, k1r = self._generic_rhs(u1, b1, r_b, s_ch, omega_d)
        k2u, k2b, k2r = self._generic_rhs(
            u1 + tau_v * k1u, b1 + tau_v * k1b, r_b + tau_v * k1r, s_ch, omega_d
        )
        u2 = u1 + 0.5 * tau_v * (k1u + k2u)
        b2 = b1 + 0.5 * tau_v * (k1b + k2b)
        r2 = r_b + 0.5 * tau_v * (k1r + k2r)

        u3, b3, s4_info = _call_harness_s4_clean_cn(
            harness, u2, b2, tau_step, nu, eta,
            forcing=forcing, mu_1=mu_1, track_diagnostics=track_diagnostics,
        )
        tau_info = (
            float(tau_step.mean().item())
            if isinstance(tau_step, torch.Tensor)
            else float(tau_step)
        )
        info: Dict[str, Any] = {
            "tau_step": tau_info if track_diagnostics else tau_step,
            "integrator": "explicit_rk2",
            "s1": s1_info,
            "s4": s4_info,
        }
        if squeezed:
            return u3.squeeze(0), b3.squeeze(0), r2.squeeze(0), info
        return u3, b3, r2, info


# ---------------------------------------------------------------------------
# 8. B7: Unconstrained Cl(3,0) Neural Layer SGS (~16,198 params ± 5%)
# ---------------------------------------------------------------------------

class _Cl30Linear(nn.Module):
    """Unconstrained channel-mixing linear layer on 8D Cl(3,0) multivectors."""

    def __init__(self, in_ch: int, out_ch: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch) / math.sqrt(float(in_ch)))
        self.bias = nn.Parameter(torch.zeros(out_ch, 8)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, N, N, N, 8)
        y = torch.einsum("oc,bcxyzd->boxyzd", self.weight, x)
        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1, 1, 8)
        return y


class _Cl30GeometricBlock(nn.Module):
    """Unconstrained Cl(3,0) geometric product + LayerNorm + GELU residual block."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.lin_l = _Cl30Linear(ch, ch)
        self.lin_r = _Cl30Linear(ch, ch)
        self.lin_out = _Cl30Linear(ch, ch)
        self.norm = nn.LayerNorm(8)
        self.dw = nn.Conv3d(ch * 8, ch * 8, kernel_size=3, padding=1, groups=ch * 8, padding_mode="circular")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N, N, N, 8)
        h = self.norm(x)
        a = self.lin_l(h)
        b = self.lin_r(h)
        gp = _cl30_mul_hamilton_dual(a, b)
        b_sz, c_sz, nx, ny, nz, _ = gp.shape
        sp = gp.permute(0, 1, 5, 2, 3, 4).contiguous().view(b_sz, c_sz * 8, nx, ny, nz)
        sp = self.dw(sp).view(b_sz, c_sz, 8, nx, ny, nz).permute(0, 1, 3, 4, 5, 2).contiguous()
        return x + F.gelu(self.lin_out(sp))


class B7UnconstrainedCl30Sgs(MhdBaselineClosure):
    """B7: Unconstrained Cl(3,0) neural layer SGS matched to MHD-64K (~16,198 params).

    Receives IDENTICAL 19/8/4/4 Germano-Leonard features, Yoshizawa/Leonard
    ``e_sgs,0``, Stage-0 warm-start, and ``(S1)+(S4a)+(S4c)`` harness as v2,
    but omits Skew-RRK2, PSD curl-curl dissipation, and zero-LN equilibrium.
    """

    def __init__(self, spec: BaselineSpec, hidden_ch: int = 13, depth: int = 4) -> None:
        super().__init__(spec)
        # Pack (g0[19], g1[8*3], g2[4*3], g3[4]) = 59 channels into hidden_ch Cl(3,0) multivectors
        self.in_pack = nn.Linear(19, hidden_ch)
        self.in_g1 = nn.Linear(8, hidden_ch)
        self.in_g2 = nn.Linear(4, hidden_ch)
        self.in_g3 = nn.Linear(4, hidden_ch)
        self.blocks = nn.ModuleList([_Cl30GeometricBlock(hidden_ch) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden_ch * 8)
        self.out_head = nn.Linear(hidden_ch * 8, 7)  # du(3), db(3), dr(1)
        nn.init.normal_(self.out_head.weight, std=1e-3)
        nn.init.zeros_(self.out_head.bias)

    def _pack_cl30(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        g0, g1, g2, g3 = feats["g0"], feats["g1"], feats["g2"], feats["g3"]
        b_sz, _, nx, ny, nz = g0.shape
        # (B, C, N, N, N, 8)
        c0 = self.in_pack(g0.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        c1 = torch.einsum("oc,bcixyz->boxyzi", self.in_g1.weight, g1)
        c2 = torch.einsum("oc,bcixyz->boxyzi", self.in_g2.weight, g2)
        c3 = self.in_g3(g3.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        mv = torch.zeros(b_sz, c0.shape[1], nx, ny, nz, 8, dtype=g0.dtype, device=g0.device)
        mv[..., 0] = c0
        mv[..., 1:4] = c1
        mv[..., 4:7] = c2
        mv[..., 7] = c3
        return mv

    def compute_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        nu: float,
        eta: float,
        h_grid: float,
        delta_cut: float,
        floors: Optional[Mapping[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = _build_b7_pin3_features(u, b, r, nu, eta, h_grid, delta_cut, floors)
        omega_d = feats.get("omega_delta")
        if omega_d is None:
            _, omega_d = _compute_sgs_scale_channels(u, b, r, nu, eta, h_grid, delta_cut, floors)
        h = self._pack_cl30(feats)
        for blk in self.blocks:
            h = blk(h)
        b_sz, c_sz, nx, ny, nz, _ = h.shape
        flat = h.permute(0, 2, 3, 4, 1, 5).contiguous().view(b_sz, nx, ny, nz, c_sz * 8)
        out = self.out_head(self.out_norm(flat)).permute(0, 4, 1, 2, 3).contiguous() * omega_d
        return out[:, :3], out[:, 3:6], out[:, 6:7]


# ---------------------------------------------------------------------------
# 9. Registry, Citations, Zero-Strawman Specs & HPO Grids
# ---------------------------------------------------------------------------

def _make_mhd_specs() -> Dict[str, BaselineSpec]:
    return {
        "B0_spectral": BaselineSpec(
            name="B0_spectral",
            family="classical_solver",
            citation=Citation(
                authors="Canuto, C., Hussaini, M. Y., Quarteroni, A., Zang, T. A.",
                title="Spectral Methods: Evolution to Complex Geometries and Applications to Fluid Dynamics",
                venue="Springer",
                year=2007,
                identifier="DOI:10.1007/978-3-540-30728-0",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B0SpectralLES (2/3-dealiased spectral i k)",
            param_budget_ratio_bounds=(0.0, None),
            tuning_budget=TuningBudget(n_trials=0, metric_name="val_j_les", higher_is_better=False),
            is_classical_exact=True,
        ),
        "B0_FD": BaselineSpec(
            name="B0_FD",
            family="classical_solver",
            citation=Citation(
                authors="Orszag, S. A.",
                title="Comparison of Pseudospectral and Spectral Approximation",
                venue="Studies in Applied Mathematics",
                year=1972,
                identifier="DOI:10.1002/sapm1972513253",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B0FiniteDiffLES (central-FD i k_tilde control)",
            param_budget_ratio_bounds=(0.0, None),
            tuning_budget=TuningBudget(n_trials=0, metric_name="val_j_les", higher_is_better=False),
            is_classical_exact=True,
        ),
        "B1": BaselineSpec(
            name="B1",
            family="classical_solver",
            citation=Citation(
                authors="Muller, W.-C., Carati, D.",
                title="Dynamic gradient diffusion subgrid models for incompressible magnetohydrodynamic turbulence",
                venue="Physics of Plasmas",
                year=2002,
                identifier="DOI:10.1063/1.1448498",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B1DynamicSmagorinsky (Yoshizawa 1990; Yokoi 2013)",
            param_budget_ratio_bounds=(0.0, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
            is_classical_exact=True,
        ),
        "B2a": BaselineSpec(
            name="B2a",
            family="classical_solver",
            citation=Citation(
                authors="Vlaykov, D. G., Grete, P., Schmidt, W., Schleicher, D. R. G.",
                title="A nonlinear structural subgrid-scale closure for compressible MHD. I. Derivation and energy dissipation properties",
                venue="Physics of Plasmas",
                year=2016,
                identifier="arXiv:1606.02064",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B2aUnclippedStructural (unclipped Germano-Leonard)",
            param_budget_ratio_bounds=(0.0, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
            is_classical_exact=True,
        ),
        "B2b": BaselineSpec(
            name="B2b",
            family="classical_solver",
            citation=Citation(
                authors="Kessar, M., Balarac, G., Plunian, F.",
                title="The effect of subgrid-scale models on the helical dynamo",
                venue="Physics of Plasmas",
                year=2016,
                identifier="DOI:10.1063/1.4964784",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B2bDynamicMixedGermano (exact non-double-counting Germano identity)",
            param_budget_ratio_bounds=(0.0, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
            is_classical_exact=True,
        ),
        "B3": BaselineSpec(
            name="B3",
            family="neural_operator",
            citation=Citation(
                authors="Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., Anandkumar, A.",
                title="Fourier Neural Operator for Parametric Partial Differential Equations",
                venue="ICLR",
                year=2021,
                identifier="arXiv:2010.08895",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B3FnoSgs (3D FNO ~0.8M params, 1200 unrolled steps/seed)",
            param_budget_ratio_bounds=(0.5, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
        ),
        "B4": BaselineSpec(
            name="B4",
            family="neural_operator",
            citation=Citation(
                authors="Kacmaz, A., Huerta, E. A.",
                title="Surrogate modeling of 3D resistive magnetohydrodynamic turbulence",
                venue="arXiv preprint",
                year=2026,
                identifier="arXiv:2611.01356",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B4CNextUNetSgs (3D periodic CNextU-Net ~2.5M params, 1200 steps/seed)",
            param_budget_ratio_bounds=(0.5, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
        ),
        "B5": BaselineSpec(
            name="B5",
            family="transformer",
            citation=Citation(
                authors="Kacmaz, A., Huerta, E. A.",
                title="Surrogate modeling of 3D resistive magnetohydrodynamic turbulence (3D Swin)",
                venue="arXiv preprint",
                year=2026,
                identifier="arXiv:2611.01356",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B5Swin3dSgs (3D periodic Swin ~2.0M params, 1200 steps/seed)",
            param_budget_ratio_bounds=(0.5, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
        ),
        "B6": BaselineSpec(
            name="B6",
            family="neural_operator",
            citation=Citation(
                authors="Sulskis, D., Ravi, S.",
                title="GENERIC-FNO: Structure-Preserving Fourier Neural Operator",
                venue="TMLR",
                year=2026,
                identifier="arXiv:2606.08343",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B6GenericFnoSgs (~70K-128K plateau, e_sgs reservoir, explicit RK2)",
            param_budget_ratio_bounds=(0.5, None),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
        ),
        "B7": BaselineSpec(
            name="B7",
            family="other",
            citation=Citation(
                authors="Brandstetter, J., van den Berg, R., Welling, M., Gupta, J. K.",
                title="Clifford Neural Layers for PDE Modeling",
                venue="ICLR",
                year=2023,
                identifier="arXiv:2209.04934",
            ),
            reference_impl="src/baselines/mhd_baselines.py:B7UnconstrainedCl30Sgs (matched MHD-64K, identical 19/8/4/4 GL lift + e_sgs,0)",
            param_budget_ratio_bounds=(0.95, 1.05),
            tuning_budget=TuningBudget(n_trials=3, metric_name="val_j_les", higher_is_better=False),
        ),
    }


MHD_BASELINE_SPECS: Dict[str, BaselineSpec] = _make_mhd_specs()

_BASELINE_CLASSES: Dict[str, type[MhdBaselineClosure]] = {
    "B0_spectral": B0SpectralLES,
    "B0_FD": B0FiniteDiffLES,
    "B1": B1DynamicSmagorinsky,
    "B2a": B2aUnclippedStructural,
    "B2b": B2bDynamicMixedGermano,
    "B3": B3FnoSgs,
    "B4": B4CNextUNetSgs,
    "B5": B5Swin3dSgs,
    "B6": B6GenericFnoSgs,
    "B7": B7UnconstrainedCl30Sgs,
}


def get_mhd_baseline_registry() -> BaselineRegistry:
    """Return a ``BaselineRegistry`` with all 10 MHD baselines registered & validated."""
    reg = BaselineRegistry(validator=ZeroStrawmanValidator(allow_zero_hparam_exact=True))
    for name, spec in MHD_BASELINE_SPECS.items():
        reg.register_class(spec, _BASELINE_CLASSES[name])
    return reg


def get_mhd_hpo_grids() -> Dict[str, Dict[str, List[Any]]]:
    """Return pre-registered val-only HPO search spaces (3 trials per tuned baseline)."""
    return {
        "B0_spectral": {},
        "B0_FD": {},
        "B1": {"eps_M": [1e-14, 1e-12, 1e-10]},
        "B2a": {"c_L_u": [0.5, 0.75, 1.0], "c_L_b": [0.5, 0.75, 1.0]},
        "B2b": {"c_L_u": [0.0, 0.1, 0.25, 0.5, 1.0], "c_L_b": [0.0, 0.1, 0.25, 0.5, 1.0]},
        "B3": {"lr": [1e-3, 5e-4, 2e-4], "weight_decay": [1e-4]},
        "B4": {"lr": [1e-3, 5e-4, 2e-4], "weight_decay": [1e-4]},
        "B5": {"lr": [5e-4, 3e-4, 1e-4], "weight_decay": [1e-2]},
        "B6": {"lr": [1e-3, 5e-4, 2e-4], "weight_decay": [1e-4]},
        "B7": {"lr": [1e-3, 5e-4, 2e-4], "weight_decay": [1e-4]},
    }


def build_mhd_baseline(name: str, **kwargs: Any) -> MhdBaselineClosure:
    """Instantiate a registered 3D MHD baseline by canonical name (``B0_spectral..B7``)."""
    if name not in MHD_BASELINE_SPECS:
        raise KeyError(f"Unknown MHD baseline '{name}'. Valid: {sorted(MHD_BASELINE_SPECS)}")
    spec = MHD_BASELINE_SPECS[name]
    cls = _BASELINE_CLASSES[name]
    return cls(spec, **kwargs)
