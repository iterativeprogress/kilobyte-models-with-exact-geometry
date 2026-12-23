"""Batched 2/3-dealiased pseudospectral 3D incompressible resistive MHD DNS solver.

Shared locked conventions (``ARCHITECTURE_MATH_SPEC.md`` §§2.1, 7.1):
- C-contiguous tensor layout ``(..., C, Nx, Ny, Nz)`` with ``dim -3 = x, -2 = y, -1 = z``.
- Periodic torus ``[0, 2*pi)^3``: ``h_grid = 2*pi/N``, ``dV = h_grid**3``, ``k_c = N // 3``.
- Exact spectral derivative ``i*k`` on ``0 < |k_a| <= k_c`` (DC and Nyquist identically zero).
- Rotational (Lamb) RHS:
    ``R_u = P_clean(u x omega + j x b)``,  ``R_b = curl_spec(P_{2/3}(u x b))``.
- Exact Coulomb vector potential ``A_hat = i*k x b_hat / |k|^2`` on ``0 < |k_a| <= k_c``.
- Deterministic sparse-shell Ornstein-Uhlenbeck forcing replayable identically across
  ``256^3``, ``128^3``, ``64^3``, and ``32^3`` grids whenever forcing modes satisfy ``|k_a| <= k_c``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

PI = math.pi
TWO_PI = 2.0 * math.pi


def _ensure_batched_vec(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Ensure shape ``(B, 3, N, N, N)``; returns ``(tensor, was_unbatched)``."""
    if x.ndim == 4 and x.shape[0] == 3:
        return x.unsqueeze(0), True
    if x.ndim == 5 and x.shape[1] == 3:
        return x, False
    raise ValueError(f"Expected vector field shape (..., 3, N, N, N), got {tuple(x.shape)}")


def _cross_vec(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross product along channel dimension ``-4`` for ``(..., 3, N, N, N)`` tensors."""
    return torch.cross(a, b, dim=-4)


@dataclasses.dataclass
class SpectralGrid3D:
    """Precomputed spectral wavenumbers and dealiasing masks on ``[0, 2*pi)^3``."""

    n: int
    device: torch.device
    dtype: torch.dtype
    h_grid: float
    dv: float
    k_c: int
    delta_cut: float
    k: torch.Tensor            # (3, N, N, N) real float
    k_int: torch.Tensor        # (3, N, N, N) int64
    k2: torch.Tensor           # (N, N, N) real float
    inv_k2: torch.Tensor       # (N, N, N) real float (0 at DC and outside k_c)
    dealias_mask: torch.Tensor # (N, N, N) bool: 0 < |k_a| <= k_c
    hypo_mask: torch.Tensor    # (N, N, N) bool: |k|^2 == 1 (exact k=1 box modes)
    k_shell: torch.Tensor      # (N, N, N) int64: round(|k|)
    # Half-space rfftn grids (last spectral axis length N // 2 + 1).
    k_r: torch.Tensor          # (3, N, N, N//2+1) real float
    k2_r: torch.Tensor         # (N, N, N//2+1) real float
    inv_k2_r: torch.Tensor     # (N, N, N//2+1) real float (0 at DC and outside k_c)
    dealias_mask_r: torch.Tensor  # (N, N, N//2+1) bool: 0 < |k_a| <= k_c, kz >= 0
    hypo_mask_r: torch.Tensor     # (N, N, N//2+1) bool: |k|^2 == 1, kz >= 0
    rfft_weight: torch.Tensor     # (N//2+1,) real float: 1 at kz=0,N/2; 2 otherwise

    @property
    def complex_dtype(self) -> torch.dtype:
        return torch.complex128 if self.dtype == torch.float64 else torch.complex64


_GRID_CACHE: Dict[Tuple[int, str, torch.dtype], SpectralGrid3D] = {}


def get_spectral_grid(
    n: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> SpectralGrid3D:
    """Return cached 3D periodic spectral grid for size ``n``."""
    if n < 4 or n % 2 != 0:
        raise ValueError(f"Grid size N must be an even integer >= 4, got {n}")
    dev = torch.device(device)
    key = (int(n), str(dev), dtype)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached

    h_grid = TWO_PI / float(n)
    dv = h_grid ** 3
    k_c = n // 3
    delta_cut = PI / float(k_c)

    freqs_int = torch.fft.fftfreq(n, d=1.0 / n, device=dev).round().to(torch.int64)
    kx_i, ky_i, kz_i = torch.meshgrid(freqs_int, freqs_int, freqs_int, indexing="ij")
    k_int = torch.stack((kx_i, ky_i, kz_i), dim=0)
    k = k_int.to(dtype)
    k2 = (k * k).sum(dim=0)

    k2_int = (k_int * k_int).sum(dim=0)
    in_cube = (kx_i.abs() <= k_c) & (ky_i.abs() <= k_c) & (kz_i.abs() <= k_c)
    dealias_mask = in_cube & (k2_int > 0)
    inv_k2 = torch.where(dealias_mask, 1.0 / torch.where(dealias_mask, k2, torch.ones_like(k2)), torch.zeros_like(k2))
    hypo_mask = k2_int == 1
    k_shell = torch.sqrt(k2).round().to(torch.int64)

    nz_r = n // 2 + 1
    freqs_r_int = torch.fft.rfftfreq(n, d=1.0 / n, device=dev).round().to(torch.int64)
    kxr_i, kyr_i, kzr_i = torch.meshgrid(freqs_int, freqs_int, freqs_r_int, indexing="ij")
    k_r = torch.stack((kxr_i, kyr_i, kzr_i), dim=0).to(dtype)
    k2_r = (k_r * k_r).sum(dim=0)
    k2_r_int = kxr_i * kxr_i + kyr_i * kyr_i + kzr_i * kzr_i
    dealias_mask_r = (kxr_i.abs() <= k_c) & (kyr_i.abs() <= k_c) & (kzr_i <= k_c) & (k2_r_int > 0)
    inv_k2_r = torch.where(
        dealias_mask_r,
        1.0 / torch.where(dealias_mask_r, k2_r, torch.ones_like(k2_r)),
        torch.zeros_like(k2_r),
    )
    hypo_mask_r = k2_r_int == 1
    rfft_weight = torch.full((nz_r,), 2.0, dtype=dtype, device=dev)
    rfft_weight[0] = 1.0
    if n % 2 == 0:
        rfft_weight[-1] = 1.0

    grid = SpectralGrid3D(
        n=n,
        device=dev,
        dtype=dtype,
        h_grid=h_grid,
        dv=dv,
        k_c=k_c,
        delta_cut=delta_cut,
        k=k,
        k_int=k_int,
        k2=k2,
        inv_k2=inv_k2,
        dealias_mask=dealias_mask,
        hypo_mask=hypo_mask,
        k_shell=k_shell,
        k_r=k_r,
        k2_r=k2_r,
        inv_k2_r=inv_k2_r,
        dealias_mask_r=dealias_mask_r,
        hypo_mask_r=hypo_mask_r,
        rfft_weight=rfft_weight,
    )
    _GRID_CACHE[key] = grid
    return grid


def _project_clean_hat(f_hat: torch.Tensor, grid: SpectralGrid3D) -> torch.Tensor:
    """Apply exact ``P_clean = P_{2/3} P_spec`` in Fourier space (DC & Nyquist zeroed)."""
    masked = f_hat * grid.dealias_mask
    k_dot_f = (grid.k * masked).sum(dim=-4, keepdim=True)
    return (masked - k_dot_f * grid.inv_k2 * grid.k) * grid.dealias_mask


def _project_clean_rhat(f_rhat: torch.Tensor, grid: SpectralGrid3D) -> torch.Tensor:
    """Apply exact ``P_clean = P_{2/3} P_spec`` in ``rfftn`` half-space."""
    masked = f_rhat * grid.dealias_mask_r
    k_dot_f = (grid.k_r * masked).sum(dim=-4, keepdim=True)
    return (masked - k_dot_f * grid.inv_k2_r * grid.k_r) * grid.dealias_mask_r


def _curl_hat(f_hat: torch.Tensor, grid: SpectralGrid3D) -> torch.Tensor:
    """Exact spectral curl ``i * k x f_hat`` with ``dealias_mask`` applied."""
    k_b = grid.k.to(f_hat.dtype)
    if f_hat.ndim == 5:
        k_b = k_b.unsqueeze(0).expand_as(f_hat)
    return 1j * torch.cross(k_b, f_hat, dim=-4) * grid.dealias_mask


def _curl_rhat(f_rhat: torch.Tensor, grid: SpectralGrid3D) -> torch.Tensor:
    """Exact spectral curl ``i * k x f_rhat`` in ``rfftn`` half-space."""
    k_b = grid.k_r.to(f_rhat.dtype)
    if f_rhat.ndim == 5:
        k_b = k_b.unsqueeze(0).expand_as(f_rhat)
    return 1j * torch.cross(k_b, f_rhat, dim=-4) * grid.dealias_mask_r


def _coulomb_A_hat(b_hat: torch.Tensor, grid: SpectralGrid3D) -> torch.Tensor:
    """Exact Coulomb vector potential ``A_hat = i*k x b_hat / |k|^2`` (0 at DC & Nyquist)."""
    k_b = grid.k.to(b_hat.dtype)
    if b_hat.ndim == 5:
        k_b = k_b.unsqueeze(0).expand_as(b_hat)
    return 1j * torch.cross(k_b, b_hat, dim=-4) * grid.inv_k2


def _div_spec_max(f_hat: torch.Tensor, grid: SpectralGrid3D) -> float:
    k_dot_f = (grid.k.to(f_hat.dtype) * (f_hat * grid.dealias_mask)).sum(dim=-4)
    div_phys = torch.fft.ifftn(1j * k_dot_f, dim=(-3, -2, -1)).real
    return float(div_phys.abs().max().item())


def compute_invariants(
    u: torch.Tensor,
    b: torch.Tensor,
) -> Dict[str, Any]:
    """Compute exact spectral/box-integral MHD invariants and diagnostics.

    Box integrals use ``dV = (2*pi/N)**3`` matching ``ARCHITECTURE_MATH_SPEC.md`` §2.1:
    ``E_u = 0.5 * dV * sum |u|^2``, ``E_b = 0.5 * dV * sum |b|^2``,
    ``H_c = dV * sum u.b``, ``H_m = dV * sum A.b``, ``H_k = dV * sum u.omega``.
    """
    ub, unbatched = _ensure_batched_vec(u)
    bb, _ = _ensure_batched_vec(b)
    if ub.shape != bb.shape:
        raise ValueError(f"u and b shapes must match, got {tuple(ub.shape)} vs {tuple(bb.shape)}")
    n = ub.shape[-1]
    grid = get_spectral_grid(n, device=ub.device, dtype=ub.dtype)

    u_hat = torch.fft.fftn(ub, dim=(-3, -2, -1))
    b_hat = torch.fft.fftn(bb, dim=(-3, -2, -1))
    omega_hat = _curl_hat(u_hat, grid)
    j_hat = _curl_hat(b_hat, grid)
    a_hat = _coulomb_A_hat(b_hat, grid)

    omega = torch.fft.ifftn(omega_hat, dim=(-3, -2, -1)).real
    j = torch.fft.ifftn(j_hat, dim=(-3, -2, -1)).real
    a = torch.fft.ifftn(a_hat, dim=(-3, -2, -1)).real

    dv = grid.dv
    e_u = 0.5 * dv * (ub * ub).sum(dim=(-4, -3, -2, -1))
    e_b = 0.5 * dv * (bb * bb).sum(dim=(-4, -3, -2, -1))
    e_tot = e_u + e_b
    h_c = dv * (ub * bb).sum(dim=(-4, -3, -2, -1))
    h_m = dv * (a * bb).sum(dim=(-4, -3, -2, -1))
    h_k = dv * (ub * omega).sum(dim=(-4, -3, -2, -1))

    u_rms = torch.sqrt((ub * ub).sum(dim=-4).mean(dim=(-3, -2, -1)))
    b_rms = torch.sqrt((bb * bb).sum(dim=-4).mean(dim=(-3, -2, -1)))
    omega_rms = torch.sqrt((omega * omega).sum(dim=-4).mean(dim=(-3, -2, -1)))
    j_rms = torch.sqrt((j * j).sum(dim=-4).mean(dim=(-3, -2, -1)))

    div_u = _div_spec_max(u_hat, grid)
    div_b = _div_spec_max(b_hat, grid)

    def _fmt(t: torch.Tensor) -> float | List[float]:
        return float(t[0].item()) if unbatched else [float(x) for x in t.tolist()]

    return {
        "E_u": _fmt(e_u),
        "E_b": _fmt(e_b),
        "E_tot": _fmt(e_tot),
        "H_c": _fmt(h_c),
        "H_m": _fmt(h_m),
        "H_k": _fmt(h_k),
        "u_rms": _fmt(u_rms),
        "b_rms": _fmt(b_rms),
        "omega_rms": _fmt(omega_rms),
        "j_rms": _fmt(j_rms),
        "div_spec_u_max": div_u,
        "div_spec_b_max": div_b,
    }


def sharp_spectral_filter_3d(field: torch.Tensor, n_les: int) -> torch.Tensor:
    """Exact sharp-spectral DNS->LES cutoff filter preserving physical amplitude.

    Copies modes ``|k_a| <= k_c = n_les // 3`` (zeroing DC/Nyquist outside ``k_c``)
    from ``(..., C, N_dns, N_dns, N_dns)`` to ``(..., C, n_les, n_les, n_les)``.
    """
    if field.ndim not in (4, 5):
        raise ValueError(f"Expected 4D or 5D tensor (..., C, N, N, N), got {tuple(field.shape)}")
    n_dns = field.shape[-1]
    if field.shape[-2] != n_dns or field.shape[-3] != n_dns:
        raise ValueError(f"Expected cubic grid, got spatial shape {tuple(field.shape[-3:])}")
    if n_les > n_dns or n_les < 4 or n_les % 2 != 0:
        raise ValueError(f"Invalid n_les={n_les} for n_dns={n_dns} (must be even, 4 <= n_les <= n_dns)")

    k_c = n_les // 3
    f_hat = torch.fft.fftn(field, dim=(-3, -2, -1))
    out_shape = field.shape[:-3] + (n_les, n_les, n_les)
    f_hat_les = torch.zeros(out_shape, dtype=f_hat.dtype, device=field.device)

    pos_idx = torch.arange(0, k_c + 1, device=field.device)
    neg_dns = torch.arange(n_dns - k_c, n_dns, device=field.device)
    neg_les = torch.arange(n_les - k_c, n_les, device=field.device)
    src_1d = torch.cat((pos_idx, neg_dns), dim=0)
    dst_1d = torch.cat((pos_idx, neg_les), dim=0)

    block = f_hat.index_select(-3, src_1d).index_select(-2, src_1d).index_select(-1, src_1d)
    # Assign corner cube into LES spectrum and rescale FFT normalization.
    grid_x, grid_y, grid_z = torch.meshgrid(dst_1d, dst_1d, dst_1d, indexing="ij")
    f_hat_les[..., grid_x, grid_y, grid_z] = block

    if n_les < n_dns:
        # Zero DC only? No, keep mean=0 for velocity/magnetic fields when caller filters u/b,
        # while allowing general scalar fields (like |u|^2) to keep DC!
        scale = (float(n_les) / float(n_dns)) ** 3
        f_hat_les = f_hat_les * scale

    return torch.fft.ifftn(f_hat_les, dim=(-3, -2, -1)).real


def filter_mhd_pair_3d(
    u_dns: torch.Tensor,
    b_dns: torch.Tensor,
    n_les: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Filter ``(u, b)`` to ``n_les^3`` and enforce exact ``P_clean`` (zero-mean solenoidal)."""
    u_bar = sharp_spectral_filter_3d(u_dns, n_les)
    b_bar = sharp_spectral_filter_3d(b_dns, n_les)
    grid = get_spectral_grid(n_les, device=u_bar.device, dtype=u_bar.dtype)
    ub, unbatched = _ensure_batched_vec(u_bar)
    bb, _ = _ensure_batched_vec(b_bar)
    u_out = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(ub, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    b_out = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(bb, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    if unbatched:
        return u_out.squeeze(0), b_out.squeeze(0)
    return u_out, b_out


def compute_true_sgs_tensors(
    u_dns: torch.Tensor,
    b_dns: torch.Tensor,
    n_les: int,
) -> Dict[str, torch.Tensor]:
    """Compute exact sharp-spectral filtered sub-grid stresses, EMF, energy & flux."""
    ub, unbatched = _ensure_batched_vec(u_dns)
    bb, _ = _ensure_batched_vec(b_dns)
    bsz = ub.shape[0]
    u_bar, b_bar = filter_mhd_pair_3d(ub, bb, n_les)

    # Compute exact filtered quadratic products (preserving DC!).
    uu_f = sharp_spectral_filter_3d(
        (ub.unsqueeze(2) * ub.unsqueeze(1)).reshape(bsz, 9, *ub.shape[-3:]), n_les
    ).reshape(bsz, 3, 3, n_les, n_les, n_les)
    bb_f = sharp_spectral_filter_3d(
        (bb.unsqueeze(2) * bb.unsqueeze(1)).reshape(bsz, 9, *bb.shape[-3:]), n_les
    ).reshape(bsz, 3, 3, n_les, n_les, n_les)

    tau_raw = (uu_f - bb_f) - (u_bar.unsqueeze(2) * u_bar.unsqueeze(1) - b_bar.unsqueeze(2) * b_bar.unsqueeze(1))
    trace = (tau_raw[:, 0, 0] + tau_raw[:, 1, 1] + tau_raw[:, 2, 2]) / 3.0
    eye = torch.eye(3, device=ub.device, dtype=ub.dtype).view(1, 3, 3, 1, 1, 1)
    tau_u_dev = tau_raw - trace.unsqueeze(1).unsqueeze(1) * eye

    uxb_f = sharp_spectral_filter_3d(_cross_vec(ub, bb), n_les)
    emf_true = uxb_f - _cross_vec(u_bar, b_bar)

    e_tot_f = 0.5 * sharp_spectral_filter_3d(
        ((ub * ub).sum(dim=1, keepdim=True) + (bb * bb).sum(dim=1, keepdim=True)),
        n_les,
    )
    e_bar_loc = 0.5 * ((u_bar * u_bar).sum(dim=1, keepdim=True) + (b_bar * b_bar).sum(dim=1, keepdim=True))
    e_sgs_true = e_tot_f - e_bar_loc

    # Exact resolved spectral strain S_bar and current j_bar on LES grid for transfer Pi_sgs.
    grid_les = get_spectral_grid(n_les, device=ub.device, dtype=ub.dtype)
    u_hat = torch.fft.fftn(u_bar, dim=(-3, -2, -1))
    b_hat = torch.fft.fftn(b_bar, dim=(-3, -2, -1))
    j_bar = torch.fft.ifftn(_curl_hat(b_hat, grid_les), dim=(-3, -2, -1)).real

    k_b = grid_les.k.to(u_hat.dtype).unsqueeze(0)
    grad_u = torch.empty((bsz, 3, 3, n_les, n_les, n_les), dtype=ub.dtype, device=ub.device)
    for i in range(3):
        for j in range(3):
            grad_u[:, i, j] = torch.fft.ifftn(1j * k_b[:, j] * u_hat[:, i], dim=(-3, -2, -1)).real
    s_bar = 0.5 * (grad_u + grad_u.transpose(1, 2))

    # Pointwise energy transfer from resolved to sub-grid: Pi_sgs < 0 => local backscatter.
    pi_sgs = -(tau_u_dev * s_bar).sum(dim=(1, 2), keepdim=False).unsqueeze(1) - (emf_true * j_bar).sum(dim=1, keepdim=True)

    if unbatched:
        return {
            "u_bar": u_bar.squeeze(0),
            "b_bar": b_bar.squeeze(0),
            "tau_u_true": tau_u_dev.squeeze(0),
            "E_true": emf_true.squeeze(0),
            "e_sgs_true": e_sgs_true.squeeze(0),
            "pi_sgs": pi_sgs.squeeze(0),
        }
    return {
        "u_bar": u_bar,
        "b_bar": b_bar,
        "tau_u_true": tau_u_dev,
        "E_true": emf_true,
        "e_sgs_true": e_sgs_true,
        "pi_sgs": pi_sgs,
    }


def compute_resolution_metrics(
    u_dns: torch.Tensor,
    b_dns: torch.Tensor,
    nu: float,
    eta: float,
    *,
    n_les: Optional[int] = None,
) -> Dict[str, float]:
    """Compute DNS Kolmogorov/Ohmic/Batchelor resolution and LES SGS diagnostics."""
    ub, _ = _ensure_batched_vec(u_dns)
    bb, _ = _ensure_batched_vec(b_dns)
    n_dns = ub.shape[-1]
    grid = get_spectral_grid(n_dns, device=ub.device, dtype=ub.dtype)

    u_hat = torch.fft.fftn(ub, dim=(-3, -2, -1))
    b_hat = torch.fft.fftn(bb, dim=(-3, -2, -1))
    omega = torch.fft.ifftn(_curl_hat(u_hat, grid), dim=(-3, -2, -1)).real
    j = torch.fft.ifftn(_curl_hat(b_hat, grid), dim=(-3, -2, -1)).real

    eps_kin = float((nu * (omega * omega).sum(dim=1).mean()).item())
    eps_mag = float((eta * (j * j).sum(dim=1).mean()).item())
    eps_tot = eps_kin + eps_mag
    eps_safe = max(eps_tot, 1e-30)

    u_rms = float(torch.sqrt((ub * ub).sum(dim=1).mean()).item())
    b_rms = float(torch.sqrt((bb * bb).sum(dim=1).mean()).item())
    pm = float(eta and (nu / eta) or 1.0)
    k_max = float(grid.k_c)

    eta_k = (nu ** 3 / eps_safe) ** 0.25
    eta_ohmic = (eta ** 3 / eps_safe) ** 0.25
    eta_b = (nu * (eta ** 2) / eps_safe) ** 0.25

    re_box = u_rms * TWO_PI / nu
    rm_box = u_rms * TWO_PI / eta
    re_lambda = ((u_rms ** 2) / 3.0) * math.sqrt(15.0 / (nu * max(eps_kin, 1e-30)))

    out: Dict[str, float] = {
        "k_max": k_max,
        "eps_kin": eps_kin,
        "eps_mag": eps_mag,
        "eps_tot": eps_tot,
        "u_rms": u_rms,
        "b_rms": b_rms,
        "Pm": pm,
        "Re_box": re_box,
        "Rm_box": rm_box,
        "Re_lambda_1d": re_lambda,
        "eta_K": eta_k,
        "eta_ohmic": eta_ohmic,
        "eta_B": eta_b,
        "k_max_eta_K": k_max * eta_k,
        "k_max_eta_ohmic": k_max * eta_ohmic,
        "k_max_eta_min": k_max * min(eta_k, eta_ohmic),
        "k_max_eta_B": k_max * eta_b,
    }

    if n_les is not None and n_les <= n_dns:
        sgs = compute_true_sgs_tensors(ub, bb, n_les)
        e_tot_mean = float((0.5 * ((ub * ub).sum(dim=1) + (bb * bb).sum(dim=1)).mean()).item())
        e_sgs_mean = float(sgs["e_sgs_true"].mean().item())
        f_sgs = e_sgs_mean / max(e_tot_mean, 1e-30)
        f_back = float((sgs["pi_sgs"] < 0.0).to(ub.dtype).mean().item())
        # Upscale magnetic helicity transfer into k in [2, 5] on the DNS grid.
        k_c_les = n_les // 3
        emf_hat = torch.fft.fftn(_cross_vec(ub, bb), dim=(-3, -2, -1)) * grid.dealias_mask
        t_hm_mode = 2.0 * (b_hat.conj() * emf_hat).sum(dim=1).real / (float(n_dns) ** 6)
        low_mask = (grid.k_shell >= 2) & (grid.k_shell <= min(5, k_c_les))
        hm_flux_low = float(t_hm_mode[:, low_mask].sum(dim=-1).mean().item())
        out["f_sgs"] = f_sgs
        out["f_back"] = f_back
        out["hm_transfer_k2_5"] = hm_flux_low

    return out


# ---------------------------------------------------------------------------
# Classic Analytic Test Initial Conditions
# ---------------------------------------------------------------------------

def _periodic_coords(n: int, device: torch.device | str, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lin = torch.linspace(0.0, TWO_PI, n + 1, device=device, dtype=dtype)[:-1]
    return torch.meshgrid(lin, lin, lin, indexing="ij")


def taylor_green_ic(
    n: int,
    *,
    b0: float = 1.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """3D incompressible MHD Taylor-Green vortex (Brachet et al. insulating form)."""
    x, y, z = _periodic_coords(n, device, dtype)
    ux = torch.sin(x) * torch.cos(y) * torch.cos(z)
    uy = -torch.cos(x) * torch.sin(y) * torch.cos(z)
    uz = torch.zeros_like(x)
    bx = b0 * torch.cos(x) * torch.sin(y) * torch.sin(z)
    by = -b0 * torch.sin(x) * torch.cos(y) * torch.sin(z)
    bz = torch.zeros_like(x)
    u = torch.stack((ux, uy, uz), dim=0)
    b = torch.stack((bx, by, bz), dim=0)
    grid = get_spectral_grid(n, device=device, dtype=dtype)
    u = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(u, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    b = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(b, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    return u, b


def orszag_tang_3d_ic(
    n: int,
    *,
    amp: float = 1.0,
    b0: float = 0.8,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """3D incompressible Orszag-Tang vortex (Mininni-Pouquet-Montgomery 2006)."""
    x, y, z = _periodic_coords(n, device, dtype)
    ux = -2.0 * torch.sin(y)
    uy = 2.0 * torch.sin(x)
    uz = torch.zeros_like(x)
    bx = b0 * (-2.0 * torch.sin(2.0 * y) + torch.sin(z))
    by = b0 * (2.0 * torch.sin(x) + torch.sin(z))
    bz = b0 * (torch.sin(x) + torch.sin(y))
    u = amp * torch.stack((ux, uy, uz), dim=0)
    b = amp * torch.stack((bx, by, bz), dim=0)
    grid = get_spectral_grid(n, device=device, dtype=dtype)
    u = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(u, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    b = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(b, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    return u, b


def abc_beltrami_ic(
    n: int,
    *,
    a_coef: float = 1.0,
    b_coef: float = 1.0,
    c_coef: float = 1.0,
    k_wave: int = 1,
    alfven_ratio: float = 0.5,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stationary maximal-helicity ABC Beltrami MHD equilibrium (curl u = k u)."""
    x, y, z = _periodic_coords(n, device, dtype)
    kf = float(k_wave)
    ux = a_coef * torch.sin(kf * z) + c_coef * torch.cos(kf * y)
    uy = b_coef * torch.sin(kf * x) + a_coef * torch.cos(kf * z)
    uz = c_coef * torch.sin(kf * y) + b_coef * torch.cos(kf * x)
    u = torch.stack((ux, uy, uz), dim=0)
    b = alfven_ratio * u
    return u, b


def _pole_free_helical_basis(k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pole-free antipodal helical eigenmodes e_+, e_- for wavevectors ``k`` of shape ``(M, 3)``."""
    k_norm = torch.linalg.norm(k, dim=-1, keepdim=True).clamp_min(1e-30)
    k_hat = k / k_norm
    z_hat = torch.tensor([0.0, 0.0, 1.0], dtype=k.dtype, device=k.device).expand_as(k_hat)
    x_hat = torch.tensor([1.0, 0.0, 0.0], dtype=k.dtype, device=k.device).expand_as(k_hat)
    cross_z = torch.cross(k_hat, z_hat, dim=-1)
    perp_norm = torch.linalg.norm(cross_z, dim=-1, keepdim=True)
    on_z = perp_norm <= 1e-12
    sgn_kz = torch.where(k[..., 2:3] >= 0.0, torch.ones_like(k[..., 2:3]), -torch.ones_like(k[..., 2:3]))
    e1 = torch.where(on_z, sgn_kz * x_hat, cross_z / perp_norm.clamp_min(1e-30))
    e2 = torch.cross(k_hat, e1, dim=-1)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    e_plus = (e1.to(torch.complex128 if k.dtype == torch.float64 else torch.complex64) + 1j * e2) * inv_sqrt2
    e_minus = (e1.to(torch.complex128 if k.dtype == torch.float64 else torch.complex64) - 1j * e2) * inv_sqrt2
    return e_plus, e_minus


def _hermitian_pairs_in_shell(
    k_min: float,
    k_max: float,
    k_c_cap: int,
) -> List[Tuple[int, int, int]]:
    """List one canonical representative per antipodal pair ``(k, -k)`` in shell ``[k_min, k_max]``."""
    hi = min(int(math.floor(k_max)), k_c_cap)
    kmin2 = k_min * k_min - 1e-12
    kmax2 = k_max * k_max + 1e-12
    pairs: List[Tuple[int, int, int]] = []
    for kx in range(-hi, hi + 1):
        for ky in range(-hi, hi + 1):
            for kz in range(-hi, hi + 1):
                # Canonical half-space avoids double-counting (k, -k).
                if (kx < 0) or (kx == 0 and ky < 0) or (kx == 0 and ky == 0 and kz <= 0):
                    continue
                r2 = kx * kx + ky * ky + kz * kz
                if kmin2 <= r2 <= kmax2:
                    pairs.append((kx, ky, kz))
    return pairs


def _scatter_hermitian_modes(
    modes_k: torch.Tensor,
    amps: torch.Tensor,
    n: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Place conjugate-symmetric Fourier modes ``(M, 3)`` into real field ``(3, N, N, N)``."""
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    f_hat = torch.zeros((3, n, n, n), dtype=cdtype, device=device)
    if modes_k.shape[0] == 0:
        return torch.zeros((3, n, n, n), dtype=dtype, device=device)
    ix = modes_k[:, 0] % n
    iy = modes_k[:, 1] % n
    iz = modes_k[:, 2] % n
    nx = (-modes_k[:, 0]) % n
    ny = (-modes_k[:, 1]) % n
    nz = (-modes_k[:, 2]) % n
    # Store unnormalized inverse-FFT spectrum scaling (N^3) so amplitudes stay N-independent.
    scaled = amps.to(cdtype) * (float(n) ** 3)
    for c in range(3):
        f_hat[c, ix, iy, iz] = scaled[:, c]
        f_hat[c, nx, ny, nz] = scaled[:, c].conj()
    return torch.fft.ifftn(f_hat, dim=(-3, -2, -1)).real


def sample_regime_ic(
    regime_kind: str,
    seed: int,
    n: int,
    *,
    sigma_m: float = 0.95,
    sigma_c: float = 0.70,
    u_rms_target: float = 1.0,
    b_rms_target: float = 1.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic zero-mean solenoidal MHD initial conditions for regimes R1-R4."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFF)
    grid = get_spectral_grid(n, device=dev, dtype=dtype)
    k_c = grid.k_c

    kind = regime_kind.lower().strip()
    if kind in ("r1a", "r1b"):
        k_lo, k_hi = (6.0, float(min(8, k_c))) if kind == "r1a" else (float(min(7, max(2, k_c - 1))), float(min(12, k_c)))
        if k_lo > k_hi:
            k_lo = max(1.0, float(k_c - 1))
            k_hi = float(k_c)
        pairs = _hermitian_pairs_in_shell(k_lo, k_hi, k_c)
        if not pairs:
            pairs = _hermitian_pairs_in_shell(1.0, float(max(1, k_c)), k_c)
        mk_cpu = torch.tensor(pairs, dtype=torch.int64)
        k_f = mk_cpu.to(dtype)
        ep, em = _pole_free_helical_basis(k_f)
        m = mk_cpu.shape[0]
        w_dom = math.sqrt(0.5 * (1.0 + abs(sigma_m)))
        w_sub = math.sqrt(0.5 * (1.0 - abs(sigma_m)))
        z_r = torch.randn((m,), generator=gen, dtype=dtype)
        z_i = torch.randn((m,), generator=gen, dtype=dtype)
        phase_b = (z_r + 1j * z_i) / math.sqrt(2.0)
        z_r2 = torch.randn((m,), generator=gen, dtype=dtype)
        z_i2 = torch.randn((m,), generator=gen, dtype=dtype)
        phase_b2 = (z_r2 + 1j * z_i2) / math.sqrt(2.0)
        if sigma_m >= 0.0:
            b_amp = (w_dom * phase_b.unsqueeze(-1) * ep + w_sub * phase_b2.unsqueeze(-1) * em)
        else:
            b_amp = (w_dom * phase_b.unsqueeze(-1) * em + w_sub * phase_b2.unsqueeze(-1) * ep)
        # Weak independent velocity kick preserving zero-mean solenoidal structure.
        u_r = torch.randn((m, 2), generator=gen, dtype=dtype)
        u_i = torch.randn((m, 2), generator=gen, dtype=dtype)
        u_c = (u_r + 1j * u_i) * 0.5
        u_amp = u_c[:, 0:1] * ep + u_c[:, 1:2] * em

        u = _scatter_hermitian_modes(mk_cpu.to(dev), u_amp.to(dev), n, dtype, dev)
        b = _scatter_hermitian_modes(mk_cpu.to(dev), b_amp.to(dev), n, dtype, dev)
    elif kind == "r2":
        k_lo, k_hi = 2.0, float(min(3, k_c))
        if k_hi < k_lo:
            k_lo, k_hi = 1.0, float(max(1, k_c))
        pairs = _hermitian_pairs_in_shell(k_lo, k_hi, k_c)
        mk_cpu = torch.tensor(pairs, dtype=torch.int64)
        ep, em = _pole_free_helical_basis(mk_cpu.to(dtype))
        m = mk_cpu.shape[0]
        # Elsasser imbalance: z^+ = u + b, z^- = u - b.
        sc = max(-0.98, min(0.98, float(sigma_c)))
        e_plus = 0.5 * (1.0 + sc)
        e_minus = 0.5 * (1.0 - sc)
        zp_c = (torch.randn((m, 2), generator=gen, dtype=dtype) + 1j * torch.randn((m, 2), generator=gen, dtype=dtype)) * math.sqrt(e_plus)
        zm_c = (torch.randn((m, 2), generator=gen, dtype=dtype) + 1j * torch.randn((m, 2), generator=gen, dtype=dtype)) * math.sqrt(e_minus)
        zp = zp_c[:, 0:1] * ep + zp_c[:, 1:2] * em
        zm = zm_c[:, 0:1] * ep + zm_c[:, 1:2] * em
        u_amp = 0.5 * (zp + zm)
        b_amp = 0.5 * (zp - zm)
        u = _scatter_hermitian_modes(mk_cpu.to(dev), u_amp.to(dev), n, dtype, dev)
        b = _scatter_hermitian_modes(mk_cpu.to(dev), b_amp.to(dev), n, dtype, dev)
    elif kind in ("r3", "r3a", "r3b", "r3c"):
        # Multi-sheet configuration: superposed shifted Orszag-Tang-like modes + k=2 solenoidal noise.
        u_ot, b_ot = orszag_tang_3d_ic(n, amp=0.5, b0=0.8, device=dev, dtype=dtype)
        k_hi = float(min(3, max(2, k_c)))
        pairs = _hermitian_pairs_in_shell(1.5, k_hi, k_c)
        mk_cpu = torch.tensor(pairs, dtype=torch.int64)
        ep, em = _pole_free_helical_basis(mk_cpu.to(dtype))
        m = mk_cpu.shape[0]
        uc = (torch.randn((m, 2), generator=gen, dtype=dtype) + 1j * torch.randn((m, 2), generator=gen, dtype=dtype)) * 0.5
        bc = (torch.randn((m, 2), generator=gen, dtype=dtype) + 1j * torch.randn((m, 2), generator=gen, dtype=dtype)) * 0.5
        u = u_ot + _scatter_hermitian_modes(mk_cpu.to(dev), (uc[:, 0:1] * ep + uc[:, 1:2] * em).to(dev), n, dtype, dev)
        b = b_ot + _scatter_hermitian_modes(mk_cpu.to(dev), (bc[:, 0:1] * ep + bc[:, 1:2] * em).to(dev), n, dtype, dev)
    elif kind == "r4":
        # Non-helical isotropic decaying control: balanced e_+ / e_- and orthogonal u/b phases.
        k_hi = float(min(3, max(2, k_c)))
        pairs = _hermitian_pairs_in_shell(1.5, k_hi, k_c)
        mk_cpu = torch.tensor(pairs, dtype=torch.int64)
        ep, em = _pole_free_helical_basis(mk_cpu.to(dtype))
        m = mk_cpu.shape[0]
        # Equal magnitudes on + and - helical polarizations for zero mean magnetic & kinetic helicity.
        bu = torch.randn((m,), generator=gen, dtype=dtype) + 1j * torch.randn((m,), generator=gen, dtype=dtype)
        phi_u = torch.exp(1j * (2.0 * PI * torch.rand((m,), generator=gen, dtype=dtype)))
        u_amp = bu.unsqueeze(-1) * (ep + phi_u.unsqueeze(-1) * em)
        # Rotate b phase by pi/2 relative to u on each mode so cross-helicity H_c cancels identically.
        b_amp = (1j * bu.abs().to(u_amp.dtype)).unsqueeze(-1) * (
            torch.exp(1j * torch.angle(bu)).unsqueeze(-1) * ep
            + phi_u.unsqueeze(-1) * torch.exp(1j * torch.angle(bu)).unsqueeze(-1) * em
        )
        u = _scatter_hermitian_modes(mk_cpu.to(dev), u_amp.to(dev), n, dtype, dev)
        b = _scatter_hermitian_modes(mk_cpu.to(dev), b_amp.to(dev), n, dtype, dev)
    else:
        raise ValueError(f"Unknown regime_kind {regime_kind!r}")

    # Enforce exact zero-mean solenoidal projection and normalize RMS amplitudes.
    u = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(u, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    b = torch.fft.ifftn(_project_clean_hat(torch.fft.fftn(b, dim=(-3, -2, -1)), grid), dim=(-3, -2, -1)).real
    urms = torch.sqrt((u * u).sum(dim=0).mean()).clamp_min(1e-12)
    brms = torch.sqrt((b * b).sum(dim=0).mean()).clamp_min(1e-12)
    u = u * (u_rms_target / urms)
    b = b * (b_rms_target / brms)
    return u, b


# ---------------------------------------------------------------------------
# Sparse-Shell Deterministic OU Forcing (Identical Across DNS & LES Grids!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SparseShellForcing:
    """Deterministic solenoidal OU forcing on sparse modes ``|k_a| <= k_c_les``.

    Because amplitudes are stored directly on the canonical Fourier half-space,
    evaluating ``field_at_step(step, N)`` or ``spectral_at_step(step, N)`` yields
    the **exact same physical forcing** on ``256^3``, ``128^3``, ``64^3``, and
    ``32^3`` grids, with zero CPU->GPU copies once staged.
    """

    kind: str
    modes_k: torch.Tensor       # (M, 3) int64 (CPU)
    fu_amps: torch.Tensor       # (n_steps, M, 3) complex (CPU)
    fb_amps: torch.Tensor       # (n_steps, M, 3) complex (CPU)
    dt: float
    sigma_m: float = 0.0
    sigma_c: float = 0.0
    eps_f: float = 0.0
    _stage_cache: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, ...]] = dataclasses.field(
        default_factory=dict, repr=False, compare=False
    )
    _rstage_cache: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, ...]] = dataclasses.field(
        default_factory=dict, repr=False, compare=False
    )

    def _get_staged(
        self,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, ...]:
        key = (int(n), str(device), dtype)
        cached = self._stage_cache.get(key)
        if cached is not None:
            return cached
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        mk = self.modes_k.to(device)
        ix = mk[:, 0] % n
        iy = mk[:, 1] % n
        iz = mk[:, 2] % n
        nx = (-mk[:, 0]) % n
        ny = (-mk[:, 1]) % n
        nz = (-mk[:, 2]) % n
        scale = float(n) ** 3
        fu_d = self.fu_amps.to(device=device, dtype=cdtype) * scale
        fb_d = self.fb_amps.to(device=device, dtype=cdtype) * scale
        staged = (ix, iy, iz, nx, ny, nz, fu_d, fb_d)
        self._stage_cache[key] = staged
        return staged

    def _get_rstaged(
        self,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, ...]:
        key = (int(n), str(device), dtype)
        cached = self._rstage_cache.get(key)
        if cached is not None:
            return cached
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        mk = self.modes_k.to(device)
        neg_kz = mk[:, 2] < 0
        rx = torch.where(neg_kz, -mk[:, 0], mk[:, 0]) % n
        ry = torch.where(neg_kz, -mk[:, 1], mk[:, 1]) % n
        rz = torch.where(neg_kz, -mk[:, 2], mk[:, 2])
        scale = float(n) ** 3
        fu_d = self.fu_amps.to(device=device, dtype=cdtype) * scale
        fb_d = self.fb_amps.to(device=device, dtype=cdtype) * scale
        if neg_kz.any():
            fu_d = fu_d.clone()
            fb_d = fb_d.clone()
            fu_d[:, neg_kz] = fu_d[:, neg_kz].conj()
            fb_d[:, neg_kz] = fb_d[:, neg_kz].conj()
        zero_idx = torch.nonzero(mk[:, 2] == 0, as_tuple=False).reshape(-1)
        zx = (-mk[zero_idx, 0]) % n
        zy = (-mk[zero_idx, 1]) % n
        staged = (rx, ry, rz, zero_idx, zx, zy, fu_d, fb_d)
        self._rstage_cache[key] = staged
        return staged

    def field_at_step(
        self,
        step_idx: int,
        n: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.modes_k.shape[0] == 0:
            z = torch.zeros((3, n, n, n), dtype=dtype, device=device)
            return z, z
        fu_rhat, fb_rhat = self.rspectral_at_step(step_idx, n, device=device, dtype=dtype)
        return (
            torch.fft.irfftn(fu_rhat, s=(n, n, n), dim=(-3, -2, -1)),
            torch.fft.irfftn(fb_rhat, s=(n, n, n), dim=(-3, -2, -1)),
        )

    def rspectral_at_step(
        self,
        step_idx: int,
        n: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        nz_r = n // 2 + 1
        if self.modes_k.shape[0] == 0:
            z = torch.zeros((3, n, n, nz_r), dtype=cdtype, device=device)
            return z, z
        dev = torch.device(device)
        rx, ry, rz, zero_idx, zx, zy, fu_d, fb_d = self._get_rstaged(n, dev, dtype)
        idx = min(max(int(step_idx), 0), fu_d.shape[0] - 1)
        fu_rhat = torch.zeros((3, n, n, nz_r), dtype=cdtype, device=dev)
        fb_rhat = torch.zeros((3, n, n, nz_r), dtype=cdtype, device=dev)
        au = fu_d[idx].transpose(0, 1)  # (3, M)
        ab = fb_d[idx].transpose(0, 1)  # (3, M)
        fu_rhat[:, rx, ry, rz] = au
        fb_rhat[:, rx, ry, rz] = ab
        if zero_idx.numel() > 0:
            fu_rhat[:, zx, zy, 0] = au[:, zero_idx].conj()
            fb_rhat[:, zx, zy, 0] = ab[:, zero_idx].conj()
        return fu_rhat, fb_rhat

    def spectral_at_step(
        self,
        step_idx: int,
        n: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        if self.modes_k.shape[0] == 0:
            z = torch.zeros((3, n, n, n), dtype=cdtype, device=device)
            return z, z
        dev = torch.device(device)
        ix, iy, iz, nx, ny, nz, fu_d, fb_d = self._get_staged(n, dev, dtype)
        idx = min(max(int(step_idx), 0), fu_d.shape[0] - 1)
        fu_hat = torch.zeros((3, n, n, n), dtype=cdtype, device=dev)
        fb_hat = torch.zeros((3, n, n, n), dtype=cdtype, device=dev)
        au = fu_d[idx].transpose(0, 1)  # (3, M)
        ab = fb_d[idx].transpose(0, 1)  # (3, M)
        fu_hat[:, ix, iy, iz] = au
        fu_hat[:, nx, ny, nz] = au.conj()
        fb_hat[:, ix, iy, iz] = ab
        fb_hat[:, nx, ny, nz] = ab.conj()
        return fu_hat, fb_hat

    def to_numpy_dict(self) -> Dict[str, Any]:
        return {
            "forcing_modes_k": self.modes_k.cpu().numpy().astype("int32"),
            "forcing_fu_amps": self.fu_amps.cpu().numpy().astype("complex64"),
            "forcing_fb_amps": self.fb_amps.cpu().numpy().astype("complex64"),
            "forcing_dt": float(self.dt),
        }


class BatchedSparseShellForcing:
    """GPU-staged vectorized sparse-shell forcing for ``B`` concurrent trajectories."""

    def __init__(
        self,
        forcings: Sequence[Optional[SparseShellForcing]],
        n: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if not forcings:
            raise ValueError("forcings must be non-empty")
        self.batch_size = len(forcings)
        self.n = int(n)
        self.device = torch.device(device)
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64

        active = [f for f in forcings if f is not None and f.kind != "none" and f.modes_k.shape[0] > 0]
        if not active:
            self.is_empty = True
            self.n_steps = 0
            return

        self.is_empty = False
        # Fast path when all active trajectories share identical modes_k (standard within a regime).
        ref_k = active[0].modes_k
        same_modes = all(
            f.modes_k.shape == ref_k.shape and torch.equal(f.modes_k, ref_k) for f in active[1:]
        )
        n_steps = max(f.fu_amps.shape[0] for f in active)
        self.n_steps = n_steps
        scale = float(self.n) ** 3

        if same_modes:
            union_k = ref_k.to(self.device)
            m = union_k.shape[0]
            fu_all = torch.zeros((self.batch_size, n_steps, 3, m), dtype=self.cdtype, device=self.device)
            fb_all = torch.zeros((self.batch_size, n_steps, 3, m), dtype=self.cdtype, device=self.device)
            for bi, f in enumerate(forcings):
                if f is None or f.kind == "none" or f.modes_k.shape[0] == 0:
                    continue
                t_f = f.fu_amps.shape[0]
                fu_all[bi, :t_f] = f.fu_amps.to(device=self.device, dtype=self.cdtype).permute(0, 2, 1) * scale
                fb_all[bi, :t_f] = f.fb_amps.to(device=self.device, dtype=self.cdtype).permute(0, 2, 1) * scale
                if t_f < n_steps:
                    fu_all[bi, t_f:] = fu_all[bi, t_f - 1 : t_f]
                    fb_all[bi, t_f:] = fb_all[bi, t_f - 1 : t_f]
        else:
            key_to_idx: Dict[Tuple[int, int, int], int] = {}
            mode_rows: List[Tuple[int, int, int]] = []
            for f in active:
                for row in f.modes_k.tolist():
                    tup = (int(row[0]), int(row[1]), int(row[2]))
                    if tup not in key_to_idx:
                        key_to_idx[tup] = len(mode_rows)
                        mode_rows.append(tup)
            union_k = torch.tensor(mode_rows, dtype=torch.int64, device=self.device)
            m = union_k.shape[0]
            fu_all = torch.zeros((self.batch_size, n_steps, 3, m), dtype=self.cdtype, device=self.device)
            fb_all = torch.zeros((self.batch_size, n_steps, 3, m), dtype=self.cdtype, device=self.device)
            for bi, f in enumerate(forcings):
                if f is None or f.kind == "none" or f.modes_k.shape[0] == 0:
                    continue
                t_f = f.fu_amps.shape[0]
                dst = torch.tensor(
                    [key_to_idx[(int(r[0]), int(r[1]), int(r[2]))] for r in f.modes_k.tolist()],
                    dtype=torch.int64,
                    device=self.device,
                )
                fu_src = f.fu_amps.to(device=self.device, dtype=self.cdtype).permute(0, 2, 1) * scale
                fb_src = f.fb_amps.to(device=self.device, dtype=self.cdtype).permute(0, 2, 1) * scale
                fu_all[bi, :t_f, :, dst] = fu_src
                fb_all[bi, :t_f, :, dst] = fb_src
                if t_f < n_steps:
                    fu_all[bi, t_f:] = fu_all[bi, t_f - 1 : t_f]
                    fb_all[bi, t_f:] = fb_all[bi, t_f - 1 : t_f]

        self.ix = union_k[:, 0] % self.n
        self.iy = union_k[:, 1] % self.n
        self.iz = union_k[:, 2] % self.n
        self.nx = (-union_k[:, 0]) % self.n
        self.ny = (-union_k[:, 1]) % self.n
        self.nz = (-union_k[:, 2]) % self.n
        self.fu_all = fu_all
        self.fb_all = fb_all

        # Precompute rfftn half-space folded indices (kz >= 0) and kz == 0 conjugates.
        neg_kz = union_k[:, 2] < 0
        self.rx = torch.where(neg_kz, -union_k[:, 0], union_k[:, 0]) % self.n
        self.ry = torch.where(neg_kz, -union_k[:, 1], union_k[:, 1]) % self.n
        self.rz = torch.where(neg_kz, -union_k[:, 2], union_k[:, 2])
        self.r_fu_all = fu_all.clone() if neg_kz.any() else fu_all
        self.r_fb_all = fb_all.clone() if neg_kz.any() else fb_all
        if neg_kz.any():
            self.r_fu_all[:, :, :, neg_kz] = self.r_fu_all[:, :, :, neg_kz].conj()
            self.r_fb_all[:, :, :, neg_kz] = self.r_fb_all[:, :, :, neg_kz].conj()
        self.zero_idx = torch.nonzero(union_k[:, 2] == 0, as_tuple=False).reshape(-1)
        self.zx = (-union_k[self.zero_idx, 0]) % self.n
        self.zy = (-union_k[self.zero_idx, 1]) % self.n

    def spectral_at_step(self, step_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_empty:
            z = torch.zeros((self.batch_size, 3, self.n, self.n, self.n), dtype=self.cdtype, device=self.device)
            return z, z
        idx = min(max(int(step_idx), 0), self.n_steps - 1)
        fu_hat = torch.zeros((self.batch_size, 3, self.n, self.n, self.n), dtype=self.cdtype, device=self.device)
        fb_hat = torch.zeros((self.batch_size, 3, self.n, self.n, self.n), dtype=self.cdtype, device=self.device)
        au = self.fu_all[:, idx]  # (B, 3, M)
        ab = self.fb_all[:, idx]  # (B, 3, M)
        fu_hat[:, :, self.ix, self.iy, self.iz] = au
        fu_hat[:, :, self.nx, self.ny, self.nz] = au.conj()
        fb_hat[:, :, self.ix, self.iy, self.iz] = ab
        fb_hat[:, :, self.nx, self.ny, self.nz] = ab.conj()
        return fu_hat, fb_hat

    def rspectral_at_step(self, step_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        nz_r = self.n // 2 + 1
        if self.is_empty:
            z = torch.zeros((self.batch_size, 3, self.n, self.n, nz_r), dtype=self.cdtype, device=self.device)
            return z, z
        idx = min(max(int(step_idx), 0), self.n_steps - 1)
        fu_rhat = torch.zeros((self.batch_size, 3, self.n, self.n, nz_r), dtype=self.cdtype, device=self.device)
        fb_rhat = torch.zeros((self.batch_size, 3, self.n, self.n, nz_r), dtype=self.cdtype, device=self.device)
        au = self.r_fu_all[:, idx]  # (B, 3, M)
        ab = self.r_fb_all[:, idx]  # (B, 3, M)
        fu_rhat[:, :, self.rx, self.ry, self.rz] = au
        fb_rhat[:, :, self.rx, self.ry, self.rz] = ab
        if self.zero_idx.numel() > 0:
            fu_rhat[:, :, self.zx, self.zy, 0] = au[:, :, self.zero_idx].conj()
            fb_rhat[:, :, self.zx, self.zy, 0] = ab[:, :, self.zero_idx].conj()
        return fu_rhat, fb_rhat


def generate_ou_forcing(
    kind: str,
    n_steps: int,
    dt: float,
    seed: int,
    *,
    k_c_cap: int = 10,
    eps_f: float = 0.20,
    tau_f: float = 0.1,
    sigma_m: float = 0.95,
    sigma_c: float = 0.70,
    dtype: torch.dtype = torch.float64,
) -> SparseShellForcing:
    """Synthesize deterministic sparse-shell Ornstein-Uhlenbeck solenoidal forcing."""
    kname = kind.lower().strip()
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    if kname in ("none", "r1b", "r4") or eps_f <= 0.0 or n_steps <= 0:
        return SparseShellForcing(
            kind="none",
            modes_k=torch.zeros((0, 3), dtype=torch.int64),
            fu_amps=torch.zeros((max(n_steps, 0), 0, 3), dtype=cdtype),
            fb_amps=torch.zeros((max(n_steps, 0), 0, 3), dtype=cdtype),
            dt=float(dt),
        )

    if kname in ("r1a", "ood-3-r1a", "helical"):
        k_lo, k_hi = min(6.0, float(max(1, k_c_cap))), float(min(8, max(1, k_c_cap)))
        if k_lo > k_hi:
            k_lo = max(1.0, float(k_c_cap - 1))
    elif kname in ("r2", "elsasser"):
        k_lo, k_hi = min(2.0, float(max(1, k_c_cap))), float(min(3, max(1, k_c_cap)))
    elif kname in ("r3", "r3a", "r3b", "r3c", "multisheet"):
        k_lo, k_hi = min(1.5, float(max(1, k_c_cap))), float(min(2.5, float(max(1, k_c_cap))))
    else:
        raise ValueError(f"Unknown forcing kind: {kind!r}")

    pairs = _hermitian_pairs_in_shell(k_lo, k_hi, k_c_cap)
    if not pairs:
        pairs = _hermitian_pairs_in_shell(1.0, float(max(1, k_c_cap)), k_c_cap)
    modes_k = torch.tensor(pairs, dtype=torch.int64)
    m = modes_k.shape[0]
    ep, em = _pole_free_helical_basis(modes_k.to(dtype))

    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFF)
    phi = math.exp(-dt / max(tau_f, 1e-6))
    noise_scale = math.sqrt(max(1.0 - phi * phi, 0.0))

    # Target per-step forcing RMS calibrated so <u.f_u + b.f_b> ~ eps_f for correlation time tau_f.
    # For OU forcing, P_inj ~ tau_f * <|f|^2> => <|f|^2> ~ eps_f / tau_f.
    total_var = eps_f / max(tau_f, 1e-3)
    # Each canonical pair (k, -k) contributes 2 * |amp|^2 to spatial mean-square <|f|^2>.
    amp_norm = math.sqrt(total_var / max(2.0 * m, 1.0))

    def _draw_helical_unit(sm: float) -> torch.Tensor:
        wd = math.sqrt(0.5 * (1.0 + abs(sm)))
        ws = math.sqrt(0.5 * (1.0 - abs(sm)))
        a1 = (torch.randn((m,), generator=gen, dtype=dtype) + 1j * torch.randn((m,), generator=gen, dtype=dtype)) / math.sqrt(2.0)
        a2 = (torch.randn((m,), generator=gen, dtype=dtype) + 1j * torch.randn((m,), generator=gen, dtype=dtype)) / math.sqrt(2.0)
        if sm >= 0.0:
            return wd * a1.unsqueeze(-1) * ep + ws * a2.unsqueeze(-1) * em
        return wd * a1.unsqueeze(-1) * em + ws * a2.unsqueeze(-1) * ep

    def _draw_iso_unit() -> torch.Tensor:
        c = (torch.randn((m, 2), generator=gen, dtype=dtype) + 1j * torch.randn((m, 2), generator=gen, dtype=dtype)) * 0.5
        return c[:, 0:1] * ep + c[:, 1:2] * em

    fu_amps = torch.zeros((n_steps, m, 3), dtype=cdtype)
    fb_amps = torch.zeros((n_steps, m, 3), dtype=cdtype)
    fu_state = torch.zeros((m, 3), dtype=cdtype)
    fb_state = torch.zeros((m, 3), dtype=cdtype)

    for step in range(n_steps):
        if kname in ("r1a", "ood-3-r1a", "helical"):
            # Dominant helical magnetic forcing drives upscale H_m inverse cascade + small kinetic drive.
            wb = math.sqrt(0.75) * amp_norm
            wu = math.sqrt(0.25) * amp_norm
            fb_state = phi * fb_state + noise_scale * wb * _draw_helical_unit(sigma_m)
            fu_state = phi * fu_state + noise_scale * wu * _draw_iso_unit()
        elif kname in ("r2", "elsasser"):
            sc = max(-0.98, min(0.98, float(sigma_c)))
            wp = math.sqrt(0.5 * (1.0 + sc)) * amp_norm
            wm = math.sqrt(0.5 * (1.0 - sc)) * amp_norm
            fp = wp * _draw_iso_unit()
            fm = wm * _draw_iso_unit()
            fu_state = phi * fu_state + noise_scale * (fp + fm) / math.sqrt(2.0)
            fb_state = phi * fb_state + noise_scale * (fp - fm) / math.sqrt(2.0)
        else:
            w = math.sqrt(0.5) * amp_norm
            fu_state = phi * fu_state + noise_scale * w * _draw_iso_unit()
            fb_state = phi * fb_state + noise_scale * w * _draw_iso_unit()
        fu_amps[step] = fu_state
        fb_amps[step] = fb_state

    return SparseShellForcing(
        kind=kname,
        modes_k=modes_k,
        fu_amps=fu_amps,
        fb_amps=fb_amps,
        dt=float(dt),
        sigma_m=float(sigma_m),
        sigma_c=float(sigma_c),
        eps_f=float(eps_f),
    )


# ---------------------------------------------------------------------------
# Pseudospectral 3D Resistive MHD DNS Solver
# ---------------------------------------------------------------------------

class MhdSpectralDNS:
    """2/3-dealiased pseudospectral 3D incompressible resistive MHD DNS solver."""

    def __init__(
        self,
        n: int,
        nu: float,
        eta: float,
        *,
        mu_1: float = 0.0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if nu < 0.0 or eta < 0.0 or mu_1 < 0.0:
            raise ValueError(f"Diffusivities/drag must be >= 0, got nu={nu}, eta={eta}, mu_1={mu_1}")
        self.n = int(n)
        self.nu = float(nu)
        self.eta = float(eta)
        self.mu_1 = float(mu_1)
        self.device = torch.device(device)
        self.dtype = dtype
        self.grid = get_spectral_grid(self.n, device=self.device, dtype=self.dtype)

    def _linear_rates(self) -> Tuple[torch.Tensor, torch.Tensor]:
        hypo = self.mu_1 * self.grid.hypo_mask.to(self.dtype)
        rate_u = self.nu * self.grid.k2 + hypo
        rate_b = self.eta * self.grid.k2 + hypo
        return rate_u, rate_b

    def _linear_rates_r(self) -> Tuple[torch.Tensor, torch.Tensor]:
        hypo = self.mu_1 * self.grid.hypo_mask_r.to(self.dtype)
        rate_u = self.nu * self.grid.k2_r + hypo
        rate_b = self.eta * self.grid.k2_r + hypo
        return rate_u, rate_b

    def rhs_rhat(
        self,
        u_rhat: torch.Tensor,
        b_rhat: torch.Tensor,
        fu_rhat: Optional[torch.Tensor] = None,
        fb_rhat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotational Lamb ideal MHD RHS in ``rfftn`` half-space (~2x faster than full ``fftn``)."""
        g = self.grid
        s_cube = (self.n, self.n, self.n)
        uh = _project_clean_rhat(u_rhat, g)
        bh = _project_clean_rhat(b_rhat, g)
        omega_rh = _curl_rhat(uh, g)
        j_rh = _curl_rhat(bh, g)

        u = torch.fft.irfftn(uh, s=s_cube, dim=(-3, -2, -1))
        b = torch.fft.irfftn(bh, s=s_cube, dim=(-3, -2, -1))
        omega = torch.fft.irfftn(omega_rh, s=s_cube, dim=(-3, -2, -1))
        j = torch.fft.irfftn(j_rh, s=s_cube, dim=(-3, -2, -1))

        lamb = _cross_vec(u, omega) + _cross_vec(j, b)
        emf = _cross_vec(u, b)

        ru_rh = _project_clean_rhat(torch.fft.rfftn(lamb, s=s_cube, dim=(-3, -2, -1)), g)
        rb_rh = _curl_rhat(torch.fft.rfftn(emf, s=s_cube, dim=(-3, -2, -1)) * g.dealias_mask_r, g)

        if fu_rhat is not None:
            ru_rh = ru_rh + _project_clean_rhat(fu_rhat, g)
        if fb_rhat is not None:
            rb_rh = rb_rh + _project_clean_rhat(fb_rhat, g)
        return ru_rh, rb_rh

    def step_rhat(
        self,
        u_rhat: torch.Tensor,
        b_rhat: torch.Tensor,
        dt: float,
        *,
        fu_rhat: Optional[torch.Tensor] = None,
        fb_rhat: Optional[torch.Tensor] = None,
        method: str = "if_rk4",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance ``rfftn`` half-space state ``(u_rhat, b_rhat)`` by ``dt``."""
        g = self.grid
        uh = _project_clean_rhat(u_rhat, g)
        bh = _project_clean_rhat(b_rhat, g)

        if method == "if_rk4":
            rate_u, rate_b = self._linear_rates_r()
            eu_half = torch.exp(-0.5 * dt * rate_u)
            eb_half = torch.exp(-0.5 * dt * rate_b)
            eu_full = eu_half * eu_half
            eb_full = eb_half * eb_half

            k1u, k1b = self.rhs_rhat(uh, bh, fu_rhat, fb_rhat)
            u2 = eu_half * (uh + 0.5 * dt * k1u)
            b2 = eb_half * (bh + 0.5 * dt * k1b)
            k2u, k2b = self.rhs_rhat(u2, b2, fu_rhat, fb_rhat)
            u3 = eu_half * uh + 0.5 * dt * k2u
            b3 = eb_half * bh + 0.5 * dt * k2b
            k3u, k3b = self.rhs_rhat(u3, b3, fu_rhat, fb_rhat)
            u4 = eu_full * uh + dt * eu_half * k3u
            b4 = eb_full * bh + dt * eb_half * k3b
            k4u, k4b = self.rhs_rhat(u4, b4, fu_rhat, fb_rhat)

            u_next = eu_full * uh + (dt / 6.0) * (eu_full * k1u + 2.0 * eu_half * (k2u + k3u) + k4u)
            b_next = eb_full * bh + (dt / 6.0) * (eb_full * k1b + 2.0 * eb_half * (k2b + k3b) + k4b)
            return _project_clean_rhat(u_next, g), _project_clean_rhat(b_next, g)

        if method in ("rk4_cn", "rrk4_cn"):
            k1u, k1b = self.rhs_rhat(uh, bh, fu_rhat, fb_rhat)
            k2u, k2b = self.rhs_rhat(uh + 0.5 * dt * k1u, bh + 0.5 * dt * k1b, fu_rhat, fb_rhat)
            k3u, k3b = self.rhs_rhat(uh + 0.5 * dt * k2u, bh + 0.5 * dt * k2b, fu_rhat, fb_rhat)
            k4u, k4b = self.rhs_rhat(uh + dt * k3u, bh + dt * k3b, fu_rhat, fb_rhat)
            du = (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            db = (dt / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)

            if method == "rrk4_cn" and fu_rhat is None and fb_rhat is None:
                # Exact half-space Parseval weights (1 at kz=0, N/2; 2 for 1 <= kz < N/2).
                wz = g.rfft_weight
                num = -2.0 * (
                    ((uh.conj() * du).real * wz).sum(dim=(-4, -3, -2, -1))
                    + ((bh.conj() * db).real * wz).sum(dim=(-4, -3, -2, -1))
                )
                den = (
                    ((du.abs() ** 2) * wz).sum(dim=(-4, -3, -2, -1))
                    + ((db.abs() ** 2) * wz).sum(dim=(-4, -3, -2, -1))
                )
                gamma = torch.where(den > 0.0, num / den.clamp_min(1e-30), torch.ones_like(den))
                gamma = torch.where((gamma >= 0.5) & (gamma <= 1.5), gamma, torch.ones_like(gamma))
                g_view = gamma.view(*gamma.shape, 1, 1, 1, 1) if uh.ndim == 5 else gamma
                u_mid = uh + g_view * du
                b_mid = bh + g_view * db
                dt_eff = gamma * dt
                dt_view = dt_eff.view(*dt_eff.shape, 1, 1, 1, 1) if uh.ndim == 5 else dt_eff
            else:
                u_mid = uh + du
                b_mid = bh + db
                dt_view = dt

            rate_u, rate_b = self._linear_rates_r()
            cn_u = (1.0 - 0.5 * dt_view * rate_u) / (1.0 + 0.5 * dt_view * rate_u)
            cn_b = (1.0 - 0.5 * dt_view * rate_b) / (1.0 + 0.5 * dt_view * rate_b)
            return _project_clean_rhat(cn_u * u_mid, g), _project_clean_rhat(cn_b * b_mid, g)

        raise ValueError(f"Unknown DNS time-integration method: {method!r}")

    def rhs_hat(
        self,
        u_hat: torch.Tensor,
        b_hat: torch.Tensor,
        fu_hat: Optional[torch.Tensor] = None,
        fb_hat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotational Lamb ideal MHD RHS in Fourier space (+ optional resolved forcing)."""
        g = self.grid
        uh = _project_clean_hat(u_hat, g)
        bh = _project_clean_hat(b_hat, g)
        omega_hat = _curl_hat(uh, g)
        j_hat = _curl_hat(bh, g)

        u = torch.fft.ifftn(uh, dim=(-3, -2, -1)).real
        b = torch.fft.ifftn(bh, dim=(-3, -2, -1)).real
        omega = torch.fft.ifftn(omega_hat, dim=(-3, -2, -1)).real
        j = torch.fft.ifftn(j_hat, dim=(-3, -2, -1)).real

        lamb = _cross_vec(u, omega) + _cross_vec(j, b)
        emf = _cross_vec(u, b)

        ru_hat = _project_clean_hat(torch.fft.fftn(lamb, dim=(-3, -2, -1)), g)
        rb_hat = _curl_hat(torch.fft.fftn(emf, dim=(-3, -2, -1)) * g.dealias_mask, g)

        if fu_hat is not None:
            ru_hat = ru_hat + _project_clean_hat(fu_hat, g)
        if fb_hat is not None:
            rb_hat = rb_hat + _project_clean_hat(fb_hat, g)
        return ru_hat, rb_hat

    def compute_cfl_dt(self, u: torch.Tensor, b: torch.Tensor, cfl: float = 0.35) -> float:
        ub, _ = _ensure_batched_vec(u)
        bb, _ = _ensure_batched_vec(b)
        speed = (torch.linalg.norm(ub, dim=1) + torch.linalg.norm(bb, dim=1)).max().item()
        return float(cfl * self.grid.h_grid / max(speed, 1e-6))

    def step_hat(
        self,
        u_hat: torch.Tensor,
        b_hat: torch.Tensor,
        dt: float,
        *,
        fu_hat: Optional[torch.Tensor] = None,
        fb_hat: Optional[torch.Tensor] = None,
        method: str = "if_rk4",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance spectral state ``(u_hat, b_hat)`` by ``dt``.

        Methods:
        - ``"if_rk4"``: Exact integrating-factor RK4 for viscous/resistive/hypo-drag terms.
        - ``"rk4_cn"``: Classic RK4 ideal substep followed by exact rational Crank-Nicolson.
        - ``"rrk4_cn"``: Energy-exact Relaxation-RK4 ideal substep + Crank-Nicolson.
        """
        g = self.grid
        uh = _project_clean_hat(u_hat, g)
        bh = _project_clean_hat(b_hat, g)

        if method == "if_rk4":
            rate_u, rate_b = self._linear_rates()
            eu_half = torch.exp(-0.5 * dt * rate_u)
            eb_half = torch.exp(-0.5 * dt * rate_b)
            eu_full = eu_half * eu_half
            eb_full = eb_half * eb_half

            k1u, k1b = self.rhs_hat(uh, bh, fu_hat, fb_hat)
            u2 = eu_half * (uh + 0.5 * dt * k1u)
            b2 = eb_half * (bh + 0.5 * dt * k1b)
            k2u, k2b = self.rhs_hat(u2, b2, fu_hat, fb_hat)
            u3 = eu_half * uh + 0.5 * dt * k2u
            b3 = eb_half * bh + 0.5 * dt * k2b
            k3u, k3b = self.rhs_hat(u3, b3, fu_hat, fb_hat)
            u4 = eu_full * uh + dt * eu_half * k3u
            b4 = eb_full * bh + dt * eb_half * k3b
            k4u, k4b = self.rhs_hat(u4, b4, fu_hat, fb_hat)

            u_next = eu_full * uh + (dt / 6.0) * (eu_full * k1u + 2.0 * eu_half * (k2u + k3u) + k4u)
            b_next = eb_full * bh + (dt / 6.0) * (eb_full * k1b + 2.0 * eb_half * (k2b + k3b) + k4b)
            return _project_clean_hat(u_next, g), _project_clean_hat(b_next, g)

        if method in ("rk4_cn", "rrk4_cn"):
            k1u, k1b = self.rhs_hat(uh, bh, fu_hat, fb_hat)
            k2u, k2b = self.rhs_hat(uh + 0.5 * dt * k1u, bh + 0.5 * dt * k1b, fu_hat, fb_hat)
            k3u, k3b = self.rhs_hat(uh + 0.5 * dt * k2u, bh + 0.5 * dt * k2b, fu_hat, fb_hat)
            k4u, k4b = self.rhs_hat(uh + dt * k3u, bh + dt * k3b, fu_hat, fb_hat)
            du = (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
            db = (dt / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)

            if method == "rrk4_cn" and fu_hat is None and fb_hat is None:
                # Ketcheson relaxation parameter for exact discrete energy conservation.
                num = -2.0 * ((uh.conj() * du).sum(dim=(-4, -3, -2, -1)).real + (bh.conj() * db).sum(dim=(-4, -3, -2, -1)).real)
                den = (du.abs() ** 2).sum(dim=(-4, -3, -2, -1)) + (db.abs() ** 2).sum(dim=(-4, -3, -2, -1))
                gamma = torch.where(den > 0.0, num / den.clamp_min(1e-30), torch.ones_like(den))
                gamma = torch.where((gamma >= 0.5) & (gamma <= 1.5), gamma, torch.ones_like(gamma))
                g_view = gamma.view(*gamma.shape, 1, 1, 1, 1) if uh.ndim == 5 else gamma
                u_mid = uh + g_view * du
                b_mid = bh + g_view * db
                dt_eff = gamma * dt
                dt_view = dt_eff.view(*dt_eff.shape, 1, 1, 1, 1) if uh.ndim == 5 else dt_eff
            else:
                u_mid = uh + du
                b_mid = bh + db
                dt_view = dt

            rate_u, rate_b = self._linear_rates()
            cn_u = (1.0 - 0.5 * dt_view * rate_u) / (1.0 + 0.5 * dt_view * rate_u)
            cn_b = (1.0 - 0.5 * dt_view * rate_b) / (1.0 + 0.5 * dt_view * rate_b)
            return _project_clean_hat(cn_u * u_mid, g), _project_clean_hat(cn_b * b_mid, g)

        raise ValueError(f"Unknown DNS time-integration method: {method!r}")

    def step(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        dt: float,
        *,
        f_u: Optional[torch.Tensor] = None,
        f_b: Optional[torch.Tensor] = None,
        method: str = "if_rk4",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance physical-space ``(u, b)`` by ``dt`` using fast ``rfftn/irfftn``."""
        s_cube = (self.n, self.n, self.n)
        ub, unbatched = _ensure_batched_vec(u)
        bb, _ = _ensure_batched_vec(b)
        urh = torch.fft.rfftn(ub, s=s_cube, dim=(-3, -2, -1))
        brh = torch.fft.rfftn(bb, s=s_cube, dim=(-3, -2, -1))
        furh = torch.fft.rfftn(_ensure_batched_vec(f_u)[0], s=s_cube, dim=(-3, -2, -1)) if f_u is not None else None
        fbrh = torch.fft.rfftn(_ensure_batched_vec(f_b)[0], s=s_cube, dim=(-3, -2, -1)) if f_b is not None else None
        urh_next, brh_next = self.step_rhat(urh, brh, dt, fu_rhat=furh, fb_rhat=fbrh, method=method)
        u_next = torch.fft.irfftn(urh_next, s=s_cube, dim=(-3, -2, -1))
        b_next = torch.fft.irfftn(brh_next, s=s_cube, dim=(-3, -2, -1))
        if unbatched:
            return u_next.squeeze(0), b_next.squeeze(0)
        return u_next, b_next

    def rollout(
        self,
        u0: torch.Tensor,
        b0: torch.Tensor,
        n_steps: int,
        dt: float,
        *,
        forcing: Optional[Union[SparseShellForcing, BatchedSparseShellForcing]] = None,
        forcing_list: Optional[Sequence[Optional[SparseShellForcing]]] = None,
        snapshot_steps: Optional[Sequence[int]] = None,
        method: str = "if_rk4",
        les_size_primary: Optional[int] = None,
        les_size_secondary: Optional[int] = None,
        compute_resolution_hist: bool = True,
    ) -> Dict[str, Any]:
        """Integrate ``n_steps`` via fast ``rfftn/irfftn`` (unbatched or batched ``B >= 1``).

        Staged ``SparseShellForcing`` / ``BatchedSparseShellForcing`` / ``forcing_list``
        keeps all forcing amplitudes resident on ``self.device`` with zero per-step
        CPU->GPU transfers or redundant FFT round-trips.
        """
        s_cube = (self.n, self.n, self.n)
        ub, unbatched = _ensure_batched_vec(u0)
        bb, _ = _ensure_batched_vec(b0)
        bsz = ub.shape[0]
        urh = _project_clean_rhat(torch.fft.rfftn(ub.to(self.device, self.dtype), s=s_cube, dim=(-3, -2, -1)), self.grid)
        brh = _project_clean_rhat(torch.fft.rfftn(bb.to(self.device, self.dtype), s=s_cube, dim=(-3, -2, -1)), self.grid)

        if forcing_list is not None:
            if len(forcing_list) != bsz:
                raise ValueError(f"forcing_list length ({len(forcing_list)}) != batch size ({bsz})")
            active_forcing: Optional[Union[SparseShellForcing, BatchedSparseShellForcing]] = BatchedSparseShellForcing(
                forcing_list, self.n, device=self.device, dtype=self.dtype
            )
        else:
            active_forcing = forcing

        if snapshot_steps is None:
            snap_set = set(range(n_steps + 1))
        else:
            snap_set = {int(s) for s in snapshot_steps}

        times: List[float] = []
        u_snaps: List[torch.Tensor] = []
        b_snaps: List[torch.Tensor] = []
        u_sec_snaps: List[torch.Tensor] = []
        b_sec_snaps: List[torch.Tensor] = []
        e_sgs_snaps: List[torch.Tensor] = []
        k_max_eta_min_hist: List[float] = []

        def _record(step_i: int, t_val: float, u_rh: torch.Tensor, b_rh: torch.Tensor) -> None:
            del step_i
            u_phys = torch.fft.irfftn(u_rh, s=s_cube, dim=(-3, -2, -1))
            b_phys = torch.fft.irfftn(b_rh, s=s_cube, dim=(-3, -2, -1))
            times.append(float(t_val))
            if les_size_primary is not None and les_size_primary < self.n:
                sgs = compute_true_sgs_tensors(u_phys, b_phys, les_size_primary)
                up, bp, es = sgs["u_bar"], sgs["b_bar"], sgs["e_sgs_true"]
                u_snaps.append(up.squeeze(0) if unbatched else up)
                b_snaps.append(bp.squeeze(0) if unbatched else bp)
                e_sgs_snaps.append(es.squeeze(0) if unbatched else es)
            else:
                u_snaps.append(u_phys.squeeze(0) if unbatched else u_phys)
                b_snaps.append(b_phys.squeeze(0) if unbatched else b_phys)
                if les_size_primary == self.n:
                    e_zero = torch.zeros((bsz, 1, self.n, self.n, self.n), dtype=self.dtype, device=self.device)
                    e_sgs_snaps.append(e_zero.squeeze(0) if unbatched else e_zero)
            if les_size_secondary is not None:
                us, bs = filter_mhd_pair_3d(u_phys, b_phys, les_size_secondary)
                u_sec_snaps.append(us.squeeze(0) if unbatched else us)
                b_sec_snaps.append(bs.squeeze(0) if unbatched else bs)
            if compute_resolution_hist and self.nu > 0.0 and self.eta > 0.0:
                res = compute_resolution_metrics(u_phys, b_phys, self.nu, self.eta)
                k_max_eta_min_hist.append(res["k_max_eta_min"])

        if 0 in snap_set:
            _record(0, 0.0, urh, brh)

        # Pre-stage single SparseShellForcing in rfftn half-space once before stepping loop.
        if isinstance(active_forcing, SparseShellForcing) and active_forcing.kind != "none":
            active_forcing._get_rstaged(self.n, self.device, self.dtype)

        for s in range(1, n_steps + 1):
            furh, fbrh = (None, None)
            if isinstance(active_forcing, BatchedSparseShellForcing):
                if not active_forcing.is_empty:
                    furh, fbrh = active_forcing.rspectral_at_step(s - 1)
            elif active_forcing is not None and active_forcing.kind != "none":
                furh, fbrh = active_forcing.rspectral_at_step(s - 1, self.n, device=self.device, dtype=self.dtype)
            urh, brh = self.step_rhat(urh, brh, dt, fu_rhat=furh, fb_rhat=fbrh, method=method)
            if s in snap_set:
                _record(s, s * dt, urh, brh)

        result: Dict[str, Any] = {
            "times": torch.tensor(times, dtype=torch.float64),
            "u": torch.stack(u_snaps, dim=0),
            "b": torch.stack(b_snaps, dim=0),
            "k_max_eta_min_hist": k_max_eta_min_hist,
        }
        if e_sgs_snaps:
            result["e_sgs_true"] = torch.stack(e_sgs_snaps, dim=0)
        if u_sec_snaps:
            result["u_sec"] = torch.stack(u_sec_snaps, dim=0)
            result["b_sec"] = torch.stack(b_sec_snaps, dim=0)
        return result
