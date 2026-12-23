"""3D Incompressible Resistive & Strongly Helical MHD Hybrid 4-Stage Stepper v2.

Implements the exact 1-to-1 Code <-> Lean 4 hybrid operator-split stepper locked in
``src/ARCHITECTURE_MATH_SPEC.md`` (§§2.1-2.3, 3.1-3.2) and ``src/math_compiler_v2.md`` (§8):

- ``(S1)`` Exact spectral ``i k`` 2/3-dealiased Lamb ideal MHD with guarded Relaxation RK4
  (``gamma_n in [0.5, 1.5]``) and zero-norm guarded Rank-2 Cayley fallback
  (tracking ``s1_fallback_count``).
- ``(S2a)`` Zero-FFT central-FD curl-potential reversible SGS backscatter
  ``B_u r = curl_h(r Psi_rev)``, ``B_b r = curl_h(r E_rev)`` via 2-matvec Skew
  Relaxation-RK2 with FP64 global scalar reductions (``gamma_rev = 0`` when ``||v1||^2 == 0``).
- ``(S3)`` Zero-FFT curl-curl PSD metric damping ``D_u = curl_h(nu_w curl_h)``,
  ``D_b = curl_h(eta_t curl_h)`` with Lean-identical ``N``-independent spectral bound
  ``Lambda_max = (4 / h_grid^2) * max_x max(tr nu_w, tr eta_t)``, ONE shared ``tau_eff``,
  FP64 cancellation-free ``Delta_E_diss = tau_eff * I_loc - 0.5 * tau_eff^2 * ||D z||^2``,
  local deposit ``delta_e_sgs(x) >= 0``, canonical non-negative gauge ``r >= 0``,
  and exact-forward / smooth-backward ``SafeSqrt``.
- ``(S4)`` Fused 1-FFT-pair orthogonal projection ``P_clean = P_{2/3} P_spec``
  (monotone ``Q_filt >= 0``), optional pole-free antipodal Craya-Herring rational
  Cayley rotation ``(S2b)``, and rational spectral Crank-Nicolson ``(S4c)``
  (monotone ``Q_mol >= 0``).

Tensor layout convention (locked across repo):
  C-contiguous ``(B, C, Nx, Ny, Nz)`` on periodic ``[0, 2*pi)^3``,
  ``dim -3 = x, dim -2 = y, dim -1 = z``,
  ``h_grid = 2*pi/N``, ``k_c = N // 3``, ``delta_cut = pi / k_c``, ``dV = h_grid**3``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Internal helpers (shapes, wavenumbers, FP64 inner products)
# ---------------------------------------------------------------------------


def _ensure_batched(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Accept ``(C, N, N, N)`` or ``(B, C, N, N, N)`` and return ``((B, C, N, N, N), squeezed)``."""
    if x.ndim == 4:
        return x.unsqueeze(0), True
    if x.ndim == 5:
        return x, False
    raise ValueError(f"Expected 4D (C,N,N,N) or 5D (B,C,N,N,N) tensor, got shape {tuple(x.shape)}")


def _grid_dims(x: torch.Tensor) -> Tuple[int, int, int]:
    return int(x.shape[-3]), int(x.shape[-2]), int(x.shape[-1])


def _grid_dv(x: torch.Tensor, h_grid: Optional[float] = None) -> float:
    nx, ny, nz = _grid_dims(x)
    if h_grid is not None:
        return float(h_grid) ** 3
    hx = 2.0 * math.pi / float(nx)
    hy = 2.0 * math.pi / float(ny)
    hz = 2.0 * math.pi / float(nz)
    return hx * hy * hz


def _dot_h_f64(a: torch.Tensor, b: torch.Tensor, dV: float) -> torch.Tensor:
    """Exact FP64 periodic ``L^2`` inner product per batch element -> shape ``(B,)`` float64."""
    prod = a.to(torch.float64) * b.to(torch.float64)
    return prod.sum(dim=(-4, -3, -2, -1)) * float(dV)


def _norm_sq_h_f64(a: torch.Tensor, dV: float) -> torch.Tensor:
    return _dot_h_f64(a, a, dV)


_K_CACHE: Dict[Tuple[Any, ...], Dict[str, torch.Tensor]] = {}


def _get_spectral_grid(
    nx: int,
    ny: int,
    nz: int,
    device: torch.device,
    dtype: torch.dtype,
    k_c: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Cached exact integer Fourier wavenumbers & masks on ``(nx, ny, nz)``."""
    kc_x = nx // 3 if k_c is None else int(k_c)
    kc_y = ny // 3 if k_c is None else int(k_c)
    kc_z = nz // 3 if k_c is None else int(k_c)
    key = (nx, ny, nz, kc_x, kc_y, kc_z, device, dtype)
    if key in _K_CACHE:
        return _K_CACHE[key]

    kx_1d = torch.fft.fftfreq(nx, d=1.0 / nx, device=device, dtype=torch.float64)
    ky_1d = torch.fft.fftfreq(ny, d=1.0 / ny, device=device, dtype=torch.float64)
    kz_1d = torch.fft.fftfreq(nz, d=1.0 / nz, device=device, dtype=torch.float64)
    kx, ky, kz = torch.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k_mag = torch.sqrt(k2)
    nonzero = k2 > 0.0
    inv_k2 = torch.where(nonzero, 1.0 / torch.where(nonzero, k2, torch.ones_like(k2)), torch.zeros_like(k2))

    # 2/3-dealiased isotropic cube mask (0 < |k_a| <= k_c and nonzero DC)
    # Match exact integer Nyquist masking as well.
    nyq_x = nx // 2 if (nx % 2 == 0) else -1
    nyq_y = ny // 2 if (ny % 2 == 0) else -1
    nyq_z = nz // 2 if (nz % 2 == 0) else -1
    not_nyq = (
        (kx.abs() != float(nyq_x))
        & (ky.abs() != float(nyq_y))
        & (kz.abs() != float(nyq_z))
    )
    mask_23 = (
        (kx.abs() <= float(kc_x))
        & (ky.abs() <= float(kc_y))
        & (kz.abs() <= float(kc_z))
        & not_nyq
    )
    mask_23_nz = mask_23 & nonzero

    # Integer-masked modified wavenumber k_tilde = sin(k * h) / h (zero at DC & Nyquist)
    hx = 2.0 * math.pi / float(nx)
    hy = 2.0 * math.pi / float(ny)
    hz = 2.0 * math.pi / float(nz)
    kt_x = torch.where((kx != 0.0) & (kx.abs() != float(nyq_x)), torch.sin(kx * hx) / hx, torch.zeros_like(kx))
    kt_y = torch.where((ky != 0.0) & (ky.abs() != float(nyq_y)), torch.sin(ky * hy) / hy, torch.zeros_like(ky))
    kt_z = torch.where((kz != 0.0) & (kz.abs() != float(nyq_z)), torch.sin(kz * hz) / hz, torch.zeros_like(kz))
    kt2 = kt_x * kt_x + kt_y * kt_y + kt_z * kt_z
    kt_tol = 1e-12 if dtype == torch.float64 else 1e-6
    kt_valid = kt2 > kt_tol
    inv_kt2 = torch.where(kt_valid, 1.0 / torch.where(kt_valid, kt2, torch.ones_like(kt2)), torch.zeros_like(kt2))

    # Pole-free antipodal Craya-Herring basis on k != 0
    k_perp = torch.sqrt(kx * kx + ky * ky)
    has_perp = k_perp > 0.0
    k_mag_safe = torch.where(nonzero, k_mag, torch.ones_like(k_mag))
    kh_x = kx / k_mag_safe
    kh_y = ky / k_mag_safe
    kh_z = kz / k_mag_safe
    # (k_hat x z_hat) = (kh_y, -kh_x, 0)
    kperp_safe = torch.where(has_perp, k_perp / k_mag_safe, torch.ones_like(k_perp))
    sgn_kz = torch.where(kz >= 0.0, torch.ones_like(kz), -torch.ones_like(kz))
    e1_x = torch.where(has_perp, kh_y / kperp_safe, sgn_kz)
    e1_y = torch.where(has_perp, -kh_x / kperp_safe, torch.zeros_like(kz))
    e1_z = torch.zeros_like(kz)
    # e2 = k_hat x e1 (equals +y_hat on k_x = k_y = 0 axis!)
    e2_x = kh_y * e1_z - kh_z * e1_y
    e2_y = kh_z * e1_x - kh_x * e1_z
    e2_z = kh_x * e1_y - kh_y * e1_x

    # Zero frames at DC and Nyquist for safety
    e1_x = torch.where(nonzero & not_nyq, e1_x, torch.zeros_like(e1_x))
    e1_y = torch.where(nonzero & not_nyq, e1_y, torch.zeros_like(e1_y))
    e1_z = torch.where(nonzero & not_nyq, e1_z, torch.zeros_like(e1_z))
    e2_x = torch.where(nonzero & not_nyq, e2_x, torch.zeros_like(e2_x))
    e2_y = torch.where(nonzero & not_nyq, e2_y, torch.zeros_like(e2_y))
    e2_z = torch.where(nonzero & not_nyq, e2_z, torch.zeros_like(e2_z))

    k_vec = torch.stack((kx, ky, kz), dim=0)
    kt_vec = torch.stack((kt_x, kt_y, kt_z), dim=0)
    e1_vec = torch.stack((e1_x, e1_y, e1_z), dim=0)
    e2_vec = torch.stack((e2_x, e2_y, e2_z), dim=0)

    kc_ref = max(1, min(kc_x, kc_y, kc_z))
    xi = (k_mag / float(kc_ref)).clamp(0.0, 1.5)

    out = {
        "k": k_vec.to(dtype=dtype),
        "k2": k2.to(dtype=dtype),
        "k_mag": k_mag.to(dtype=dtype),
        "inv_k2": inv_k2.to(dtype=dtype),
        "mask_23": mask_23,
        "mask_23_nz": mask_23_nz,
        "not_nyq": not_nyq,
        "nonzero": nonzero,
        "kt": kt_vec.to(dtype=dtype),
        "kt2": kt2.to(dtype=dtype),
        "inv_kt2": inv_kt2.to(dtype=dtype),
        "e1": e1_vec.to(dtype=dtype),
        "e2": e2_vec.to(dtype=dtype),
        "xi": xi.to(dtype=dtype),
        "k_f64": k_vec,
        "k2_f64": k2,
        "inv_k2_f64": inv_k2,
        "e1_f64": e1_vec,
        "e2_f64": e2_vec,
    }
    _K_CACHE[key] = out
    return out


def _cross_field(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pointwise 3D cross product on channel dim -4: ``(..., 3, Nx, Ny, Nz)``."""
    ax, ay, az = a[..., 0, :, :, :], a[..., 1, :, :, :], a[..., 2, :, :, :]
    bx, by, bz = b[..., 0, :, :, :], b[..., 1, :, :, :], b[..., 2, :, :, :]
    return torch.stack(
        (
            ay * bz - az * by,
            az * bx - ax * bz,
            ax * by - ay * bx,
        ),
        dim=-4,
    )


def _cross_spectral(k: torch.Tensor, f_hat: torch.Tensor) -> torch.Tensor:
    """Compute ``i k x f_hat`` for complex ``f_hat`` of shape ``(..., 3, Nx, Ny, Nz)``."""
    kx, ky, kz = k[0], k[1], k[2]
    fx, fy, fz = f_hat[..., 0, :, :, :], f_hat[..., 1, :, :, :], f_hat[..., 2, :, :, :]
    cx = ky * fz - kz * fy
    cy = kz * fx - kx * fz
    cz = kx * fy - ky * fx
    return 1j * torch.stack((cx, cy, cz), dim=-4)


# ---------------------------------------------------------------------------
# 1. Exact Zero-FFT Periodic Central-FD Operators (h_grid = 2*pi/N)
# ---------------------------------------------------------------------------


def _cdiff_1d(f: torch.Tensor, axis: int, h_grid: float) -> torch.Tensor:
    inv_2h = 0.5 / float(h_grid)
    return (torch.roll(f, shifts=-1, dims=axis) - torch.roll(f, shifts=1, dims=axis)) * inv_2h


def fd_grad(f: torch.Tensor, h_grid: Optional[float] = None) -> torch.Tensor:
    """Central-FD gradient on periodic ``T^3``.

    - Scalar ``(..., 1, N, N, N)`` or ``(..., N, N, N)`` -> ``(..., 3, N, N, N)``.
    - Vector ``(..., 3, N, N, N)`` -> Jacobian ``(..., 3, 3, N, N, N)`` where
      entry ``[..., i, j, x, y, z] = d_j f_i``.
    """
    nx = int(f.shape[-3])
    h = (2.0 * math.pi / float(nx)) if h_grid is None else float(h_grid)
    if f.ndim >= 4 and f.shape[-4] == 1:
        s = f[..., 0, :, :, :]
        return torch.stack(
            (_cdiff_1d(s, -3, h), _cdiff_1d(s, -2, h), _cdiff_1d(s, -1, h)),
            dim=-4,
        )
    if f.ndim >= 4 and f.shape[-4] == 3:
        dx = _cdiff_1d(f, -3, h)
        dy = _cdiff_1d(f, -2, h)
        dz = _cdiff_1d(f, -1, h)
        return torch.stack((dx, dy, dz), dim=-4)
    # Scalar without explicit channel dim
    return torch.stack(
        (_cdiff_1d(f, -3, h), _cdiff_1d(f, -2, h), _cdiff_1d(f, -1, h)),
        dim=-4,
    )


def fd_curl(v: torch.Tensor, h_grid: Optional[float] = None) -> torch.Tensor:
    """Zero-FFT skew-adjoint periodic central-FD curl ``nabla_h x v``."""
    nx = int(v.shape[-3])
    h = (2.0 * math.pi / float(nx)) if h_grid is None else float(h_grid)
    vx, vy, vz = v[..., 0, :, :, :], v[..., 1, :, :, :], v[..., 2, :, :, :]
    cx = _cdiff_1d(vz, -2, h) - _cdiff_1d(vy, -1, h)
    cy = _cdiff_1d(vx, -1, h) - _cdiff_1d(vz, -3, h)
    cz = _cdiff_1d(vy, -3, h) - _cdiff_1d(vx, -2, h)
    return torch.stack((cx, cy, cz), dim=-4)


def fd_div(v: torch.Tensor, h_grid: Optional[float] = None) -> torch.Tensor:
    """Zero-FFT periodic central-FD divergence ``nabla_h . v`` -> ``(..., 1, N, N, N)``."""
    nx = int(v.shape[-3])
    h = (2.0 * math.pi / float(nx)) if h_grid is None else float(h_grid)
    vx, vy, vz = v[..., 0, :, :, :], v[..., 1, :, :, :], v[..., 2, :, :, :]
    div = _cdiff_1d(vx, -3, h) + _cdiff_1d(vy, -2, h) + _cdiff_1d(vz, -1, h)
    return div.unsqueeze(-4)


# ---------------------------------------------------------------------------
# 2. Exact Spectral Calculus (i k on 0 < |k_a| <= k_c, Zero Nyquist Blow-Up)
# ---------------------------------------------------------------------------


def spectral_curl(v: torch.Tensor, k_c: Optional[int] = None) -> torch.Tensor:
    """Exact spectral curl ``i k x v_hat`` masked to ``0 < |k_a| <= k_c``."""
    nx, ny, nz = _grid_dims(v)
    sg = _get_spectral_grid(nx, ny, nz, v.device, v.dtype, k_c=k_c)
    v_hat = torch.fft.fftn(v, dim=(-3, -2, -1))
    mask = sg["mask_23_nz"]
    out_hat = _cross_spectral(sg["k"], v_hat) * mask
    return torch.fft.ifftn(out_hat, dim=(-3, -2, -1)).real.to(dtype=v.dtype)


def spectral_div(v: torch.Tensor, k_c: Optional[int] = None) -> torch.Tensor:
    """Exact spectral divergence ``i k . v_hat`` (zero-mean, Nyquist-safe)."""
    nx, ny, nz = _grid_dims(v)
    sg = _get_spectral_grid(nx, ny, nz, v.device, v.dtype, k_c=k_c)
    v_hat = torch.fft.fftn(v, dim=(-3, -2, -1))
    k = sg["k"]
    div_hat = 1j * (
        k[0] * v_hat[..., 0, :, :, :]
        + k[1] * v_hat[..., 1, :, :, :]
        + k[2] * v_hat[..., 2, :, :, :]
    )
    div_hat = div_hat * sg["not_nyq"]
    return torch.fft.ifftn(div_hat, dim=(-3, -2, -1)).real.to(dtype=v.dtype).unsqueeze(-4)


def spectral_coulomb_A(
    b: torch.Tensor, k_c: Optional[int] = None, use_modified_k: bool = False
) -> torch.Tensor:
    """Exact Coulomb vector potential ``A_hat = i k x b_hat / |k|^2``.

    Explicitly enforces exact ``0.0`` at DC (``k=0``) and ALL Nyquist planes
    (``|k_a| == N/2``) to prevent IEEE-754 ``sin(pi)/h`` blow-up (``R1-B03``).
    """
    nx, ny, nz = _grid_dims(b)
    sg = _get_spectral_grid(nx, ny, nz, b.device, b.dtype, k_c=k_c)
    b_hat = torch.fft.fftn(b, dim=(-3, -2, -1))
    if use_modified_k:
        k_use = sg["kt"]
        inv_k2 = sg["inv_kt2"]
        mask = sg["not_nyq"] & sg["nonzero"] & (sg["kt2"] > (1e-12 if b.dtype == torch.float64 else 1e-6))
    else:
        k_use = sg["k"]
        inv_k2 = sg["inv_k2"]
        mask = sg["mask_23_nz"]
    a_hat = _cross_spectral(k_use, b_hat) * (inv_k2 * mask.to(dtype=b.dtype))
    return torch.fft.ifftn(a_hat, dim=(-3, -2, -1)).real.to(dtype=b.dtype)


def project_clean(
    u: torch.Tensor,
    b: torch.Tensor,
    k_c: Optional[int] = None,
    return_energy: bool = False,
    h_grid: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthogonal spectral projector ``P_clean = P_{2/3} P_spec`` (zero-mean, solenoidal).

    Returns ``(u_clean, b_clean)`` or ``(u_clean, b_clean, delta_e_proj)`` where
    ``delta_e_proj = 0.5 * ||(I - P_clean) z||_h^2 >= 0`` (exact FP64 per-batch tensor).
    """
    nx, ny, nz = _grid_dims(u)
    sg = _get_spectral_grid(nx, ny, nz, u.device, u.dtype, k_c=k_c)
    k = sg["k"]
    inv_k2 = sg["inv_k2"]
    mask = sg["mask_23_nz"].to(dtype=u.dtype)

    def _proj_one(f: torch.Tensor) -> torch.Tensor:
        f_hat = torch.fft.fftn(f, dim=(-3, -2, -1))
        k_dot_f = (
            k[0] * f_hat[..., 0, :, :, :]
            + k[1] * f_hat[..., 1, :, :, :]
            + k[2] * f_hat[..., 2, :, :, :]
        )
        proj_hat = f_hat - k * (k_dot_f * inv_k2).unsqueeze(-4)
        proj_hat = proj_hat * mask.unsqueeze(-4)
        return torch.fft.ifftn(proj_hat, dim=(-3, -2, -1)).real.to(dtype=f.dtype)

    u_c = _proj_one(u)
    b_c = _proj_one(b)
    if not return_energy:
        return u_c, b_c
    dv = _grid_dv(u, h_grid=h_grid)
    u_b, _ = _ensure_batched(u)
    uc_b, _ = _ensure_batched(u_c)
    b_b, _ = _ensure_batched(b)
    bc_b, _ = _ensure_batched(b_c)
    de = 0.5 * (_norm_sq_h_f64(u_b - uc_b, dv) + _norm_sq_h_f64(b_b - bc_b, dv))
    return u_c, b_c, torch.clamp(de, min=0.0)


def craya_herring_basis(
    nx: int,
    ny: int,
    nz: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
    k_c: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Return pole-free antipodal Craya-Herring frame ``(e1, e2, e_plus, e_minus, k, xi)``.

    On the ``z``-axis ``k_x = k_y = 0, k_z != 0``, uses ``e1 = sgn(k_z) x_hat, e2 = y_hat``
    so ``e1(-k) = -e1(k), e2(-k) = +e2(k), e_+(-k) = -conj(e_+(k))`` everywhere with zero pole.
    """
    dev = torch.device("cpu") if device is None else device
    sg = _get_spectral_grid(nx, ny, nz, dev, dtype, k_c=k_c)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    e1 = sg["e1"]
    e2 = sg["e2"]
    e_plus = (e1 + 1j * e2) * inv_sqrt2
    e_minus = (e1 - 1j * e2) * inv_sqrt2
    return {
        "k": sg["k"],
        "k_mag": sg["k_mag"],
        "xi": sg["xi"],
        "e1": e1,
        "e2": e2,
        "e_plus": e_plus,
        "e_minus": e_minus,
        "mask_23_nz": sg["mask_23_nz"],
    }


# ---------------------------------------------------------------------------
# 3. Separable 3-Pass Germano-Leonard Test Filter & Yoshizawa/Leonard Init
# ---------------------------------------------------------------------------


def _g1d(f: torch.Tensor, axis: int) -> torch.Tensor:
    return 0.25 * torch.roll(f, shifts=1, dims=axis) + 0.5 * f + 0.25 * torch.roll(f, shifts=-1, dims=axis)


def germano_test_filter(f: torch.Tensor) -> torch.Tensor:
    """Separable 3-pass binomial local test filter ``G = (1/4, 1/2, 1/4)^3`` (0 FFTs)."""
    return _g1d(_g1d(_g1d(f, -3), -2), -1)


def _outer_sym_dev(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Symmetric traceless outer product ``dev(a (x) b)`` -> ``(..., 3, 3, N, N, N)``."""
    out = a.unsqueeze(-4) * b.unsqueeze(-5)  # (..., i, j, N, N, N)
    tr = (out[..., 0, 0, :, :, :] + out[..., 1, 1, :, :, :] + out[..., 2, 2, :, :, :]) / 3.0
    eye = torch.eye(3, device=a.device, dtype=a.dtype).view(
        *((1,) * (out.ndim - 5)), 3, 3, 1, 1, 1
    )
    return out - tr.unsqueeze(-4).unsqueeze(-5) * eye


def _tensor_dev(t: torch.Tensor) -> torch.Tensor:
    tr = (t[..., 0, 0, :, :, :] + t[..., 1, 1, :, :, :] + t[..., 2, 2, :, :, :]) / 3.0
    eye = torch.eye(3, device=t.device, dtype=t.dtype).view(
        *((1,) * (t.ndim - 5)), 3, 3, 1, 1, 1
    )
    return t - tr.unsqueeze(-4).unsqueeze(-5) * eye


def compute_germano_leonard(
    u: torch.Tensor, b: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 1-voxel SMEM-equivalent Germano-Leonard tensors (0 FFTs).

    Returns ``(L_u_germ, L_E_germ, q_germ_sq)`` where:
    - ``L_u_germ`` has shape ``(..., 3, 3, N, N, N)`` (symmetric traceless, parity +1)
    - ``L_E_germ`` has shape ``(..., 3, N, N, N)`` (polar vector, parity -1)
    - ``q_germ_sq`` has shape ``(..., 1, N, N, N)`` computed via the centered
      FP64 separable variance identity
      ``G(|u_c|^2 + |b_c|^2) - (|G u_c|^2 + |G b_c|^2) >= 0``
      (exact algebraic match to the 27-point weighted sum-of-squares without
      catastrophic cancellation under large constant ``U_0`` shifts and with
      ~4x lower autograd VRAM).
    """
    gu = germano_test_filter(u)
    gb = germano_test_filter(b)

    uu = u.unsqueeze(-4) * u.unsqueeze(-5)
    bb = b.unsqueeze(-4) * b.unsqueeze(-5)
    guu = gu.unsqueeze(-4) * gu.unsqueeze(-5)
    gbb = gb.unsqueeze(-4) * gb.unsqueeze(-5)
    L_u_raw = germano_test_filter(uu - bb) - (guu - gbb)
    L_u = _tensor_dev(0.5 * (L_u_raw + L_u_raw.transpose(-5, -4)))

    L_E = germano_test_filter(_cross_field(u, b)) - _cross_field(gu, gb)

    # Centered FP64 separable variance identity (algebraically identical to the
    # 27-roll weighted sum-of-squares, zero U_0^2 cancellation even at U_0=1e6,
    # and eliminates 27 sequential 3D roll autograd nodes).
    u64 = u.to(torch.float64)
    b64 = b.to(torch.float64)
    u64_c = u64 - u64.mean(dim=(-3, -2, -1), keepdim=True)
    b64_c = b64 - b64.mean(dim=(-3, -2, -1), keepdim=True)
    gu64 = germano_test_filter(u64_c)
    gb64 = germano_test_filter(b64_c)
    e_sq = (u64_c * u64_c).sum(dim=-4, keepdim=True) + (b64_c * b64_c).sum(dim=-4, keepdim=True)
    ge_sq = (gu64 * gu64).sum(dim=-4, keepdim=True) + (gb64 * gb64).sum(dim=-4, keepdim=True)
    q_sq = (germano_test_filter(e_sq) - ge_sq).clamp_min(0.0).to(dtype=u.dtype)

    return L_u, L_E, q_sq


def init_e_sgs_yoshizawa_leonard(
    u: torch.Tensor,
    b: torch.Tensor,
    delta_cut: Optional[float] = None,
    h_grid: Optional[float] = None,
    eps_delta: float = 1e-6,
    c_e: float = 0.005,
    c_q: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cold-start Yoshizawa/Leonard local reservoir initializer (zero DNS leakage).

    ``e_sgs_0 = c_e * delta_cut^2 * omega_Delta^2 + 0.5 * c_q * q_germ_sq >= 0``
    ``r_0 = +sqrt(2 * e_sgs_0) >= 0``.
    """
    nx = int(u.shape[-3])
    h = (2.0 * math.pi / float(nx)) if h_grid is None else float(h_grid)
    k_c = max(1, nx // 3)
    dc = (math.pi / float(k_c)) if delta_cut is None else float(delta_cut)

    grad_u = fd_grad(u, h_grid=h)
    S_h = 0.5 * (grad_u + grad_u.transpose(-5, -4))
    omega_h = fd_curl(u, h_grid=h)
    j_h = fd_curl(b, h_grid=h)
    _, _, q_germ_sq = compute_germano_leonard(u, b)

    s_sq = (S_h * S_h).sum(dim=(-5, -4)).unsqueeze(-4)
    w_sq = (omega_h * omega_h).sum(dim=-4, keepdim=True)
    j_sq = (j_h * j_h).sum(dim=-4, keepdim=True)
    omega_delta_sq = 2.0 * s_sq + w_sq + j_sq + q_germ_sq / (h * h) + float(eps_delta) ** 2
    e_sgs_0 = float(c_e) * (dc * dc) * omega_delta_sq + 0.5 * float(c_q) * q_germ_sq
    e_sgs_0 = torch.clamp(e_sgs_0, min=0.0)
    r_0 = torch.sqrt(2.0 * e_sgs_0)
    return e_sgs_0, r_0


# ---------------------------------------------------------------------------
# 4. SafeSqrt Autograd Function (Exact Forward, Smooth Backward)
# ---------------------------------------------------------------------------


class _SafeSqrtFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, two_e: torch.Tensor, eps_r: float) -> torch.Tensor:
        two_e_pos = torch.clamp(two_e, min=0.0)
        ctx.save_for_backward(two_e_pos)
        ctx.eps_r_sq = float(eps_r) * float(eps_r)
        return torch.sqrt(two_e_pos)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (two_e_pos,) = ctx.saved_tensors
        denom = torch.sqrt(two_e_pos + ctx.eps_r_sq)
        # Note: if input is 2*e, d(sqrt(2*e))/d(2*e) = 0.5 / sqrt(2*e + eps_r^2)
        # so chain rule with d(2*e)/de = 2 gives dr/de = 1 / sqrt(2*e + eps_r^2)!
        return 0.5 * grad_out / denom, None


def SafeSqrt(two_e: torch.Tensor, eps_r: float = 1e-6) -> torch.Tensor:
    """Exact forward ``sqrt(max(two_e, 0))`` with smooth gradient ``0.5 / sqrt(max(two_e, 0) + eps_r^2)``.

    Calling ``SafeSqrt(2.0 * e_sgs, eps_r=eps_r)`` gives exact ``dr/de = 1 / sqrt(2*e + eps_r^2)``
    with relative error ``~ eps_r^2 / (4 * e_sgs)`` and zero NaN/Inf at ``e_sgs == 0``.
    """
    return _SafeSqrtFn.apply(two_e, float(eps_r))


# ---------------------------------------------------------------------------
# 5. Exact Spectral MHD Harness (Shared Verbatim by v2 AND Baselines B0-B7)
# ---------------------------------------------------------------------------


def _ideal_mhd_rhs_spectral(
    u: torch.Tensor,
    b: torch.Tensor,
    k_c: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 2/3-dealiased spectral rotational (Lamb) ideal MHD RHS."""
    nx, ny, nz = _grid_dims(u)
    sg = _get_spectral_grid(nx, ny, nz, u.device, u.dtype, k_c=k_c)
    k = sg["k"]
    inv_k2 = sg["inv_k2"]
    mask = sg["mask_23_nz"].to(dtype=u.dtype)

    u_hat = torch.fft.fftn(u, dim=(-3, -2, -1)) * mask.unsqueeze(-4)
    b_hat = torch.fft.fftn(b, dim=(-3, -2, -1)) * mask.unsqueeze(-4)

    omega = torch.fft.ifftn(_cross_spectral(k, u_hat), dim=(-3, -2, -1)).real.to(dtype=u.dtype)
    j = torch.fft.ifftn(_cross_spectral(k, b_hat), dim=(-3, -2, -1)).real.to(dtype=u.dtype)

    lamb = _cross_field(u, omega) + _cross_field(j, b)
    lamb_hat = torch.fft.fftn(lamb, dim=(-3, -2, -1)) * mask.unsqueeze(-4)
    k_dot_l = (
        k[0] * lamb_hat[..., 0, :, :, :]
        + k[1] * lamb_hat[..., 1, :, :, :]
        + k[2] * lamb_hat[..., 2, :, :, :]
    )
    ru_hat = (lamb_hat - k * (k_dot_l * inv_k2).unsqueeze(-4)) * mask.unsqueeze(-4)
    ru = torch.fft.ifftn(ru_hat, dim=(-3, -2, -1)).real.to(dtype=u.dtype)

    uxb = _cross_field(u, b)
    uxb_hat = torch.fft.fftn(uxb, dim=(-3, -2, -1)) * mask.unsqueeze(-4)
    rb_hat = _cross_spectral(k, uxb_hat) * mask.unsqueeze(-4)
    rb = torch.fft.ifftn(rb_hat, dim=(-3, -2, -1)).real.to(dtype=u.dtype)
    return ru, rb


def _rank2_cayley_ideal(
    u: torch.Tensor,
    b: torch.Tensor,
    k1_u: torch.Tensor,
    k1_b: torch.Tensor,
    tau: float | torch.Tensor,
    dV: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-norm guarded Rank-2 rational Cayley safeguard for extreme ``tau`` in ``(S1)``."""
    u_b, sq = _ensure_batched(u)
    b_b, _ = _ensure_batched(b)
    k1u_b, _ = _ensure_batched(k1_u)
    k1b_b, _ = _ensure_batched(k1_b)

    z_sq = _norm_sq_h_f64(u_b, dV) + _norm_sq_h_f64(b_b, dV)
    k_sq = _norm_sq_h_f64(k1u_b, dV) + _norm_sq_h_f64(k1b_b, dV)
    valid = (z_sq > 0.0) & (k_sq > 0.0)
    z_safe = torch.where(valid, z_sq, torch.ones_like(z_sq))
    tau_t = (
        tau.to(device=z_sq.device, dtype=torch.float64)
        if isinstance(tau, torch.Tensor)
        else torch.full_like(z_sq, float(tau))
    )
    s = torch.where(valid, 0.5 * tau_t / z_safe, torch.zeros_like(z_sq))

    # Project k1 orthogonal to z numerically for exact Rank-2 isometry
    zk = _dot_h_f64(u_b, k1u_b, dV) + _dot_h_f64(b_b, k1b_b, dV)
    proj_c = (zk / z_safe).view(-1, 1, 1, 1, 1).to(dtype=u.dtype)
    vu = k1u_b - proj_c * u_b
    vb = k1b_b - proj_c * b_b
    v_sq = _norm_sq_h_f64(vu, dV) + _norm_sq_h_f64(vb, dV)

    # Exact Rank-2 Cayley on w = z (where <z, z> = z_sq, <v, z> = 0)
    denom = 1.0 + s * s * z_sq * v_sq
    coeff = (2.0 * s / denom) * z_sq
    cu = (-s * z_sq * v_sq * (2.0 * s / denom)).view(-1, 1, 1, 1, 1).to(dtype=u.dtype)
    cv = coeff.view(-1, 1, 1, 1, 1).to(dtype=u.dtype)
    out_u = u_b + cu * u_b + cv * vu
    out_b = b_b + cu * b_b + cv * vb
    if sq:
        return out_u.squeeze(0), out_b.squeeze(0)
    return out_u, out_b


def stage_s1_ideal_mhd(
    u: torch.Tensor,
    b: torch.Tensor,
    tau: float | torch.Tensor,
    k_c: Optional[int] = None,
    h_grid: Optional[float] = None,
    track_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Any, Any]:
    """Stage ``(S1)`` exact spectral ``i k`` ideal MHD via vectorized guarded Relaxation RK4.

    Returns ``(u_1, b_1, tau_step, fallback_count)``.
    When ``track_diagnostics=False``, executes 100% vectorized on GPU with **ZERO ``.item()``
    CPU syncs** (returning ``tau_step`` as a ``(B,)`` float64 tensor and ``fallback_count``
    as a scalar int64 device tensor).
    """
    u_b, sq = _ensure_batched(u)
    b_b, _ = _ensure_batched(b)
    dv = _grid_dv(u_b, h_grid=h_grid)
    tau_vec = (
        tau.to(device=u_b.device, dtype=torch.float64).reshape(-1).expand(u_b.shape[0])
        if isinstance(tau, torch.Tensor)
        else torch.full((u_b.shape[0],), float(tau), device=u_b.device, dtype=torch.float64)
    )
    tau_view = tau_vec.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)

    z_sq = _norm_sq_h_f64(u_b, dv) + _norm_sq_h_f64(b_b, dv)
    k1u, k1b = _ideal_mhd_rhs_spectral(u_b, b_b, k_c=k_c)
    k2u, k2b = _ideal_mhd_rhs_spectral(u_b + 0.5 * tau_view * k1u, b_b + 0.5 * tau_view * k1b, k_c=k_c)
    k3u, k3b = _ideal_mhd_rhs_spectral(u_b + 0.5 * tau_view * k2u, b_b + 0.5 * tau_view * k2b, k_c=k_c)
    k4u, k4b = _ideal_mhd_rhs_spectral(u_b + tau_view * k3u, b_b + tau_view * k3b, k_c=k_c)

    du = (tau_view / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
    db = (tau_view / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)

    d_sq = _norm_sq_h_f64(du, dv) + _norm_sq_h_f64(db, dv)
    z_dot_d = _dot_h_f64(u_b, du, dv) + _dot_h_f64(b_b, db, dv)

    valid_z = (z_sq > 0.0) & (d_sq > 0.0)
    d_safe = torch.where(valid_z, d_sq, torch.ones_like(d_sq))
    gamma_raw = -2.0 * z_dot_d / d_safe
    use_rrk4 = valid_z & (gamma_raw >= 0.5) & (gamma_raw <= 1.5) & torch.isfinite(gamma_raw)
    use_fb = valid_z & (~use_rrk4)

    gamma_use = torch.where(use_rrk4, gamma_raw, torch.ones_like(gamma_raw))
    g_view = gamma_use.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)
    u_rrk4 = u_b + g_view * du
    b_rrk4 = b_b + g_view * db

    # Vectorized Rank-2 Cayley candidate (zero .any()/.item() syncs!)
    u_cay, b_cay = _rank2_cayley_ideal(u_b, b_b, k1u, k1b, tau_vec, dv)
    fb_mask = use_fb.view(-1, 1, 1, 1, 1)
    z_zero_mask = (z_sq == 0.0).view(-1, 1, 1, 1, 1)
    out_u = torch.where(z_zero_mask, u_b, torch.where(fb_mask, u_cay, u_rrk4))
    out_b = torch.where(z_zero_mask, b_b, torch.where(fb_mask, b_cay, b_rrk4))

    tau_step_vec = tau_vec * gamma_use
    if track_diagnostics:
        # Preserve per-sample (B,) tau_step vector when B > 1 so batched eval has 0 cross-sample coupling!
        tau_out: Any = float(tau_step_vec[0].item()) if int(u_b.shape[0]) == 1 else tau_step_vec
        fb_out: Any = int(use_fb.sum().item())
    else:
        tau_out = tau_step_vec
        fb_out = use_fb.sum()

    if sq:
        return out_u.squeeze(0), out_b.squeeze(0), tau_out, fb_out
    return out_u, out_b, tau_out, fb_out


# ---------------------------------------------------------------------------
# 6. Stage (S2a): Zero-FFT Curl-Potential Skew Relaxation-RK2
# ---------------------------------------------------------------------------


def _apply_A_theta(
    u: torch.Tensor,
    b: torch.Tensor,
    r: torch.Tensor,
    Psi_rev: torch.Tensor,
    E_rev: torch.Tensor,
    h_grid: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply block-skew operator ``A_theta`` on ``Z = (u, b, r)`` with ZERO FFTs."""
    omega_h = fd_curl(u, h_grid=h_grid)
    j_h = fd_curl(b, h_grid=h_grid)
    bu_r = fd_curl(r * Psi_rev, h_grid=h_grid)
    bb_r = fd_curl(r * E_rev, h_grid=h_grid)
    dr = -((omega_h * Psi_rev).sum(dim=-4, keepdim=True) + (j_h * E_rev).sum(dim=-4, keepdim=True))
    return bu_r, bb_r, dr


def stage_s2a_skew_rrk2(
    u: torch.Tensor,
    b: torch.Tensor,
    r: torch.Tensor,
    Psi_rev: torch.Tensor,
    E_rev: torch.Tensor,
    tau: float | torch.Tensor,
    h_grid: Optional[float] = None,
    track_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Stage ``(S2a)`` 2-matvec zero-FFT Skew Relaxation-RK2 (FP64 global reductions)."""
    u_b, sq = _ensure_batched(u)
    b_b, _ = _ensure_batched(b)
    r_b, _ = _ensure_batched(r)
    psi_b, _ = _ensure_batched(Psi_rev)
    e_b, _ = _ensure_batched(E_rev)
    nx = int(u_b.shape[-3])
    h = (2.0 * math.pi / float(nx)) if h_grid is None else float(h_grid)
    dv = _grid_dv(u_b, h_grid=h)

    tau_vec = (
        tau.to(device=u_b.device, dtype=torch.float64).reshape(-1).expand(u_b.shape[0])
        if isinstance(tau, torch.Tensor)
        else torch.full((u_b.shape[0],), float(tau), device=u_b.device, dtype=torch.float64)
    )
    tau_view = tau_vec.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)

    v1u, v1b, v1r = _apply_A_theta(u_b, b_b, r_b, psi_b, e_b, h)
    v2u, v2b, v2r = _apply_A_theta(v1u, v1b, v1r, psi_b, e_b, h)

    n1 = _norm_sq_h_f64(v1u, dv) + _norm_sq_h_f64(v1b, dv) + _norm_sq_h_f64(v1r, dv)
    n2 = _norm_sq_h_f64(v2u, dv) + _norm_sq_h_f64(v2b, dv) + _norm_sq_h_f64(v2r, dv)

    denom = n1 + 0.25 * (tau_vec * tau_vec) * n2
    gamma_rev = torch.where(n1 > 0.0, n1 / torch.where(denom > 0.0, denom, torch.ones_like(denom)), torch.zeros_like(n1))
    g = gamma_rev.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)

    du = tau_view * v1u + 0.5 * (tau_view * tau_view) * v2u
    db = tau_view * v1b + 0.5 * (tau_view * tau_view) * v2b
    dr = tau_view * v1r + 0.5 * (tau_view * tau_view) * v2r

    u_next = u_b + g * du
    b_next = b_b + g * db
    r_next = r_b + g * dr

    if track_diagnostics:
        div_inc_u = float(fd_div(u_next - u_b, h_grid=h).abs().max().item())
        div_inc_b = float(fd_div(b_next - b_b, h_grid=h).abs().max().item())
        info: Dict[str, Any] = {
            "gamma_rev_mean": float(gamma_rev.mean().item()),
            "div_fd_inc_max": max(div_inc_u, div_inc_b),
        }
    else:
        info = {"gamma_rev_mean": gamma_rev.mean(), "div_fd_inc_max": 0.0}
    if sq:
        return u_next.squeeze(0), b_next.squeeze(0), r_next.squeeze(0), info
    return u_next, b_next, r_next, info


# ---------------------------------------------------------------------------
# 7. Stage (S3): Zero-FFT Curl-Curl PSD Metric Damping (Shared tau_eff + FP64)
# ---------------------------------------------------------------------------


def _apply_3x3_mat(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply voxel-wise ``3x3`` matrix ``(..., 3, 3, N, N, N)`` to vector ``(..., 3, N, N, N)``."""
    return torch.einsum("...ijxyz,...jxyz->...ixyz", mat, vec)


def _apply_3x3_mat_t(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...jixyz,...jxyz->...ixyz", mat, vec)


def stage_s3_curl_curl_psd(
    u: torch.Tensor,
    b: torch.Tensor,
    r: torch.Tensor,
    nu_w: torch.Tensor,
    eta_t: torch.Tensor,
    tau: float | torch.Tensor,
    h_grid: Optional[float] = None,
    eps_r: float = 1e-6,
    training: bool = False,
    B_u: Optional[torch.Tensor] = None,
    B_b: Optional[torch.Tensor] = None,
    track_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Stage ``(S3)`` zero-FFT curl-curl PSD metric damping (Lean-identical ``4/h_grid^2``).

    Returns ``(u_3, b_3, r_3, delta_e_diss, info)``.
    If factored ``B_u, B_b`` are supplied (where ``nu_w = B_u B_u^T, eta_t = B_b B_b^T``),
    pointwise dissipation ``d_loc = ||B_u^T omega_h||^2 + ||B_b^T j_h||^2 >= 0`` is
    guaranteed strictly non-negative pointwise even in FP32!
    """
    u_b, sq = _ensure_batched(u)
    b_b, _ = _ensure_batched(b)
    r_b, _ = _ensure_batched(r)
    nu_b = nu_w.unsqueeze(0) if nu_w.ndim == 5 else nu_w
    et_b = eta_t.unsqueeze(0) if eta_t.ndim == 5 else eta_t
    nx = int(u_b.shape[-3])
    h = (2.0 * math.pi / float(nx)) if h_grid is None else float(h_grid)
    dv = _grid_dv(u_b, h_grid=h)

    omega_h = fd_curl(u_b, h_grid=h)
    j_h = fd_curl(b_b, h_grid=h)

    du_vec = fd_curl(_apply_3x3_mat(nu_b, omega_h), h_grid=h)
    db_vec = fd_curl(_apply_3x3_mat(et_b, j_h), h_grid=h)

    # Lean-identical N-independent spectral bound: Lambda_max = (4 / h_grid^2) * max_x max(tr nu_w, tr eta_t)
    tr_nu = (nu_b[:, 0, 0] + nu_b[:, 1, 1] + nu_b[:, 2, 2]).to(torch.float64)
    tr_et = (et_b[:, 0, 0] + et_b[:, 1, 1] + et_b[:, 2, 2]).to(torch.float64)
    max_tr = torch.maximum(tr_nu, tr_et).amax(dim=(-3, -2, -1))  # (B,) float64
    max_tr = torch.clamp(max_tr, min=0.0)
    lambda_max = (4.0 / (h * h)) * max_tr
    tau_f64 = (
        tau.to(device=u_b.device, dtype=torch.float64).reshape(-1).expand(u_b.shape[0])
        if isinstance(tau, torch.Tensor)
        else torch.full((u_b.shape[0],), float(tau), device=u_b.device, dtype=torch.float64)
    )
    tau_eff = tau_f64 / (1.0 + tau_f64 * lambda_max)  # ONE shared tau_eff per batch!
    te_view = tau_eff.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)

    u_next = u_b - te_view * du_vec
    b_next = b_b - te_view * db_vec

    # Strictly non-negative pointwise dissipation d_loc(x) >= 0
    if B_u is not None and B_b is not None:
        Bu_b = B_u.unsqueeze(0) if B_u.ndim == 5 else B_u
        Bb_b = B_b.unsqueeze(0) if B_b.ndim == 5 else B_b
        wu = _apply_3x3_mat_t(Bu_b, omega_h)
        wb = _apply_3x3_mat_t(Bb_b, j_h)
        d_loc = (wu * wu).sum(dim=-4, keepdim=True) + (wb * wb).sum(dim=-4, keepdim=True)
    else:
        d_loc = (
            (omega_h * _apply_3x3_mat(nu_b, omega_h)).sum(dim=-4, keepdim=True)
            + (j_h * _apply_3x3_mat(et_b, j_h)).sum(dim=-4, keepdim=True)
        )
        d_loc = torch.clamp(d_loc, min=0.0)

    # FP64 cancellation-free global energy dissipation
    I_loc = d_loc.to(torch.float64).sum(dim=(-4, -3, -2, -1)) * dv  # (B,)
    Dz_sq = _norm_sq_h_f64(du_vec, dv) + _norm_sq_h_f64(db_vec, dv)  # (B,)
    delta_e_diss = tau_eff * I_loc - 0.5 * (tau_eff * tau_eff) * Dz_sq
    delta_e_diss = torch.clamp(delta_e_diss, min=0.0)

    rho_diss = torch.where(
        I_loc > 0.0,
        delta_e_diss / torch.where(I_loc > 0.0, I_loc, torch.ones_like(I_loc)),
        torch.zeros_like(I_loc),
    )
    rho_view = rho_diss.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)
    delta_e_sgs = rho_view * d_loc

    # Canonical non-negative gauge r >= 0 (re-absorbing any fp32 roundoff residual e_rem!)
    two_e_next = r_b * r_b + 2.0 * delta_e_sgs
    if training:
        r_next = SafeSqrt(two_e_next, eps_r=eps_r)
    else:
        r_next = torch.sqrt(torch.clamp(two_e_next, min=0.0))

    if track_diagnostics:
        div_inc_u = float(fd_div(u_next - u_b, h_grid=h).abs().max().item())
        div_inc_b = float(fd_div(b_next - b_b, h_grid=h).abs().max().item())
        info: Dict[str, Any] = {
            "lambda_max_mean": float(lambda_max.mean().item()),
            "tau_eff_mean": float(tau_eff.mean().item()),
            "rho_diss_mean": float(rho_diss.mean().item()),
            "div_fd_inc_max": max(div_inc_u, div_inc_b),
        }
    else:
        info = {"div_fd_inc_max": 0.0}
    if sq:
        return u_next.squeeze(0), b_next.squeeze(0), r_next.squeeze(0), delta_e_diss, info
    return u_next, b_next, r_next, delta_e_diss, info


# ---------------------------------------------------------------------------
# 8. Stage (S4): Fused 1-FFT-Pair P_clean + (S2b) Craya-Herring + (S4c) CN
# ---------------------------------------------------------------------------


def stage_s4_projection_ch_cn(
    u: torch.Tensor,
    b: torch.Tensor,
    tau: float | torch.Tensor,
    nu: float,
    eta: float,
    k_c: Optional[int] = None,
    h_grid: Optional[float] = None,
    ch_angle_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    spec_visc_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    mu_1: float = 0.0,
    track_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Fused single-FFT-pair ``(S4a) P_clean -> (S2b) Craya-Herring -> (S4c) Spectral CN``.

    Returns ``(u_next, b_next, delta_e_filt, delta_e_mol, info)``.
    Applies optional identical resolved forcing ``(f_u, f_b)`` and ``k=1`` hypo-drag ``mu_1``.
    """
    u_b, sq = _ensure_batched(u)
    b_b, _ = _ensure_batched(b)
    nx, ny, nz = _grid_dims(u_b)
    sg = _get_spectral_grid(nx, ny, nz, u_b.device, u_b.dtype, k_c=k_c)
    dv = _grid_dv(u_b, h_grid=h_grid)

    tau_vec = (
        tau.to(device=u_b.device, dtype=torch.float64).reshape(-1).expand(u_b.shape[0])
        if isinstance(tau, torch.Tensor)
        else torch.full((u_b.shape[0],), float(tau), device=u_b.device, dtype=torch.float64)
    )
    tau_view_f64 = tau_vec.view(-1, 1, 1, 1)
    tau_view_c = tau_vec.view(-1, 1, 1, 1, 1).to(dtype=u_b.dtype)

    k = sg["k"]
    inv_k2 = sg["inv_k2"]
    mask = sg["mask_23_nz"].to(dtype=u_b.dtype)

    u_hat = torch.fft.fftn(u_b, dim=(-3, -2, -1))
    b_hat = torch.fft.fftn(b_b, dim=(-3, -2, -1))

    # (S4a) Orthogonal projection P_clean = P_{2/3} P_spec
    def _proj(f_hat: torch.Tensor) -> torch.Tensor:
        kd = (
            k[0] * f_hat[..., 0, :, :, :]
            + k[1] * f_hat[..., 1, :, :, :]
            + k[2] * f_hat[..., 2, :, :, :]
        )
        return (f_hat - k * (kd * inv_k2).unsqueeze(-4)) * mask.unsqueeze(-4)

    u_hat_p = _proj(u_hat)
    b_hat_p = _proj(b_hat)

    # Exact Parseval energy removed by P_clean (matches orthProj_energy_nonincreasing)
    n_cells = float(nx * ny * nz)
    du_hat = (u_hat - u_hat_p).to(torch.complex128)
    db_hat = (b_hat - b_hat_p).to(torch.complex128)
    delta_e_filt = 0.5 * (dv / n_cells) * (
        (du_hat.real ** 2 + du_hat.imag ** 2).sum(dim=(-4, -3, -2, -1))
        + (db_hat.real ** 2 + db_hat.imag ** 2).sum(dim=(-4, -3, -2, -1))
    )
    delta_e_filt = torch.clamp(delta_e_filt, min=0.0)

    # (S2b) Optional pole-free antipodal Craya-Herring rational Cayley rotation
    # Time-step consistent: rotation tangent scales strictly linearly with tau!
    if ch_angle_fn is not None:
        a_plus, a_minus = ch_angle_fn(sg["xi"])
        a_plus = a_plus.to(dtype=u_b.dtype, device=u_b.device)
        a_minus = a_minus.to(dtype=u_b.dtype, device=u_b.device)
        if a_plus.ndim == 3:
            a_plus = a_plus.unsqueeze(0)
        if a_minus.ndim == 3:
            a_minus = a_minus.unsqueeze(0)
        tau_s = tau_view_f64.to(dtype=u_b.dtype)
        a_plus = tau_s * a_plus
        a_minus = tau_s * a_minus
        # Rational Cayley factors c_s = (1-a^2)/(1+a^2), d_s = 2a/(1+a^2)
        c_p = (1.0 - a_plus * a_plus) / (1.0 + a_plus * a_plus)
        d_p = (2.0 * a_plus) / (1.0 + a_plus * a_plus)
        c_m = (1.0 - a_minus * a_minus) / (1.0 + a_minus * a_minus)
        d_m = (2.0 * a_minus) / (1.0 + a_minus * a_minus)
        e1, e2 = sg["e1"], sg["e2"]
        inv_s2 = 1.0 / math.sqrt(2.0)
        ep = (e1 + 1j * e2) * inv_s2
        em = (e1 - 1j * e2) * inv_s2

        up = (u_hat_p * ep.conj()).sum(dim=-4)
        um = (u_hat_p * em.conj()).sum(dim=-4)
        bp = (b_hat_p * ep.conj()).sum(dim=-4)
        bm = (b_hat_p * em.conj()).sum(dim=-4)

        up2 = c_p * up + d_p * bp
        bp2 = -d_p * up + c_p * bp
        um2 = c_m * um + d_m * bm
        bm2 = -d_m * um + c_m * bm

        u_hat_p = (up2.unsqueeze(-4) * ep + um2.unsqueeze(-4) * em) * mask.unsqueeze(-4)
        b_hat_p = (bp2.unsqueeze(-4) * ep + bm2.unsqueeze(-4) * em) * mask.unsqueeze(-4)

    # Pre-(S4c) fields in FP64
    u_4b = u_hat_p.to(torch.complex128)
    b_4b = b_hat_p.to(torch.complex128)

    # Optional identical resolved forcing (added explicitly in spectral space inside (S4))
    if forcing is not None:
        f_u, f_b = forcing
        fu_b, _ = _ensure_batched(f_u)
        fb_b, _ = _ensure_batched(f_b)
        u_hat_p = u_hat_p + tau_view_c * _proj(torch.fft.fftn(fu_b.to(dtype=u_b.dtype), dim=(-3, -2, -1)))
        b_hat_p = b_hat_p + tau_view_c * _proj(torch.fft.fftn(fb_b.to(dtype=b_b.dtype), dim=(-3, -2, -1)))

    # (S4c) Rational spectral Crank-Nicolson (+ optional k=1 hypo-drag mu_1 + optional SGS cusp visc >= 0)
    k2_d = sg["k2_f64"]
    half_tau = 0.5 * tau_view_f64
    drag_mask = ((k2_d > 0.5) & (k2_d <= 1.5)).to(torch.float64) * float(mu_1)
    rate_u = float(nu) * k2_d + drag_mask
    rate_b = float(eta) * k2_d + drag_mask
    if spec_visc_fn is not None:
        nu_spec, eta_spec = spec_visc_fn(sg["xi"])
        nu_spec_d = torch.clamp(nu_spec.to(device=u_b.device, dtype=torch.float64), min=0.0)
        eta_spec_d = torch.clamp(eta_spec.to(device=u_b.device, dtype=torch.float64), min=0.0)
        if nu_spec_d.ndim == 3:
            nu_spec_d = nu_spec_d.unsqueeze(0)
        if eta_spec_d.ndim == 3:
            eta_spec_d = eta_spec_d.unsqueeze(0)
        rate_u = rate_u.unsqueeze(0) + nu_spec_d * k2_d.unsqueeze(0)
        rate_b = rate_b.unsqueeze(0) + eta_spec_d * k2_d.unsqueeze(0)
    cu_f64 = (1.0 - half_tau * rate_u) / (1.0 + half_tau * rate_u)
    cb_f64 = (1.0 - half_tau * rate_b) / (1.0 + half_tau * rate_b)
    cu = cu_f64.to(dtype=u_b.dtype).unsqueeze(1)
    cb = cb_f64.to(dtype=b_b.dtype).unsqueeze(1)

    u_hat_n = u_hat_p * cu
    b_hat_n = b_hat_p * cb

    # Exact cancellation-free Q_mol in FP64: 0.5 * (dV/N^3) * sum((1 - c^2) |f_hat|^2)
    diss_u_f64 = ((4.0 * half_tau * rate_u) / ((1.0 + half_tau * rate_u) ** 2)).unsqueeze(1)
    diss_b_f64 = ((4.0 * half_tau * rate_b) / ((1.0 + half_tau * rate_b) ** 2)).unsqueeze(1)
    delta_e_mol = 0.5 * (dv / n_cells) * (
        (diss_u_f64 * (u_4b.real ** 2 + u_4b.imag ** 2)).sum(dim=(-4, -3, -2, -1))
        + (diss_b_f64 * (b_4b.real ** 2 + b_4b.imag ** 2)).sum(dim=(-4, -3, -2, -1))
    )
    delta_e_mol = torch.clamp(delta_e_mol, min=0.0)

    # Spectral divergence check (skip .item() sync when track_diagnostics=False!)
    if track_diagnostics:
        div_u_hat = 1j * (k[0] * u_hat_n[:, 0] + k[1] * u_hat_n[:, 1] + k[2] * u_hat_n[:, 2])
        div_b_hat = 1j * (k[0] * b_hat_n[:, 0] + k[1] * b_hat_n[:, 1] + k[2] * b_hat_n[:, 2])
        div_spec_max: Any = float(max(div_u_hat.abs().max().item(), div_b_hat.abs().max().item()) / n_cells)
    else:
        div_spec_max = 0.0

    u_next = torch.fft.ifftn(u_hat_n, dim=(-3, -2, -1)).real.to(dtype=u_b.dtype)
    b_next = torch.fft.ifftn(b_hat_n, dim=(-3, -2, -1)).real.to(dtype=b_b.dtype)

    info: Dict[str, Any] = {"div_spec_max": div_spec_max}
    if sq:
        return u_next.squeeze(0), b_next.squeeze(0), delta_e_filt, delta_e_mol, info
    return u_next, b_next, delta_e_filt, delta_e_mol, info


# ---------------------------------------------------------------------------
# 9. Shared SpectralMhdHarness (Used Verbatim by v2 AND Baselines B0-B7)
# ---------------------------------------------------------------------------


class SpectralMhdHarness:
    """Shared spectral ``(S1) + (S4a) + (S4c)`` MHD harness for v2 and ALL baselines ``B0-B7``."""

    def __init__(self, N: int, k_c: Optional[int] = None) -> None:
        self.N = int(N)
        self.h_grid = 2.0 * math.pi / float(self.N)
        self.k_c = (self.N // 3) if k_c is None else int(k_c)
        self.delta_cut = math.pi / float(self.k_c)
        self.dV = self.h_grid ** 3

    def energy_bar(self, u: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        u_b, _ = _ensure_batched(u)
        b_b, _ = _ensure_batched(b)
        return 0.5 * (_norm_sq_h_f64(u_b, self.dV) + _norm_sq_h_f64(b_b, self.dV))

    def energy_sgs(self, r: torch.Tensor) -> torch.Tensor:
        r_b, _ = _ensure_batched(r)
        return 0.5 * _norm_sq_h_f64(r_b, self.dV)

    def project(
        self, u: torch.Tensor, b: torch.Tensor, return_energy: bool = False
    ) -> Any:
        return project_clean(u, b, k_c=self.k_c, return_energy=return_energy, h_grid=self.h_grid)

    def s1_step(
        self, u: torch.Tensor, b: torch.Tensor, tau: float | torch.Tensor, track_diagnostics: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Any, Any]:
        return stage_s1_ideal_mhd(
            u, b, tau=tau, k_c=self.k_c, h_grid=self.h_grid, track_diagnostics=track_diagnostics
        )

    def s4_step(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        tau: float | torch.Tensor,
        nu: float,
        eta: float,
        ch_angle_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        spec_visc_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mu_1: float = 0.0,
        track_diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        return stage_s4_projection_ch_cn(
            u,
            b,
            tau=tau,
            nu=nu,
            eta=eta,
            k_c=self.k_c,
            h_grid=self.h_grid,
            ch_angle_fn=ch_angle_fn,
            spec_visc_fn=spec_visc_fn,
            forcing=forcing,
            mu_1=mu_1,
            track_diagnostics=track_diagnostics,
        )

    def step_with_tendencies(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        tau: float,
        nu: float,
        eta: float,
        du_sgs: Optional[torch.Tensor] = None,
        db_sgs: Optional[torch.Tensor] = None,
        forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mu_1: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Run ``(S1) -> add SGS tendency -> (S4a)+(S4c)`` for baseline closures ``B0-B7``."""
        u1, b1, tau_step, fb = self.s1_step(u, b, tau)
        if du_sgs is not None:
            u1 = u1 + tau_step * du_sgs
        if db_sgs is not None:
            b1 = b1 + tau_step * db_sgs
        u_next, b_next, de_filt, de_mol, s4_info = self.s4_step(
            u1, b1, tau=tau_step, nu=nu, eta=eta, forcing=forcing, mu_1=mu_1
        )
        return u_next, b_next, {
            "tau_step": tau_step,
            "s1_fallback_count": fb,
            "delta_e_filt": de_filt,
            "delta_e_mol": de_mol,
            **s4_info,
        }


# ---------------------------------------------------------------------------
# 10. Full Coupled Hybrid 4-Stage MetriplecticMhdStepperV2
# ---------------------------------------------------------------------------


class MetriplecticMhdStepperV2(nn.Module):
    """Chains ``(S1) -> (S2a) -> (S3) -> (S4a/b/c)`` with full energy & divergence ledger.

    Supports ``stepper_dtype=torch.float64`` (keeping the neural closure forward in ``fp32``
    for exact ``sm_90`` parity while executing `(S1)+(S2a)+(S3)+(S4)` + energy ledger in
    ``fp64`` to eliminate multi-hundred-step cumulative FP32 drift: ``< 1e-12`` over 1,000 steps!).
    """

    def __init__(
        self,
        N: int,
        k_c: Optional[int] = None,
        ablation_mode: Optional[str] = None,
        eps_r: float = 1e-6,
        stepper_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.harness = SpectralMhdHarness(N=N, k_c=k_c)
        self.N = self.harness.N
        self.h_grid = self.harness.h_grid
        self.k_c = self.harness.k_c
        self.delta_cut = self.harness.delta_cut
        self.dV = self.harness.dV
        self.ablation_mode = ablation_mode
        self.eps_r = float(eps_r)
        self.stepper_dtype = stepper_dtype

    def forward(
        self,
        u: torch.Tensor,
        b: torch.Tensor,
        r: torch.Tensor,
        closure: Any,
        tau: float,
        nu: float,
        eta: float,
        forcing: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mu_1: float = 0.0,
        floors: Optional[Dict[str, float]] = None,
        enable_s2a: bool = True,
        enable_s3: bool = True,
        track_diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Execute one full 4-stage hybrid step returning ``(u_next, b_next, r_next, ledger)``."""
        mode = self.ablation_mode
        if mode == "abl2_M_only":
            enable_s2a = False
        elif mode == "abl3_L_only":
            enable_s3 = False

        work_dtype = self.stepper_dtype if self.stepper_dtype is not None else u.dtype
        u_w = u.to(dtype=work_dtype)
        b_w = b.to(dtype=work_dtype)
        r_w = r.to(dtype=work_dtype)

        # (S1) Exact spectral ideal MHD
        u1, b1, tau_step, fb = self.harness.s1_step(
            u_w, b_w, tau, track_diagnostics=track_diagnostics
        )
        r1 = r_w

        # Run neural closure in its native parameter dtype (e.g., fp32 for exact sm_90 parity)
        cl_dtype = work_dtype
        if isinstance(closure, nn.Module):
            first_p = next(closure.parameters(), None)
            if first_p is not None:
                cl_dtype = first_p.dtype

        eps_r_use = float(floors["eps_r"]) if (floors is not None and "eps_r" in floors) else self.eps_r
        out_cl = closure(
            u1.to(dtype=cl_dtype),
            b1.to(dtype=cl_dtype),
            r1.to(dtype=cl_dtype),
            nu=nu,
            eta=eta,
            h_grid=self.h_grid,
            delta_cut=self.delta_cut,
            floors=floors,
        )
        Psi_rev = out_cl["Psi_rev"].to(dtype=work_dtype)
        E_rev = out_cl["E_rev"].to(dtype=work_dtype)
        B_u = out_cl.get("B_u")
        B_b = out_cl.get("B_b")
        if B_u is not None:
            B_u = B_u.to(dtype=work_dtype)
        if B_b is not None:
            B_b = B_b.to(dtype=work_dtype)
        if B_u is not None and B_b is not None and work_dtype != cl_dtype:
            # Re-form nu_w = B_u B_u^T and eta_t = B_b B_b^T in work_dtype (e.g., fp64)
            # so <omega, nu_w omega> == ||B_u^T omega||^2 to full fp64 precision (zero fp32 mismatch).
            nu_w = torch.einsum("...ikxyz,...jkxyz->...ijxyz", B_u, B_u)
            eta_t = torch.einsum("...ikxyz,...jkxyz->...ijxyz", B_b, B_b)
        else:
            nu_w = out_cl["nu_w"].to(dtype=work_dtype)
            eta_t = out_cl["eta_t"].to(dtype=work_dtype)
        ch_angle_fn = out_cl.get("ch_angle_fn") if enable_s2a else None
        spec_visc_fn = out_cl.get("spec_visc_fn") if enable_s3 else None

        div_fd_inc_max = 0.0
        gamma_rev_mean: Any = 0.0
        delta_e_diss = torch.zeros_like(self.harness.energy_bar(u1, b1))

        if mode == "abl4_explicit_rk4":
            tau_v = (
                tau_step.view(-1, 1, 1, 1, 1).to(dtype=work_dtype)
                if isinstance(tau_step, torch.Tensor)
                else float(tau_step)
            )
            tau_s = tau_step.view(-1, 1, 1, 1, 1).to(dtype=torch.float64) if isinstance(tau_step, torch.Tensor) else float(tau_step)
            u2, b2, r2 = u1, b1, r1
            if enable_s2a:
                du_a, db_a, dr_a = _apply_A_theta(u1, b1, r1, Psi_rev, E_rev, self.h_grid)
                u2 = u2 + tau_v * du_a
                b2 = b2 + tau_v * db_a
                r2 = r2 + tau_v * dr_a
            u3, b3, r3 = u2, b2, r2
            if enable_s3:
                om = fd_curl(u2, h_grid=self.h_grid)
                jj = fd_curl(b2, h_grid=self.h_grid)
                du_d = fd_curl(_apply_3x3_mat(nu_w, om), h_grid=self.h_grid)
                db_d = fd_curl(_apply_3x3_mat(eta_t, jj), h_grid=self.h_grid)
                u3 = u2 - tau_v * du_d
                b3 = b2 - tau_v * db_d
                d_loc = (
                    (om * _apply_3x3_mat(nu_w, om)).sum(dim=-4, keepdim=True)
                    + (jj * _apply_3x3_mat(eta_t, jj)).sum(dim=-4, keepdim=True)
                )
                delta_e_diss = (tau_s * d_loc.to(torch.float64)).sum(dim=(-4, -3, -2, -1)) * self.dV
                r3 = torch.sqrt(torch.clamp(r2 * r2 + 2.0 * tau_v * d_loc, min=0.0))
        else:
            # (S2a) Zero-FFT Skew Relaxation-RK2
            if enable_s2a:
                u2, b2, r2, s2_info = stage_s2a_skew_rrk2(
                    u1,
                    b1,
                    r1,
                    Psi_rev,
                    E_rev,
                    tau=tau_step,
                    h_grid=self.h_grid,
                    track_diagnostics=track_diagnostics,
                )
                div_fd_inc_max = max(div_fd_inc_max, float(s2_info["div_fd_inc_max"]))
                gamma_rev_mean = s2_info["gamma_rev_mean"]
            else:
                u2, b2, r2 = u1, b1, r1

            # (S3) Zero-FFT Curl-Curl PSD Metric Damping
            if enable_s3:
                u3, b3, r3, delta_e_diss, s3_info = stage_s3_curl_curl_psd(
                    u2,
                    b2,
                    r2,
                    nu_w,
                    eta_t,
                    tau=tau_step,
                    h_grid=self.h_grid,
                    eps_r=eps_r_use,
                    training=self.training,
                    B_u=B_u,
                    B_b=B_b,
                    track_diagnostics=track_diagnostics,
                )
                div_fd_inc_max = max(div_fd_inc_max, float(s3_info["div_fd_inc_max"]))
            else:
                u3, b3, r3 = u2, b2, r2

        # (S4) Fused 1-FFT-pair P_clean + optional (S2b) Craya-Herring + (S4c) CN (+ optional SGS cusp visc)
        u_next, b_next, delta_e_filt, delta_e_mol, s4_info = self.harness.s4_step(
            u3,
            b3,
            tau=tau_step,
            nu=nu,
            eta=eta,
            ch_angle_fn=ch_angle_fn,
            spec_visc_fn=spec_visc_fn,
            forcing=forcing,
            mu_1=mu_1,
            track_diagnostics=track_diagnostics,
        )
        r_next = r3

        e_bar = self.harness.energy_bar(u_next, b_next)
        e_sgs = self.harness.energy_sgs(r_next)
        e_tot = e_bar + e_sgs

        ledger: Dict[str, Any] = {
            "tau_step": tau_step,
            "E_bar": e_bar,
            "E_sgs": e_sgs,
            "E_tot": e_tot,
            "delta_e_diss": delta_e_diss,
            "delta_e_filt": delta_e_filt,
            "delta_e_mol": delta_e_mol,
            "s1_fallback_count": fb,
            "gamma_rev_mean": gamma_rev_mean,
            "div_fd_inc_max": div_fd_inc_max,
            "div_spec_max": s4_info["div_spec_max"],
            "eq_residual": out_cl.get("eq_residual", 0.0),
        }
        return u_next, b_next, r_next, ledger


__all__ = [
    "SpectralMhdHarness",
    "SafeSqrt",
    "fd_grad",
    "fd_curl",
    "fd_div",
    "spectral_curl",
    "spectral_div",
    "spectral_coulomb_A",
    "project_clean",
    "germano_test_filter",
    "compute_germano_leonard",
    "init_e_sgs_yoshizawa_leonard",
    "craya_herring_basis",
    "stage_s1_ideal_mhd",
    "stage_s2a_skew_rrk2",
    "stage_s3_curl_curl_psd",
    "stage_s4_projection_ch_cn",
    "MetriplecticMhdStepperV2",
]
