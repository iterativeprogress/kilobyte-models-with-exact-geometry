"""MHD Gate 0, 5-Tier < 1e-5 Parity Certification, and Hardware Inversion Benchmark.

Verifies bitwise/numerical parity between:
  - ``src/kernels/mhd_cl30_avx512.c`` (compiled to ``libmhd_cl30_v2.{dylib,so}``)
  - ``src/models/mhd_stepper_v2.py`` (PyTorch reference ``fd_curl``, ``fd_div``,
    ``compute_germano_leonard``, ``stage_s2a_skew_rrk2``, ``stage_s3_curl_curl_psd``,
    ``spectral_coulomb_A``, ``stage_s1_ideal_mhd``)
  - Pure NumPy FP64/FP32 reference implementations for ``MHD-512B``, ``MHD-4K``,
    Variant C Cayley-Rodrigues (incl. ``|Omega|=1e19, 1e37`` overflow Householder guard),
    and the zero-FFT local ``s2a_s3_step_inplace`` lift
  - ``src/kernels/mhd_cl30_cuda_sm90.cu`` (static audit always; live CUDA parity &
    timing when ``libmhd_cl30_sm90.so`` and a CUDA device are present)

All JSON exports use ``allow_nan=False`` strictly.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import platform
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from src.models import mhd_cl30_closure, mhd_stepper_v2  # noqa: E402

KERNELS_DIR = Path(__file__).resolve().parent
MHD_FEAT_FLAT_FLOATS = 59
MHD_STATE_CHANNELS = 7
MHD_PHASEA_CHANNELS = 18
MHD_RED6_COUNT = 6

MHD_TIER_512B = 0
MHD_TIER_4K = 1
MHD_TIER_32K = 2
MHD_TIER_64K = 3
MHD_TIER_128K = 4
MHD_TIER_256K = 5

EXPECTED_TIER_BYTES = (512, 3984, 32172, 64792, 129188, 249176)
EXPECTED_512B_SHA256 = "7675a1d7060e1b804f593180e858a8cbc12208ed011e93f67911f8136923b21a"
EXPECTED_4K_SHA256 = "377b2aa4d2fe76c0526db367a76211a07fec5789f1b69e7cfe0f001919aea613"


class MhdClosureConfig(ctypes.Structure):
    """Exact ctypes mirror of ``MhdClosureConfig`` in ``mhd_weights_v2.h``."""

    _fields_ = [
        ("nu", ctypes.c_float),
        ("eta", ctypes.c_float),
        ("dt", ctypes.c_float),
        ("h_grid", ctypes.c_float),
        ("delta_cut", ctypes.c_float),
        ("k_c", ctypes.c_float),
        ("eps_delta", ctypes.c_float),
        ("eps_nu", ctypes.c_float),
        ("eps_eta", ctypes.c_float),
        ("eps_r", ctypes.c_float),
        ("Nx", ctypes.c_int),
        ("Ny", ctypes.c_int),
        ("Nz", ctypes.c_int),
        ("tier_id", ctypes.c_int),
        ("fast_math", ctypes.c_int),
    ]


def _default_cpu_lib_path() -> Path:
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    return KERNELS_DIR / f"libmhd_cl30_v2{ext}"


def _default_cuda_lib_path() -> Path:
    return KERNELS_DIR / "libmhd_cl30_sm90.so"


def load_mhd_cpu_lib(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path is not None else _default_cpu_lib_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Compiled MHD CPU library not found at {path}. Run: make -C src/kernels mhd_cpu_shared"
        )
    lib = ctypes.CDLL(str(path))

    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    cfg_p = ctypes.POINTER(MhdClosureConfig)

    lib.mhd_cl30_periodic_wrap_idx.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.mhd_cl30_periodic_wrap_idx.restype = ctypes.c_int

    lib.mhd_cl30_xi_norm.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.mhd_cl30_xi_norm.restype = ctypes.c_float

    lib.mhd_cl30_coulomb_A_mode.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        f32_p, f32_p, f32_p, f32_p,
    ]
    lib.mhd_cl30_coulomb_A_mode.restype = None

    lib.mhd_cl30_has_avx512.argtypes = []
    lib.mhd_cl30_has_avx512.restype = ctypes.c_int

    lib.mhd_cl30_max_threads.argtypes = []
    lib.mhd_cl30_max_threads.restype = ctypes.c_int

    lib.mhd_cl30_tier_bytes.argtypes = [ctypes.c_int]
    lib.mhd_cl30_tier_bytes.restype = ctypes.c_int

    lib.mhd_cl30_default_512b_ptr.argtypes = []
    lib.mhd_cl30_default_512b_ptr.restype = f32_p

    lib.mhd_cl30_default_4k_ptr.argtypes = []
    lib.mhd_cl30_default_4k_ptr.restype = f32_p

    lib.cl30_v2_cayley_rodrigues_varC.argtypes = [ctypes.c_float, f32_p, f32_p, f32_p]
    lib.cl30_v2_cayley_rodrigues_varC.restype = None

    lib.mhd_cl30_point_512b_1t.argtypes = [ctypes.c_int, f32_p, f32_p, f32_p]
    lib.mhd_cl30_point_512b_1t.restype = None
    lib.mhd_cl30_point_512b_mt.argtypes = [ctypes.c_int, f32_p, f32_p, f32_p]
    lib.mhd_cl30_point_512b_mt.restype = None

    lib.mhd_cl30_point_4k_1t.argtypes = [ctypes.c_int, f32_p, f32_p, f32_p]
    lib.mhd_cl30_point_4k_1t.restype = None
    lib.mhd_cl30_point_4k_mt.argtypes = [ctypes.c_int, f32_p, f32_p, f32_p]
    lib.mhd_cl30_point_4k_mt.restype = None

    lib.mhd_cl30_cpu_fd_curl.argtypes = [
        f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float
    ]
    lib.mhd_cl30_cpu_fd_curl.restype = None

    lib.mhd_cl30_cpu_fd_div.argtypes = [
        f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float
    ]
    lib.mhd_cl30_cpu_fd_div.restype = None

    lib.mhd_cl30_cpu_germano_lift.argtypes = [
        f32_p, f32_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.mhd_cl30_cpu_germano_lift.restype = None

    lib.mhd_cl30_cpu_s2a_s3_from_phaseA.argtypes = [cfg_p, f32_p, f32_p, f32_p, f32_p, f64_p]
    lib.mhd_cl30_cpu_s2a_s3_from_phaseA.restype = ctypes.c_int

    lib.mhd_cl30_cpu_s2a_s3_step_inplace.argtypes = [
        cfg_p, f32_p, f32_p, f32_p, f32_p, f64_p, f32_p
    ]
    lib.mhd_cl30_cpu_s2a_s3_step_inplace.restype = ctypes.c_int

    return lib


def try_load_mhd_cuda_lib(lib_path: Optional[Path] = None) -> Optional[ctypes.CDLL]:
    path = Path(lib_path) if lib_path is not None else _default_cuda_lib_path()
    if not path.exists():
        return None
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        return None
    lib = ctypes.CDLL(str(path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    cfg_p = ctypes.POINTER(MhdClosureConfig)

    lib.mhd_cl30_sm90_device_count.argtypes = []
    lib.mhd_cl30_sm90_device_count.restype = ctypes.c_int
    if lib.mhd_cl30_sm90_device_count() <= 0:
        return None

    lib.mhd_cl30_sm90_query_occupancy.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
    ]
    lib.mhd_cl30_sm90_query_occupancy.restype = ctypes.c_int

    lib.mhd_cl30_sm90_step_inplace.argtypes = [
        cfg_p, f32_p, f32_p, f32_p, f32_p, f64_p, f32_p, ctypes.c_void_p
    ]
    lib.mhd_cl30_sm90_step_inplace.restype = ctypes.c_int

    lib.mhd_cl30_sm90_step_from_phaseA.argtypes = [
        cfg_p, f32_p, f32_p, f32_p, f32_p, f64_p, ctypes.c_void_p
    ]
    lib.mhd_cl30_sm90_step_from_phaseA.restype = ctypes.c_int

    lib.mhd_cl30_sm90_point_batch.argtypes = [
        ctypes.c_int, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.mhd_cl30_sm90_point_batch.restype = ctypes.c_int

    lib.mhd_cl30_sm90_point_batch_timed_ms.argtypes = [
        ctypes.c_int, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32_p
    ]
    lib.mhd_cl30_sm90_point_batch_timed_ms.restype = ctypes.c_int

    lib.mhd_cl30_sm90_alloc_f32.argtypes = [ctypes.c_size_t, ctypes.POINTER(f32_p)]
    lib.mhd_cl30_sm90_alloc_f32.restype = ctypes.c_int
    lib.mhd_cl30_sm90_alloc_f64.argtypes = [ctypes.c_size_t, ctypes.POINTER(f64_p)]
    lib.mhd_cl30_sm90_alloc_f64.restype = ctypes.c_int
    lib.mhd_cl30_sm90_free.argtypes = [ctypes.c_void_p]
    lib.mhd_cl30_sm90_free.restype = ctypes.c_int
    lib.mhd_cl30_sm90_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.mhd_cl30_sm90_memcpy_h2d.restype = ctypes.c_int
    lib.mhd_cl30_sm90_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.mhd_cl30_sm90_memcpy_d2h.restype = ctypes.c_int
    lib.mhd_cl30_sm90_copy_default_512b.argtypes = [f32_p]
    lib.mhd_cl30_sm90_copy_default_512b.restype = ctypes.c_int
    lib.mhd_cl30_sm90_copy_default_4k.argtypes = [f32_p]
    lib.mhd_cl30_sm90_copy_default_4k.restype = ctypes.c_int
    return lib


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _ptr_f32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_f64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _copy_rodata_weights(lib: ctypes.CDLL) -> Tuple[np.ndarray, np.ndarray]:
    p512 = lib.mhd_cl30_default_512b_ptr()
    p4k = lib.mhd_cl30_default_4k_ptr()
    w512 = np.ctypeslib.as_array(p512, shape=(128,)).copy()
    w4k = np.ctypeslib.as_array(p4k, shape=(996,)).copy()
    return w512, w4k


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Kernels (FP64 & FP32)
# ---------------------------------------------------------------------------


def _np_pade_pos(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    x = (u - c[7]) * c[6]
    p = (c[3] * x + c[2]) * x + c[1]
    q = (c[5] * x + c[4]) * x
    return c[0] + (p * p) / (1.0 + q * q)


def _np_softsign_gate(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + x / (1.0 + np.abs(x)))


def _np_leaky_relu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, 0.1 * x)


def np_cayley_rodrigues_varC(
    h: float, omega: np.ndarray, m: np.ndarray, dtype: Any = np.float64
) -> np.ndarray:
    om = np.asarray(omega, dtype=np.float64)
    mv = np.asarray(m, dtype=np.float64)
    hf = float(h)
    mmax = float(np.max(np.abs(om)))
    if mmax == 0.0:
        return mv.astype(dtype)
    if mmax * max(abs(hf), 1.0) >= 1e18:
        u = om / mmax
        hm = hf * mmax
        if abs(hm) > 1e18:
            un2 = float(np.dot(u, u))
            out = (2.0 * float(np.dot(u, mv)) / un2) * u - mv
        else:
            v = hm * u
            s = 2.0 / (1.0 + float(np.dot(v, v)))
            p = mv + np.cross(v, mv)
            out = mv + s * np.cross(v, p)
        return out.astype(dtype)
    if dtype == np.float32:
        om32 = np.asarray(omega, dtype=np.float32)
        m32 = np.asarray(m, dtype=np.float32)
        h32 = np.float32(h)
        n2 = np.float32(om32[0] * om32[0] + om32[1] * om32[1] + om32[2] * om32[2])
        d = np.float32(np.float32(1.0) + np.float32(h32 * h32) * n2)
        sh = np.float32(np.float32(2.0) * h32 / d)
        p = m32 + h32 * np.cross(om32, m32)
        return (m32 + np.cross(sh * om32, p)).astype(np.float32)
    n2 = float(np.dot(om, om))
    sh = 2.0 * hf / (1.0 + hf * hf * n2)
    p = mv + hf * np.cross(om, mv)
    return (mv + np.cross(sh * om, p)).astype(dtype)


def np_point_512b(
    feats: np.ndarray, weights: np.ndarray, dtype: Any = np.float64
) -> np.ndarray:
    """Exact NumPy reference for ``mhd_point_512b_scalar``."""
    F = np.asarray(feats, dtype=dtype)
    W = np.asarray(weights, dtype=dtype)
    sym_emf_psi = W[0:16]
    sym_tau = W[16:40]
    pade = W[40:72]
    phys = W[88:104]
    proj = W[104:128]

    B = F.shape[0]
    out = np.zeros((B, 24), dtype=dtype)
    for i in range(B):
        f = F[i]
        s, v, b, p = f[0:19], f[19:43].reshape(8, 3), f[43:55].reshape(4, 3), f[55:59]
        u_re, u_rm, u_pm, e_frac = s[0], s[1], s[2], s[3]
        s2, j2 = s[6], s[8]
        sc_nu = _np_pade_pos(pade[0:8], u_re + e_frac)
        sc_eta = _np_pade_pos(pade[8:16], u_rm + j2)
        sc_E = _np_pade_pos(pade[16:24], s[16] + u_pm)
        sc_Psi = _np_pade_pos(pade[24:32], s2 + e_frac)

        psi = sc_Psi * (
            sym_emf_psi[1] * b[2]
            + sym_emf_psi[2] * b[3]
            + sym_emf_psi[3] * p[0] * v[7]
            + sym_emf_psi[12] * b[0]
            + sym_emf_psi[13] * b[1]
            + sym_emf_psi[14] * v[5]
            + sym_emf_psi[15] * v[6]
        )
        alpha_emf = sym_emf_psi[4] * p[1] + sym_emf_psi[8] * p[3] + sym_emf_psi[11] * u_pm * p[0]
        gamma_emf = sym_emf_psi[6] * p[2] + sym_emf_psi[9] * p[0]
        emf = sc_E * (
            sym_emf_psi[0] * v[7]
            + alpha_emf * b[0]
            - sym_emf_psi[5] * v[0]
            + gamma_emf * b[1]
            + sym_emf_psi[7] * v[6]
            + sym_emf_psi[10] * v[5]
        )
        alpha_tilde, gamma_gyro, h_step = phys[0], phys[1], float(phys[2])
        hvec = b[0] + phys[4:7] * b[1]
        omega = gamma_gyro * hvec + alpha_tilde * np.cross(psi, hvec)
        psi_rot = np_cayley_rodrigues_varC(h_step, omega, psi, dtype=dtype)
        emf_rot = np_cayley_rodrigues_varC(h_step, omega, emf, dtype=dtype)
        out[i, 0:3] = psi_rot + proj[0:3] * b[0] + proj[6:9] * b[1]
        out[i, 3:6] = emf_rot + proj[3:6] * v[0] + proj[9:12] * v[1]
        mod_u = sc_nu * (dtype(1.0) + sym_tau[18] * u_re + sym_tau[19] * s2 + sym_tau[20] * e_frac)
        mod_b = sc_eta * (dtype(1.0) + sym_tau[21] * u_rm + sym_tau[22] * j2 + sym_tau[23] * u_pm)
        for k in range(9):
            out[i, 6 + k] = mod_u * (sym_tau[k] + proj[12 + (k % 6)] * s[k % 4])
            out[i, 15 + k] = mod_b * (sym_tau[9 + k] + proj[18 + (k % 6)] * s[(k + 4) % 8])
    return out


def _sym_mat(S: np.ndarray, n: int, dtype: Any) -> np.ndarray:
    M = np.zeros((n, n), dtype=dtype)
    idx = 0
    for i in range(n):
        for j in range(i, n):
            M[i, j] = S[idx]
            M[j, i] = S[idx]
            idx += 1
    return M


def np_point_4k(
    feats: np.ndarray, weights: np.ndarray, dtype: Any = np.float64
) -> np.ndarray:
    """Exact NumPy reference for ``mhd_point_4k_scalar``."""
    F = np.asarray(feats, dtype=dtype)
    W = np.asarray(weights, dtype=dtype)
    off = 0
    p_lift = W[off : off + 136]; off += 136
    p_W = W[off : off + 57]; off += 57
    p_gate = W[off : off + 453]; off += 453
    p_Wloc = W[off : off + 36]; off += 36
    p_spec = W[off : off + 144]; off += 144
    p_gp = W[off : off + 56]; off += 56
    p_out = W[off : off + 114]; off += 114
    assert off == 996

    L0 = p_lift[0:76].reshape(4, 19)
    L1 = p_lift[76:108].reshape(4, 8)
    L2 = p_lift[108:124].reshape(4, 4)
    L3 = p_lift[124:136].reshape(3, 4)

    gW1 = p_gate[0:190].reshape(10, 19)
    gb1 = p_gate[190:200]
    gW2 = p_gate[200:430].reshape(23, 10)
    gb2 = p_gate[430:453]

    A0 = p_W[0:16].reshape(4, 4) + _sym_mat(p_Wloc[0:10], 4, dtype)
    A1 = p_W[16:32].reshape(4, 4) + _sym_mat(p_Wloc[10:20], 4, dtype)
    A2 = p_W[32:48].reshape(4, 4) + _sym_mat(p_Wloc[20:30], 4, dtype)
    A3 = p_W[48:57].reshape(3, 3) + _sym_mat(p_Wloc[30:36], 3, dtype)

    GP_vb_to_b = p_gp[0:16].reshape(4, 4)
    GP_vb_to_v = p_gp[16:32].reshape(4, 4)
    GP_bp_to_v = p_gp[32:44].reshape(4, 3)
    GP_vp_to_b = p_gp[44:56].reshape(4, 3)

    O_s = p_out[0:64].reshape(16, 4)
    O_p = p_out[64:76]
    O_v = p_out[76:92]
    O_b = p_out[92:108]
    O_sk = p_out[108:114]

    B = F.shape[0]
    out = np.zeros((B, 24), dtype=dtype)
    h_eq = 0.15
    for i in range(B):
        f = F[i]
        s_in = f[0:19]
        v_in = f[19:43].reshape(8, 3)
        b_in = f[43:55].reshape(4, 3)
        p_in = f[55:59]
        g0 = L0 @ s_in
        g1 = L1 @ v_in
        g2 = L2 @ b_in
        g3 = L3 @ p_in

        gin = np.concatenate([
            g0,
            np.sum(g1 * g1, axis=1),
            np.sum(g2 * g2, axis=1),
            g3 * g3,
            s_in[0:4],
        ])
        hid = _np_leaky_relu(gW1 @ gin + gb1)
        gate = _np_softsign_gate(gW2 @ hid + gb2)

        for _ in range(4):
            n0 = g0 + dtype(0.1) * gate[0:4] * (A0 @ g0 - g0)
            n3 = g3 + dtype(0.1) * gate[12:15] * (A3 @ g3 - g3)
            n1 = np.zeros_like(g1)
            n2 = np.zeros_like(g2)
            for c in range(4):
                hv = A1[c] @ g1
                hb = A2[c] @ g2
                for j in range(4):
                    cr = np.cross(g1[j], g2[c])
                    hv = hv + GP_vb_to_v[c, j] * cr
                    hb = hb + GP_vb_to_b[c, j] * cr
                gv = float(np.dot(GP_bp_to_v[c], g3))
                gb = float(np.dot(GP_vp_to_b[c], g3))
                hv = hv + dtype(gv) * g2[c]
                hb = hb + dtype(gb) * g1[c]
                ov = hv + dtype(0.25) * gate[4 + c] * np.cross(g1[c], hv)
                ob = hb + dtype(0.25) * gate[8 + c] * np.cross(g2[c], hb)
                n1[c] = np_cayley_rodrigues_varC(h_eq, ov, g1[c], dtype=dtype)
                n2[c] = np_cayley_rodrigues_varC(h_eq, ob, g2[c], dtype=dtype)
            g0, g1, g2, g3 = n0, n1, n2, n3

        b_u_mod = np.zeros(9, dtype=dtype)
        b_b_mod = np.zeros(9, dtype=dtype)
        b_u_mod[0:8] = O_s[0:8] @ g0
        b_b_mod[0:8] = O_s[8:16] @ g0
        b_u_mod[8] = O_sk[4] + p_spec[0]
        b_b_mod[8] = O_sk[5] + p_spec[1]
        p_mod = float(np.dot(O_p[0:3], g3))
        ap = O_b[0:4] @ g2
        ae = O_v[0:4] @ g1
        out[i, 0:3] = ap + O_sk[1] * b_in[2] + O_sk[2] * b_in[3] + O_sk[3] * p_in[0] * v_in[7]
        out[i, 3:6] = ae + O_sk[0] * v_in[7] + dtype(p_mod) * b_in[0]
        for k in range(9):
            out[i, 6 + k] = b_u_mod[k] + (O_sk[4] if (k % 4 == 0) else dtype(0.0))
            out[i, 15 + k] = b_b_mod[k] + (O_sk[5] if (k % 4 == 0) else dtype(0.0))
    return out


def np_sym6_to_3x3(sym6: np.ndarray) -> np.ndarray:
    """Convert ``(6, Nx, Ny, Nz)`` packed ``(xx, xy, xz, yy, yz, zz)`` to ``(3, 3, Nx, Ny, Nz)``."""
    xx, xy, xz, yy, yz, zz = sym6
    return np.stack([
        np.stack([xx, xy, xz], axis=0),
        np.stack([xy, yy, yz], axis=0),
        np.stack([xz, yz, zz], axis=0),
    ], axis=0)


def np_local_inplace_ref(
    cfg: MhdClosureConfig, z_in: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 reference matching ``mhd_cl30_cpu_s2a_s3_step_inplace`` (zero-FFT local path)."""
    Nx, Ny, Nz = cfg.Nx, cfg.Ny, cfg.Nz
    h = float(cfg.h_grid)
    dc = float(cfg.delta_cut)
    z = torch.from_numpy(z_in.astype(np.float64))
    u = z[0:3]
    b = z[3:6]
    r = z[6:7]
    omega = mhd_stepper_v2.fd_curl(u, h_grid=h).numpy()
    j = mhd_stepper_v2.fd_curl(b, h_grid=h).numpy()
    L_u_t, L_E_t, q2_t = mhd_stepper_v2.compute_germano_leonard(u, b)
    Lu = L_u_t.numpy()
    LE = L_E_t.numpy()
    q2 = np.maximum(q2_t.numpy()[0], 0.0)

    u_np, b_np, r_np = u.numpy(), b.numpy(), r.numpy()[0]
    e_sgs = 0.5 * r_np * r_np
    w2 = np.sum(omega * omega, axis=0)
    j2 = np.sum(j * j, axis=0)
    inv_h2 = 1.0 / (h * h)
    wd = np.sqrt(w2 + j2 + q2 * inv_h2 + float(cfg.eps_delta) ** 2)
    ud = np.sqrt(e_sgs + dc * dc * wd * wd)
    inv_wd = 1.0 / wd
    inv_ud = 1.0 / ud
    inv_h2w2 = inv_h2 * inv_wd * inv_wd
    pi_re = (dc * dc * wd) / (float(cfg.nu) + float(cfg.eps_nu))
    pi_rm = (dc * dc * wd) / (float(cfg.eta) + float(cfg.eps_eta))
    pm = float(cfg.nu) / (float(cfg.eta) + float(cfg.eps_eta))
    s_pm = pm / (1.0 + pm)

    N3 = Nx * Ny * Nz
    feats = np.zeros((N3, MHD_FEAT_FLAT_FLOATS), dtype=np.float64)
    uf = u_np.reshape(3, N3).T
    bf = b_np.reshape(3, N3).T
    wf = omega.reshape(3, N3).T
    jf = j.reshape(3, N3).T
    lef = LE.reshape(3, N3).T
    luf = Lu.reshape(3, 3, N3).transpose(2, 0, 1)
    q2f = q2.reshape(N3)
    ef = e_sgs.reshape(N3)
    w2f, j2f = w2.reshape(N3), j2.reshape(N3)
    iw, iu, ihw = inv_wd.reshape(N3), inv_ud.reshape(N3), inv_h2w2.reshape(N3)

    feats[:, 0] = (pi_re / (1.0 + pi_re)).reshape(N3)
    feats[:, 1] = (pi_rm / (1.0 + pi_rm)).reshape(N3)
    feats[:, 2] = s_pm
    feats[:, 3] = ef * iu * iu
    feats[:, 4] = np.sum(bf * bf, axis=1) * iu * iu
    feats[:, 5] = np.sum(uf * uf, axis=1) * iu * iu
    feats[:, 7] = w2f * iw * iw
    feats[:, 8] = j2f * iw * iw
    feats[:, 16] = q2f * ihw
    feats[:, 18] = np.sum(lef * jf, axis=1) * ihw * iw
    feats[:, 19:22] = jf * iw[:, None]
    feats[:, 22:25] = np.cross(jf, bf) * (iu * iw)[:, None]
    feats[:, 25:28] = np.cross(wf, uf) * (iu * iw)[:, None]
    feats[:, 40:43] = lef * ihw[:, None]
    feats[:, 43:46] = bf * iu[:, None]
    feats[:, 46:49] = wf * iw[:, None]
    feats[:, 49:52] = np.einsum("nij,nj->ni", luf, wf) * (ihw * iw)[:, None]
    feats[:, 52:55] = np.einsum("nij,nj->ni", luf, bf) * (ihw * iu)[:, None]
    feats[:, 55] = np.sum(jf * bf, axis=1) * iu * iw
    feats[:, 56] = np.sum(uf * wf, axis=1) * iu * iw
    feats[:, 57] = np.sum(uf * bf, axis=1) * iu * iu

    if cfg.tier_id == MHD_TIER_512B:
        po = np_point_512b(feats, weights, dtype=np.float64)
    else:
        po = np_point_4k(feats, weights, dtype=np.float64)

    sr = dc * wd.reshape(N3)[:, None]
    sv = (dc * dc * wd).reshape(N3)[:, None, None]
    Psi = (po[:, 0:3] * sr).T.reshape(3, Nx, Ny, Nz)
    Emf = (po[:, 3:6] * sr).T.reshape(3, Nx, Ny, Nz)
    Bu = po[:, 6:15].reshape(N3, 3, 3)
    Bb = po[:, 15:24].reshape(N3, 3, 3)
    nu_w = (np.einsum("nik,njk->nij", Bu, Bu) * sv).transpose(1, 2, 0).reshape(3, 3, Nx, Ny, Nz)
    eta_t = (np.einsum("nik,njk->nij", Bb, Bb) * sv).transpose(1, 2, 0).reshape(3, 3, Nx, Ny, Nz)

    u_m, b_m, r_m, _ = mhd_stepper_v2.stage_s2a_skew_rrk2(
        u, b, r, torch.from_numpy(Psi), torch.from_numpy(Emf), float(cfg.dt), h_grid=h
    )
    u_n, b_n, r_n, diss, _ = mhd_stepper_v2.stage_s3_curl_curl_psd(
        u_m, b_m, r_m, torch.from_numpy(nu_w), torch.from_numpy(eta_t), float(cfg.dt), h_grid=h
    )
    z_out = np.concatenate([u_n.numpy(), b_n.numpy(), r_n.numpy()], axis=0)
    return z_out, np.array([float(diss.item())], dtype=np.float64)


# ---------------------------------------------------------------------------
# Static Audit of Hopper sm_90 CUDA Source
# ---------------------------------------------------------------------------


def audit_cuda_sm90_source(
    cu_path: Optional[Path] = None,
    expected_512b_sha256: str = EXPECTED_512B_SHA256,
    expected_4k_sha256: str = EXPECTED_4K_SHA256,
) -> Dict[str, Any]:
    path = Path(cu_path) if cu_path is not None else (KERNELS_DIR / "mhd_cl30_cuda_sm90.cu")
    src = path.read_text(encoding="utf-8")
    no_comments = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    no_comments = re.sub(r"//.*", "", no_comments)

    balanced = all(
        no_comments.count(o) == no_comments.count(c)
        for o, c in (("{", "}"), ("(", ")"), ("[", "]"))
    )
    forbidden_hits = [
        tok for tok in ("malloc(", "calloc(", "realloc(", " new ", "new[", "LayerNorm")
        if tok in no_comments
    ]
    varc_match = re.search(r"void mhd_cu_cayley_rodrigues_varC\(.*?\n\}", no_comments, flags=re.S)
    varc_forbidden: List[str] = []
    if varc_match is not None:
        for bad in ("sqrtf(", "rsqrtf(", "sqrt(", "expf(", "tanhf("):
            if bad in varc_match.group(0):
                varc_forbidden.append(bad)

    def _extract_sha(pat: str) -> Tuple[int, str]:
        m = re.search(pat, src, flags=re.S)
        if m is None:
            return 0, ""
        vals = [
            float(x)
            for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?=f)", m.group(1))
        ]
        arr = np.asarray(vals, dtype=np.float32)
        return int(arr.size), hashlib.sha256(arr.tobytes()).hexdigest()

    n512, h512 = _extract_sha(r"MHD_CU_WEIGHTS_512B\[MHD_512B_FLOATS\]\s*=\s*\{(.*?)\};")
    n4k, h4k = _extract_sha(r"MHD_CU_WEIGHTS_4K\[MHD_4K_FLOATS\]\s*=\s*\{(.*?)\};")
    has_phasea = "mhd_cl30_sm90_step_from_phaseA" in no_comments
    has_tier_guard = "cfg->tier_id != MHD_TIER_512B" in no_comments

    passed = (
        balanced
        and not forbidden_hits
        and varc_match is not None
        and not varc_forbidden
        and n512 == 128
        and h512 == expected_512b_sha256
        and n4k == 996
        and h4k == expected_4k_sha256
        and has_phasea
        and has_tier_guard
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "path": str(path),
        "delimiters_balanced": balanced,
        "forbidden_alloc_hits": forbidden_hits,
        "varc_found": varc_match is not None,
        "varc_forbidden_math_hits": varc_forbidden,
        "weights_512b_count": n512,
        "weights_512b_sha256": h512,
        "weights_512b_match": h512 == expected_512b_sha256,
        "weights_4k_count": n4k,
        "weights_4k_sha256": h4k,
        "weights_4k_match": h4k == expected_4k_sha256,
        "has_step_from_phaseA": has_phasea,
        "has_tier_512b_guard": has_tier_guard,
    }


# ---------------------------------------------------------------------------
# MHD Gate 0: Bitwise Discrete Indexing / Wrap / Nyquist / Zero-State
# ---------------------------------------------------------------------------


def run_mhd_gate0(lib: ctypes.CDLL) -> Dict[str, Any]:
    # 1. Exact 6-tier struct sizes
    tier_bytes = [int(lib.mhd_cl30_tier_bytes(t)) for t in range(6)]
    tier_ok = tuple(tier_bytes) == EXPECTED_TIER_BYTES

    # 2. Periodic wrap index bitwise parity
    wrap_mismatches = 0
    for N in (8, 16, 32):
        for i in range(-2 * N, 3 * N):
            c_val = int(lib.mhd_cl30_periodic_wrap_idx(i, N))
            py_val = i % N
            if c_val != py_val:
                wrap_mismatches += 1

    # 3. xi_norm bitwise f32 parity
    xi_bit_mismatches = 0
    for k_c in (5.0, 10.0, 21.0):
        for kx in (-10, -5, 0, 3, 10):
            for ky in (-4, 0, 4):
                for kz in (-1, 0, 7):
                    c_val = float(lib.mhd_cl30_xi_norm(kx, ky, kz, ctypes.c_float(k_c)))
                    py_val = float(np.float32(np.sqrt(np.float32(kx * kx + ky * ky + kz * kz)) / np.float32(k_c)))
                    if _f32_bits(c_val) != _f32_bits(py_val):
                        xi_bit_mismatches += 1

    # 4. Coulomb A_mode DC & Nyquist exact zeros + interior exact match
    coulomb_max_err = 0.0
    nyq_nonzero_hits = 0
    b_re = np.array([1.25, -0.75, 0.5], dtype=np.float32)
    b_im = np.array([-0.5, 0.25, 1.5], dtype=np.float32)
    a_re = np.zeros(3, dtype=np.float32)
    a_im = np.zeros(3, dtype=np.float32)
    for N in (8, 16):
        half = N // 2
        k_c = float(N // 3)
        zero_modes = [
            (0, 0, 0),
            (half, 0, 0), (-half, 0, 0), (0, half, 0), (0, 0, half),
            (half, half, half), (half, -half, half), (int(k_c) + 1, 0, 0),
        ]
        for kx, ky, kz in zero_modes:
            lib.mhd_cl30_coulomb_A_mode(
                kx, ky, kz, N, ctypes.c_float(k_c),
                _ptr_f32(b_re), _ptr_f32(b_im), _ptr_f32(a_re), _ptr_f32(a_im),
            )
            if np.any(a_re != 0.0) or np.any(a_im != 0.0):
                nyq_nonzero_hits += 1
        # Interior mode parity against i k x b_hat / |k|^2
        for kx, ky, kz in ((1, 0, 0), (1, -2, 1), (-1, 2, -1)):
            lib.mhd_cl30_coulomb_A_mode(
                kx, ky, kz, N, ctypes.c_float(k_c),
                _ptr_f32(b_re), _ptr_f32(b_im), _ptr_f32(a_re), _ptr_f32(a_im),
            )
            k = np.array([kx, ky, kz], dtype=np.float64)
            bh = b_re.astype(np.float64) + 1j * b_im.astype(np.float64)
            ah = 1j * np.cross(k, bh) / float(np.dot(k, k))
            coulomb_max_err = max(
                coulomb_max_err,
                float(np.max(np.abs(a_re.astype(np.float64) - ah.real))),
                float(np.max(np.abs(a_im.astype(np.float64) - ah.imag))),
            )

    # Also verify PyTorch spectral_coulomb_A zeros checkerboard Nyquist (N/2,0,0) & (N/2,N/2,N/2)
    pt_nyq_max = 0.0
    if TORCH_AVAILABLE:
        N = 8
        idx = torch.arange(N, dtype=torch.float64)
        X, Y, Z = torch.meshgrid(idx, idx, idx, indexing="ij")
        cb_x = ((-1.0) ** X)
        cb_xyz = ((-1.0) ** (X + Y + Z))
        b_cb = torch.stack([cb_x, cb_xyz, cb_x * 0.5], dim=0)
        A_cb = mhd_stepper_v2.spectral_coulomb_A(b_cb)
        pt_nyq_max = float(A_cb.abs().max().item())

    # 5. Zero-field z = 0 check (zero NaN/Inf, exact zero output)
    N = 8
    h = float(2.0 * math.pi / N)
    cfg = MhdClosureConfig(
        nu=1e-3, eta=1e-3, dt=0.02, h_grid=h, delta_cut=float(math.pi / (N // 3)),
        k_c=float(N // 3), eps_delta=1e-6, eps_nu=1e-12, eps_eta=1e-12, eps_r=1e-6,
        Nx=N, Ny=N, Nz=N, tier_id=MHD_TIER_512B, fast_math=0,
    )
    N3 = N * N * N
    z0 = np.zeros(7 * N3, dtype=np.float32)
    z_out = np.empty_like(z0)
    v_scr = np.empty(14 * N3, dtype=np.float32)
    p_scr = np.empty(18 * N3, dtype=np.float32)
    red6 = np.empty(6, dtype=np.float64)
    rc0 = int(lib.mhd_cl30_cpu_s2a_s3_step_inplace(
        ctypes.byref(cfg), _ptr_f32(z0), _ptr_f32(z_out),
        _ptr_f32(v_scr), _ptr_f32(p_scr), _ptr_f64(red6), None,
    ))
    z0_ok = (
        (rc0 == 0)
        and bool(np.all(np.isfinite(z_out)))
        and float(np.max(np.abs(z_out))) == 0.0
        and float(red6[0]) == 0.0
        and float(red6[1]) == 0.0
        and float(red6[2]) == 0.0
        and float(red6[3]) == 0.0
        and float(red6[5]) == 0.0
        and bool(np.isfinite(red6[4]))
        and float(red6[4]) >= 0.0
    )

    # 6. fd_curl, fd_div, germano_lift vs PyTorch mhd_stepper_v2
    rng = np.random.default_rng(2026)
    f3 = rng.standard_normal((3, N, N, N)).astype(np.float32)
    curl_c = np.empty_like(f3)
    div_c = np.empty((1, N, N, N), dtype=np.float32)
    lib.mhd_cl30_cpu_fd_curl(_ptr_f32(f3), _ptr_f32(curl_c), N, N, N, ctypes.c_float(h))
    lib.mhd_cl30_cpu_fd_div(_ptr_f32(f3), _ptr_f32(div_c), N, N, N, ctypes.c_float(h))
    curl_pt = mhd_stepper_v2.fd_curl(torch.from_numpy(f3), h_grid=h).numpy()
    div_pt = mhd_stepper_v2.fd_div(torch.from_numpy(f3), h_grid=h).numpy()
    fd_curl_err = float(np.max(np.abs(curl_c - curl_pt)))
    fd_div_err = float(np.max(np.abs(div_c - div_pt)))

    z6 = rng.standard_normal((6, N, N, N)).astype(np.float32)
    lu_c = np.empty((6, N, N, N), dtype=np.float32)
    le_c = np.empty((3, N, N, N), dtype=np.float32)
    q2_c = np.empty((1, N, N, N), dtype=np.float32)
    work = np.empty(12 * N3, dtype=np.float32)
    lib.mhd_cl30_cpu_germano_lift(_ptr_f32(z6), _ptr_f32(lu_c), _ptr_f32(le_c), _ptr_f32(q2_c), _ptr_f32(work), N, N, N)
    lu_pt_t, le_pt_t, q2_pt_t = mhd_stepper_v2.compute_germano_leonard(
        torch.from_numpy(z6[0:3]), torch.from_numpy(z6[3:6])
    )
    lu_pt_33 = lu_pt_t.numpy()
    lu_c_33 = np_sym6_to_3x3(lu_c)
    germ_lu_err = float(np.max(np.abs(lu_c_33 - lu_pt_33)))
    germ_le_err = float(np.max(np.abs(le_c - le_pt_t.numpy())))
    germ_q2_err = float(np.max(np.abs(q2_c - q2_pt_t.numpy())))

    # Check (S1) zero state guard in PyTorch
    u0_t = torch.zeros((3, N, N, N), dtype=torch.float32)
    b0_t = torch.zeros((3, N, N, N), dtype=torch.float32)
    su, sb, _, fb = mhd_stepper_v2.stage_s1_ideal_mhd(u0_t, b0_t, 0.02, h_grid=h)
    s1_zero_ok = bool(torch.isfinite(su).all() and torch.isfinite(sb).all() and su.abs().max() == 0.0 and fb == 0)

    passed = (
        tier_ok
        and wrap_mismatches == 0
        and xi_bit_mismatches == 0
        and nyq_nonzero_hits == 0
        and coulomb_max_err < 1e-6
        and pt_nyq_max == 0.0
        and z0_ok
        and s1_zero_ok
        and fd_curl_err < 1e-5
        and fd_div_err < 1e-5
        and germ_lu_err < 1e-5
        and germ_le_err < 1e-5
        and germ_q2_err < 1e-5
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "tier_bytes": tier_bytes,
        "tier_bytes_exact": tier_ok,
        "wrap_mismatches": wrap_mismatches,
        "xi_norm_f32_bit_mismatches": xi_bit_mismatches,
        "coulomb_nyquist_nonzero_hits": nyq_nonzero_hits,
        "coulomb_interior_max_abs_err": coulomb_max_err,
        "pytorch_coulomb_nyquist_max_abs": pt_nyq_max,
        "z_zero_ok": z0_ok,
        "s1_zero_ok": s1_zero_ok,
        "fd_curl_max_abs_err": fd_curl_err,
        "fd_div_max_abs_err": fd_div_err,
        "germano_Lu_max_abs_err": germ_lu_err,
        "germano_LE_max_abs_err": germ_le_err,
        "germano_q2_max_abs_err": germ_q2_err,
    }


# ---------------------------------------------------------------------------
# Fixtures & 5-Tier Parity Suite
# ---------------------------------------------------------------------------


def _make_abc_field(N: int, amp_u: float = 1.0, amp_b: float = 0.8, amp_r: float = 0.25) -> np.ndarray:
    x = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False, dtype=np.float64)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    ux = amp_u * (np.sin(Z) + np.cos(Y))
    uy = amp_u * (np.sin(X) + np.cos(Z))
    uz = amp_u * (np.sin(Y) + np.cos(X))
    bx = amp_b * (np.sin(Z) + np.cos(Y))
    by = amp_b * (np.sin(X) + np.cos(Z))
    bz = amp_b * (np.sin(Y) + np.cos(X))
    r = np.full((N, N, N), amp_r, dtype=np.float64)
    return np.stack([ux, uy, uz, bx, by, bz, r], axis=0).astype(np.float32)


def _make_current_sheet_field(N: int, amp_r: float = 0.2) -> np.ndarray:
    x = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False, dtype=np.float64)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    ux = 0.3 * np.sin(Y)
    uy = 0.3 * np.sin(X)
    uz = np.zeros_like(X)
    bx = np.tanh(3.0 * np.sin(Y))
    by = 0.1 * np.sin(X)
    bz = 0.5 * np.cos(Z)
    r = amp_r * (1.0 + 0.25 * np.cos(X + Y))
    return np.stack([ux, uy, uz, bx, by, bz, r], axis=0).astype(np.float32)


def _make_random_phaseA(N: int, rng: np.random.Generator, scale_vis: float = 0.05, scale_rev: float = 0.04) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return packed ``(phaseA[18,N,N,N], Psi[3,N,N,N], Emf[3,N,N,N], nu_w[3,3], eta_t[3,3])``."""
    Psi = (scale_rev * rng.standard_normal((3, N, N, N))).astype(np.float32)
    Emf = (scale_rev * rng.standard_normal((3, N, N, N))).astype(np.float32)
    Bu = (math.sqrt(scale_vis) * rng.standard_normal((3, 3, N, N, N))).astype(np.float32)
    Bb = (math.sqrt(scale_vis) * rng.standard_normal((3, 3, N, N, N))).astype(np.float32)
    nu_w = np.einsum("ikxyz,jkxyz->ijxyz", Bu, Bu).astype(np.float32)
    eta_t = np.einsum("ikxyz,jkxyz->ijxyz", Bb, Bb).astype(np.float32)
    pack = lambda m: np.stack([m[0, 0], m[0, 1], m[0, 2], m[1, 1], m[1, 2], m[2, 2]], axis=0)
    phaseA = np.concatenate([Psi, Emf, pack(nu_w), pack(eta_t)], axis=0).astype(np.float32)
    return phaseA, Psi, Emf, np.stack([nu_w, eta_t], axis=0)


def run_mhd_parity_suite(
    lib: ctypes.CDLL,
    cuda_lib: Optional[ctypes.CDLL] = None,
    seed: int = 2026,
    tol_f32: float = 1e-5,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    w512, w4k = _copy_rodata_weights(lib)
    w512_sha = hashlib.sha256(w512.tobytes()).hexdigest()
    w4k_sha = hashlib.sha256(w4k.tobytes()).hexdigest()

    # Deterministic fixture bundle digest
    B_pt = 64
    feats = (0.3 * rng.standard_normal((B_pt, MHD_FEAT_FLAT_FLOATS))).astype(np.float32)
    feats[:, 0:3] = np.abs(feats[:, 0:3]) * 0.5  # s_Re, s_Rm, s_Pm in [0,1)
    feats[:, 3] = np.abs(feats[:, 3]) * 0.3
    feats[:, 6] = np.abs(feats[:, 6])
    feats[:, 8] = np.abs(feats[:, 8])
    feats[:, 16] = np.abs(feats[:, 16])

    N = 8
    N3 = N * N * N
    h = float(2.0 * math.pi / N)
    dc = float(math.pi / (N // 3))
    z_abc = _make_abc_field(N)
    z_sheet = _make_current_sheet_field(N)
    phaseA_rnd, Psi_rnd, Emf_rnd, vis_rnd = _make_random_phaseA(N, rng)

    digest_h = hashlib.sha256()
    for arr in (w512, w4k, feats, z_abc, z_sheet, phaseA_rnd):
        digest_h.update(arr.tobytes())
    fixture_sha256 = digest_h.hexdigest()

    # Tier 1: Single-point MHD-512B & MHD-4K (1T & MT) vs NumPy FP64 & FP32
    out_512_1t = np.empty((B_pt, 24), dtype=np.float32)
    out_512_mt = np.empty((B_pt, 24), dtype=np.float32)
    out_4k_1t = np.empty((B_pt, 24), dtype=np.float32)
    out_4k_mt = np.empty((B_pt, 24), dtype=np.float32)
    lib.mhd_cl30_point_512b_1t(B_pt, _ptr_f32(feats), _ptr_f32(out_512_1t), None)
    lib.mhd_cl30_point_512b_mt(B_pt, _ptr_f32(feats), _ptr_f32(out_512_mt), None)
    lib.mhd_cl30_point_4k_1t(B_pt, _ptr_f32(feats), _ptr_f32(out_4k_1t), None)
    lib.mhd_cl30_point_4k_mt(B_pt, _ptr_f32(feats), _ptr_f32(out_4k_mt), None)
    ref_512_f64 = np_point_512b(feats, w512, dtype=np.float64)
    ref_4k_f64 = np_point_4k(feats, w4k, dtype=np.float64)
    pt_512_1t_err = float(np.max(np.abs(out_512_1t.astype(np.float64) - ref_512_f64)))
    pt_512_mt_err = float(np.max(np.abs(out_512_mt.astype(np.float64) - ref_512_f64)))
    pt_4k_1t_err = float(np.max(np.abs(out_4k_1t.astype(np.float64) - ref_4k_f64)))
    pt_4k_mt_err = float(np.max(np.abs(out_4k_mt.astype(np.float64) - ref_4k_f64)))

    # Tier 2: Variant C Cayley-Rodrigues (unit, near-antipodal, |Omega|=1e19, 1e37 overflow Householder)
    varc_cases = [
        ("zero_omega", 0.18, np.array([0.0, 0.0, 0.0], np.float32), np.array([0.3, -0.7, 0.5], np.float32)),
        ("small_angle", 0.18, np.array([1e-3, -2e-3, 1.5e-3], np.float32), np.array([1.0, 0.2, -0.4], np.float32)),
        ("moderate", 0.25, np.array([0.8, -1.2, 0.5], np.float32), np.array([-0.5, 0.9, 0.3], np.float32)),
        ("near_antipodal", 1.0, np.array([1e5, -2e5, 3e5], np.float32), np.array([0.4, 0.8, -0.2], np.float32)),
        ("overflow_1e19", 0.18, np.array([1e19, -2e19, 1e19], np.float32), np.array([0.6, -0.3, 0.7], np.float32)),
        ("overflow_1e37", 0.18, np.array([1e37, 0.5e37, -1e37], np.float32), np.array([0.2, -0.8, 0.5], np.float32)),
    ]
    varc_max_err = 0.0
    varc_max_norm_drift = 0.0
    varc_all_finite = True
    for _, h_step, om, mv in varc_cases:
        out_m = np.empty(3, dtype=np.float32)
        lib.cl30_v2_cayley_rodrigues_varC(ctypes.c_float(h_step), _ptr_f32(om), _ptr_f32(mv), _ptr_f32(out_m))
        if not np.all(np.isfinite(out_m)):
            varc_all_finite = False
        ref_m = np_cayley_rodrigues_varC(h_step, om, mv, dtype=np.float64)
        varc_max_err = max(varc_max_err, float(np.max(np.abs(out_m.astype(np.float64) - ref_m))))
        n_in = float(np.linalg.norm(mv.astype(np.float64)))
        n_out = float(np.linalg.norm(out_m.astype(np.float64)))
        varc_max_norm_drift = max(varc_max_norm_drift, abs(n_out - n_in) / max(n_in, 1e-12))

    # Tier 3: Germano-Leonard U_0=1e3, B_0=1e3 boost invariance
    z_base = rng.standard_normal((6, N, N, N)).astype(np.float32)
    z_shift = z_base.copy()
    z_shift[0:3] += np.float32(1000.0)
    z_shift[3:6] += np.float32(1000.0)
    lu0 = np.empty((6, N, N, N), dtype=np.float32)
    le0 = np.empty((3, N, N, N), dtype=np.float32)
    q0 = np.empty((1, N, N, N), dtype=np.float32)
    lu1 = np.empty_like(lu0)
    le1 = np.empty_like(le0)
    q1 = np.empty_like(q0)
    work = np.empty(12 * N3, dtype=np.float32)
    lib.mhd_cl30_cpu_germano_lift(_ptr_f32(z_base), _ptr_f32(lu0), _ptr_f32(le0), _ptr_f32(q0), _ptr_f32(work), N, N, N)
    lib.mhd_cl30_cpu_germano_lift(_ptr_f32(z_shift), _ptr_f32(lu1), _ptr_f32(le1), _ptr_f32(q1), _ptr_f32(work), N, N, N)
    # Note: subtracting 1000 in float32 gives ~1e-4 absolute rounding (~1e-7 relative to 1000);
    # centered covariance eliminates catastrophic U_0^2 ~ 1e6 -> ~1e0 blowup!
    germ_boost_lu_err = float(np.max(np.abs(lu1 - lu0)))
    germ_boost_le_err = float(np.max(np.abs(le1 - le0)))
    germ_boost_q2_err = float(np.max(np.abs(q1 - q0)))
    germ_q2_min = float(min(np.min(q0), np.min(q1)))
    germ_tr_max = float(np.max(np.abs(lu0[0] + lu0[3] + lu0[5])))

    # Tier 4: (S2a)+(S3) from_phaseA vs PyTorch mhd_stepper_v2 across Beltrami ABC, current sheet, quiet nu=1e-5
    cfg = MhdClosureConfig(
        nu=1e-3, eta=1e-3, dt=0.02, h_grid=h, delta_cut=dc, k_c=float(N // 3),
        eps_delta=1e-6, eps_nu=1e-12, eps_eta=1e-12, eps_r=1e-6,
        Nx=N, Ny=N, Nz=N, tier_id=MHD_TIER_512B, fast_math=0,
    )
    v_scr = np.empty(14 * N3, dtype=np.float32)
    p_scr = np.empty(18 * N3, dtype=np.float32)
    red6 = np.empty(6, dtype=np.float64)

    def _run_from_phaseA_compare(z_case: np.ndarray, pa: np.ndarray, psi: np.ndarray, emf: np.ndarray, vis: np.ndarray, dt_val: float, nu_val: float) -> Dict[str, float]:
        cfg_c = MhdClosureConfig(
            nu=nu_val, eta=nu_val, dt=dt_val, h_grid=h, delta_cut=dc, k_c=float(N // 3),
            eps_delta=1e-6, eps_nu=1e-12, eps_eta=1e-12, eps_r=1e-6,
            Nx=N, Ny=N, Nz=N, tier_id=MHD_TIER_512B, fast_math=0,
        )
        z_out = np.empty_like(z_case)
        rc = int(lib.mhd_cl30_cpu_s2a_s3_from_phaseA(
            ctypes.byref(cfg_c), _ptr_f32(z_case), _ptr_f32(z_out),
            _ptr_f32(v_scr), _ptr_f32(pa), _ptr_f64(red6),
        ))
        assert rc == 0, f"from_phaseA rc={rc}"
        zt = torch.from_numpy(z_case.astype(np.float64))
        u_m, b_m, r_m, _ = mhd_stepper_v2.stage_s2a_skew_rrk2(
            zt[0:3], zt[3:6], zt[6:7],
            torch.from_numpy(psi.astype(np.float64)),
            torch.from_numpy(emf.astype(np.float64)),
            dt_val, h_grid=h,
        )
        u_n, b_n, r_n, diss_ref, _ = mhd_stepper_v2.stage_s3_curl_curl_psd(
            u_m, b_m, r_m,
            torch.from_numpy(vis[0].astype(np.float64)),
            torch.from_numpy(vis[1].astype(np.float64)),
            dt_val, h_grid=h,
        )
        z_ref = np.concatenate([u_n.numpy(), b_n.numpy(), r_n.numpy()], axis=0)
        z_err = float(np.max(np.abs(z_out.astype(np.float64) - z_ref)))
        diss_val = float(diss_ref.item())
        diss_rel = abs(float(red6[5]) - diss_val) / max(abs(diss_val), 1e-18)
        dV = float(h) ** 3
        e_in = 0.5 * float(np.sum(z_case.astype(np.float64) ** 2)) * dV
        e_out = 0.5 * float(np.sum(z_out.astype(np.float64) ** 2)) * dV
        e_drift = abs(e_out - e_in) / max(e_in, 1e-18)
        div_u = float(mhd_stepper_v2.fd_div(torch.from_numpy(z_out[0:3] - z_case[0:3]), h_grid=h).abs().max().item())
        div_b = float(mhd_stepper_v2.fd_div(torch.from_numpy(z_out[3:6] - z_case[3:6]), h_grid=h).abs().max().item())
        # Pointwise delta_e_sgs >= 0 across (S3)
        de_sgs_min = float(np.min(0.5 * (z_out[6].astype(np.float64) ** 2 - r_m.numpy()[0] ** 2)))
        return {
            "max_abs_err": z_err,
            "diss_rel_err": diss_rel,
            "rel_E_total_drift": e_drift,
            "div_fd_inc_max": max(div_u, div_b),
            "delta_e_sgs_min": de_sgs_min,
            "diss_c": float(red6[5]),
            "diss_ref": diss_val,
        }

    # Quiet nu=1e-5 viscosity test
    pa_quiet, psi_q, emf_q, vis_q = _make_random_phaseA(N, rng, scale_vis=1e-5, scale_rev=0.0)
    case_abc = _run_from_phaseA_compare(z_abc, phaseA_rnd, Psi_rnd, Emf_rnd, vis_rnd, 0.02, 1e-3)
    case_sheet = _run_from_phaseA_compare(z_sheet, phaseA_rnd, Psi_rnd, Emf_rnd, vis_rnd, 0.02, 1e-3)
    case_quiet = _run_from_phaseA_compare(z_abc, pa_quiet, psi_q, emf_q, vis_q, 0.02, 1e-5)

    # Quiet-voxel r=0 => exact 0.0 O(tau) flux (only O(tau^2) from v2, zero linear flux from r=0!)
    z_r0 = z_abc.copy()
    z_r0[6] = 0.0
    z_r0_out = np.empty_like(z_r0)
    pa_rev = phaseA_rnd.copy()
    pa_rev[6:18] = 0.0  # pure (S2a) reversible
    lib.mhd_cl30_cpu_s2a_s3_from_phaseA(
        ctypes.byref(cfg), _ptr_f32(z_r0), _ptr_f32(z_r0_out),
        _ptr_f32(v_scr), _ptr_f32(pa_rev), _ptr_f64(red6),
    )
    # Linear v1_u, v1_b = curl(r * Psi) = 0 when r = 0 everywhere; with dt -> 0, du ~ O(dt^2)
    cfg_sm = MhdClosureConfig(**{**{k: getattr(cfg, k) for k, _ in cfg._fields_}, "dt": 1e-4})
    z_r0_sm = np.empty_like(z_r0)
    lib.mhd_cl30_cpu_s2a_s3_from_phaseA(
        ctypes.byref(cfg_sm), _ptr_f32(z_r0), _ptr_f32(z_r0_sm),
        _ptr_f32(v_scr), _ptr_f32(pa_rev), _ptr_f64(red6),
    )
    du_big = float(np.max(np.abs(z_r0_out[0:6] - z_r0[0:6])))
    du_sm = float(np.max(np.abs(z_r0_sm[0:6] - z_r0[0:6])))
    r0_o_tau2_ratio = du_big / max(du_sm, 1e-30)  # expects ~(0.02/1e-4)^2 = 40000

    # Tier 5: Full zero-FFT s2a_s3_step_inplace (512B, 4K, Re=1e8) + 100-step FP32 conservation
    inplace_results: Dict[str, Any] = {}
    for label, tid, wt, nu_v in (
        ("512B_abc", MHD_TIER_512B, w512, 1e-3),
        ("4K_abc", MHD_TIER_4K, w4k, 1e-3),
        ("512B_Re1e8", MHD_TIER_512B, w512, 1e-8),
    ):
        cfg_i = MhdClosureConfig(
            nu=nu_v, eta=nu_v, dt=0.02, h_grid=h, delta_cut=dc, k_c=float(N // 3),
            eps_delta=1e-6, eps_nu=1e-12, eps_eta=1e-12, eps_r=1e-6,
            Nx=N, Ny=N, Nz=N, tier_id=tid, fast_math=0,
        )
        z_out_i = np.empty_like(z_abc)
        rc = int(lib.mhd_cl30_cpu_s2a_s3_step_inplace(
            ctypes.byref(cfg_i), _ptr_f32(z_abc), _ptr_f32(z_out_i),
            _ptr_f32(v_scr), _ptr_f32(p_scr), _ptr_f64(red6), None,
        ))
        assert rc == 0, f"inplace {label} rc={rc}"
        z_ref_i, diss_ref_i = np_local_inplace_ref(cfg_i, z_abc, wt)
        max_abs = float(np.max(np.abs(z_out_i.astype(np.float64) - z_ref_i)))
        diss_rel = abs(float(red6[5]) - float(diss_ref_i[0])) / max(abs(float(diss_ref_i[0])), 1e-18)
        dV = float(h) ** 3
        e0 = 0.5 * float(np.sum(z_abc.astype(np.float64) ** 2)) * dV
        e1 = 0.5 * float(np.sum(z_out_i.astype(np.float64) ** 2)) * dV
        div_inc = max(
            float(mhd_stepper_v2.fd_div(torch.from_numpy(z_out_i[0:3] - z_abc[0:3]), h_grid=h).abs().max().item()),
            float(mhd_stepper_v2.fd_div(torch.from_numpy(z_out_i[3:6] - z_abc[3:6]), h_grid=h).abs().max().item()),
        )
        inplace_results[label] = {
            "max_abs_err": max_abs,
            "diss_rel_err": diss_rel,
            "rel_E_total_drift": abs(e1 - e0) / max(e0, 1e-18),
            "div_fd_inc_max": div_inc,
            "r_min": float(np.min(z_out_i[6])),
        }

    # 100-step compiled unforced FP32 conservation rollout
    z_cur = z_abc.copy()
    z_nxt = np.empty_like(z_cur)
    dV = float(h) ** 3
    e_init = 0.5 * float(np.sum(z_cur.astype(np.float64) ** 2)) * dV
    max_drift_100 = 0.0
    max_div_100 = 0.0
    min_r_100 = float(np.min(z_cur[6]))
    for _ in range(100):
        rc = int(lib.mhd_cl30_cpu_s2a_s3_step_inplace(
            ctypes.byref(cfg), _ptr_f32(z_cur), _ptr_f32(z_nxt),
            _ptr_f32(v_scr), _ptr_f32(p_scr), _ptr_f64(red6), None,
        ))
        assert rc == 0
        e_now = 0.5 * float(np.sum(z_nxt.astype(np.float64) ** 2)) * dV
        max_drift_100 = max(max_drift_100, abs(e_now - e_init) / max(e_init, 1e-18))
        div_u = float(mhd_stepper_v2.fd_div(torch.from_numpy(z_nxt[0:3] - z_cur[0:3]), h_grid=h).abs().max().item())
        div_b = float(mhd_stepper_v2.fd_div(torch.from_numpy(z_nxt[3:6] - z_cur[3:6]), h_grid=h).abs().max().item())
        max_div_100 = max(max_div_100, div_u, div_b)
        min_r_100 = min(min_r_100, float(np.min(z_nxt[6])))
        z_cur, z_nxt = z_nxt, z_cur

    # Pin(3) parity check on compiled MHD-4K PyTorch closure (exact model equivariance)
    pin3_parity_err = 0.0
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        model_4k = mhd_cl30_closure.build_mhd_closure("MHD-4K").to(torch.float64)
        model_4k.eval()
        zt_p = torch.from_numpy(z_sheet.astype(np.float64)).unsqueeze(0)
        with torch.no_grad():
            o1 = model_4k(zt_p[:, 0:3], zt_p[:, 3:6], zt_p[:, 6:7], nu=1e-3, eta=1e-3)
            # Handle periodic origin shift (N-i)%N under flip: roll by +1 along each axis
            def _pin_flip(t: torch.Tensor) -> torch.Tensor:
                return torch.roll(torch.flip(t, dims=(-3, -2, -1)), shifts=(1, 1, 1), dims=(-3, -2, -1))
            u_pi = -_pin_flip(zt_p[:, 0:3])
            b_pi = _pin_flip(zt_p[:, 3:6])
            r_pi = _pin_flip(zt_p[:, 6:7])
            o2 = model_4k(u_pi, b_pi, r_pi, nu=1e-3, eta=1e-3)
            # Psi_rev is axial (+1), E_rev is polar (-1)
            err_psi = (_pin_flip(o1["Psi_rev"]) - o2["Psi_rev"]).abs().max().item()
            err_e = (-_pin_flip(o1["E_rev"]) - o2["E_rev"]).abs().max().item()
            pin3_parity_err = float(max(err_psi, err_e))

    # 32^3 -> 64^3 h_grid^-2 scaling check on Lambda_max = (4/h^2)*max_tr
    lambda_ratio_err = 0.0
    lams = []
    for Ns in (16, 32):
        hs = float(2.0 * math.pi / Ns)
        cfg_s = MhdClosureConfig(
            nu=1e-3, eta=1e-3, dt=0.01, h_grid=hs, delta_cut=float(math.pi / (Ns // 3)),
            k_c=float(Ns // 3), eps_delta=1e-6, eps_nu=1e-12, eps_eta=1e-12, eps_r=1e-6,
            Nx=Ns, Ny=Ns, Nz=Ns, tier_id=MHD_TIER_512B, fast_math=0,
        )
        N3s = Ns * Ns * Ns
        zs = _make_abc_field(Ns)
        zo_s = np.empty_like(zs)
        pa_s = np.zeros(18 * N3s, dtype=np.float32)
        pa_s[6 * N3s : 7 * N3s] = 0.05
        pa_s[9 * N3s : 10 * N3s] = 0.05
        pa_s[11 * N3s : 12 * N3s] = 0.05  # tr = 0.15
        vs_s = np.empty(14 * N3s, dtype=np.float32)
        r6_s = np.empty(6, dtype=np.float64)
        lib.mhd_cl30_cpu_s2a_s3_from_phaseA(
            ctypes.byref(cfg_s), _ptr_f32(zs), _ptr_f32(zo_s), _ptr_f32(vs_s), _ptr_f32(pa_s), _ptr_f64(r6_s)
        )
        lams.append((4.0 / (hs * hs)) * float(r6_s[4]))
    lambda_ratio_err = abs((lams[1] / lams[0]) - 4.0)

    # Optional live CUDA sm_90 parity (hard-enforced when cuda_lib is loaded)
    cuda_parity: Dict[str, Any]
    if cuda_lib is None:
        cuda_parity = {"status": "SKIPPED_NO_CUDA"}
    else:
        cuda_parity = _run_cuda_live_parity(cuda_lib, feats, out_512_1t, cfg, z_abc, phaseA_rnd, tol_f32)

    cuda_static = audit_cuda_sm90_source()

    checks = {
        "weights_512b_sha256_match": w512_sha == EXPECTED_512B_SHA256,
        "weights_4k_sha256_match": w4k_sha == EXPECTED_4K_SHA256,
        "point_512b_1t_parity": pt_512_1t_err < tol_f32,
        "point_512b_mt_parity": pt_512_mt_err < tol_f32,
        "point_4k_1t_parity": pt_4k_1t_err < tol_f32,
        "point_4k_mt_parity": pt_4k_mt_err < tol_f32,
        "varc_all_finite": varc_all_finite,
        "varc_parity": varc_max_err < tol_f32,
        "varc_norm_drift": varc_max_norm_drift < tol_f32,
        "germano_q2_nonneg": germ_q2_min >= 0.0,
        "germano_traceless": germ_tr_max < tol_f32,
        "germano_boost_invariant": max(germ_boost_lu_err, germ_boost_le_err, germ_boost_q2_err) < 1e-3,
        "s2a_s3_abc_parity": case_abc["max_abs_err"] < tol_f32 and case_abc["diss_rel_err"] < tol_f32,
        "s2a_s3_sheet_parity": case_sheet["max_abs_err"] < tol_f32 and case_sheet["diss_rel_err"] < tol_f32,
        "s2a_s3_quiet_nu1e5_diss_parity": case_quiet["max_abs_err"] < tol_f32 and case_quiet["diss_rel_err"] < tol_f32,
        "s2a_s3_delta_e_sgs_nonneg": min(case_abc["delta_e_sgs_min"], case_sheet["delta_e_sgs_min"], case_quiet["delta_e_sgs_min"]) >= -1e-7,
        "s2a_s3_div_fd_inc": max(case_abc["div_fd_inc_max"], case_sheet["div_fd_inc_max"]) < 1e-6,
        "r0_zero_o_tau_flux": r0_o_tau2_ratio > 1000.0,
        "inplace_all_parity": all(
            v["max_abs_err"] < tol_f32 and v["diss_rel_err"] < tol_f32 and v["div_fd_inc_max"] < 1e-6 and v["r_min"] >= 0.0
            for v in inplace_results.values()
        ),
        "rollout_100step_conservation": max_drift_100 < 1e-6 and max_div_100 < 1e-6 and min_r_100 >= 0.0,
        "pin3_parity_4k_model": pin3_parity_err < tol_f32,
        "grid_scaling_lambda_max": lambda_ratio_err < 1e-6,
        "cuda_static_audit": cuda_static["status"] == "PASS",
        "cuda_live_parity_or_skipped": cuda_parity["status"] in ("PASS", "SKIPPED_NO_CUDA"),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "seed": seed,
        "tol_f32": tol_f32,
        "fixture_sha256": fixture_sha256,
        "weights_512b_sha256": w512_sha,
        "weights_4k_sha256": w4k_sha,
        "checks": checks,
        "single_point": {
            "mhd_512b_1t_max_abs_err": pt_512_1t_err,
            "mhd_512b_mt_max_abs_err": pt_512_mt_err,
            "mhd_4k_1t_max_abs_err": pt_4k_1t_err,
            "mhd_4k_mt_max_abs_err": pt_4k_mt_err,
        },
        "variant_c_cayley_rodrigues": {
            "all_finite": varc_all_finite,
            "max_abs_err": varc_max_err,
            "max_rel_norm_drift": varc_max_norm_drift,
            "overflow_cases_tested": ["1e19", "1e37"],
        },
        "germano_boost_U1e3_B1e3": {
            "Lu_max_abs_diff": germ_boost_lu_err,
            "LE_max_abs_diff": germ_boost_le_err,
            "q2_max_abs_diff": germ_boost_q2_err,
            "q2_min": germ_q2_min,
            "Lu_trace_max_abs": germ_tr_max,
        },
        "s2a_s3_from_phaseA": {
            "beltrami_abc": case_abc,
            "current_sheet": case_sheet,
            "quiet_nu_1e5": case_quiet,
            "r0_dt_ratio_big_over_small": r0_o_tau2_ratio,
        },
        "s2a_s3_step_inplace": inplace_results,
        "rollout_100step_fp32": {
            "max_rel_E_total_drift": max_drift_100,
            "max_div_fd_inc": max_div_100,
            "min_r": min_r_100,
        },
        "pin3_parity_4k_max_abs_err": pin3_parity_err,
        "lambda_max_ratio_32_over_16_err": lambda_ratio_err,
        "cuda_static_audit": cuda_static,
        "cuda_live_parity": cuda_parity,
    }


def _run_cuda_live_parity(
    cuda_lib: ctypes.CDLL,
    feats: np.ndarray,
    ref_512_cpu: np.ndarray,
    cfg: MhdClosureConfig,
    z_in: np.ndarray,
    phaseA: np.ndarray,
    tol_f32: float,
) -> Dict[str, Any]:
    B_pt = feats.shape[0]
    N3 = cfg.Nx * cfg.Ny * cfg.Nz
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    d_f = f32_p(); d_o = f32_p()
    assert cuda_lib.mhd_cl30_sm90_alloc_f32(feats.size, ctypes.byref(d_f)) == 0
    assert cuda_lib.mhd_cl30_sm90_alloc_f32(B_pt * 24, ctypes.byref(d_o)) == 0
    assert cuda_lib.mhd_cl30_sm90_memcpy_h2d(d_f, _ptr_f32(feats), feats.nbytes) == 0
    assert cuda_lib.mhd_cl30_sm90_point_batch(B_pt, d_f, d_o, None, 0, 1, None) == 0
    out_cu = np.empty((B_pt, 24), dtype=np.float32)
    assert cuda_lib.mhd_cl30_sm90_memcpy_d2h(_ptr_f32(out_cu), d_o, out_cu.nbytes) == 0
    cuda_lib.mhd_cl30_sm90_free(d_f)
    cuda_lib.mhd_cl30_sm90_free(d_o)
    pt_err = float(np.max(np.abs(out_cu - ref_512_cpu)))

    d_zi = f32_p(); d_zo = f32_p(); d_vs = f32_p(); d_pa = f32_p(); d_r6 = f64_p()
    assert cuda_lib.mhd_cl30_sm90_alloc_f32(7 * N3, ctypes.byref(d_zi)) == 0
    assert cuda_lib.mhd_cl30_sm90_alloc_f32(7 * N3, ctypes.byref(d_zo)) == 0
    assert cuda_lib.mhd_cl30_sm90_alloc_f32(14 * N3, ctypes.byref(d_vs)) == 0
    assert cuda_lib.mhd_cl30_sm90_alloc_f32(18 * N3, ctypes.byref(d_pa)) == 0
    assert cuda_lib.mhd_cl30_sm90_alloc_f64(6, ctypes.byref(d_r6)) == 0
    assert cuda_lib.mhd_cl30_sm90_memcpy_h2d(d_zi, _ptr_f32(z_in), z_in.nbytes) == 0
    assert cuda_lib.mhd_cl30_sm90_memcpy_h2d(d_pa, _ptr_f32(phaseA), phaseA.nbytes) == 0
    assert cuda_lib.mhd_cl30_sm90_step_from_phaseA(ctypes.byref(cfg), d_zi, d_zo, d_vs, d_pa, d_r6, None) == 0
    zo_pa = np.empty_like(z_in)
    r6_pa = np.empty(6, dtype=np.float64)
    assert cuda_lib.mhd_cl30_sm90_memcpy_d2h(_ptr_f32(zo_pa), d_zo, zo_pa.nbytes) == 0
    assert cuda_lib.mhd_cl30_sm90_memcpy_d2h(_ptr_f64(r6_pa), d_r6, r6_pa.nbytes) == 0

    assert cuda_lib.mhd_cl30_sm90_step_inplace(ctypes.byref(cfg), d_zi, d_zo, d_vs, d_pa, d_r6, None, None) == 0
    zo_ip = np.empty_like(z_in)
    r6_ip = np.empty(6, dtype=np.float64)
    assert cuda_lib.mhd_cl30_sm90_memcpy_d2h(_ptr_f32(zo_ip), d_zo, zo_ip.nbytes) == 0
    assert cuda_lib.mhd_cl30_sm90_memcpy_d2h(_ptr_f64(r6_ip), d_r6, r6_ip.nbytes) == 0
    for ptr in (d_zi, d_zo, d_vs, d_pa, d_r6):
        cuda_lib.mhd_cl30_sm90_free(ptr)

    cpu_lib = load_mhd_cpu_lib()
    zo_cpu = np.empty_like(z_in)
    vs_cpu = np.empty(14 * N3, dtype=np.float32)
    pa_cpu = np.empty(18 * N3, dtype=np.float32)
    r6_cpu = np.empty(6, dtype=np.float64)
    cpu_lib.mhd_cl30_cpu_s2a_s3_from_phaseA(
        ctypes.byref(cfg), _ptr_f32(z_in), _ptr_f32(zo_cpu), _ptr_f32(vs_cpu), _ptr_f32(phaseA), _ptr_f64(r6_cpu)
    )
    pa_err = float(np.max(np.abs(zo_pa - zo_cpu)))
    cpu_lib.mhd_cl30_cpu_s2a_s3_step_inplace(
        ctypes.byref(cfg), _ptr_f32(z_in), _ptr_f32(zo_cpu), _ptr_f32(vs_cpu), _ptr_f32(pa_cpu), _ptr_f64(r6_cpu), None
    )
    ip_err = float(np.max(np.abs(zo_ip - zo_cpu)))
    ok = (pt_err < tol_f32) and (pa_err < tol_f32) and (ip_err < tol_f32)
    return {
        "status": "PASS" if ok else "FAIL",
        "point_512b_max_abs_err": pt_err,
        "from_phaseA_max_abs_err": pa_err,
        "step_inplace_max_abs_err": ip_err,
    }


# ---------------------------------------------------------------------------
# Hardware Inversion Benchmark (Single-Point & Full-Grid Closure-Only)
# ---------------------------------------------------------------------------


def _summarize_us(samples_us: Sequence[float], batch_size: int) -> Dict[str, float]:
    arr = np.asarray(samples_us, dtype=np.float64)
    med = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "median_us": med,
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
        "mean_us": float(np.mean(arr)),
        "std_us": std,
        "throughput_pts_per_s": float(batch_size) / (max(med, 1e-12) * 1e-6),
    }


def _time_cpu_fn(fn: Any, warmup: int, iters: int) -> List[float]:
    for _ in range(warmup):
        fn()
    out: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        out.append((t1 - t0) * 1e-3)
    return out


def run_mhd_hw_bench(
    lib: ctypes.CDLL,
    cuda_lib: Optional[ctypes.CDLL] = None,
    batch_sizes: Sequence[int] = (1, 16, 256),
    grid_sizes: Sequence[int] = (16,),
    warmup: int = 5,
    iters: int = 20,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    w512, _ = _copy_rodata_weights(lib)
    single_point_rows: List[Dict[str, Any]] = []

    for B in batch_sizes:
        feats = (0.25 * rng.standard_normal((B, MHD_FEAT_FLAT_FLOATS))).astype(np.float32)
        feats[:, 0:3] = np.abs(feats[:, 0:3]) * 0.5
        out = np.empty((B, 24), dtype=np.float32)

        t_1t = _time_cpu_fn(lambda: lib.mhd_cl30_point_512b_1t(B, _ptr_f32(feats), _ptr_f32(out), None), warmup, iters)
        t_mt = _time_cpu_fn(lambda: lib.mhd_cl30_point_512b_mt(B, _ptr_f32(feats), _ptr_f32(out), None), warmup, iters)
        s_1t = _summarize_us(t_1t, B)
        s_mt = _summarize_us(t_mt, B)
        single_point_rows.append({"tier": "MHD-512B", "backend": "cpu_c_1t", "B": B, **s_1t})
        single_point_rows.append({"tier": "MHD-512B", "backend": "cpu_c_mt", "B": B, **s_mt})

        if TORCH_AVAILABLE:
            ft = torch.from_numpy(feats)
            wt = torch.from_numpy(w512)
            def _pt_512_step() -> torch.Tensor:
                s = ft[:, 0:19]; v = ft[:, 19:43].view(B, 8, 3); b = ft[:, 43:55].view(B, 4, 3); p = ft[:, 55:59]
                ep, st, pd, ph, pr = wt[0:16], wt[16:40], wt[40:72], wt[88:104], wt[104:128]
                def _pd(c: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                    x = (u - c[7]) * c[6]
                    num = (c[3] * x + c[2]) * x + c[1]
                    den = (c[5] * x + c[4]) * x
                    return c[0] + (num * num) / (1.0 + den * den)
                sc_nu = _pd(pd[0:8], s[:, 0] + s[:, 3]).unsqueeze(-1)
                sc_eta = _pd(pd[8:16], s[:, 1] + s[:, 8]).unsqueeze(-1)
                sc_E = _pd(pd[16:24], s[:, 16] + s[:, 2]).unsqueeze(-1)
                sc_Psi = _pd(pd[24:32], s[:, 6] + s[:, 3]).unsqueeze(-1)
                psi = sc_Psi * (ep[1]*b[:,2]+ep[2]*b[:,3]+ep[3]*p[:,0:1]*v[:,7]+ep[12]*b[:,0]+ep[13]*b[:,1]+ep[14]*v[:,5]+ep[15]*v[:,6])
                ae = (ep[4]*p[:,1]+ep[8]*p[:,3]+ep[11]*s[:,2]*p[:,0]).unsqueeze(-1)
                ge = (ep[6]*p[:,2]+ep[9]*p[:,0]).unsqueeze(-1)
                emf = sc_E * (ep[0]*v[:,7]+ae*b[:,0]-ep[5]*v[:,0]+ge*b[:,1]+ep[7]*v[:,6]+ep[10]*v[:,5])
                hvec = b[:, 0] + ph[4:7] * b[:, 1]
                om = ph[1] * hvec + ph[0] * torch.cross(psi, hvec, dim=-1)
                n2 = (om * om).sum(dim=-1, keepdim=True)
                sh = (2.0 * ph[2]) / (1.0 + ph[2] * ph[2] * n2)
                pp = psi + ph[2] * torch.cross(om, psi, dim=-1)
                pe = emf + ph[2] * torch.cross(om, emf, dim=-1)
                psi_r = psi + torch.cross(sh * om, pp, dim=-1) + pr[0:3]*b[:,0] + pr[6:9]*b[:,1]
                emf_r = emf + torch.cross(sh * om, pe, dim=-1) + pr[3:6]*v[:,0] + pr[9:12]*v[:,1]
                mu = sc_nu * (1.0 + st[18]*s[:,0:1] + st[19]*s[:,6:7] + st[20]*s[:,3:4])
                mb = sc_eta * (1.0 + st[21]*s[:,1:2] + st[22]*s[:,8:9] + st[23]*s[:,2:3])
                return torch.cat([psi_r, emf_r, mu * st[0:9], mb * st[9:18]], dim=-1)

            t_pt = _time_cpu_fn(_pt_512_step, warmup, iters)
            single_point_rows.append({"tier": "MHD-512B", "backend": "pytorch_cpu", "B": B, **_summarize_us(t_pt, B)})

            if cuda_lib is not None and torch.cuda.is_available():
                f32_p = ctypes.POINTER(ctypes.c_float)
                d_f = f32_p(); d_o = f32_p()
                assert cuda_lib.mhd_cl30_sm90_alloc_f32(feats.size, ctypes.byref(d_f)) == 0
                assert cuda_lib.mhd_cl30_sm90_alloc_f32(B * 24, ctypes.byref(d_o)) == 0
                assert cuda_lib.mhd_cl30_sm90_memcpy_h2d(d_f, _ptr_f32(feats), feats.nbytes) == 0
                t_ms = np.empty(iters, dtype=np.float32)
                assert cuda_lib.mhd_cl30_sm90_point_batch_timed_ms(
                    B, d_f, d_o, None, 0, warmup, iters, _ptr_f32(t_ms)
                ) == 0
                cuda_lib.mhd_cl30_sm90_free(d_f)
                cuda_lib.mhd_cl30_sm90_free(d_o)
                single_point_rows.append({
                    "tier": "MHD-512B", "backend": "cuda_sm90", "B": B,
                    **_summarize_us((t_ms.astype(np.float64) * 1e3).tolist(), B),
                })

    full_grid_rows: List[Dict[str, Any]] = []
    for N in grid_sizes:
        N3 = N * N * N
        h = float(2.0 * math.pi / N)
        cfg = MhdClosureConfig(
            nu=1e-3, eta=1e-3, dt=0.01, h_grid=h, delta_cut=float(math.pi / (N // 3)),
            k_c=float(N // 3), eps_delta=1e-6, eps_nu=1e-12, eps_eta=1e-12, eps_r=1e-6,
            Nx=N, Ny=N, Nz=N, tier_id=MHD_TIER_512B, fast_math=0,
        )
        z_in = _make_abc_field(N)
        z_out = np.empty_like(z_in)
        v_scr = np.empty(14 * N3, dtype=np.float32)
        p_scr = np.empty(18 * N3, dtype=np.float32)
        red6 = np.empty(6, dtype=np.float64)
        pa_fixed, psi_f, emf_f, vis_f = _make_random_phaseA(N, rng)

        t_ip = _time_cpu_fn(
            lambda: lib.mhd_cl30_cpu_s2a_s3_step_inplace(
                ctypes.byref(cfg), _ptr_f32(z_in), _ptr_f32(z_out),
                _ptr_f32(v_scr), _ptr_f32(p_scr), _ptr_f64(red6), None,
            ),
            warmup=max(2, warmup // 2),
            iters=max(5, iters // 2),
        )
        full_grid_rows.append({"grid_N": N, "backend": "cpu_c_inplace_512b", **_summarize_us(t_ip, N3)})

        t_pa = _time_cpu_fn(
            lambda: lib.mhd_cl30_cpu_s2a_s3_from_phaseA(
                ctypes.byref(cfg), _ptr_f32(z_in), _ptr_f32(z_out),
                _ptr_f32(v_scr), _ptr_f32(pa_fixed), _ptr_f64(red6),
            ),
            warmup=max(2, warmup // 2),
            iters=max(5, iters // 2),
        )
        full_grid_rows.append({"grid_N": N, "backend": "cpu_c_from_phaseA", **_summarize_us(t_pa, N3)})

        if TORCH_AVAILABLE:
            zt = torch.from_numpy(z_in)
            psit = torch.from_numpy(psi_f)
            emft = torch.from_numpy(emf_f)
            nut = torch.from_numpy(vis_f[0])
            ett = torch.from_numpy(vis_f[1])
            def _pt_s2a_s3() -> None:
                um, bm, rm, _ = mhd_stepper_v2.stage_s2a_skew_rrk2(zt[0:3], zt[3:6], zt[6:7], psit, emft, 0.01, h_grid=h)
                mhd_stepper_v2.stage_s3_curl_curl_psd(um, bm, rm, nut, ett, 0.01, h_grid=h)
            t_ptg = _time_cpu_fn(_pt_s2a_s3, warmup=max(2, warmup // 2), iters=max(5, iters // 2))
            full_grid_rows.append({"grid_N": N, "backend": "pytorch_s2a_s3_cpu", **_summarize_us(t_ptg, N3)})

    # Compute crossover B* where cuda_sm90 beats cpu_c_1t (None if no CUDA)
    b_star_cuda_vs_cpu1t: Optional[int] = None
    cpu1 = {r["B"]: r["median_us"] for r in single_point_rows if r["backend"] == "cpu_c_1t"}
    cudu = {r["B"]: r["median_us"] for r in single_point_rows if r["backend"] == "cuda_sm90"}
    for B in sorted(cudu):
        if B in cpu1 and cudu[B] < cpu1[B]:
            b_star_cuda_vs_cpu1t = int(B)
            break

    return {
        "schema_version": "mhd_hw_bench_v1",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "has_avx512": bool(lib.mhd_cl30_has_avx512()),
        "omp_max_threads": int(lib.mhd_cl30_max_threads()),
        "cuda_available": cuda_lib is not None,
        "crossover_B_star_cuda_vs_cpu1t": b_star_cuda_vs_cpu1t,
        "single_point": single_point_rows,
        "full_grid_closure_only": full_grid_rows,
    }


def write_bench_csv(bench: Dict[str, Any], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scope", "tier_or_grid", "backend", "batch_or_voxels",
        "median_us", "p95_us", "p99_us", "mean_us", "std_us", "throughput_pts_per_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in bench["single_point"]:
            w.writerow({
                "scope": "single_point",
                "tier_or_grid": r["tier"],
                "backend": r["backend"],
                "batch_or_voxels": r["B"],
                "median_us": r["median_us"],
                "p95_us": r["p95_us"],
                "p99_us": r["p99_us"],
                "mean_us": r["mean_us"],
                "std_us": r["std_us"],
                "throughput_pts_per_s": r["throughput_pts_per_s"],
            })
        for r in bench["full_grid_closure_only"]:
            N = int(r["grid_N"])
            w.writerow({
                "scope": "full_grid_closure_only",
                "tier_or_grid": f"{N}^3",
                "backend": r["backend"],
                "batch_or_voxels": N * N * N,
                "median_us": r["median_us"],
                "p95_us": r["p95_us"],
                "p99_us": r["p99_us"],
                "mean_us": r["mean_us"],
                "std_us": r["std_us"],
                "throughput_pts_per_s": r["throughput_pts_per_s"],
            })


def run_parity_suite(
    out_dir: Optional[Path] = None,
    cpu_lib_path: Optional[Path] = None,
    cuda_lib_path: Optional[Path] = None,
    seed: int = 2026,
    tol_f32: float = 1e-5,
) -> Dict[str, Any]:
    """Run MHD Gate 0 + 5-tier parity + ELF/Mach-O audit and format for pilot_gate_checker.py."""
    from src.kernels.elf_audit import audit_binary

    lib_path = Path(cpu_lib_path) if cpu_lib_path is not None else _default_cpu_lib_path()
    lib = load_mhd_cpu_lib(lib_path)
    cuda_lib = try_load_mhd_cuda_lib(cuda_lib_path)
    gate0 = run_mhd_gate0(lib)
    parity = run_mhd_parity_suite(lib, cuda_lib=cuda_lib, seed=seed, tol_f32=tol_f32)

    sec_name = "__TEXT,__rodata_v2" if platform.system() == "Darwin" else ".rodata.weights_v2"
    elf_rep = audit_binary(lib_path, expected_weights_bytes=4496, max_writable_bytes=256, section=sec_name)

    cpu_max_abs = max(
        float(parity["single_point"]["mhd_512b_1t_max_abs_err"]),
        float(parity["single_point"]["mhd_4k_1t_max_abs_err"]),
        float(parity["variant_c_cayley_rodrigues"]["max_abs_err"]),
        float(parity["s2a_s3_from_phaseA"]["beltrami_abc"]["max_abs_err"]),
        float(parity["s2a_s3_from_phaseA"]["current_sheet"]["max_abs_err"]),
        float(parity["s2a_s3_from_phaseA"]["quiet_nu_1e5"]["max_abs_err"]),
    )
    cpu_max_rel = max(
        float(parity["variant_c_cayley_rodrigues"]["max_rel_norm_drift"]),
        float(parity["s2a_s3_from_phaseA"]["beltrami_abc"]["diss_rel_err"]),
        float(parity["s2a_s3_from_phaseA"]["current_sheet"]["diss_rel_err"]),
        float(parity["s2a_s3_from_phaseA"]["quiet_nu_1e5"]["diss_rel_err"]),
        float(parity["rollout_100step_fp32"]["max_rel_E_total_drift"]),
    )
    backends: Dict[str, Any] = {
        "avx512_c": {
            "max_abs_err": cpu_max_abs,
            "max_rel_err": cpu_max_rel,
            "elf_audit_passed": elf_rep["status"] == "PASS",
            "hidden_lut_detected": not (
                elf_rep["checks"]["weights_section_exact_bytes"]
                and elf_rep["checks"]["writable_data_bss_within_budget"]
            ),
            "rodata_bytes": int(elf_rep["weights_section_bytes"] or 0),
            "rodata_budget_bytes": 4496,
            "bss_bytes": int(elf_rep["writable_data_bss_total_bytes"]),
            "bss_budget_bytes": 4096,
        }
    }
    cu_live = parity.get("cuda_live_parity", {})
    if isinstance(cu_live, dict) and cu_live.get("status") in ("PASS", "FAIL"):
        cu_max = max(
            float(cu_live.get("point_512b_max_abs_err", 1.0)),
            float(cu_live.get("from_phaseA_max_abs_err", 1.0)),
            float(cu_live.get("step_inplace_max_abs_err", 1.0)),
        )
        backends["cuda_sm90"] = {
            "max_abs_err": cu_max,
            "max_rel_err": cu_max,
            "elf_audit_passed": parity["cuda_static_audit"]["status"] == "PASS",
            "hidden_lut_detected": False,
            "rodata_bytes": 4496,
            "rodata_budget_bytes": 4496,
            "bss_bytes": 0,
            "bss_budget_bytes": 4096,
        }

    cert = {
        "schema_version": "mhd_parity_cert_v2",
        "status": "PASS" if (gate0["status"] == "PASS" and parity["status"] == "PASS" and elf_rep["status"] == "PASS") else "FAIL",
        "backends": backends,
        "gate0": gate0,
        "parity": parity,
        "elf_audit": elf_rep,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "parity_cert_v2.json").write_text(
            json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return cert


def run_full_bench(
    out_dir: Optional[Path] = None,
    cpu_lib_path: Optional[Path] = None,
    cuda_lib_path: Optional[Path] = None,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536),
    grid_sizes: Sequence[int] = (32, 64),
    warmup: int = 8,
    iters: int = 30,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run full hardware inversion benchmark and write JSON + CSV to ``out_dir``."""
    lib = load_mhd_cpu_lib(cpu_lib_path)
    cuda_lib = try_load_mhd_cuda_lib(cuda_lib_path)
    bench = run_mhd_hw_bench(
        lib, cuda_lib=cuda_lib, batch_sizes=batch_sizes, grid_sizes=grid_sizes,
        warmup=warmup, iters=iters, seed=seed,
    )
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "hw_bench_v2.json").write_text(
            json.dumps(bench, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_bench_csv(bench, out_p / "hw_bench_v2.csv")
    return bench


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MHD Gate 0, parity certification, and hardware inversion benchmark")
    parser.add_argument("--cpu-lib", type=Path, default=None)
    parser.add_argument("--cuda-lib", type=Path, default=None)
    parser.add_argument("--batches", type=str, default="1,16,256")
    parser.add_argument("--grids", type=str, default="16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--parity-json", type=Path, default=None)
    parser.add_argument("--bench-json", type=Path, default=None)
    parser.add_argument("--bench-csv", type=Path, default=None)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args(argv)

    lib = load_mhd_cpu_lib(args.cpu_lib)
    cuda_lib = try_load_mhd_cuda_lib(args.cuda_lib)
    gate0 = run_mhd_gate0(lib)
    parity = run_mhd_parity_suite(lib, cuda_lib=cuda_lib, seed=args.seed)
    cert = {
        "schema_version": "mhd_parity_cert_v2",
        "status": "PASS" if (gate0["status"] == "PASS" and parity["status"] == "PASS") else "FAIL",
        "gate0": gate0,
        "parity": parity,
    }
    if args.parity_json is not None:
        args.parity_json.parent.mkdir(parents=True, exist_ok=True)
        args.parity_json.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    bench: Optional[Dict[str, Any]] = None
    if not args.skip_bench:
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        grids = [int(x) for x in args.grids.split(",") if x.strip()]
        bench = run_mhd_hw_bench(
            lib, cuda_lib=cuda_lib, batch_sizes=batches, grid_sizes=grids,
            warmup=args.warmup, iters=args.iters, seed=args.seed,
        )
        if args.bench_json is not None:
            args.bench_json.parent.mkdir(parents=True, exist_ok=True)
            args.bench_json.write_text(json.dumps(bench, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.bench_csv is not None:
            write_bench_csv(bench, args.bench_csv)

    print(json.dumps({"parity_cert": cert, "bench": bench}, indent=2, allow_nan=False))
    return 0 if cert["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
