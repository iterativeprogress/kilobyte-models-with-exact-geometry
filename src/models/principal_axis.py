"""Principal-Axis X-Ray & Analytical Compiler API (domain-agnostic core).

Provides:
1. SVD principal-axis alignment (canonical sign-stabilized) for operator
   matrices and HOSVD factor alignment for Clifford coupling tensors.
2. Real Schur block-diagonalization (``schur_block_decompose``) via
   ``scipy.linalg.schur`` extracting exact ``1x1`` real and ``2x2`` conjugate
   rotation blocks, with orthogonality and reconstruction verification.
3. Symmetry-irrep basis alignment hooks (``orthogonal_align`` for commuting
   symmetry operators / group generators and orthogonal/SO(d) Procrustes).
4. Pure-NumPy float64 factorized-GMM MDL bits & Gaussian Total Correlation.
5. Shaw Theorem 2 rotation-cliff diagnostic (``shaw_rotation_cliff_diagnostic``)
   comparing sparsity, MDL bits, Total Correlation, and coordinate-L1 ISTA
   convergence across native, ``SO(d)``-rotated, and Principal-Axis bases.
6. Compact deterministic parameter export to strict ``allow_nan=False`` JSON
   and ELF/Mach-O ``.rodata``-tagged C99 header structs
   (``export_rodata_header``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import linalg as sp_linalg

    HAS_SCIPY = True
except ImportError:  # pragma: no cover
    sp_linalg = None  # type: ignore[assignment]
    HAS_SCIPY = False

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_f64_np(arr: Any) -> np.ndarray:
    if HAS_TORCH and isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
    return np.asarray(arr, dtype=np.float64).copy()


def _validate_finite_tree(obj: Any, path: str = "$") -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float at {path}: {val!r}")
        return val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _validate_finite_tree(obj.tolist(), path)
    if isinstance(obj, Mapping):
        return {str(k): _validate_finite_tree(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_validate_finite_tree(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if HAS_TORCH and isinstance(obj, torch.Tensor):
        return _validate_finite_tree(_to_f64_np(obj), path)
    raise TypeError(f"Unsupported type for strict JSON export at {path}: {type(obj).__name__}")


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    data = text.encode("utf-8")
    with open(tmp_path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return hashlib.sha256(data).hexdigest()


def _sanitize_c_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned:
        cleaned = "param"
    if cleaned[0].isdigit():
        cleaned = "_" + cleaned
    return cleaned


def _format_c_float(val: float, dtype: str) -> str:
    if not math.isfinite(val):
        raise ValueError(f"Cannot export non-finite value {val!r} to C header")
    if dtype == "float":
        s = f"{float(np.float32(val)):.9g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s + "f"
    if dtype == "double":
        s = f"{float(val):.17g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s
    raise ValueError(f"Unsupported C dtype '{dtype}'; expected 'float' or 'double'")


# ---------------------------------------------------------------------------
# 1. Random SO(d) Helper & SVD / HOSVD Principal-Axis Alignment
# ---------------------------------------------------------------------------


def sample_haar_so(d: int, seed: int = 0) -> np.ndarray:
    """Deterministically sample a Haar-uniform proper rotation ``Q in SO(d)``."""
    if d < 1:
        raise ValueError(f"d must be >= 1, got {d}")
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    diag_r = np.diag(r)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def verify_so_d_rotation(Q: Any, tol: float = 1e-10) -> Dict[str, Any]:
    """Verify orthogonality ``Q^T Q = I`` and proper determinant ``det(Q) = +1``."""
    q = _to_f64_np(Q)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {q.shape}")
    d = q.shape[0]
    orth_err = float(np.max(np.abs(q.T @ q - np.eye(d, dtype=np.float64))))
    det = float(np.linalg.det(q))
    det_err = abs(det - 1.0)
    return {
        "passed": bool(orth_err <= tol and det_err <= tol),
        "orth_err": orth_err,
        "det": det,
        "det_err": det_err,
    }


def _stabilize_svd_signs(u: np.ndarray, vh: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Make the largest-magnitude entry of each column of ``U`` positive."""
    u_out = u.copy()
    vh_out = vh.copy()
    k = min(u_out.shape[1], vh_out.shape[0])
    for i in range(k):
        pivot = int(np.argmax(np.abs(u_out[:, i])))
        if u_out[pivot, i] < 0.0:
            u_out[:, i] = -u_out[:, i]
            vh_out[i, :] = -vh_out[i, :]
    return u_out, vh_out


def principal_svd_align(
    matrix: Any,
    rank_tol: float = 1e-10,
) -> Dict[str, Any]:
    """Compute sign-stabilized SVD principal-axis alignment for a 2D operator matrix."""
    m = _to_f64_np(matrix)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {m.shape}")
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    u, vh = _stabilize_svd_signs(u, vh)
    s_max = float(s[0]) if s.size > 0 else 0.0
    eff_rank = int(np.sum(s > rank_tol * max(1.0, s_max)))
    s_sq = s * s
    s_sq_sum = float(np.sum(s_sq))
    if s_sq_sum > 0.0:
        energy_cum = np.cumsum(s_sq) / s_sq_sum
        p_norm = s_sq / s_sq_sum
        part_ratio = float(1.0 / max(np.sum(p_norm * p_norm), 1e-30))
    else:
        energy_cum = np.zeros_like(s)
        part_ratio = 0.0

    diag_core = np.zeros_like(m)
    k = int(s.size)
    diag_core[:k, :k] = np.diag(s)
    rec = (u * s[None, :]) @ vh
    rec_err = float(np.max(np.abs(m - rec)))
    fro_err = float(np.linalg.norm(m - rec) / max(1.0, float(np.linalg.norm(m))))

    return {
        "U": u,
        "s": s,
        "Vh": vh,
        "diag_core": diag_core,
        "effective_rank": eff_rank,
        "participation_ratio": part_ratio,
        "cumulative_energy": energy_cum,
        "max_abs_rec_err": rec_err,
        "rel_fro_rec_err": fro_err,
    }


def _unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    moved = np.moveaxis(tensor, mode, 0)
    return moved.reshape(tensor.shape[mode], -1)


def _mode_product(tensor: np.ndarray, mat: np.ndarray, mode: int) -> np.ndarray:
    moved = np.moveaxis(tensor, mode, 0)
    orig_rest = moved.shape[1:]
    res = mat @ moved.reshape(moved.shape[0], -1)
    return np.moveaxis(res.reshape(mat.shape[0], *orig_rest), 0, mode)


def align_clifford_coupling_tensor(
    tensor: Any,
    rank_tol: float = 1e-10,
) -> Dict[str, Any]:
    """HOSVD principal-axis alignment for multi-mode Clifford coupling tensors.

    Computes orthogonal factor matrices ``U_m`` along every axis ``m = 0..nd-1``,
    forms the aligned Tucker core ``G = T x_0 U_0^T x_1 U_1^T ...``, and checks
    exact reconstruction ``||T - G x_0 U_0 x_1 U_1 ...||``.
    """
    t = _to_f64_np(tensor)
    if t.ndim < 2:
        raise ValueError(f"Expected tensor with ndim >= 2, got shape {t.shape}")

    factors: List[np.ndarray] = []
    singular_values: List[np.ndarray] = []
    effective_ranks: List[int] = []
    for mode in range(t.ndim):
        unf = _unfold(t, mode)
        u, s, _ = np.linalg.svd(unf, full_matrices=True)
        # Canonicalize column signs of U
        for i in range(u.shape[1]):
            piv = int(np.argmax(np.abs(u[:, i])))
            if u[piv, i] < 0.0:
                u[:, i] = -u[:, i]
        factors.append(u)
        singular_values.append(s)
        s_max = float(s[0]) if s.size > 0 else 0.0
        effective_ranks.append(int(np.sum(s > rank_tol * max(1.0, s_max))))

    core = t
    for mode, u in enumerate(factors):
        core = _mode_product(core, u.T, mode)

    rec = core
    for mode, u in enumerate(factors):
        rec = _mode_product(rec, u, mode)

    max_err = float(np.max(np.abs(t - rec)))
    rel_err = float(np.linalg.norm(t - rec) / max(1.0, float(np.linalg.norm(t))))
    return {
        "core": core,
        "factors": factors,
        "singular_values": singular_values,
        "effective_ranks": effective_ranks,
        "max_abs_rec_err": max_err,
        "rel_fro_rec_err": rel_err,
    }


# ---------------------------------------------------------------------------
# 2. Real Schur Block-Diagonalization
# ---------------------------------------------------------------------------


def schur_block_decompose(
    matrix: Any,
    block_tol: float = 1e-10,
    sort: Optional[str] = None,
) -> Dict[str, Any]:
    """Real Schur decomposition ``A = Q T Q^T`` with parsed ``1x1`` and ``2x2`` blocks.

    Requires SciPy (``scipy.linalg.schur``). Optionally orders blocks via ``sort``
    (e.g. ``'lhp'``, ``'rhp'``, ``'iuc'``, ``'ouc'``, or a callable passed to
    ``scipy.linalg.schur``).
    """
    if not HAS_SCIPY:
        raise RuntimeError("scipy is required for schur_block_decompose().")
    a = _to_f64_np(matrix)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {a.shape}")
    n = a.shape[0]

    if sort is None:
        t_mat, q_mat = sp_linalg.schur(a, output="real")
    else:
        t_mat, q_mat, _ = sp_linalg.schur(a, output="real", sort=sort)

    blocks: List[Dict[str, Any]] = []
    i = 0
    scale = max(1.0, float(np.max(np.abs(t_mat)))) if t_mat.size else 1.0
    sub_tol = block_tol * scale
    while i < n:
        if i + 1 < n and abs(float(t_mat[i + 1, i])) > sub_tol:
            blk = t_mat[i : i + 2, i : i + 2].copy()
            eigs = np.linalg.eigvals(blk)
            blocks.append(
                {
                    "offset": i,
                    "size": 2,
                    "matrix": blk,
                    "eigenvalues": eigs,
                }
            )
            i += 2
        else:
            val = float(t_mat[i, i])
            blocks.append(
                {
                    "offset": i,
                    "size": 1,
                    "matrix": np.array([[val]], dtype=np.float64),
                    "eigenvalues": np.array([complex(val, 0.0)]),
                }
            )
            i += 1

    rec = q_mat @ t_mat @ q_mat.T
    rec_err = float(np.max(np.abs(a - rec)))
    rel_err = float(np.linalg.norm(a - rec) / max(1.0, float(np.linalg.norm(a))))
    orth_err = float(np.max(np.abs(q_mat.T @ q_mat - np.eye(n, dtype=np.float64))))
    strict_lower_err = 0.0
    for r in range(2, n):
        for c in range(r - 1):
            strict_lower_err = max(strict_lower_err, abs(float(t_mat[r, c])))

    return {
        "Q": q_mat,
        "T": t_mat,
        "blocks": blocks,
        "n_blocks_1x1": sum(1 for b in blocks if b["size"] == 1),
        "n_blocks_2x2": sum(1 for b in blocks if b["size"] == 2),
        "max_abs_rec_err": rec_err,
        "rel_fro_rec_err": rel_err,
        "orth_err": orth_err,
        "strict_lower_err": strict_lower_err,
    }


# ---------------------------------------------------------------------------
# 3. Symmetry-Irrep Basis Alignment & Procrustes Hooks
# ---------------------------------------------------------------------------


def orthogonal_align(
    operator: Any,
    symmetry_op: Optional[Any] = None,
    generators: Optional[Sequence[Any]] = None,
    eig_tol: float = 1e-8,
    proper_so: bool = False,
) -> Dict[str, Any]:
    """Align a square operator matrix into a symmetry-irrep or eigen/Schur basis.

    Modes:
    1. If ``symmetry_op`` (symmetric or skew/orthogonal operator commuting with
       ``operator``) is provided: decomposes into sorted isotypic eigenspaces
       (symmetric ``eigh`` or real Schur blocks for general/orthogonal ``S``),
       producing orthogonal basis ``Q`` in which ``Q^T operator Q`` is block-diagonal
       across distinct irreps / eigenvalues.
    2. Else if ``generators`` (finite group / commuting family ``{g_i}``) is
       provided: forms the symmetrized Casimir/commutant probe
       ``sum_i (g_i + g_i^T)`` (falling back to skew/random deterministic linear
       combination if symmetric part is scalar) to separate isotypic subspaces,
       and reports commutation defects ``||[operator, g_i]||_F``.
    3. Else: aligns via symmetric ``eigh`` (if symmetric) or Real Schur ``schur``.
    """
    a = _to_f64_np(operator)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected square 2D operator, got shape {a.shape}")
    n = a.shape[0]

    comm_defects: List[float] = []
    if generators is not None and len(generators) > 0:
        g_mats = [_to_f64_np(g) for g in generators]
        for g in g_mats:
            if g.shape != (n, n):
                raise ValueError(f"Generator shape {g.shape} does not match operator {(n, n)}")
            comm_defects.append(float(np.linalg.norm(a @ g - g @ a)))
        if symmetry_op is None:
            # Build deterministic self-adjoint probe commuting with the group action
            # when generators are orthogonal involutions/permutations.
            probe = np.zeros((n, n), dtype=np.float64)
            for idx, g in enumerate(g_mats):
                weight = float(idx + 1)
                probe += weight * (g + g.T)
            if np.max(np.abs(probe - np.diag(np.diag(probe)))) <= eig_tol and (
                float(np.ptp(np.diag(probe))) <= eig_tol
            ):
                # Fallback: symmetric part of operator itself
                symmetry_op = 0.5 * (a + a.T)
            else:
                symmetry_op = probe

    if symmetry_op is not None:
        s_mat = _to_f64_np(symmetry_op)
        if s_mat.shape != (n, n):
            raise ValueError(f"symmetry_op shape {s_mat.shape} does not match operator {(n, n)}")
        comm_defects.insert(0, float(np.linalg.norm(a @ s_mat - s_mat @ a)))
        is_sym = float(np.max(np.abs(s_mat - s_mat.T))) <= eig_tol * max(
            1.0, float(np.max(np.abs(s_mat)))
        )
        if is_sym:
            eigvals, q_mat = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
            # Group near-equal eigenvalues into isotypic block sizes
            block_sizes: List[int] = []
            i = 0
            while i < n:
                j = i + 1
                while j < n and abs(float(eigvals[j] - eigvals[i])) <= eig_tol * max(
                    1.0, abs(float(eigvals[i]))
                ):
                    j += 1
                block_sizes.append(j - i)
                i = j
            mode = "symmetric_irrep"
        else:
            sch = schur_block_decompose(s_mat, block_tol=eig_tol)
            q_mat = sch["Q"]
            block_sizes = [int(b["size"]) for b in sch["blocks"]]
            mode = "schur_irrep"
    else:
        is_sym = float(np.max(np.abs(a - a.T))) <= eig_tol * max(1.0, float(np.max(np.abs(a))))
        if is_sym:
            _, q_mat = np.linalg.eigh(0.5 * (a + a.T))
            block_sizes = [1] * n
            mode = "symmetric_eigen"
        else:
            sch = schur_block_decompose(a, block_tol=eig_tol)
            q_mat = sch["Q"]
            block_sizes = [int(b["size"]) for b in sch["blocks"]]
            mode = "real_schur"

    if proper_so and float(np.linalg.det(q_mat)) < 0.0:
        q_mat = q_mat.copy()
        q_mat[:, 0] = -q_mat[:, 0]

    a_aligned = q_mat.T @ a @ q_mat
    orth_err = float(np.max(np.abs(q_mat.T @ q_mat - np.eye(n, dtype=np.float64))))
    rec_err = float(np.max(np.abs(a - q_mat @ a_aligned @ q_mat.T)))

    # Measure energy strictly outside the identified block diagonal
    off_block_mask = np.ones((n, n), dtype=bool)
    pos = 0
    for sz in block_sizes:
        off_block_mask[pos : pos + sz, pos : pos + sz] = False
        pos += sz
    a_norm = float(np.linalg.norm(a_aligned))
    off_block_fro = float(np.linalg.norm(a_aligned[off_block_mask]))
    off_block_ratio = off_block_fro / max(a_norm, 1e-30)

    return {
        "mode": mode,
        "Q": q_mat,
        "aligned": a_aligned,
        "block_sizes": block_sizes,
        "commutation_defects": comm_defects,
        "off_block_fro": off_block_fro,
        "off_block_ratio": off_block_ratio,
        "orth_err": orth_err,
        "max_abs_rec_err": rec_err,
        "det_Q": float(np.linalg.det(q_mat)),
    }


def procrustes_align(source: Any, target: Any, proper_so: bool = True) -> Dict[str, Any]:
    """Find optimal orthogonal ``R`` (``SO(d)`` if ``proper_so``) minimizing ``||source @ R - target||_F``."""
    a = _to_f64_np(source)
    b = _to_f64_np(target)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching 2D matrices, got {a.shape} and {b.shape}")
    u, s, vh = np.linalg.svd(a.T @ b, full_matrices=True)
    r = u @ vh
    if proper_so and float(np.linalg.det(r)) < 0.0:
        u_fix = u.copy()
        u_fix[:, -1] = -u_fix[:, -1]
        r = u_fix @ vh
    res_err = float(np.linalg.norm(a @ r - b))
    return {
        "R": r,
        "singular_values": s,
        "fro_err": res_err,
        "det_R": float(np.linalg.det(r)),
    }


# ---------------------------------------------------------------------------
# 4. Factorized-GMM MDL Bits & Gaussian Total Correlation (pure NumPy fp64)
# ---------------------------------------------------------------------------


def _logsumexp_np(arr: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def fit_1d_gmm_mdl_bits(
    values_1d: Any,
    n_components: int = 4,
    eps_quant: float = 1e-3,
    n_iter: int = 30,
) -> float:
    """Deterministic 1D GMM EM returning quantized MDL code length in bits."""
    vals = _to_f64_np(values_1d).reshape(-1)
    n = int(vals.size)
    if n == 0:
        return 0.0

    k = max(1, min(int(n_components), max(1, n // 2)))
    min_var = max(float(eps_quant) ** 2, 1e-12)
    sample_var = float(np.var(vals)) if n > 1 else min_var
    log_2pi = math.log(2.0 * math.pi)
    log_eps = math.log(float(eps_quant))

    if k == 1:
        mu = float(np.mean(vals))
        var = max(sample_var, min_var)
        log_prob = -0.5 * (log_2pi + math.log(var) + ((vals - mu) ** 2) / var) + log_eps
        log_prob = np.clip(log_prob, -100.0, 0.0)
        return float(-np.sum(log_prob) / math.log(2.0)) + float((3 - 1) * 16)

    qs = np.linspace(0.0, 1.0, num=k + 2)[1:-1]
    means = np.quantile(vals, qs)
    if int(np.unique(means).size) < k:
        uniq = np.unique(vals)
        if int(uniq.size) <= k:
            seed = uniq.tolist()
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            while len(seed) < k:
                seed.append(vmin + (vmax - vmin) * (len(seed) + 1) / float(k + 1))
            means = np.array(seed, dtype=np.float64)
        else:
            nz = vals[np.abs(vals) > eps_quant]
            if int(nz.size) >= max(1, k - 1):
                nz_qs = np.linspace(0.0, 1.0, num=k + 1)[1:-1]
                means = np.concatenate(([0.0], np.quantile(nz, nz_qs)))
            else:
                u_qs = np.linspace(0.0, 1.0, num=k + 2)[1:-1]
                means = np.quantile(uniq, u_qs)

    vars_ = np.full((k,), max(sample_var / float(k), min_var), dtype=np.float64)
    weights = np.full((k,), 1.0 / float(k), dtype=np.float64)
    x_col = vals[:, None]

    for _ in range(n_iter):
        log_w = np.log(np.maximum(weights, 1e-12))
        log_gauss = -0.5 * (log_2pi + np.log(vars_)[None, :] + ((x_col - means[None, :]) ** 2) / vars_[None, :])
        log_joint = log_gauss + log_w[None, :]
        log_norm = _logsumexp_np(log_joint, axis=1, keepdims=True)
        resp = np.exp(log_joint - log_norm)
        nk = np.maximum(np.sum(resp, axis=0), 1e-12)
        weights = nk / float(n)
        means = np.sum(resp * x_col, axis=0) / nk
        diff = x_col - means[None, :]
        vars_ = np.maximum(np.sum(resp * (diff * diff), axis=0) / nk, min_var)

    log_w = np.log(np.maximum(weights, 1e-12))
    log_gauss = -0.5 * (log_2pi + np.log(vars_)[None, :] + ((x_col - means[None, :]) ** 2) / vars_[None, :])
    log_density = _logsumexp_np(log_gauss + log_w[None, :], axis=1, keepdims=False)
    log_prob = np.clip(log_density + log_eps, -100.0, 0.0)
    nll_bits = float(-np.sum(log_prob) / math.log(2.0))
    model_bits = float((3 * k - 1) * 16)
    return nll_bits + model_bits


def compute_factorized_gmm_mdl_bits(
    mat: Any,
    n_components: int = 4,
    eps_quant: float = 1e-3,
) -> Dict[str, Any]:
    """Compute coordinate-factorized GMM MDL bits and Gaussian Total Correlation."""
    m = _to_f64_np(mat)
    if m.ndim == 1:
        m = m[None, :]
    elif m.ndim > 2:
        m = m.reshape(m.shape[0], -1)
    r, c = m.shape

    gmm_bits_flat = fit_1d_gmm_mdl_bits(m.reshape(-1), n_components=n_components, eps_quant=eps_quant)
    gmm_bits_cols = sum(
        fit_1d_gmm_mdl_bits(m[:, j], n_components=n_components, eps_quant=eps_quant)
        for j in range(c)
    )

    samples = m if r >= c else m.T
    n_s, d = samples.shape
    if n_s < 2 or d < 2:
        tc_bits = 0.0
    else:
        centered = samples - np.mean(samples, axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(n_s)
        ridge = 1e-9 * max(1.0, float(np.mean(np.diag(cov))))
        cov_reg = cov + ridge * np.eye(d, dtype=np.float64)
        _, logdet = np.linalg.slogdet(cov_reg)
        diag_log = float(np.sum(np.log(np.maximum(np.diag(cov_reg), 1e-18))))
        tc_bits = max(0.0, float(0.5 * (diag_log - float(logdet)) / math.log(2.0)))

    return {
        "gmm_bits": float(gmm_bits_cols),
        "gmm_bits_flat": float(gmm_bits_flat),
        "tc_bits": float(tc_bits),
        "shape": (int(r), int(c)),
    }


def _sparsity_stats(mat: np.ndarray, eps: float = 1e-6) -> Dict[str, float]:
    flat = mat.reshape(-1)
    n = float(max(1, flat.size))
    nnz_frac = float(np.mean(np.abs(flat) > eps))
    l1 = float(np.sum(np.abs(flat)))
    l2 = float(np.linalg.norm(flat))
    if flat.size <= 1 or l2 == 0.0:
        hoyer = 0.0
    else:
        sqrt_n = math.sqrt(n)
        hoyer = float((sqrt_n - l1 / l2) / max(sqrt_n - 1.0, 1e-12))
    return {"nnz_frac": nnz_frac, "l1_norm": l1, "hoyer_sparsity": hoyer}


# ---------------------------------------------------------------------------
# 5. Shaw Rotation-Cliff Diagnostic
# ---------------------------------------------------------------------------


def shaw_rotation_cliff_diagnostic(
    matrix: Any,
    rotated_basis_left: Optional[Any] = None,
    rotated_basis_right: Optional[Any] = None,
    seed: int = 0,
    eps_nnz: float = 1e-6,
    eps_quant: float = 1e-3,
    n_gmm_components: int = 4,
    run_ista_probe: bool = True,
    ista_steps: int = 300,
    ista_l1: float = 1e-2,
    ista_tol: float = 1e-3,
) -> Dict[str, Any]:
    """Compare sparsity, MDL bits, TC, and Principal-Axis recovery across ``SO(d)``.

    Given a matrix ``matrix`` (either already rotated in an arbitrary basis, or a
    structured/low-rank native matrix), compares:
    1. ``native``: the input matrix as given,
    2. ``rotated``: ``Q_L @ matrix @ Q_R^T`` (either caller-supplied ``SO`` rotations
       or deterministically sampled Haar ``SO(d)`` matrices),
    3. ``principal_axis_recovered``: ``U^T @ rotated @ V = diag(s)`` recovered solely
       from the rotated matrix via SVD Principal-Axis alignment.

    Optionally runs a coordinate-L1 ISTA recovery probe directly mirroring Shaw
    Theorem 2's optimization step cliff between rotated and Principal-Axis bases.
    """
    m = _to_f64_np(matrix)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {m.shape}")
    r, c = m.shape

    q_l = sample_haar_so(r, seed=seed) if rotated_basis_left is None else _to_f64_np(rotated_basis_left)
    q_r = (
        sample_haar_so(c, seed=seed + 1009)
        if rotated_basis_right is None
        else _to_f64_np(rotated_basis_right)
    )
    so_l_check = verify_so_d_rotation(q_l)
    so_r_check = verify_so_d_rotation(q_r)
    if not (so_l_check["passed"] and so_r_check["passed"]):
        raise ValueError("Left/right rotation bases must be valid SO(d) orthogonal matrices.")

    m_rot = q_l @ m @ q_r.T
    svd_native = principal_svd_align(m)
    svd_rot = principal_svd_align(m_rot)
    m_rec_core = svd_rot["diag_core"]

    # Singular-value recovery error (basis-invariant spectral fidelity)
    sv_recovery_err = float(np.max(np.abs(svd_native["s"] - svd_rot["s"])))

    def _summarize(mat: np.ndarray) -> Dict[str, Any]:
        mdl = compute_factorized_gmm_mdl_bits(
            mat, n_components=n_gmm_components, eps_quant=eps_quant
        )
        sp = _sparsity_stats(mat, eps=eps_nnz)
        return {**sp, **mdl}

    stats_native = _summarize(m)
    stats_rot = _summarize(m_rot)
    stats_pa = _summarize(m_rec_core)

    mdl_compression = stats_rot["gmm_bits_flat"] / max(stats_pa["gmm_bits_flat"], 1e-12)
    sparsity_jump = stats_rot["nnz_frac"] / max(stats_pa["nnz_frac"], 1e-12)
    tc_drop = stats_rot["tc_bits"] - stats_pa["tc_bits"]

    result: Dict[str, Any] = {
        "shape": (int(r), int(c)),
        "effective_rank": int(svd_native["effective_rank"]),
        "participation_ratio": float(svd_native["participation_ratio"]),
        "singular_value_recovery_err": sv_recovery_err,
        "native": stats_native,
        "rotated": stats_rot,
        "principal_axis": stats_pa,
        "mdl_compression_rot_to_pa": float(mdl_compression),
        "nnz_ratio_rot_to_pa": float(sparsity_jump),
        "tc_drop_bits": float(tc_drop),
        "so_left_check": so_l_check,
        "so_right_check": so_r_check,
    }

    if run_ista_probe:
        # Proximal gradient (ISTA) minimizing 0.5 ||W - target||_F^2 + l1 * ||W||_1
        # in rotated vs principal-axis basis, evaluating unregularized reconstruction MSE.
        def _ista_fit(target: np.ndarray) -> Dict[str, Any]:
            w = np.zeros_like(target)
            lr = 0.25
            lam = lr * ista_l1
            scale = max(1.0, float(np.mean(target * target)))
            steps_to_tol: Optional[int] = None
            final_mse = float(np.mean((w - target) ** 2) / scale)
            for st in range(1, ista_steps + 1):
                grad = w - target
                z = w - lr * grad
                w = np.sign(z) * np.maximum(np.abs(z) - lam, 0.0)
                final_mse = float(np.mean((w - target) ** 2) / scale)
                if steps_to_tol is None and final_mse < ista_tol:
                    steps_to_tol = st
            return {
                "steps_to_tol": steps_to_tol,
                "final_rel_mse": final_mse,
                "final_nnz_frac": float(np.mean(np.abs(w) > eps_nnz)),
            }

        result["ista_probe"] = {
            "ista_steps": int(ista_steps),
            "ista_l1": float(ista_l1),
            "ista_tol": float(ista_tol),
            "rotated": _ista_fit(m_rot),
            "principal_axis": _ista_fit(m_rec_core),
        }

    return result


# ---------------------------------------------------------------------------
# 6. Deterministic JSON & ELF/Mach-O .rodata C Header Compiler Export
# ---------------------------------------------------------------------------


def export_rodata_json(
    params: Mapping[str, Any],
    path: Optional[str | os.PathLike[str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Export parameter tensors to deterministic, strict ``allow_nan=False`` JSON."""
    encoded_params: Dict[str, Any] = {}
    total_elements = 0
    for key in sorted(params.keys()):
        arr = _to_f64_np(params[key])
        flat_check = _validate_finite_tree(arr, f"params.{key}")
        encoded_params[str(key)] = {
            "shape": [int(s) for s in arr.shape],
            "numel": int(arr.size),
            "data": flat_check,
        }
        total_elements += int(arr.size)

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "total_elements": total_elements,
        "metadata": _validate_finite_tree(dict(metadata) if metadata else {}, "metadata"),
        "params": encoded_params,
    }
    text = json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if path is not None:
        sha256 = _atomic_write_text(Path(path), text)
    return {
        "json_text": text,
        "sha256": sha256,
        "total_elements": total_elements,
        "path": str(path) if path is not None else None,
    }


def export_rodata_header(
    params: Mapping[str, Any],
    guard_name: str = "CL_V2_WEIGHTS_H",
    section_name: str = ".rodata.cl_v2_weights",
    macos_section: str = "__TEXT,__rodata_clv2",
    dtype: str = "float",
    prefix: str = "clv2_",
    sparse_threshold: Optional[float] = None,
    path: Optional[str | os.PathLike[str]] = None,
) -> Dict[str, Any]:
    """Compile model weights into a deterministic, ``.rodata``-tagged C99 header.

    Matches the ELF/Mach-O section attributes expected by ``src/kernels/`` so
    ``size -A`` / ``readelf -S`` / ``otool -l`` can audit exact static weight
    bytes with zero hidden mutable ``.data`` or ``.bss`` buffers.
    """
    if dtype not in ("float", "double"):
        raise ValueError(f"Unsupported dtype '{dtype}'; expected 'float' or 'double'")
    elem_bytes = 4 if dtype == "float" else 8
    guard = _sanitize_c_ident(guard_name).upper()
    pref = _sanitize_c_ident(prefix)

    canonical_digest_hasher = hashlib.sha256()
    arrays_meta: List[Dict[str, Any]] = []
    lines: List[str] = [
        "/* Auto-generated by src/models/principal_axis.py:export_rodata_header */",
        "/* Deterministic read-only weight table (zero .data/.bss allocations). */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#if defined(__APPLE__)",
        f'#define {guard}_RODATA __attribute__((section("{macos_section}"), aligned(64)))',
        "#elif defined(__GNUC__) || defined(__clang__)",
        f'#define {guard}_RODATA __attribute__((section("{section_name}"), aligned(64)))',
        "#else",
        f"#define {guard}_RODATA",
        "#endif",
        "",
    ]

    total_bytes = 0
    total_elements = 0

    for raw_key in sorted(params.keys()):
        arr = _to_f64_np(params[raw_key])
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Parameter '{raw_key}' contains NaN or Inf values")
        ident = _sanitize_c_ident(str(raw_key))
        macro_base = f"{pref}{ident}".upper()
        flat = arr.reshape(-1)
        numel = int(flat.size)
        nbytes = numel * elem_bytes
        canonical_digest_hasher.update(str(raw_key).encode("utf-8"))
        canonical_digest_hasher.update(str(tuple(int(s) for s in arr.shape)).encode("utf-8"))
        if dtype == "float":
            canonical_digest_hasher.update(flat.astype("<f4").tobytes())
        else:
            canonical_digest_hasher.update(flat.astype("<f8").tobytes())

        lines.append(f"/* Parameter: {raw_key} | shape={tuple(int(s) for s in arr.shape)} */")
        lines.append(f"#define {macro_base}_SIZE {numel}u")
        if arr.ndim == 2:
            lines.append(f"#define {macro_base}_ROWS {int(arr.shape[0])}u")
            lines.append(f"#define {macro_base}_COLS {int(arr.shape[1])}u")

        if sparse_threshold is not None and arr.ndim == 2:
            # Sparse COO emission for Principal-Axis compressed weights
            rows_idx, cols_idx = np.nonzero(np.abs(arr) > float(sparse_threshold))
            nnz = int(rows_idx.size)
            vals = [_format_c_float(float(arr[r, c]), dtype) for r, c in zip(rows_idx, cols_idx)]
            lines.append(f"#define {macro_base}_NNZ {nnz}u")
            lines.append(
                f"static const {dtype} {pref}{ident}_val[{max(1, nnz)}] {guard}_RODATA = {{"
            )
            lines.append("    " + (", ".join(vals) if vals else _format_c_float(0.0, dtype)))
            lines.append("};")
            lines.append(
                f"static const uint16_t {pref}{ident}_row[{max(1, nnz)}] {guard}_RODATA = {{"
            )
            lines.append("    " + (", ".join(str(int(r)) for r in rows_idx) if nnz else "0"))
            lines.append("};")
            lines.append(
                f"static const uint16_t {pref}{ident}_col[{max(1, nnz)}] {guard}_RODATA = {{"
            )
            lines.append("    " + (", ".join(str(int(c)) for c in cols_idx) if nnz else "0"))
            lines.append("};")
            sp_bytes = max(1, nnz) * (elem_bytes + 4)
            total_bytes += sp_bytes
            total_elements += nnz
            arrays_meta.append(
                {
                    "name": str(raw_key),
                    "c_ident": f"{pref}{ident}",
                    "shape": [int(s) for s in arr.shape],
                    "storage": "sparse_coo",
                    "nnz": nnz,
                    "bytes": sp_bytes,
                }
            )
        else:
            formatted = [_format_c_float(float(v), dtype) for v in flat]
            lines.append(
                f"static const {dtype} {pref}{ident}[{max(1, numel)}] {guard}_RODATA = {{"
            )
            if formatted:
                for off in range(0, len(formatted), 8):
                    chunk = ", ".join(formatted[off : off + 8])
                    suffix = "," if off + 8 < len(formatted) else ""
                    lines.append(f"    {chunk}{suffix}")
            else:
                lines.append(f"    {_format_c_float(0.0, dtype)}")
            lines.append("};")
            total_bytes += nbytes
            total_elements += numel
            arrays_meta.append(
                {
                    "name": str(raw_key),
                    "c_ident": f"{pref}{ident}",
                    "shape": [int(s) for s in arr.shape],
                    "storage": "dense",
                    "numel": numel,
                    "bytes": nbytes,
                }
            )
        lines.append("")

    payload_sha = canonical_digest_hasher.hexdigest()
    lines.extend(
        [
            f"#define {pref.upper()}TOTAL_ELEMENTS {total_elements}u",
            f"#define {pref.upper()}TOTAL_BYTES {total_bytes}u",
            f'#define {pref.upper()}PAYLOAD_SHA256 "{payload_sha}"',
            "",
            "typedef struct {",
            f"    const {dtype} *data;",
            "    size_t numel;",
            "    uint32_t ndim;",
            "    uint32_t shape[4];",
            f"}} {pref}tensor_desc_t;",
            "",
            f"#endif /* {guard} */",
            "",
        ]
    )

    header_text = "\n".join(lines)
    file_sha = hashlib.sha256(header_text.encode("utf-8")).hexdigest()
    if path is not None:
        file_sha = _atomic_write_text(Path(path), header_text)

    return {
        "header_text": header_text,
        "header_sha256": file_sha,
        "payload_sha256": payload_sha,
        "total_elements": total_elements,
        "total_bytes": total_bytes,
        "arrays": arrays_meta,
        "path": str(path) if path is not None else None,
    }


__all__ = [
    "HAS_SCIPY",
    "HAS_TORCH",
    "sample_haar_so",
    "verify_so_d_rotation",
    "principal_svd_align",
    "align_clifford_coupling_tensor",
    "schur_block_decompose",
    "orthogonal_align",
    "procrustes_align",
    "fit_1d_gmm_mdl_bits",
    "compute_factorized_gmm_mdl_bits",
    "shaw_rotation_cliff_diagnostic",
    "export_rodata_json",
    "export_rodata_header",
]
