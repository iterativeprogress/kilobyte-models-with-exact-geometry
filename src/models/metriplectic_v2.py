"""Metriplectic Clifford v2 dynamics library (domain-agnostic core).

Provides:
1. Exact geometric algebras supporting both PyTorch tensors (with autograd)
   and NumPy arrays seamlessly:
   - ``Cl+(3,0) ~= H`` (4D even subalgebra): naive 16-mult reference, exact
     de Groote 8-mult bilinear algorithm, reversion, grade involution,
     Clifford conjugation, commutator, and squared norm.
   - ``Cl(3,0)`` (8D full 3D/Pauli Clifford algebra): programmatic exact
     Cayley table, geometric product, reversion, grade involution,
     Clifford conjugation, grade projection, commutator, anticommutator,
     and exact embedding of ``Cl+(3,0)``.
   - ``Cl(3,0,1)`` (16D Projective Geometric Algebra with degenerate
     ``e0^2 = 0``, ``e1^2 = e2^2 = e3^2 = +1``): programmatic exact Cayley
     table, geometric product, reversion, grade involution, Clifford
     conjugation, grade projection, commutator, and semi-norm.
   - ``Cl(1,3)`` (16D Spacetime Algebra hook with Minkowski metric
     ``e0^2 = +1``, ``e1^2 = e2^2 = e3^2 = -1``): programmatic exact Cayley
     table, geometric product, reversion, grade involution, Clifford
     conjugation, grade projection, commutator, and Minkowski norm squared.
2. Exact rational Rodrigues-Cayley rotor steps (``cayley_rotor_step``,
   ``cayley_rotor_rational``, and fused ``rodrigues_cayley_rotor_step``)
   avoiding ``sqrt`` completely while preserving ``||M||`` to machine precision
   across ``K = 1..512`` steps with zero normalization layers.
3. Metriplectic Clifford v2 dynamics (two-generator GENERIC & single-generator LLG):
   - Full two-generator GENERIC operators ``dz/dt = L grad_E + M grad_S`` with
     exact skew ``L = -L^T``, PSD ``M = M^T >= 0``, orthogonal degeneracy
     projection ``L grad_S = 0, M grad_E = 0``, optional Casimir constraints,
     and strict ``verify_two_generator_generic`` verification.
   - Single-generator Lie-Poisson conservative bracket + PSD dissipative metric
     bracket with ``verify_generic_conditions`` hooks.
   - Learnable positive adaptive damping ``alpha(k) > 0`` (softplus) and
     adaptive step size ``dt(k) > 0``.
   - ``MetriplecticLoopV2``, optional ``OrthogonalSparseRoutingGate``, and
     ``MetriplecticCliffordV2Net`` (PyTorch, flexible scale from 4 KB to 2 MB+
     with no artificial byte cap) featuring variable inference depth ``K``,
     per-step Lyapunov energy and equilibrium residual tracking, multi-horizon
     equilibrium loss (fixing Phase 1's ``K=3 -> 32`` readout drift), optional
     phantom-gradient truncation, and optional sphere-retracted Anderson
     acceleration.
   - Strict ``assert_zero_layernorm(model)`` checker forbidding all
     normalization layers.

Note: PyTorch is imported optionally so pure-NumPy/Python algebraic reference
checks and CPU verification work even before PyTorch is installed in an env.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


ArrayLike = Any  # Union[torch.Tensor, np.ndarray]


# ---------------------------------------------------------------------------
# Internal backend helpers (PyTorch <-> NumPy dual support)
# ---------------------------------------------------------------------------


def _is_torch(x: Any) -> bool:
    return HAS_TORCH and isinstance(x, torch.Tensor)


def _require_torch() -> None:
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch is required for nn.Module / autograd features in metriplectic_v2.py, "
            "but torch is not installed in the current Python environment."
        )


def _stack_last(parts: Sequence[Any], use_torch: bool) -> Any:
    if use_torch:
        return torch.stack(tuple(parts), dim=-1)
    return np.stack(tuple(parts), axis=-1)


def _unbind_last(x: Any, use_torch: bool) -> Tuple[Any, ...]:
    if use_torch:
        return tuple(x.unbind(-1))
    return tuple(x[..., i] for i in range(x.shape[-1]))


def _ones_like(x: Any, use_torch: bool) -> Any:
    if use_torch:
        return torch.ones_like(x)
    return np.ones_like(x)


def _zeros_like(x: Any, use_torch: bool) -> Any:
    if use_torch:
        return torch.zeros_like(x)
    return np.zeros_like(x)


def _vec_norm(x: Any, use_torch: bool, keepdims: bool = False) -> Any:
    if use_torch:
        return x.norm(dim=-1, keepdim=keepdims)
    return np.linalg.norm(x, axis=-1, keepdims=keepdims)


def _dot_last(a: Any, b: Any, use_torch: bool, keepdims: bool = True) -> Any:
    prod = a * b
    if use_torch:
        return prod.sum(dim=-1, keepdim=keepdims)
    return np.sum(prod, axis=-1, keepdims=keepdims)


def _cross3(a: Any, b: Any, use_torch: bool) -> Any:
    a0, a1, a2 = _unbind_last(a, use_torch)
    b0, b1, b2 = _unbind_last(b, use_torch)
    return _stack_last(
        (
            a1 * b2 - a2 * b1,
            a2 * b0 - a0 * b2,
            a0 * b1 - a1 * b0,
        ),
        use_torch,
    )


def _to_table_cache(
    cache: Dict[Tuple[Any, ...], Any],
    array_np: np.ndarray,
    ref: Any,
    use_torch: bool,
) -> Any:
    if not use_torch:
        key = ("np", str(ref.dtype))
        if key not in cache:
            cache[key] = array_np.astype(ref.dtype, copy=False)
        return cache[key]
    key = ("torch", ref.device, ref.dtype)
    if key not in cache:
        cache[key] = torch.as_tensor(array_np, dtype=ref.dtype, device=ref.device)
    return cache[key]


def _check_last_dim(x: Any, expected: int, name: str) -> None:
    if x.shape[-1] != expected:
        raise ValueError(f"Expected {name}.shape[-1] == {expected}, got {x.shape[-1]}")


# ---------------------------------------------------------------------------
# 1a. Exact Cl+(3,0) ~= H Algebra (4D)
#     Basis (1, i, j, k) with i^2 = j^2 = k^2 = ijk = -1.
#     Isomorphic to even subalgebra of Cl(3,0) via:
#       1 <-> 1,  i <-> -e23 (e32),  j <-> -e31 (e13),  k <-> -e12 (e21).
# ---------------------------------------------------------------------------

CLPLUS30_BASIS_NAMES: Tuple[str, ...] = ("1", "i", "j", "k")
CLPLUS30_GRADES: Tuple[int, ...] = (0, 2, 2, 2)


def clifford_mul_naive(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Reference 16-multiplication ``Cl+(3,0) ~= H`` product."""
    _check_last_dim(a, 4, "a")
    _check_last_dim(b, 4, "b")
    ut = _is_torch(a) or _is_torch(b)
    a0, a1, a2, a3 = _unbind_last(a, ut)
    b0, b1, b2, b3 = _unbind_last(b, ut)
    c0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
    c1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2
    c2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1
    c3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0
    return _stack_last((c0, c1, c2, c3), ut)


def clifford_mul_degroote(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Exact de Groote 8-multiplication bilinear ``Cl+(3,0) ~= H`` product."""
    _check_last_dim(a, 4, "a")
    _check_last_dim(b, 4, "b")
    ut = _is_torch(a) or _is_torch(b)
    a0, a1, a2, a3 = _unbind_last(a, ut)
    b0, b1, b2, b3 = _unbind_last(b, ut)
    t1 = (a0 + a1) * (b0 + b1)
    t2 = (a3 - a2) * (b2 - b3)
    t3 = (a0 - a1) * (b2 + b3)
    t4 = (a2 + a3) * (b0 - b1)
    t5 = (a1 + a3) * (b1 + b2)
    t6 = (a1 - a3) * (b1 - b2)
    t7 = (a0 + a2) * (b0 - b3)
    t8 = (a0 - a2) * (b0 + b3)
    c0 = t2 + 0.5 * (-t5 - t6 + t7 + t8)
    c1 = t1 - 0.5 * (t5 + t6 + t7 + t8)
    c2 = t3 + 0.5 * (t5 - t6 + t7 - t8)
    c3 = t4 + 0.5 * (t5 - t6 - t7 + t8)
    return _stack_last((c0, c1, c2, c3), ut)


def clifford_rev(a: ArrayLike) -> ArrayLike:
    """``Cl+(3,0)`` reversion (quaternion conjugation): ``(a0, -a1, -a2, -a3)``."""
    _check_last_dim(a, 4, "a")
    ut = _is_torch(a)
    a0, a1, a2, a3 = _unbind_last(a, ut)
    return _stack_last((a0, -a1, -a2, -a3), ut)


def clifford_grade_involution(a: ArrayLike) -> ArrayLike:
    """``Cl+(3,0)`` grade involution: identity since all grades (0, 2) are even."""
    _check_last_dim(a, 4, "a")
    if _is_torch(a):
        return a.clone()
    return np.array(a, copy=True)


def clifford_conj(a: ArrayLike) -> ArrayLike:
    """``Cl+(3,0)`` Clifford conjugation ``rev(grade_involution(a)) == rev(a)``."""
    return clifford_rev(a)


def clifford_comm(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """``Cl+(3,0)`` commutator ``[a, b] = ab - ba`` via exact de Groote product."""
    return clifford_mul_degroote(a, b) - clifford_mul_degroote(b, a)


def clifford_norm_sq(a: ArrayLike) -> ArrayLike:
    """``Cl+(3,0)`` squared norm ``a0^2 + a1^2 + a2^2 + a3^2 = (a * rev(a))_0``."""
    _check_last_dim(a, 4, "a")
    ut = _is_torch(a)
    return _dot_last(a, a, ut, keepdims=False)


# ---------------------------------------------------------------------------
# Programmatic exact Cayley table builder for arbitrary Cl(p, q, r)
# ---------------------------------------------------------------------------


def _build_oriented_blade_table(
    metric: Tuple[int, ...],
    basis_tuples: Tuple[Tuple[int, ...], ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Cayley index, sign, and dense structure tensors for Cl(p, q, r).

    Args:
        metric: Tuple of basis squares ``e_i^2 in {-1, 0, +1}``.
        basis_tuples: Ordered basis blades given as tuples of generator indices.
            For example, ``(2, 3)`` means ``e2 * e3``, ``(3, 1)`` means ``e3 * e1``.

    Returns:
        ``(index_table, sign_table, structure_flat)`` where:
        - ``index_table`` has shape ``(D, D)`` int64 mapping ``(i, j) -> k``
        - ``sign_table`` has shape ``(D, D)`` int64 in ``{-1, 0, +1}``
        - ``structure_flat`` has shape ``(D * D, D)`` float64 where
          ``(outer(a, b).reshape(..., D*D) @ structure_flat) == a * b``.
    """
    dim = len(basis_tuples)

    def _canonicalize_sorted(indices: Tuple[int, ...]) -> Tuple[int, Tuple[int, ...]]:
        arr = list(indices)
        sign = 1
        # Bubble sort tracks exact transposition parity for anticommuting generators
        n = len(arr)
        for i in range(n):
            for j in range(0, n - i - 1):
                if arr[j] > arr[j + 1]:
                    arr[j], arr[j + 1] = arr[j + 1], arr[j]
                    sign = -sign
        out: List[int] = []
        idx = 0
        while idx < len(arr):
            if idx + 1 < len(arr) and arr[idx] == arr[idx + 1]:
                m = metric[arr[idx]]
                if m == 0:
                    return 0, ()
                sign *= m
                idx += 2
            else:
                out.append(arr[idx])
                idx += 1
        return sign, tuple(out)

    # Map sorted generator tuple -> (basis index, orientation sign)
    sorted_to_basis: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    for b_idx, b_tup in enumerate(basis_tuples):
        s_orient, s_tup = _canonicalize_sorted(b_tup)
        if s_orient == 0:
            raise ValueError(f"Degenerate basis blade {b_tup} under metric {metric}")
        if s_tup in sorted_to_basis:
            raise ValueError(f"Duplicate basis blade {b_tup} in basis definition")
        sorted_to_basis[s_tup] = (b_idx, s_orient)

    index_table = np.zeros((dim, dim), dtype=np.int64)
    sign_table = np.zeros((dim, dim), dtype=np.int64)
    struct = np.zeros((dim, dim, dim), dtype=np.float64)

    for i, bi in enumerate(basis_tuples):
        for j, bj in enumerate(basis_tuples):
            prod_sign, prod_sorted = _canonicalize_sorted(bi + bj)
            if prod_sign == 0:
                index_table[i, j] = 0
                sign_table[i, j] = 0
                continue
            k, basis_orient = sorted_to_basis[prod_sorted]
            # prod_sorted = basis_orient * basis_k  =>  bi*bj = (prod_sign * basis_orient) * basis_k
            # Since basis_orient in {-1, +1}, basis_orient^-1 == basis_orient.
            final_sign = prod_sign * basis_orient
            index_table[i, j] = k
            sign_table[i, j] = final_sign
            struct[i, j, k] = float(final_sign)

    return index_table, sign_table, struct.reshape(dim * dim, dim)


def _grade_signs(grades: Tuple[int, ...], kind: str) -> np.ndarray:
    if kind == "rev":
        return np.array([(-1) ** (k * (k - 1) // 2) for k in grades], dtype=np.float64)
    if kind == "inv":
        return np.array([(-1) ** k for k in grades], dtype=np.float64)
    if kind == "conj":
        return np.array([(-1) ** (k * (k + 1) // 2) for k in grades], dtype=np.float64)
    raise ValueError(f"Unknown involution kind: {kind}")


# ---------------------------------------------------------------------------
# 1b. Exact Cl(3,0) Algebra (8D: full 3D / Pauli Clifford algebra)
#     Basis: (1, e1, e2, e3, e12, e23, e31, e123), metric (+1, +1, +1).
# ---------------------------------------------------------------------------

CL30_METRIC: Tuple[int, ...] = (1, 1, 1)
CL30_BASIS_TUPLES: Tuple[Tuple[int, ...], ...] = (
    (),
    (1,),
    (2,),
    (3,),
    (1, 2),
    (2, 3),
    (3, 1),
    (1, 2, 3),
)
CL30_BASIS_NAMES: Tuple[str, ...] = ("1", "e1", "e2", "e3", "e12", "e23", "e31", "e123")
CL30_GRADES: Tuple[int, ...] = tuple(len(t) for t in CL30_BASIS_TUPLES)

CL30_INDEX_TABLE, CL30_SIGN_TABLE, _CL30_STRUCT_FLAT = _build_oriented_blade_table(
    metric=(0,) + CL30_METRIC,  # generator indices are 1, 2, 3
    basis_tuples=CL30_BASIS_TUPLES,
)
_CL30_REV_SIGNS = _grade_signs(CL30_GRADES, "rev")
_CL30_INV_SIGNS = _grade_signs(CL30_GRADES, "inv")
_CL30_CONJ_SIGNS = _grade_signs(CL30_GRADES, "conj")
_CL30_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _table_mul(
    a: ArrayLike,
    b: ArrayLike,
    dim: int,
    struct_flat: np.ndarray,
    cache: Dict[Tuple[Any, ...], Any],
) -> ArrayLike:
    _check_last_dim(a, dim, "a")
    _check_last_dim(b, dim, "b")
    ut = _is_torch(a) or _is_torch(b)
    if ut:
        batch_shape = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1])
        a_b = a.expand(*batch_shape, dim)
        b_b = b.expand(*batch_shape, dim)
        outer = (a_b.unsqueeze(-1) * b_b.unsqueeze(-2)).reshape(*batch_shape, dim * dim)
        t_mat = _to_table_cache(cache, struct_flat, a_b, True)
        return outer @ t_mat
    batch_shape_np = np.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    a_np = np.broadcast_to(a, (*batch_shape_np, dim))
    b_np = np.broadcast_to(b, (*batch_shape_np, dim))
    outer_np = (a_np[..., :, None] * b_np[..., None, :]).reshape(*batch_shape_np, dim * dim)
    t_mat_np = _to_table_cache(cache, struct_flat, a_np, False)
    return outer_np @ t_mat_np


def _apply_diag_signs(
    a: ArrayLike,
    signs_np: np.ndarray,
    cache: Dict[Tuple[Any, ...], Any],
    cache_tag: str,
) -> ArrayLike:
    ut = _is_torch(a)
    if ut:
        key = ("torch", cache_tag, a.device, a.dtype)
        if key not in cache:
            cache[key] = torch.as_tensor(signs_np, dtype=a.dtype, device=a.device)
        return a * cache[key]
    key = ("np", cache_tag, str(a.dtype))
    if key not in cache:
        cache[key] = signs_np.astype(a.dtype, copy=False)
    return a * cache[key]


def _grade_project(
    a: ArrayLike,
    grade: int,
    grades: Tuple[int, ...],
    cache: Dict[Tuple[Any, ...], Any],
    cache_prefix: str,
) -> ArrayLike:
    max_g = max(grades)
    if grade < 0 or grade > max_g:
        raise ValueError(f"grade must be in [0, {max_g}], got {grade}")
    mask = np.array([1.0 if g == grade else 0.0 for g in grades], dtype=np.float64)
    return _apply_diag_signs(a, mask, cache, f"{cache_prefix}_g{grade}")


def cl30_mul(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Exact ``Cl(3,0)`` geometric product on last dim 8."""
    return _table_mul(a, b, 8, _CL30_STRUCT_FLAT, _CL30_CACHE)


def cl30_rev(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0)`` reversion: flips sign on grades 2 and 3."""
    _check_last_dim(a, 8, "a")
    return _apply_diag_signs(a, _CL30_REV_SIGNS, _CL30_CACHE, "cl30_rev")


def cl30_grade_involution(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0)`` grade involution: flips sign on odd grades (1, 3)."""
    _check_last_dim(a, 8, "a")
    return _apply_diag_signs(a, _CL30_INV_SIGNS, _CL30_CACHE, "cl30_inv")


def cl30_clifford_conj(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0)`` Clifford conjugation: ``rev(grade_involution(a))``."""
    _check_last_dim(a, 8, "a")
    return _apply_diag_signs(a, _CL30_CONJ_SIGNS, _CL30_CACHE, "cl30_conj")


def cl30_grade_project(a: ArrayLike, grade: int) -> ArrayLike:
    """Project a ``Cl(3,0)`` multivector onto a single grade ``k in {0, 1, 2, 3}``."""
    _check_last_dim(a, 8, "a")
    return _grade_project(a, grade, CL30_GRADES, _CL30_CACHE, "cl30")


def cl30_comm(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """``Cl(3,0)`` commutator ``[a, b] = ab - ba``."""
    return cl30_mul(a, b) - cl30_mul(b, a)


def cl30_anticomm(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """``Cl(3,0)`` anticommutator ``{a, b} = ab + ba``."""
    return cl30_mul(a, b) + cl30_mul(b, a)


def cl30_norm_sq(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0)`` squared norm ``sum_i a_i^2 == (a * rev(a))_0``."""
    _check_last_dim(a, 8, "a")
    return _dot_last(a, a, _is_torch(a), keepdims=False)


def cl30_embed_even(q: ArrayLike) -> ArrayLike:
    """Embed ``Cl+(3,0) ~= H`` ``(1, i, j, k)`` into ``Cl(3,0)`` via ``(1, -e23, -e31, -e12)``."""
    _check_last_dim(q, 4, "q")
    ut = _is_torch(q)
    q0, q1, q2, q3 = _unbind_last(q, ut)
    z = _zeros_like(q0, ut)
    return _stack_last((q0, z, z, z, -q3, -q1, -q2, z), ut)


def cl30_extract_even(x: ArrayLike) -> ArrayLike:
    """Extract ``Cl+(3,0) ~= H`` coordinates ``(1, -e23, -e31, -e12)`` from ``Cl(3,0)``."""
    _check_last_dim(x, 8, "x")
    ut = _is_torch(x)
    comps = _unbind_last(x, ut)
    return _stack_last((comps[0], -comps[5], -comps[6], -comps[4]), ut)


# ---------------------------------------------------------------------------
# 1c. Exact Cl(3,0,1) Projective Geometric Algebra (16D)
#     Degenerate metric: e0^2 = 0, e1^2 = e2^2 = e3^2 = +1.
# ---------------------------------------------------------------------------

CL301_METRIC: Tuple[int, ...] = (0, 1, 1, 1)
CL301_BASIS_TUPLES: Tuple[Tuple[int, ...], ...] = (
    # Grade 0 (1)
    (),
    # Grade 1 (4)
    (0,),
    (1,),
    (2,),
    (3,),
    # Grade 2 (6): ideal (e0i) + Euclidean cyclic (e12, e23, e31)
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (2, 3),
    (3, 1),
    # Grade 3 (4)
    (0, 1, 2),
    (0, 2, 3),
    (0, 3, 1),
    (1, 2, 3),
    # Grade 4 (1): pseudoscalar e0123 (satisfies I^2 = 0)
    (0, 1, 2, 3),
)
CL301_BASIS_NAMES: Tuple[str, ...] = (
    "1",
    "e0", "e1", "e2", "e3",
    "e01", "e02", "e03", "e12", "e23", "e31",
    "e012", "e023", "e031", "e123",
    "e0123",
)
CL301_GRADES: Tuple[int, ...] = tuple(len(t) for t in CL301_BASIS_TUPLES)

CL301_INDEX_TABLE, CL301_SIGN_TABLE, _CL301_STRUCT_FLAT = _build_oriented_blade_table(
    metric=CL301_METRIC,
    basis_tuples=CL301_BASIS_TUPLES,
)
_CL301_REV_SIGNS = _grade_signs(CL301_GRADES, "rev")
_CL301_INV_SIGNS = _grade_signs(CL301_GRADES, "inv")
_CL301_CONJ_SIGNS = _grade_signs(CL301_GRADES, "conj")
_CL301_NONIDEAL_MASK = np.array([0.0 if 0 in t else 1.0 for t in CL301_BASIS_TUPLES], dtype=np.float64)
_CL301_CACHE: Dict[Tuple[Any, ...], Any] = {}


def cl301_mul(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Exact ``Cl(3,0,1)`` PGA geometric product on last dim 16 (``e0^2 = 0``)."""
    return _table_mul(a, b, 16, _CL301_STRUCT_FLAT, _CL301_CACHE)


def cl301_rev(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0,1)`` reversion: flips sign on grades 2 and 3."""
    _check_last_dim(a, 16, "a")
    return _apply_diag_signs(a, _CL301_REV_SIGNS, _CL301_CACHE, "cl301_rev")


def cl301_grade_involution(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0,1)`` grade involution: flips sign on odd grades (1, 3)."""
    _check_last_dim(a, 16, "a")
    return _apply_diag_signs(a, _CL301_INV_SIGNS, _CL301_CACHE, "cl301_inv")


def cl301_clifford_conj(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0,1)`` Clifford conjugation: ``rev(grade_involution(a))``."""
    _check_last_dim(a, 16, "a")
    return _apply_diag_signs(a, _CL301_CONJ_SIGNS, _CL301_CACHE, "cl301_conj")


def cl301_grade_project(a: ArrayLike, grade: int) -> ArrayLike:
    """Project a ``Cl(3,0,1)`` multivector onto grade ``k in {0, 1, 2, 3, 4}``."""
    _check_last_dim(a, 16, "a")
    return _grade_project(a, grade, CL301_GRADES, _CL301_CACHE, "cl301")


def cl301_comm(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """``Cl(3,0,1)`` commutator ``[a, b] = ab - ba``."""
    return cl301_mul(a, b) - cl301_mul(b, a)


def cl301_norm_sq(a: ArrayLike) -> ArrayLike:
    """``Cl(3,0,1)`` PGA semi-norm squared ``(a * rev(a))_0`` (vanishes on ideal blades)."""
    _check_last_dim(a, 16, "a")
    ut = _is_torch(a)
    masked = _apply_diag_signs(a, _CL301_NONIDEAL_MASK, _CL301_CACHE, "cl301_nonideal")
    return _dot_last(masked, masked, ut, keepdims=False)


# ---------------------------------------------------------------------------
# 1d. Exact Cl(1,3) Spacetime Algebra (STA) Hook (16D)
#     Mostly-minus Minkowski metric: e0^2 = +1, e1^2 = e2^2 = e3^2 = -1.
# ---------------------------------------------------------------------------

CL13_METRIC: Tuple[int, ...] = (1, -1, -1, -1)
CL13_BASIS_TUPLES: Tuple[Tuple[int, ...], ...] = CL301_BASIS_TUPLES
CL13_BASIS_NAMES: Tuple[str, ...] = CL301_BASIS_NAMES
CL13_GRADES: Tuple[int, ...] = CL301_GRADES

CL13_INDEX_TABLE, CL13_SIGN_TABLE, _CL13_STRUCT_FLAT = _build_oriented_blade_table(
    metric=CL13_METRIC,
    basis_tuples=CL13_BASIS_TUPLES,
)
_CL13_REV_SIGNS = _grade_signs(CL13_GRADES, "rev")
_CL13_INV_SIGNS = _grade_signs(CL13_GRADES, "inv")
_CL13_CONJ_SIGNS = _grade_signs(CL13_GRADES, "conj")
_CL13_CACHE: Dict[Tuple[Any, ...], Any] = {}


def cl13_mul(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """Exact ``Cl(1,3)`` Spacetime Algebra geometric product on last dim 16."""
    return _table_mul(a, b, 16, _CL13_STRUCT_FLAT, _CL13_CACHE)


def cl13_rev(a: ArrayLike) -> ArrayLike:
    """``Cl(1,3)`` reversion: flips sign on grades 2 and 3."""
    _check_last_dim(a, 16, "a")
    return _apply_diag_signs(a, _CL13_REV_SIGNS, _CL13_CACHE, "cl13_rev")


def cl13_grade_involution(a: ArrayLike) -> ArrayLike:
    """``Cl(1,3)`` grade involution: flips sign on odd grades (1, 3)."""
    _check_last_dim(a, 16, "a")
    return _apply_diag_signs(a, _CL13_INV_SIGNS, _CL13_CACHE, "cl13_inv")


def cl13_clifford_conj(a: ArrayLike) -> ArrayLike:
    """``Cl(1,3)`` Clifford conjugation: ``rev(grade_involution(a))``."""
    _check_last_dim(a, 16, "a")
    return _apply_diag_signs(a, _CL13_CONJ_SIGNS, _CL13_CACHE, "cl13_conj")


def cl13_grade_project(a: ArrayLike, grade: int) -> ArrayLike:
    """Project a ``Cl(1,3)`` multivector onto grade ``k in {0, 1, 2, 3, 4}``."""
    _check_last_dim(a, 16, "a")
    return _grade_project(a, grade, CL13_GRADES, _CL13_CACHE, "cl13")


def cl13_comm(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    """``Cl(1,3)`` commutator ``[a, b] = ab - ba``."""
    return cl13_mul(a, b) - cl13_mul(b, a)


def cl13_minkowski_norm_sq(a: ArrayLike) -> ArrayLike:
    """``Cl(1,3)`` scalar Minkowski form ``(a * rev(a))_0`` (indefinite quadratic form)."""
    _check_last_dim(a, 16, "a")
    return cl13_mul(a, cl13_rev(a))[..., 0]


# ---------------------------------------------------------------------------
# 2. Exact Rational Cayley Rotor Step (ZERO sqrt, ZERO LayerNorm)
# ---------------------------------------------------------------------------


def _prepare_half_dt(dt: Any, ref: Any, use_torch: bool) -> Any:
    half_dt = 0.5 * dt
    if use_torch and isinstance(half_dt, torch.Tensor) and half_dt.ndim > ref.ndim:
        half_dt = half_dt.squeeze(-1)
    if (not use_torch) and isinstance(half_dt, np.ndarray) and half_dt.ndim > ref.ndim:
        half_dt = np.squeeze(half_dt, axis=-1)
    return half_dt


def cayley_rotor_step(
    M: ArrayLike,
    Omega: ArrayLike,
    dt: Union[float, ArrayLike],
) -> ArrayLike:
    """Exact sqrt-free Cayley rotor conjugation ``R_raw * M * rev(R_raw) / (1 + |v|^2)``.

    Uses exact de Groote 8-mult products with ``R_raw = (1, 0.5*dt*Omega_vec)``.
    Because ``||R_raw||^2 = 1 + |v|^2``, dividing once by ``1 + |v|^2`` computes
    the exact orthogonal rotation ``R M ~R`` with zero ``sqrt`` and preserves
    ``||M||`` to machine precision across hundreds of steps with zero LayerNorm.
    """
    _check_last_dim(M, 4, "M")
    _check_last_dim(Omega, 4, "Omega")
    ut = _is_torch(M) or _is_torch(Omega) or _is_torch(dt)
    _, o1, o2, o3 = _unbind_last(Omega, ut)
    half_dt = _prepare_half_dt(dt, o1, ut)
    v1, v2, v3 = half_dt * o1, half_dt * o2, half_dt * o3
    ones = _ones_like(v1, ut)
    R_raw = _stack_last((ones, v1, v2, v3), ut)
    denom = ones + (v1 * v1 + v2 * v2 + v3 * v3)
    inv_denom = (1.0 / denom).unsqueeze(-1) if ut else (1.0 / denom)[..., None]
    rm = clifford_mul_degroote(R_raw, M)
    rmr = clifford_mul_degroote(rm, clifford_rev(R_raw))
    return rmr * inv_denom


def cayley_rotor_rational(
    M: ArrayLike,
    Omega: ArrayLike,
    dt: Union[float, ArrayLike],
) -> ArrayLike:
    """Closed-form rational Cayley rotor step (explicit ``(1 - |v|^2)/(1 + |v|^2)``).

    For ``M = (m0, m)`` and ``v = 0.5 * dt * Omega_{1:4}``:
      ``m0' = m0``
      ``m'  = ((1 - |v|^2) m + 2 (v x m) + 2 (v . m) v) / (1 + |v|^2)``

    Completely avoids ``sqrt`` and preserves ``||M||`` and ``||m||`` identically.
    Matches ``cayley_rotor_step`` to machine precision.
    """
    _check_last_dim(M, 4, "M")
    _check_last_dim(Omega, 4, "Omega")
    ut = _is_torch(M) or _is_torch(Omega) or _is_torch(dt)
    m0 = M[..., :1]
    m = M[..., 1:]
    o = Omega[..., 1:]
    half_dt = _prepare_half_dt(dt, o[..., 0], ut)
    if ut and isinstance(half_dt, torch.Tensor):
        half_dt_exp = half_dt.unsqueeze(-1)
    elif (not ut) and isinstance(half_dt, np.ndarray):
        half_dt_exp = half_dt[..., None]
    else:
        half_dt_exp = half_dt

    v = half_dt_exp * o
    v_sq = _dot_last(v, v, ut, keepdims=True)
    v_dot_m = _dot_last(v, m, ut, keepdims=True)
    v_cross_m = _cross3(v, m, ut)
    inv_denom = 1.0 / (1.0 + v_sq)
    m_next = ((1.0 - v_sq) * m + 2.0 * v_cross_m + 2.0 * v_dot_m * v) * inv_denom
    if ut:
        return torch.cat((m0, m_next), dim=-1)
    return np.concatenate((m0, m_next), axis=-1)


def rodrigues_cayley_rotor_step(
    M: ArrayLike,
    Omega: ArrayLike,
    dt: Union[float, ArrayLike],
) -> ArrayLike:
    """Fused square-root-free Rodrigues-Cayley rotor step (better small-angle accuracy).

    For ``M = (m0, m)`` and ``v = 0.5 * dt * Omega_{1:4}``:
      ``m0' = m0``
      ``m'  = m + (2 / (1 + |v|^2)) * (v x m + v x (v x m))``

    Algebraically identical to ``cayley_rotor_rational`` and ``cayley_rotor_step``,
    requires zero ``sqrt``, avoids ``1 - |v|^2`` cancellation as ``|v| -> 0``, and
    preserves ``||M||`` and ``||m||`` to machine precision across ``K = 1..512`` steps.
    """
    _check_last_dim(M, 4, "M")
    _check_last_dim(Omega, 4, "Omega")
    ut = _is_torch(M) or _is_torch(Omega) or _is_torch(dt)
    m0 = M[..., :1]
    m = M[..., 1:]
    o = Omega[..., 1:]
    half_dt = _prepare_half_dt(dt, o[..., 0], ut)
    if ut and isinstance(half_dt, torch.Tensor):
        half_dt_exp = half_dt.unsqueeze(-1)
    elif (not ut) and isinstance(half_dt, np.ndarray):
        half_dt_exp = half_dt[..., None]
    else:
        half_dt_exp = half_dt

    v = half_dt_exp * o
    v_sq = _dot_last(v, v, ut, keepdims=True)
    vx_m = _cross3(v, m, ut)
    vx_vx_m = _cross3(v, vx_m, ut)
    coeff = 2.0 / (1.0 + v_sq)
    m_next = m + coeff * (vx_m + vx_vx_m)
    if ut:
        return torch.cat((m0, m_next), dim=-1)
    return np.concatenate((m0, m_next), axis=-1)


# ---------------------------------------------------------------------------
# 3. GENERIC / Metriplectic Brackets & Strict Verification Hooks
# ---------------------------------------------------------------------------


def conservative_bracket(
    M: ArrayLike, H_eff: ArrayLike, gamma: Union[float, ArrayLike] = 1.0
) -> ArrayLike:
    """Lie-Poisson conservative bracket ``dM_cons = 0.5 * gamma * [H_eff, M]``.

    On pure bivectors ``M = (0, m), H_eff = (0, h)`` this equals ``(0, gamma * (h x m))``.
    Satisfies both ``m . dM_cons = 0`` (Casimir) and ``h . dM_cons = 0`` (energy).
    """
    return 0.5 * gamma * clifford_comm(H_eff, M)


def dissipative_bracket(
    M: ArrayLike, H_eff: ArrayLike, alpha: Union[float, ArrayLike] = 1.0
) -> ArrayLike:
    """PSD Gilbert/metric dissipative bracket ``dM_diss = -alpha * m x (m x h)``.

    Equivalently ``0.25 * alpha * [[M, H_eff], M] = alpha * (|m|^2 h - (m . h) m)``
    on pure bivectors. Satisfies ``m . dM_diss = 0`` (Casimir degeneracy) and
    ``h . dM_diss = alpha * |m x h|^2 >= 0`` (strict Lyapunov descent ``dF/dt <= 0``).
    """
    _check_last_dim(M, 4, "M")
    _check_last_dim(H_eff, 4, "H_eff")
    ut = _is_torch(M) or _is_torch(H_eff)
    m = M[..., 1:]
    h = H_eff[..., 1:]
    d_vec = -alpha * _cross3(m, _cross3(m, h, ut), ut)
    z = _zeros_like(M[..., :1], ut)
    if ut:
        return torch.cat((z, d_vec), dim=-1)
    return np.concatenate((z, d_vec), axis=-1)


def metriplectic_generator(
    M: ArrayLike,
    H_eff: ArrayLike,
    gamma: Union[float, ArrayLike] = 1.0,
    alpha: Union[float, ArrayLike] = 0.5,
) -> ArrayLike:
    """Effective Cayley generator ``Omega = gamma * H_eff + 0.5 * alpha * [M, H_eff]``.

    Its infinitesimal action ``dm/dt = Omega_vec x m`` equals the exact textbook
    Landau-Lifshitz-Gilbert equation:
      ``dm/dt = gamma * (h x m) - alpha * m x (m x h)``
    with strict Lyapunov descent ``dF/dt = -<h, dm/dt> = -alpha * |m x h|^2 <= 0``.
    """
    return gamma * H_eff + 0.5 * alpha * clifford_comm(M, H_eff)


def equilibrium_residual(M: ArrayLike, H_eff: ArrayLike) -> ArrayLike:
    """Pointwise stationarity residual ``||[M, H_eff]||`` (0 at fixed points on S^2)."""
    comm = clifford_comm(M, H_eff)
    return _vec_norm(comm, _is_torch(comm), keepdims=False)


def verify_generic_conditions(
    M: ArrayLike,
    H_eff: ArrayLike,
    gamma: float = 1.0,
    alpha: float = 0.5,
    tol: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify exact GENERIC orthogonality, degeneracy, and PSD metric conditions.

    Checks on the bivector manifold ``S^2``:
    1. ``M . dM_cons == 0`` (norm/Casimir conservation by Poisson bracket)
    2. ``M . dM_diss == 0`` (norm/Casimir degeneracy of metric bracket)
    3. ``H_eff . dM_cons == 0`` (energy conservation by Poisson bracket)
    4. ``H_eff . dM_diss >= -tol`` (non-negative entropy production / ``dF/dt <= 0``)
    5. Metric operator ``G_M = |m|^2 I - m m^T`` is symmetric PSD with null vector ``m``.
    """
    ut = _is_torch(M) or _is_torch(H_eff)
    if ut:
        m_np = M.detach().to(device="cpu", dtype=torch.float64).numpy()
        h_np = H_eff.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        m_np = np.asarray(M, dtype=np.float64)
        h_np = np.asarray(H_eff, dtype=np.float64)

    if tol is None:
        tol = 1e-11

    d_cons = conservative_bracket(m_np, h_np, gamma=gamma)
    d_diss = dissipative_bracket(m_np, h_np, alpha=alpha)

    mv = m_np[..., 1:]
    hv = h_np[..., 1:]
    dc = d_cons[..., 1:]
    dd = d_diss[..., 1:]

    m_dot_cons = float(np.max(np.abs(np.sum(mv * dc, axis=-1))))
    m_dot_diss = float(np.max(np.abs(np.sum(mv * dd, axis=-1))))
    h_dot_cons = float(np.max(np.abs(np.sum(hv * dc, axis=-1))))
    h_dot_diss_vals = np.sum(hv * dd, axis=-1)
    min_h_dot_diss = float(np.min(h_dot_diss_vals))

    # Compare infinitesimal generator action vs explicit brackets
    omega = metriplectic_generator(m_np, h_np, gamma=gamma, alpha=alpha)
    inf_action = np.cross(omega[..., 1:], mv)
    bracket_sum = dc + dd
    generator_match_err = float(np.max(np.abs(inf_action - bracket_sum)))

    # Metric matrix G_m = (|m|^2 I - m m^T) symmetry, PSD, and m in ker(G_m)
    flat_m = mv.reshape(-1, 3)
    sample_idx = np.linspace(0, flat_m.shape[0] - 1, num=min(16, flat_m.shape[0]), dtype=int)
    max_asym = 0.0
    min_eig = float("inf")
    max_null_res = 0.0
    eye3 = np.eye(3, dtype=np.float64)
    for idx in sample_idx:
        vec = flat_m[idx]
        g_mat = float(np.dot(vec, vec)) * eye3 - np.outer(vec, vec)
        max_asym = max(max_asym, float(np.max(np.abs(g_mat - g_mat.T))))
        eigs = np.linalg.eigvalsh(g_mat)
        min_eig = min(min_eig, float(np.min(eigs)))
        max_null_res = max(max_null_res, float(np.linalg.norm(g_mat @ vec)))

    all_passed = bool(
        m_dot_cons <= tol
        and m_dot_diss <= tol
        and h_dot_cons <= tol
        and min_h_dot_diss >= -tol
        and generator_match_err <= tol
        and max_asym <= tol
        and min_eig >= -tol
        and max_null_res <= tol
    )
    return {
        "passed": all_passed,
        "tol": float(tol),
        "max_m_dot_cons": m_dot_cons,
        "max_m_dot_diss": m_dot_diss,
        "max_h_dot_cons": h_dot_cons,
        "min_h_dot_diss": min_h_dot_diss,
        "max_generator_match_err": generator_match_err,
        "metric_max_asym": max_asym,
        "metric_min_eig": min_eig,
        "metric_max_null_residual": max_null_res,
    }


def _orth_complement_projector_np(vectors: Sequence[np.ndarray], dim: int) -> np.ndarray:
    """Build symmetric orthogonal projector onto ``span(vectors)^perp`` in ``R^dim``."""
    valid = [np.asarray(v, dtype=np.float64).reshape(dim) for v in vectors]
    basis_cols: List[np.ndarray] = []
    for vec in valid:
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-14:
            basis_cols.append(vec / nrm)
    if not basis_cols:
        return np.eye(dim, dtype=np.float64)
    mat = np.column_stack(basis_cols)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    keep = s > 1e-12 * max(1.0, float(s[0]))
    if not np.any(keep):
        return np.eye(dim, dtype=np.float64)
    q = u[:, keep]
    return np.eye(dim, dtype=np.float64) - q @ q.T


def project_two_generator_generic_operators(
    L_raw: Any,
    M_raw: Any,
    grad_E: Any,
    grad_S: Any,
    casimir_grads: Optional[Sequence[Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact two-generator GENERIC operators ``(L, M)`` by orthogonal projection.

    Guarantees identically:
    - ``L = -L^T`` (skew Poisson operator) and ``L @ grad_S = 0``
    - ``M = M^T >= 0`` (symmetric PSD friction operator) and ``M @ grad_E = 0``
    - ``L @ grad_C = 0`` and ``M @ grad_C = 0`` for every Casimir gradient in ``casimir_grads``
    - First Law ``dE/dt = grad_E^T (L grad_E + M grad_S) = 0``
    - Second Law ``dS/dt = grad_S^T (L grad_E + M grad_S) >= 0``.
    """
    ge = np.asarray(grad_E, dtype=np.float64).reshape(-1)
    gs = np.asarray(grad_S, dtype=np.float64).reshape(-1)
    dim = ge.size
    if gs.size != dim:
        raise ValueError(f"grad_E size ({dim}) != grad_S size ({gs.size})")

    l_in = np.asarray(L_raw, dtype=np.float64)
    m_in = np.asarray(M_raw, dtype=np.float64)
    if l_in.shape != (dim, dim) or m_in.shape != (dim, dim):
        raise ValueError(f"Expected operator matrices of shape {(dim, dim)}")

    # Enforce raw skew-symmetry on L and raw symmetric PSD on M
    l_skew = 0.5 * (l_in - l_in.T)
    m_sym = 0.5 * (m_in + m_in.T)
    eigvals, eigvecs = np.linalg.eigh(m_sym)
    m_psd = (eigvecs * np.maximum(eigvals, 0.0)[None, :]) @ eigvecs.T

    cas_list = list(casimir_grads) if casimir_grads is not None else []
    p_l = _orth_complement_projector_np([gs, *cas_list], dim)
    p_m = _orth_complement_projector_np([ge, *cas_list], dim)
    l_exact = p_l @ l_skew @ p_l
    m_exact = p_m @ m_psd @ p_m
    # Re-symmetrize / re-skew to eliminate 1e-16 roundoff asymmetry
    l_exact = 0.5 * (l_exact - l_exact.T)
    m_exact = 0.5 * (m_exact + m_exact.T)
    return l_exact, m_exact


def two_generator_generic_rhs(
    L: Any,
    M: Any,
    grad_E: Any,
    grad_S: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute full two-generator GENERIC RHS ``dz/dt = L grad_E + M grad_S``.

    Returns ``(dz_total, dz_reversible, dz_irreversible)``.
    """
    l_np = np.asarray(L, dtype=np.float64)
    m_np = np.asarray(M, dtype=np.float64)
    ge = np.asarray(grad_E, dtype=np.float64).reshape(-1)
    gs = np.asarray(grad_S, dtype=np.float64).reshape(-1)
    dz_rev = l_np @ ge
    dz_irr = m_np @ gs
    return dz_rev + dz_irr, dz_rev, dz_irr


def verify_two_generator_generic(
    L: Any,
    M: Any,
    grad_E: Any,
    grad_S: Any,
    casimir_grads: Optional[Sequence[Any]] = None,
    tol: float = 1e-11,
) -> Dict[str, Any]:
    """Verify full two-generator Grmela-Oettinger GENERIC axioms on ``(L, M, grad_E, grad_S)``."""
    l_np = np.asarray(L, dtype=np.float64)
    m_np = np.asarray(M, dtype=np.float64)
    ge = np.asarray(grad_E, dtype=np.float64).reshape(-1)
    gs = np.asarray(grad_S, dtype=np.float64).reshape(-1)
    dz, _, _ = two_generator_generic_rhs(l_np, m_np, ge, gs)

    l_skew_err = float(np.max(np.abs(l_np + l_np.T)))
    m_sym_err = float(np.max(np.abs(m_np - m_np.T)))
    m_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (m_np + m_np.T))))
    degen_l_s = float(np.linalg.norm(l_np @ gs))
    degen_m_e = float(np.linalg.norm(m_np @ ge))
    dE_dt = float(np.dot(ge, dz))
    dS_dt = float(np.dot(gs, dz))

    cas_l_max = 0.0
    cas_m_max = 0.0
    cas_dC_max = 0.0
    if casimir_grads is not None:
        for gc_raw in casimir_grads:
            gc = np.asarray(gc_raw, dtype=np.float64).reshape(-1)
            cas_l_max = max(cas_l_max, float(np.linalg.norm(l_np @ gc)))
            cas_m_max = max(cas_m_max, float(np.linalg.norm(m_np @ gc)))
            cas_dC_max = max(cas_dC_max, abs(float(np.dot(gc, dz))))

    passed = bool(
        l_skew_err <= tol
        and m_sym_err <= tol
        and m_min_eig >= -tol
        and degen_l_s <= tol
        and degen_m_e <= tol
        and abs(dE_dt) <= tol
        and dS_dt >= -tol
        and cas_l_max <= tol
        and cas_m_max <= tol
        and cas_dC_max <= tol
    )
    return {
        "passed": passed,
        "tol": float(tol),
        "l_skew_err": l_skew_err,
        "m_sym_err": m_sym_err,
        "m_min_eig": m_min_eig,
        "degen_L_gradS": degen_l_s,
        "degen_M_gradE": degen_m_e,
        "dE_dt": dE_dt,
        "dS_dt": dS_dt,
        "casimir_L_max": cas_l_max,
        "casimir_M_max": cas_m_max,
        "casimir_dC_max": cas_dC_max,
    }


def anderson_fixed_point_solve_np(
    step_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iter: int = 40,
    tol: float = 1e-8,
    m_hist: int = 5,
    reg: float = 1e-10,
    beta: float = 1.0,
    retract_sphere: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Type-II Anderson-accelerated fixed-point solver (pure NumPy, zero LayerNorm).

    When ``retract_sphere=True`` and ``x0.shape[-1] == 4``, preserves exact
    pure-bivector unit-sphere normalization by rescaling the bivector part only
    to match the initial per-spinor radius (no mean-centering, no affine scale).
    """
    x = np.array(x0, dtype=np.float64, copy=True)
    orig_shape = x.shape
    is_bivector_s2 = retract_sphere and (orig_shape[-1] == 4)
    if is_bivector_s2:
        radii = np.linalg.norm(x0[..., 1:], axis=-1, keepdims=True)

    def _retract(z: np.ndarray) -> np.ndarray:
        if not is_bivector_s2:
            return z
        out = np.array(z, copy=True)
        out[..., 0] = 0.0
        nrm = np.maximum(np.linalg.norm(out[..., 1:], axis=-1, keepdims=True), 1e-15)
        out[..., 1:] = out[..., 1:] * (radii / nrm)
        return out

    x_hist: List[np.ndarray] = []
    f_hist: List[np.ndarray] = []
    residuals: List[float] = []
    converged = False

    for k in range(max_iter):
        gx = step_fn(x)
        fx = gx - x
        res = float(np.linalg.norm(fx.reshape(-1)) / max(1.0, math.sqrt(fx.size)))
        residuals.append(res)
        if res <= tol:
            x = _retract(gx)
            converged = True
            break

        x_hist.append(x.reshape(-1).copy())
        f_hist.append(fx.reshape(-1).copy())
        if len(x_hist) > m_hist + 1:
            x_hist.pop(0)
            f_hist.pop(0)

        if len(x_hist) >= 2:
            mk = len(x_hist) - 1
            dx = np.column_stack([x_hist[i + 1] - x_hist[i] for i in range(mk)])
            df = np.column_stack([f_hist[i + 1] - f_hist[i] for i in range(mk)])
            gram = df.T @ df
            trace_avg = float(np.trace(gram)) / float(mk)
            ridge = reg * trace_avg if trace_avg > 0.0 else 1e-30
            gram += max(ridge, 1e-30) * np.eye(mk)
            rhs = df.T @ f_hist[-1]
            try:
                gamma_aa = np.linalg.solve(gram, rhs)
                x_aa = x_hist[-1] - dx @ gamma_aa
                f_aa = f_hist[-1] - df @ gamma_aa
                cand = (x_aa + beta * f_aa).reshape(orig_shape)
                x = _retract(cand)
            except np.linalg.LinAlgError:
                x = _retract(gx)
        else:
            x = _retract(gx)

    return x, {
        "iterations": len(residuals),
        "converged": converged,
        "final_residual": residuals[-1] if residuals else 0.0,
        "residuals": residuals,
    }


def _build_forbidden_norm_classes() -> Tuple[type, ...]:
    if not HAS_TORCH:
        return ()
    names = (
        "LayerNorm",
        "RMSNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "LazyBatchNorm1d",
        "LazyBatchNorm2d",
        "LazyBatchNorm3d",
        "SyncBatchNorm",
        "GroupNorm",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
        "LazyInstanceNorm1d",
        "LazyInstanceNorm2d",
        "LazyInstanceNorm3d",
        "LocalResponseNorm",
        "CrossMapLRN2d",
    )
    classes: List[type] = []
    for nm in names:
        cls = getattr(nn, nm, None)
        if isinstance(cls, type):
            classes.append(cls)
    return tuple(classes)


_FORBIDDEN_NORM_CLASSES: Tuple[type, ...] = _build_forbidden_norm_classes()
_FORBIDDEN_NORM_TOKENS: Tuple[str, ...] = (
    "layernorm",
    "rmsnorm",
    "batchnorm",
    "groupnorm",
    "instancenorm",
    "localresponsenorm",
)


def assert_zero_layernorm(model: Any) -> None:
    """Strictly assert that zero normalization layers exist anywhere in ``model``.

    Forbids ``LayerNorm``, ``RMSNorm``, ``BatchNorm*``, ``GroupNorm``,
    ``InstanceNorm*``, and ``LocalResponseNorm`` (both by class check when
    PyTorch is installed and by case-insensitive class-name token matching).
    Also supports duck-typed mock modules exposing ``.named_modules()``.
    """
    if not hasattr(model, "named_modules"):
        raise TypeError("model must be a torch.nn.Module (or expose named_modules())")
    for name, mod in model.named_modules():
        if _FORBIDDEN_NORM_CLASSES and isinstance(mod, _FORBIDDEN_NORM_CLASSES):
            raise AssertionError(
                f"Forbidden normalization layer found at '{name}': {type(mod).__name__}"
            )
        cls_name = type(mod).__name__.lower()
        for tok in _FORBIDDEN_NORM_TOKENS:
            if tok in cls_name:
                raise AssertionError(
                    f"Forbidden normalization-like layer found at '{name}': {type(mod).__name__}"
                )


# ---------------------------------------------------------------------------
# 4. Reference pure-NumPy Metriplectic Rollout (for CPU/CI verification)
# ---------------------------------------------------------------------------


@dataclass
class RolloutDiagnostics:
    """Diagnostics captured across a multi-step Metriplectic Clifford v2 rollout."""

    energies: List[float] = field(default_factory=list)
    eq_residuals: List[float] = field(default_factory=list)
    step_deltas: List[float] = field(default_factory=list)
    norm_drifts: List[float] = field(default_factory=list)
    alpha_schedule: List[float] = field(default_factory=list)
    dt_schedule: List[float] = field(default_factory=list)
    monotone_drops: int = 0
    total_steps: int = 0

    @property
    def max_norm_drift(self) -> float:
        return max(self.norm_drifts, default=0.0)


def _softplus_np(x: float) -> float:
    if x > 40.0:
        return x
    if x < -40.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def metriplectic_rollout_np(
    M0: np.ndarray,
    energy_and_field_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    n_steps: int,
    gamma: float = 1.0,
    alpha: float = 0.5,
    dt: float = 0.25,
    strict_lyapunov: bool = True,
    use_rational: bool = True,
    rotor_mode: Optional[str] = None,
    max_backtrack: int = 16,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, RolloutDiagnostics]:
    """Pure-NumPy float64 reference Metriplectic Clifford v2 rollout on ``S^2``."""
    M = np.asarray(M0, dtype=np.float64).copy()
    init_norms = np.linalg.norm(M, axis=-1)
    mode = rotor_mode if rotor_mode is not None else ("rodrigues_cayley" if use_rational else "degroote")
    if mode == "rodrigues_cayley":
        rotor_fn = rodrigues_cayley_rotor_step
    elif mode == "rational":
        rotor_fn = cayley_rotor_rational
    elif mode == "degroote":
        rotor_fn = cayley_rotor_step
    else:
        raise ValueError(f"Unsupported rotor_mode '{mode}'")
    diag = RolloutDiagnostics(total_steps=int(n_steps))

    F_curr, H_eff = energy_and_field_fn(M)
    diag.energies.append(float(np.mean(F_curr)))
    diag.eq_residuals.append(float(np.mean(equilibrium_residual(M, H_eff))))

    for _ in range(int(n_steps)):
        omega = metriplectic_generator(M, H_eff, gamma=gamma, alpha=alpha)
        omega_scale = float(np.mean(np.linalg.norm(omega, axis=-1)))
        dt_eff = dt / (1.0 + 0.5 * omega_scale)
        step_factor = 1.0
        if strict_lyapunov:
            f_base = np.asarray(F_curr, dtype=np.float64)
            f_tol = tol * (1.0 + np.abs(f_base))
            for _ in range(max_backtrack):
                M_try = rotor_fn(M, omega, dt_eff * step_factor)
                F_try, _ = energy_and_field_fn(M_try)
                if bool(np.all(np.asarray(F_try) <= f_base + f_tol)):
                    break
                step_factor *= 0.5
            else:
                step_factor = 0.0

        dt_use = dt_eff * step_factor
        M_next = rotor_fn(M, omega, dt_use)
        F_next, H_next = energy_and_field_fn(M_next)

        f_prev_mean = float(np.mean(F_curr))
        f_next_mean = float(np.mean(F_next))
        if f_next_mean <= f_prev_mean + tol * (1.0 + abs(f_prev_mean)):
            diag.monotone_drops += 1

        diag.alpha_schedule.append(float(alpha))
        diag.dt_schedule.append(float(dt_use))
        diag.energies.append(f_next_mean)
        diag.eq_residuals.append(float(np.mean(equilibrium_residual(M_next, H_next))))
        diag.step_deltas.append(float(np.max(np.linalg.norm(M_next - M, axis=-1))))
        diag.norm_drifts.append(float(np.max(np.abs(np.linalg.norm(M_next, axis=-1) - init_norms))))

        M, F_curr, H_eff = M_next, F_next, H_next

    return M, diag


def make_quadratic_energy_np(
    J: np.ndarray, h_ext: np.ndarray
) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Create symmetric quadratic spin-glass energy ``F(M) = -0.5 m^T J m - h^T m`` (NumPy).

    Args:
        J: Coupling matrix ``(C, C)`` (symmetrized internally).
        h_ext: External bivector field ``(..., C, 4)`` or ``(C, 4)`` (scalar part ignored).
    """
    J_sym = 0.5 * (np.asarray(J, dtype=np.float64) + np.asarray(J, dtype=np.float64).T)
    h_vec = np.asarray(h_ext, dtype=np.float64)[..., 1:]

    def _ef(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mv = M[..., 1:]
        # J_sym acts on spinor channel axis -2
        jm = np.einsum("ce,...ed->...cd", J_sym, mv)
        H_vec = jm + h_vec
        F_quad = -0.5 * np.sum(mv * jm, axis=(-1, -2))
        F_ext = -np.sum(h_vec * mv, axis=(-1, -2))
        F_tot = F_quad + F_ext
        H_full = np.concatenate((np.zeros_like(M[..., :1]), H_vec), axis=-1)
        return F_tot, H_full

    return _ef


# ---------------------------------------------------------------------------
# 5. PyTorch Metriplectic Clifford v2 Modules (ZERO LayerNorm)
# ---------------------------------------------------------------------------


def _inv_softplus(y: float) -> float:
    y_c = max(float(y), 1e-6)
    if y_c > 30.0:
        return y_c
    return math.log(math.expm1(y_c))


def _logit(p: float) -> float:
    p_c = min(max(float(p), 1e-5), 1.0 - 1e-5)
    return math.log(p_c / (1.0 - p_c))


if HAS_TORCH:

    def count_params(model: nn.Module) -> int:
        """Count total trainable parameters in a PyTorch module."""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def anderson_fixed_point_solve(
        step_fn: Callable[[torch.Tensor], torch.Tensor],
        x0: torch.Tensor,
        max_iter: int = 32,
        tol: float = 1e-6,
        m_hist: int = 5,
        reg: float = 1e-8,
        beta: float = 1.0,
        retract_sphere: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Type-II Anderson-accelerated fixed-point hook in PyTorch (zero LayerNorm)."""
        x = x0
        orig_shape = x.shape
        flat_n = x.numel()
        is_bivector_s2 = retract_sphere and (orig_shape[-1] == 4)
        radii = x0[..., 1:].norm(dim=-1, keepdim=True) if is_bivector_s2 else None

        def _retract(z: torch.Tensor) -> torch.Tensor:
            if not is_bivector_s2 or radii is None:
                return z
            z0 = torch.zeros_like(z[..., :1])
            zv = z[..., 1:]
            nrm = zv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            return torch.cat((z0, zv * (radii / nrm)), dim=-1)

        x_hist: List[torch.Tensor] = []
        f_hist: List[torch.Tensor] = []
        residuals: List[float] = []
        converged = False

        with torch.no_grad():
            for _ in range(max_iter):
                gx = step_fn(x)
                fx = gx - x
                res = float(fx.norm().item() / max(1.0, math.sqrt(float(flat_n))))
                residuals.append(res)
                if res <= tol:
                    x = _retract(gx)
                    converged = True
                    break

                x_hist.append(x.reshape(-1))
                f_hist.append(fx.reshape(-1))
                if len(x_hist) > m_hist + 1:
                    x_hist.pop(0)
                    f_hist.pop(0)

                if len(x_hist) >= 2:
                    mk = len(x_hist) - 1
                    dx = torch.stack([x_hist[i + 1] - x_hist[i] for i in range(mk)], dim=1)
                    df = torch.stack([f_hist[i + 1] - f_hist[i] for i in range(mk)], dim=1)
                    gram = df.t() @ df
                    trace_avg = float(torch.trace(gram).item()) / float(mk)
                    ridge_floor = 1e-30 if x.dtype == torch.float64 else 1e-20
                    ridge = max(reg * trace_avg, ridge_floor)
                    gram = gram + ridge * torch.eye(mk, device=x.device, dtype=x.dtype)
                    rhs = df.t() @ f_hist[-1]
                    try:
                        gamma_aa = torch.linalg.solve(gram, rhs)
                        x_aa = x_hist[-1] - dx @ gamma_aa
                        f_aa = f_hist[-1] - df @ gamma_aa
                        x = _retract((x_aa + beta * f_aa).reshape(orig_shape))
                    except RuntimeError:
                        x = _retract(gx)
                else:
                    x = _retract(gx)

        return x, {
            "iterations": len(residuals),
            "converged": converged,
            "final_residual": residuals[-1] if residuals else 0.0,
            "residuals": residuals,
        }

    class MetriplecticHopfieldEnergy(nn.Module):
        """Domain-agnostic variational free energy ``F(M)`` with exact ``H_eff = -nabla_M F``.

        Supports symmetric channel coupling ``W``, logsumexp Hopfield attention energy,
        and external field ``h_ext`` — strictly zero normalization layers.
        """

        def __init__(self, n_spinors: int, beta_init: float = 1.0) -> None:
            super().__init__()
            self.n_spinors = int(n_spinors)
            self.W = nn.Parameter(
                torch.randn(n_spinors, n_spinors) / math.sqrt(float(n_spinors))
            )
            self.beta_raw = nn.Parameter(torch.tensor(_inv_softplus(beta_init)))

        def forward(
            self, M: torch.Tensor, h_ext: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Return ``(F_batch, H_eff)`` with ``F_batch.shape == (B,)``."""
            beta = F.softplus(self.beta_raw).clamp_min(1e-4)
            inv_sqrt_d = 1.0 / math.sqrt(3.0 * float(self.n_spinors))
            M_tilde = torch.einsum("bncd,ec->bned", M, self.W)
            dot = torch.einsum("bncd,bmcd->bnm", M_tilde[..., 1:], M_tilde[..., 1:])
            S = beta * dot * inv_sqrt_d
            F_att = -(0.5 / beta) * torch.logsumexp(S, dim=-1).sum(dim=-1)
            P = torch.softmax(S, dim=-1)
            P_sym = 0.5 * (P + P.transpose(-1, -2))
            M_agg = torch.einsum("bnm,bmcd->bncd", P_sym, M_tilde)
            H_att = inv_sqrt_d * torch.einsum("bned,ec->bncd", M_agg, self.W)
            F_ext = -(h_ext[..., 1:] * M[..., 1:]).sum(dim=(-1, -2, -3))
            H_eff = H_att + h_ext
            H_eff = torch.cat((torch.zeros_like(H_eff[..., :1]), H_eff[..., 1:]), dim=-1)
            return F_att + F_ext, H_eff

    class MetriplecticLoopV2(nn.Module):
        """Multi-step Lyapunov & equilibrium contraction loop (zero LayerNorm).

        Directly fixes Phase 1's ``K=3 -> 32`` readout drift by combining:
        - Learnable per-step positive damping ``alpha(k) > 0`` (softplus) and
          adaptive step size ``dt(k) > 0`` (sigmoid * dt_max),
        - Exact rational Cayley rotor updates (sqrt-free, machine-precision norm lock),
        - Per-step Lyapunov energy ``E(M_k)`` and equilibrium residual
          ``||[M_k, H_eff(M_k)]||`` tracking,
        - Optional multi-horizon trajectory return for equilibrium supervision,
        - Optional phantom-gradient truncation (differentiating last ``p`` steps),
        - Optional Anderson-accelerated fixed-point refinement hook.
        """

        def __init__(
            self,
            energy_module: Optional[nn.Module] = None,
            n_spinors: Optional[int] = None,
            K_default: int = 8,
            K_schedule: int = 16,
            alpha_init: float = 0.5,
            alpha_floor: float = 1e-2,
            gamma_init: float = 0.5,
            dt_init: float = 0.25,
            dt_max: float = 0.5,
            strict_lyapunov: bool = True,
            use_rational: bool = True,
            rotor_mode: Optional[str] = None,
            max_backtrack: int = 12,
            phantom_grad_steps: Optional[int] = None,
            use_anderson_eval: bool = False,
            anderson_max_iter: int = 16,
            anderson_tol: float = 1e-6,
            stop_tol: Optional[float] = None,
        ) -> None:
            super().__init__()
            if energy_module is None:
                if n_spinors is None:
                    raise ValueError("Provide either energy_module or n_spinors")
                energy_module = MetriplecticHopfieldEnergy(n_spinors=n_spinors)
            self.energy_module = energy_module
            self.K_default = int(K_default)
            self.K_schedule = max(1, int(K_schedule))
            self.alpha_floor = float(alpha_floor)
            self.dt_max = float(dt_max)
            self.strict_lyapunov = bool(strict_lyapunov)
            self.use_rational = bool(use_rational)
            self.rotor_mode = rotor_mode if rotor_mode is not None else (
                "rodrigues_cayley" if use_rational else "degroote"
            )
            if self.rotor_mode not in {"rodrigues_cayley", "rational", "degroote"}:
                raise ValueError(f"Unsupported rotor_mode '{self.rotor_mode}'")
            self.max_backtrack = int(max_backtrack)
            self.phantom_grad_steps = phantom_grad_steps
            self.use_anderson_eval = bool(use_anderson_eval)
            self.anderson_max_iter = int(anderson_max_iter)
            self.anderson_tol = float(anderson_tol)
            self.stop_tol = stop_tol

            self.alpha_raw = nn.Parameter(
                torch.full((self.K_schedule,), _inv_softplus(max(alpha_init - alpha_floor, 1e-3)))
            )
            self.dt_raw = nn.Parameter(
                torch.full((self.K_schedule,), _logit(dt_init / self.dt_max))
            )
            self.gamma_raw = nn.Parameter(torch.full((self.K_schedule,), float(gamma_init)))

        def get_step_params(self, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            idx = min(int(k), self.K_schedule - 1)
            alpha_k = F.softplus(self.alpha_raw[idx]) + self.alpha_floor
            dt_k = torch.sigmoid(self.dt_raw[idx]) * self.dt_max
            gamma_k = self.gamma_raw[idx]
            return alpha_k, dt_k, gamma_k

        def _rotor(self, M: torch.Tensor, Omega: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
            if self.rotor_mode == "rodrigues_cayley":
                return rodrigues_cayley_rotor_step(M, Omega, dt)
            if self.rotor_mode == "rational":
                return cayley_rotor_rational(M, Omega, dt)
            return cayley_rotor_step(M, Omega, dt)

        def _single_step(
            self,
            M: torch.Tensor,
            h_ext: torch.Tensor,
            k: int,
            F_curr: Optional[torch.Tensor],
            H_eff: Optional[torch.Tensor],
            tol: float,
            energy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ef = self.energy_module if energy_fn is None else energy_fn
            if F_curr is None or H_eff is None:
                F_curr, H_eff = ef(M, h_ext)

            alpha_k, dt_k, gamma_k = self.get_step_params(k)
            omega = metriplectic_generator(M, H_eff, gamma=gamma_k, alpha=alpha_k)
            omega_scale = omega.norm(dim=-1).detach().mean()
            dt_eff = dt_k / (1.0 + 0.5 * omega_scale)

            if self.strict_lyapunov:
                step_factor = 1.0
                with torch.no_grad():
                    f_base = F_curr.detach()
                    f_tol = tol * (1.0 + f_base.abs())
                    for _ in range(self.max_backtrack):
                        m_try = self._rotor(M.detach(), omega.detach(), dt_eff.detach() * step_factor)
                        f_try, _ = ef(m_try, h_ext.detach())
                        if bool(torch.all(f_try <= f_base + f_tol)):
                            break
                        step_factor *= 0.5
                    else:
                        step_factor = 0.0
                dt_use = dt_eff * step_factor
            else:
                dt_use = dt_eff

            M_next = self._rotor(M, omega, dt_use)
            F_next, H_next = ef(M_next, h_ext)
            return M_next, F_next, H_next, alpha_k, dt_use, gamma_k

        def forward(
            self,
            M0: torch.Tensor,
            h_ext: torch.Tensor,
            K: Optional[int] = None,
            return_trajectory: bool = False,
            return_diagnostics: bool = False,
            energy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            steps = self.K_default if K is None else int(K)
            ef = self.energy_module if energy_fn is None else energy_fn
            tol = 1e-12 if M0.dtype == torch.float64 else 1e-5
            init_norms = M0.norm(dim=-1).detach()

            M = M0
            F_curr, H_eff = ef(M, h_ext)

            phantom_cutoff = 0
            if self.training and self.phantom_grad_steps is not None and steps > self.phantom_grad_steps:
                phantom_cutoff = steps - int(self.phantom_grad_steps)

            energies: List[float] = []
            eq_residuals: List[float] = []
            eq_residual_tensors: List[torch.Tensor] = []
            energy_tensors: List[torch.Tensor] = []
            norm_drifts: List[float] = []
            step_deltas: List[float] = []
            alpha_hist: List[float] = []
            dt_hist: List[float] = []
            trajectory: List[torch.Tensor] = [M] if return_trajectory else []
            monotone_drops = 0

            if return_diagnostics:
                energies.append(float(F_curr.mean().item()))
                eq_residuals.append(float(equilibrium_residual(M, H_eff).mean().item()))
            if return_trajectory:
                energy_tensors.append(F_curr)
                eq_residual_tensors.append(equilibrium_residual(M, H_eff))

            for k in range(steps):
                in_phantom = k < phantom_cutoff
                if in_phantom:
                    with torch.no_grad():
                        M_next, F_next, H_next, alpha_k, dt_use, _ = self._single_step(
                            M, h_ext, k, F_curr, H_eff, tol, energy_fn=ef
                        )
                    M_next = M_next.detach()
                    F_next = F_next.detach()
                    H_next = H_next.detach()
                else:
                    M_next, F_next, H_next, alpha_k, dt_use, _ = self._single_step(
                        M, h_ext, k, F_curr, H_eff, tol, energy_fn=ef
                    )

                if return_diagnostics:
                    f_prev_val = float(F_curr.mean().item())
                    f_next_val = float(F_next.mean().item())
                    energies.append(f_next_val)
                    if f_next_val <= f_prev_val + tol * (1.0 + abs(f_prev_val)):
                        monotone_drops += 1
                    eq_val = float(equilibrium_residual(M_next, H_next).mean().item())
                    eq_residuals.append(eq_val)
                    norm_drifts.append(float((M_next.norm(dim=-1) - init_norms).abs().max().item()))
                    step_deltas.append(float((M_next - M).norm(dim=-1).max().item()))
                    alpha_hist.append(float(alpha_k.item()))
                    dt_hist.append(float(dt_use.item()))
                else:
                    eq_val = None

                if return_trajectory:
                    trajectory.append(M_next)
                    energy_tensors.append(F_next)
                    eq_residual_tensors.append(equilibrium_residual(M_next, H_next))

                M, F_curr, H_eff = M_next, F_next, H_next

                if self.stop_tol is not None and not self.training:
                    res_now = eq_val if eq_val is not None else float(
                        equilibrium_residual(M, H_eff).mean().item()
                    )
                    if res_now <= self.stop_tol:
                        break

            anderson_info: Optional[Dict[str, Any]] = None
            if self.use_anderson_eval and not self.training:
                last_k = max(0, steps - 1)
                alpha_last, dt_last, gamma_last = self.get_step_params(last_k)

                def _fp_step(state: torch.Tensor) -> torch.Tensor:
                    _, h_st = ef(state, h_ext)
                    om = metriplectic_generator(state, h_st, gamma=gamma_last, alpha=alpha_last)
                    om_scale = om.norm(dim=-1).mean()
                    dt_loc = dt_last / (1.0 + 0.5 * om_scale)
                    return self._rotor(state, om, dt_loc)

                M, anderson_info = anderson_fixed_point_solve(
                    _fp_step,
                    M,
                    max_iter=self.anderson_max_iter,
                    tol=self.anderson_tol,
                    retract_sphere=True,
                )

            diag: Dict[str, Any] = {
                "energies": energies,
                "eq_residuals": eq_residuals,
                "norm_drifts": norm_drifts,
                "max_norm_drift": max(norm_drifts, default=0.0),
                "step_deltas": step_deltas,
                "alpha_schedule": alpha_hist,
                "dt_schedule": dt_hist,
                "monotone_drops": monotone_drops,
                "steps_executed": len(norm_drifts) if return_diagnostics else steps,
                "final_eq_residual": eq_residuals[-1] if eq_residuals else None,
                "anderson": anderson_info,
            }
            if return_trajectory:
                diag["trajectory"] = trajectory
                diag["energy_tensors"] = energy_tensors
                diag["eq_residual_tensors"] = eq_residual_tensors
            return M, diag

    class _CayleyOrthogonalMap(nn.Module):
        """Exact ``SO(d)`` Cayley map ``Q = (I + S)^{-1} (I - S)`` with skew ``S = A - A^T``."""

        def __init__(self, dim: int, init_scale: float = 0.05) -> None:
            super().__init__()
            self.dim = int(dim)
            self.A = nn.Parameter(torch.randn(self.dim, self.dim) * float(init_scale))

        def matrix(self) -> torch.Tensor:
            skew = self.A - self.A.t()
            eye = torch.eye(self.dim, device=skew.device, dtype=skew.dtype)
            return torch.linalg.solve(eye + skew, eye - skew)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.matrix()

    class OrthogonalSparseRoutingGate(nn.Module):
        """Operator-orthogonal sparse top-k routing gate (zero LayerNorm, arbitrary scale).

        Applies exact Cayley-parameterized ``SO(d_gate)`` projections to Q/K/V in gate
        space so query/key norms and operator conditioning remain strictly invariant,
        routes discretely over top-``k`` sequence tokens (optional causal masking), and
        adds a near-zero-initialized residual correction without any LayerNorm.
        """

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            d_gate: int = 32,
            top_k: int = 4,
            causal: bool = False,
            tau_init: float = 0.25,
        ) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.out_dim = int(out_dim)
            self.d_gate = int(d_gate)
            self.top_k = int(top_k)
            self.causal = bool(causal)

            self.in_lift = (
                nn.Identity()
                if self.in_dim == self.d_gate
                else nn.Linear(self.in_dim, self.d_gate, bias=False)
            )
            self.q_orth = _CayleyOrthogonalMap(self.d_gate)
            self.k_orth = _CayleyOrthogonalMap(self.d_gate)
            self.v_orth = _CayleyOrthogonalMap(self.d_gate)
            self.tau_raw = nn.Parameter(torch.tensor(_inv_softplus(max(tau_init - 0.05, 1e-3))))
            self.gate_proj = nn.Linear(self.d_gate, self.out_dim)
            nn.init.normal_(self.gate_proj.weight, std=0.01)
            nn.init.zeros_(self.gate_proj.bias)

        def orthogonality_errors(self) -> Dict[str, float]:
            eye = torch.eye(self.d_gate, device=self.q_orth.A.device, dtype=self.q_orth.A.dtype)
            out: Dict[str, float] = {}
            for label, mod in (("q", self.q_orth), ("k", self.k_orth), ("v", self.v_orth)):
                mat = mod.matrix().detach()
                out[label] = float((mat.t() @ mat - eye).abs().max().item())
            return out

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, n, _ = x.shape
            h = self.in_lift(x)
            q = self.q_orth(h)
            k = self.k_orth(h)
            v = self.v_orth(h)
            tau = F.softplus(self.tau_raw) + 0.05
            scale = 1.0 / (math.sqrt(float(self.d_gate)) * tau)
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale
            if self.causal:
                mask = torch.triu(
                    torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1
                )
                logits = logits.masked_fill(mask, float("-inf"))
            k_eff = min(max(1, self.top_k), n)
            top_vals, top_idx = torch.topk(logits, k=k_eff, dim=-1)
            weights = torch.softmax(top_vals, dim=-1)
            v_exp = v.unsqueeze(1).expand(b, n, n, self.d_gate)
            gather_idx = top_idx.unsqueeze(-1).expand(b, n, k_eff, self.d_gate)
            v_top = torch.gather(v_exp, dim=2, index=gather_idx)
            retrieved = (weights.unsqueeze(-1) * v_top).sum(dim=2)
            return self.gate_proj(retrieved)

    class MetriplecticCliffordV2Net(nn.Module):
        """Zero-LayerNorm end-to-end Metriplectic Clifford v2 network (flexible scale)."""

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            n_spinors: int,
            K_default: int = 8,
            K_schedule: int = 16,
            alpha_init: float = 0.5,
            alpha_floor: float = 1e-2,
            gamma_init: float = 0.5,
            dt_init: float = 0.25,
            strict_lyapunov: bool = True,
            use_rational: bool = True,
            rotor_mode: Optional[str] = None,
            phantom_grad_steps: Optional[int] = None,
            use_anderson_eval: bool = False,
            use_sparse_gate: bool = False,
            d_gate: int = 32,
            top_k: int = 4,
            causal_gate: bool = False,
        ) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.out_dim = int(out_dim)
            self.n_spinors = int(n_spinors)
            self.use_sparse_gate = bool(use_sparse_gate)
            spin_dim = 3 * self.n_spinors

            self.in_proj = nn.Linear(self.in_dim, spin_dim)
            self.h_proj = nn.Linear(self.in_dim, spin_dim)
            self.loop = MetriplecticLoopV2(
                n_spinors=self.n_spinors,
                K_default=K_default,
                K_schedule=K_schedule,
                alpha_init=alpha_init,
                alpha_floor=alpha_floor,
                gamma_init=gamma_init,
                dt_init=dt_init,
                strict_lyapunov=strict_lyapunov,
                use_rational=use_rational,
                rotor_mode=rotor_mode,
                phantom_grad_steps=phantom_grad_steps,
                use_anderson_eval=use_anderson_eval,
            )
            self.readout = nn.Linear(spin_dim, self.out_dim)
            self.sparse_gate = (
                OrthogonalSparseRoutingGate(
                    in_dim=self.in_dim,
                    out_dim=self.out_dim,
                    d_gate=d_gate,
                    top_k=top_k,
                    causal=causal_gate,
                )
                if self.use_sparse_gate
                else None
            )

        def _embed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            b, n, _ = x.shape
            c = self.n_spinors
            v = self.in_proj(x).view(b, n, c, 3)
            h = self.h_proj(x).view(b, n, c, 3)
            v_unit = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            zeros = torch.zeros((b, n, c, 1), device=x.device, dtype=x.dtype)
            return torch.cat((zeros, v_unit), dim=-1), torch.cat((zeros, h), dim=-1)

        def readout_state(self, M: torch.Tensor) -> torch.Tensor:
            b, n, c, _ = M.shape
            return self.readout(M[..., 1:].reshape(b, n, 3 * c))

        def forward(
            self,
            x: torch.Tensor,
            K: Optional[int] = None,
            return_trajectory: bool = False,
            return_diagnostics: bool = False,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            M0, h_ext = self._embed(x)
            M_final, diag = self.loop(
                M0,
                h_ext,
                K=K,
                return_trajectory=return_trajectory,
                return_diagnostics=return_diagnostics,
            )
            gate_out = self.sparse_gate(x) if self.sparse_gate is not None else None
            out = self.readout_state(M_final)
            if gate_out is not None:
                out = out + gate_out
            if return_trajectory:
                diag["readout_trajectory"] = [
                    self.readout_state(m) if gate_out is None else (self.readout_state(m) + gate_out)
                    for m in diag["trajectory"]
                ]
            return out, diag

    def multi_horizon_equilibrium_loss(
        readout_trajectory: Sequence[torch.Tensor],
        target: torch.Tensor,
        task_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        eq_residual_tensors: Optional[Sequence[torch.Tensor]] = None,
        energy_tensors: Optional[Sequence[torch.Tensor]] = None,
        horizons: Optional[Sequence[int]] = None,
        horizon_weights: Optional[Sequence[float]] = None,
        lambda_eq: float = 0.05,
        lambda_cons: float = 0.1,
        lambda_lyap: float = 0.01,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Multi-horizon equilibrium contraction loss eliminating ``K_train -> K_deep`` drift.

        Combines:
        - Weighted task loss across multiple readout horizons ``k in horizons``,
        - Equilibrium stationarity penalty ``mean ||[M_k, H_eff(M_k)]||^2``,
        - Cross-horizon readout consistency ``||y_k - y_final||^2``,
        - Optional Lyapunov energy monotonicity hinge ``mean ReLU(E_{k+1} - E_k)``.
        """
        n_states = len(readout_trajectory)
        if n_states == 0:
            raise ValueError("readout_trajectory must be non-empty")
        if horizons is None:
            k_final = n_states - 1
            k_mid = max(1, k_final // 2)
            raw_h = sorted({k_mid, k_final}) if k_final > 1 else [k_final]
            horizons_use = [h for h in raw_h if 0 <= h < n_states]
        else:
            horizons_use = [int(h) for h in horizons if 0 <= int(h) < n_states]
        if not horizons_use:
            raise ValueError("No valid horizons in range of readout_trajectory")

        if horizon_weights is None:
            # Geometrically emphasize deeper equilibrium horizons while anchoring earlier ones
            raw_w = [float(i + 1) for i in range(len(horizons_use))]
        else:
            if len(horizon_weights) != len(horizons_use):
                raise ValueError("horizon_weights length must match valid horizons length")
            raw_w = [float(w) for w in horizon_weights]
        w_sum = sum(raw_w)
        norm_w = [w / w_sum for w in raw_w]

        loss_task = readout_trajectory[0].new_zeros(())
        for h, w in zip(horizons_use, norm_w):
            loss_task = loss_task + w * task_loss_fn(readout_trajectory[h], target)

        loss_cons = readout_trajectory[0].new_zeros(())
        if lambda_cons > 0.0 and len(horizons_use) >= 2:
            y_ref = readout_trajectory[horizons_use[-1]].detach()
            for h in horizons_use[:-1]:
                loss_cons = loss_cons + F.mse_loss(readout_trajectory[h], y_ref)
            loss_cons = loss_cons / float(len(horizons_use) - 1)

        loss_eq = readout_trajectory[0].new_zeros(())
        if lambda_eq > 0.0 and eq_residual_tensors is not None:
            eq_terms = [
                (eq_residual_tensors[h] ** 2).mean()
                for h in horizons_use
                if h < len(eq_residual_tensors)
            ]
            if eq_terms:
                loss_eq = torch.stack(eq_terms).mean()

        loss_lyap = readout_trajectory[0].new_zeros(())
        if lambda_lyap > 0.0 and energy_tensors is not None and len(energy_tensors) >= 2:
            hinge_terms = [
                F.relu(energy_tensors[k + 1] - energy_tensors[k]).mean()
                for k in range(len(energy_tensors) - 1)
            ]
            loss_lyap = torch.stack(hinge_terms).mean()

        total = loss_task + lambda_eq * loss_eq + lambda_cons * loss_cons + lambda_lyap * loss_lyap
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_task": float(loss_task.detach().item()),
            "loss_eq": float(loss_eq.detach().item()),
            "loss_cons": float(loss_cons.detach().item()),
            "loss_lyap": float(loss_lyap.detach().item()),
        }
        return total, metrics

else:

    def count_params(model: Any) -> int:
        raise RuntimeError("PyTorch is required for count_params().")

    class MetriplecticHopfieldEnergy:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class MetriplecticLoopV2:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class MetriplecticCliffordV2Net:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class OrthogonalSparseRoutingGate:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    def anderson_fixed_point_solve(*args: Any, **kwargs: Any) -> Any:
        _require_torch()

    def multi_horizon_equilibrium_loss(*args: Any, **kwargs: Any) -> Any:
        _require_torch()


__all__ = [
    "HAS_TORCH",
    # Cl+(3,0)
    "CLPLUS30_BASIS_NAMES",
    "CLPLUS30_GRADES",
    "clifford_mul_naive",
    "clifford_mul_degroote",
    "clifford_rev",
    "clifford_grade_involution",
    "clifford_conj",
    "clifford_comm",
    "clifford_norm_sq",
    # Cl(3,0)
    "CL30_METRIC",
    "CL30_BASIS_TUPLES",
    "CL30_BASIS_NAMES",
    "CL30_GRADES",
    "CL30_INDEX_TABLE",
    "CL30_SIGN_TABLE",
    "cl30_mul",
    "cl30_rev",
    "cl30_grade_involution",
    "cl30_clifford_conj",
    "cl30_grade_project",
    "cl30_comm",
    "cl30_anticomm",
    "cl30_norm_sq",
    "cl30_embed_even",
    "cl30_extract_even",
    # Cl(3,0,1)
    "CL301_METRIC",
    "CL301_BASIS_TUPLES",
    "CL301_BASIS_NAMES",
    "CL301_GRADES",
    "CL301_INDEX_TABLE",
    "CL301_SIGN_TABLE",
    "cl301_mul",
    "cl301_rev",
    "cl301_grade_involution",
    "cl301_clifford_conj",
    "cl301_grade_project",
    "cl301_comm",
    "cl301_norm_sq",
    # Cl(1,3)
    "CL13_METRIC",
    "CL13_BASIS_TUPLES",
    "CL13_BASIS_NAMES",
    "CL13_GRADES",
    "CL13_INDEX_TABLE",
    "CL13_SIGN_TABLE",
    "cl13_mul",
    "cl13_rev",
    "cl13_grade_involution",
    "cl13_clifford_conj",
    "cl13_grade_project",
    "cl13_comm",
    "cl13_minkowski_norm_sq",
    # Rotors & GENERIC
    "cayley_rotor_step",
    "cayley_rotor_rational",
    "rodrigues_cayley_rotor_step",
    "conservative_bracket",
    "dissipative_bracket",
    "metriplectic_generator",
    "equilibrium_residual",
    "verify_generic_conditions",
    "project_two_generator_generic_operators",
    "two_generator_generic_rhs",
    "verify_two_generator_generic",
    "anderson_fixed_point_solve_np",
    "anderson_fixed_point_solve",
    "assert_zero_layernorm",
    # Rollout & modules
    "RolloutDiagnostics",
    "metriplectic_rollout_np",
    "make_quadratic_energy_np",
    "count_params",
    "MetriplecticHopfieldEnergy",
    "MetriplecticLoopV2",
    "OrthogonalSparseRoutingGate",
    "MetriplecticCliffordV2Net",
    "multi_horizon_equilibrium_loss",
]
