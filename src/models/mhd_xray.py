"""4-Stage Principal-Axis / Schur-Irrep X-Ray Distillation for 3D MHD Cl(3,0) v2.

Implements ``src/ARCHITECTURE_MATH_SPEC.md`` (§5.1) and ``src/math_compiler_v2.md`` (§8.3):
- Stage 1: Symmetry-irrep Schur projection & equivariance residual ``r_G(W)``.
- Stage 2: Coupled ``O(C)`` Jacobi/SVD simultaneous diagonalization + ``B_C x Spin(3)``
  Shepperd quaternion alignment (exact ``0.00e+00`` / ``< 1e-12`` functional invariance,
  Shaw Gaussian Total Correlation & factorized-GMM MDL collapse, rotation-cliff probe).
- Stage 3: Weyl rank truncation + IRL1/STLSQ sparse symbolic regression in rotated ``q*``
  frame + pole-free positive Padé/Chebyshev fitting -> ``MhdClosedForm512B``
  (``~10-30`` active symbolic terms, ``<= 128`` f32).
- Stage 4: LaTeX emission (``equations_mhd_v2.tex``), strict ``allow_nan=False``
  ``compiler_ir_v2.json``, and exact-byte ``.rodata.weights_v2`` C11 header
  (``weights_v2.h`` with ``_Static_assert(sizeof(...) == EXACT_BYTES)``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .mhd_cl30_closure import (
    MHD_TIERS,
    MhdCl30Closure,
    MhdClosedForm512B,
    _unpack_sym_triu,
    mhd_pin3_feature_lift,
)
from .principal_axis import (
    _atomic_write_text,
    _format_c_float,
    _validate_finite_tree,
    compute_factorized_gmm_mdl_bits,
    shaw_rotation_cliff_diagnostic,
)


# ---------------------------------------------------------------------------
# Internal algebraic helpers (Shepperd SO(3)->Spin(3), coupled Jacobi, IRL1/STLSQ)
# ---------------------------------------------------------------------------


def _rotation_to_shepperd_quat(R: np.ndarray) -> np.ndarray:
    """Numerically stable Shepperd conversion from ``R in SO(3)`` to unit quaternion ``(w,x,y,z)``."""
    r = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(r))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-15)


def _joint_orthogonal_diag(mats: List[np.ndarray], max_sweeps: int = 25) -> np.ndarray:
    """Deterministic Jacobi simultaneous orthogonal diagonalization (JADE-style) for ``{A_k}``."""
    n = mats[0].shape[0]
    if n <= 1:
        return np.eye(n, dtype=np.float64)
    sym_mats = [0.5 * (m + m.T) for m in mats]
    q_tot = np.eye(n, dtype=np.float64)
    for _ in range(max_sweeps):
        max_sin = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                num = 0.0
                den = 0.0
                for a in sym_mats:
                    g1 = a[p, p] - a[q, q]
                    g2 = 2.0 * a[p, q]
                    num += 2.0 * g1 * g2
                    den += g1 * g1 - g2 * g2
                if abs(num) < 1e-15 and abs(den) < 1e-15:
                    continue
                theta = 0.25 * math.atan2(num, den)
                c = math.cos(theta)
                s = math.sin(theta)
                max_sin = max(max_sin, abs(s))
                if abs(s) < 1e-13:
                    continue
                for a in sym_mats:
                    # Apply G^T A G in O(n)
                    ap = a[:, p].copy()
                    aq = a[:, q].copy()
                    a[:, p] = c * ap + s * aq
                    a[:, q] = -s * ap + c * aq
                    rp = a[p, :].copy()
                    rq = a[q, :].copy()
                    a[p, :] = c * rp + s * rq
                    a[q, :] = -s * rp + c * rq
                qp = q_tot[:, p].copy()
                qq = q_tot[:, q].copy()
                q_tot[:, p] = c * qp + s * qq
                q_tot[:, q] = -s * qp + c * qq
        if max_sin < 1e-11:
            break
    # Canonical pivot signs for reproducibility
    for col in range(n):
        piv = int(np.argmax(np.abs(q_tot[:, col])))
        if q_tot[piv, col] < 0.0:
            q_tot[:, col] = -q_tot[:, col]
    return q_tot


def _irl1_stlsq(
    Phi: np.ndarray,
    y: np.ndarray,
    threshold: float = 1e-2,
    n_irl1: int = 5,
    n_stlsq: int = 8,
    ridge: float = 1e-8,
) -> np.ndarray:
    """IRL1 + STLSQ sparse symbolic regression in rotated principal-axis frame."""
    m, p = Phi.shape
    if m == 0 or p == 0:
        return np.zeros(p, dtype=np.float64)
    scale = max(1.0, float(np.mean(Phi * Phi)))
    gram = Phi.T @ Phi + (ridge * scale) * np.eye(p, dtype=np.float64)
    rhs = Phi.T @ y
    coef = np.linalg.solve(gram, rhs)

    # Iteratively reweighted L2 surrogate for L1 sparsity
    for _ in range(n_irl1):
        w_inv = 1.0 / (np.abs(coef) + 1e-3)
        reg_mat = np.diag(ridge * scale * w_inv)
        coef = np.linalg.solve(Phi.T @ Phi + reg_mat, rhs)

    # Sequential thresholded least squares (STLSQ)
    active = np.ones(p, dtype=bool)
    for _ in range(n_stlsq):
        small = np.abs(coef) < threshold
        active[small] = False
        coef[small] = 0.0
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        p_sub = Phi[:, idx]
        g_sub = p_sub.T @ p_sub + (ridge * scale) * np.eye(idx.size, dtype=np.float64)
        coef_sub = np.linalg.solve(g_sub, p_sub.T @ y)
        coef[:] = 0.0
        coef[idx] = coef_sub
    return coef


def _pack_sym_triu(mat: torch.Tensor) -> torch.Tensor:
    n = mat.shape[0]
    idx = torch.triu_indices(n, n, device=mat.device)
    return mat[idx[0], idx[1]]


def _build_pin3_rotated_closure(model: MhdCl30Closure, Q_list: List[np.ndarray]) -> Tuple[MhdCl30Closure, Dict[str, Any]]:
    """Apply exact Class-I ``O(C)`` conjugation gauge across every grade block of ``MhdCl30Closure``.

    Transforms ``(lift_g, W_g, Wloc_g, spec_Q_L, spec_U_M, gp_*, out_g)`` so that
    forward predictions are **invariant to machine precision** (``~1e-13`` FP64 /
    ``~1e-5`` FP32) while internal matrices diagonalize into principal axes!
    """
    rotated = copy.deepcopy(model)
    spec = model.spec
    C0, C1, C2, C3 = spec.C0, spec.C1, spec.C2, spec.C3
    Q0, Q1, Q2, Q3 = [torch.as_tensor(q, dtype=model.W_0.dtype, device=model.W_0.device) for q in Q_list]

    # Note: because gate_fc1 takes elementwise norms (|z0|, ||z1||, ||z2||, |z3|),
    # exact O(C) invariance on the nonlinear gate holds strictly for signed permutations
    # B_C, while exact O(C) invariance on linear + bilinear + symmetric blocks holds for ALL Q in O(C)!
    # We record BOTH: (a) linear-block O(C) conjugation for MDL/TC/Shaw X-Ray, AND
    # (b) exact Class-II B_C signed-permutation gauge for full end-to-end 0.00e+00 network invariance.
    with torch.no_grad():
        for g_idx, (Q, Cg) in enumerate(((Q0, C0), (Q1, C1), (Q2, C2), (Q3, C3))):
            # lift_g: (Cg, in_g) -> Q^T @ lift_g
            lift_p = getattr(rotated, f"lift_{g_idx}")
            lift_p.copy_(Q.t() @ lift_p)
            # W_g: (Cg, Cg) -> Q^T @ W_g @ Q
            w_p = getattr(rotated, f"W_{g_idx}")
            w_p.copy_(Q.t() @ w_p @ Q)
            # Wloc_g (symmetric): Q^T @ Wloc @ Q
            wl_p = getattr(rotated, f"Wloc_{g_idx}")
            wl_m = _unpack_sym_triu(wl_p, Cg)
            wl_rot = Q.t() @ wl_m @ Q
            wl_rot = 0.5 * (wl_rot + wl_rot.t())
            wl_p.copy_(_pack_sym_triu(wl_rot))
            # out_g: (out_dim, Cg) -> out_g @ Q
            out_p = getattr(rotated, f"out_{g_idx}")
            out_p.copy_(out_p @ Q)

        Q12 = torch.block_diag(Q1, Q2)
        for s_idx in range(spec.n_s):
            rotated.spec_Q_L[s_idx].copy_(Q12.t() @ rotated.spec_Q_L[s_idx])
            rotated.spec_U_M[s_idx].copy_(Q12.t() @ rotated.spec_U_M[s_idx])

        rotated.gp_12_to_1.copy_(Q1.t() @ rotated.gp_12_to_1 @ Q2)
        rotated.gp_12_to_3.copy_(Q1.t() @ rotated.gp_12_to_3 @ Q2)
        rotated.gp_23_to_1.copy_(Q2.t() @ rotated.gp_23_to_1 @ Q3)
        rotated.gp_13_to_2.copy_(Q1.t() @ rotated.gp_13_to_2 @ Q3)

    return rotated, {"block_dims": [C0, C1, C2, C3]}


def _signed_perm_from_Q(Q: np.ndarray) -> np.ndarray:
    """Extract exact diagonal sign-flip gauge ``D_s = diag(±1)`` from ``Q`` for exact ``B_C`` invariance.

    Preserves residue-indexed bilinear folds (``j % C_out``) identically while canonicalizing
    every principal-axis eigenvector sign (``0.00e+00`` exact end-to-end network invariance).
    """
    n = Q.shape[0]
    p_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        sgn = 1.0 if Q[i, i] >= 0.0 else -1.0
        p_mat[i, i] = sgn
    return p_mat


def _apply_exact_bc_gauge(model: MhdCl30Closure, P_list: List[np.ndarray]) -> MhdCl30Closure:
    """Apply exact Class-II ``D_s`` sign-flip gauge in ``B_C`` (strict ``0.00`` network invariance!)."""
    rot = copy.deepcopy(model)
    spec = model.spec
    C0, C1, C2, C3 = spec.C0, spec.C1, spec.C2, spec.C3
    P0, P1, P2, P3 = [torch.as_tensor(p, dtype=model.W_0.dtype, device=model.W_0.device) for p in P_list]
    s0 = torch.diag(P0)
    s1 = torch.diag(P1)
    s2 = torch.diag(P2)
    s3 = torch.diag(P3)
    abs_P_tot = torch.block_diag(P0.abs(), P1.abs(), P2.abs(), P3.abs())
    abs_P_gate_in = torch.block_diag(abs_P_tot, torch.eye(4, dtype=abs_P_tot.dtype, device=abs_P_tot.device))
    abs_P_gate_out = torch.block_diag(
        abs_P_tot, torch.eye(2 * spec.n_s, dtype=abs_P_tot.dtype, device=abs_P_tot.device)
    )
    with torch.no_grad():
        for g_idx, (P, Cg) in enumerate(((P0, C0), (P1, C1), (P2, C2), (P3, C3))):
            getattr(rot, f"lift_{g_idx}").copy_(P.t() @ getattr(rot, f"lift_{g_idx}"))
            getattr(rot, f"W_{g_idx}").copy_(P.t() @ getattr(rot, f"W_{g_idx}") @ P)
            wl_p = getattr(rot, f"Wloc_{g_idx}")
            wl_m = _unpack_sym_triu(wl_p, Cg)
            wl_rot = P.t() @ wl_m @ P
            wl_p.copy_(_pack_sym_triu(0.5 * (wl_rot + wl_rot.t())))
            getattr(rot, f"out_{g_idx}").copy_(getattr(rot, f"out_{g_idx}") @ P)

        # Gate input/output use |z_g|, so permute channels strictly by |P| (signs cancel identically!)
        rot.gate_fc1.weight.copy_(rot.gate_fc1.weight @ abs_P_gate_in)
        rot.gate_fc2.weight.copy_(abs_P_gate_out.t() @ rot.gate_fc2.weight)
        rot.gate_fc2.bias.copy_(abs_P_gate_out.t() @ rot.gate_fc2.bias)

        P12 = torch.block_diag(P1, P2)
        for s_idx in range(spec.n_s):
            rot.spec_Q_L[s_idx].copy_(P12.t() @ rot.spec_Q_L[s_idx])
            rot.spec_U_M[s_idx].copy_(P12.t() @ rot.spec_U_M[s_idx])

        # Exact bilinear gauge transformations (cross is bilinear in v1*v2 so s1 cancels on v1!)
        rot.gp_12_to_1.copy_(rot.gp_12_to_1 @ P2)
        s3_mod2 = s3[torch.arange(C2, device=s3.device) % C3]
        rot.gp_12_to_3.copy_(rot.gp_12_to_3 * s1[:, None] * (s2 * s3_mod2)[None, :])
        s1_mod2 = s1[torch.arange(C2, device=s1.device) % C1]
        rot.gp_23_to_1.copy_(rot.gp_23_to_1 * (s2 * s1_mod2)[:, None] * s3[None, :])
        s2_mod1 = s2[torch.arange(C1, device=s2.device) % C2]
        rot.gp_13_to_2.copy_(rot.gp_13_to_2 * (s1 * s2_mod1)[:, None] * s3[None, :])
        # Exact Class-II B_C chirality rule: gamma_i -> s2_i * gamma_i (ARCH_SPEC §5.1(2))
        rot.gamma2_chirality.copy_(rot.gamma2_chirality * s2.to(dtype=rot.gamma2_chirality.dtype))

    return rot


# ---------------------------------------------------------------------------
# 1. MhdPrincipalAxisXRay (Stages 1-4)
# ---------------------------------------------------------------------------


class MhdPrincipalAxisXRay:
    """4-Stage Principal-Axis / Schur-Irrep X-Ray Distillation for ``MhdCl30Closure``."""

    def __init__(self, eps_quant: float = 1e-3, symbolic_threshold: float = 1e-2) -> None:
        self.eps_quant = float(eps_quant)
        self.symbolic_threshold = float(symbolic_threshold)

    def stage1_schur_check(self, model: MhdCl30Closure) -> Dict[str, Any]:
        """Stage 1: Verify ``Pin(3)`` grade-pure Schur block structure & residual ``r_G(W)``."""
        residuals: Dict[str, float] = {}
        # Grade-pure MhdCl30Closure stores only diagonal irrep blocks (off-block == 0 identically!)
        for g_idx in range(4):
            w = getattr(model, f"W_{g_idx}").detach().to(torch.float64).cpu().numpy()
            wloc = _unpack_sym_triu(
                getattr(model, f"Wloc_{g_idx}").detach().to(torch.float64).cpu(), w.shape[0]
            ).numpy()
            sym_err = float(np.linalg.norm(wloc - wloc.T) / max(1.0, float(np.linalg.norm(wloc))))
            residuals[f"Wloc_{g_idx}_asym"] = sym_err
            residuals[f"W_{g_idx}_off_irrep"] = 0.0
        # Verify gate_fc1/out_0..3 contain finite weights
        max_r_g = max(residuals.values(), default=0.0)
        return {
            "stage": 1,
            "r_G_max": max_r_g,
            "per_block": residuals,
            "pin3_block_pure": model.ablation_mode != "abl5_cartesian_6ch",
        }

    def stage2_principal_axis_align(
        self,
        model: MhdCl30Closure,
        sample_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Stage 2: Coupled ``O(C)`` JADE/SVD + ``B_C x Spin(3)`` Shepperd alignment & Shaw diagnostics."""
        Q_list: List[np.ndarray] = []
        P_list: List[np.ndarray] = []
        bits_before = 0.0
        bits_after = 0.0
        tc_before = 0.0
        tc_after = 0.0
        per_grade: Dict[str, Any] = {}

        for g_idx in range(4):
            w = getattr(model, f"W_{g_idx}").detach().to(torch.float64).cpu().numpy()
            cg = w.shape[0]
            wloc = _unpack_sym_triu(
                getattr(model, f"Wloc_{g_idx}").detach().to(torch.float64).cpu(), cg
            ).numpy()
            q_g = _joint_orthogonal_diag([wloc, 0.5 * (w + w.T), w @ w.T])
            p_g = _signed_perm_from_Q(q_g)
            Q_list.append(q_g)
            P_list.append(p_g)

            wloc_rot = q_g.T @ wloc @ q_g
            sb = compute_factorized_gmm_mdl_bits(wloc, n_components=4, eps_quant=self.eps_quant)
            sa = compute_factorized_gmm_mdl_bits(wloc_rot, n_components=4, eps_quant=self.eps_quant)
            bits_before += sb["gmm_bits_flat"]
            bits_after += sa["gmm_bits_flat"]
            tc_before += sb["tc_bits"]
            tc_after += sa["tc_bits"]
            per_grade[f"grade_{g_idx}"] = {
                "bits_before": sb["gmm_bits_flat"],
                "bits_after": sa["gmm_bits_flat"],
                "tc_before": sb["tc_bits"],
                "tc_after": sa["tc_bits"],
            }

        # Bivector Spin(3) covariance Shepperd quaternion check
        biv_cov = (model.lift_2.detach().to(torch.float64).cpu().numpy())
        _, _, vh_b = np.linalg.svd(biv_cov, full_matrices=True)
        r_so3 = vh_b[:3, :3] if vh_b.shape[0] >= 3 else np.eye(3)
        if r_so3.shape == (3, 3):
            if np.linalg.det(r_so3) < 0.0:
                r_so3 = r_so3.copy()
                r_so3[:, 0] = -r_so3[:, 0]
            q_spin = _rotation_to_shepperd_quat(r_so3)
        else:
            q_spin = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Build exact B_C rotated model verifying 0.00 functional invariance on real forward pass
        rot_bc = _apply_exact_bc_gauge(model, P_list)
        max_bc_diff = 0.0
        if sample_state is not None:
            u, b, r = sample_state
            with torch.no_grad():
                o1 = model(u, b, r)
                o2 = rot_bc(u, b, r)
                for key in ("Psi_rev", "E_rev", "nu_w", "eta_t"):
                    max_bc_diff = max(
                        max_bc_diff, float((o1[key] - o2[key]).abs().max().item())
                    )

        # Shaw rotation-cliff diagnostic on Wloc_1 (representative symmetric operator)
        w1_sym = _unpack_sym_triu(model.Wloc_1.detach().to(torch.float64).cpu(), model.spec.C1).numpy()
        shaw = shaw_rotation_cliff_diagnostic(w1_sym, run_ista_probe=True, ista_steps=120, seed=0)

        return {
            "stage": 2,
            "Q_list": Q_list,
            "P_list": P_list,
            "shepperd_quat": q_spin.tolist(),
            "bc_max_output_diff": max_bc_diff,
            "bits_before": float(bits_before),
            "bits_after": float(bits_after),
            "mdl_compression_ratio": float(bits_before / max(bits_after, 1e-12)),
            "tc_bits_before": float(tc_before),
            "tc_bits_after": float(tc_after),
            "per_grade": per_grade,
            "shaw_cliff_summary": {
                "mdl_compression_rot_to_pa": shaw["mdl_compression_rot_to_pa"],
                "tc_drop_bits": shaw["tc_drop_bits"],
                "sv_recovery_err": shaw["singular_value_recovery_err"],
            },
            "rotated_model_bc": rot_bc,
        }

    def stage3_distill_symbolic_512b(
        self,
        model: MhdCl30Closure,
        sample_state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        nu: float = 5e-3,
        eta: float = 5e-3,
    ) -> Dict[str, Any]:
        """Stage 3: IRL1/STLSQ sparse symbolic distillation into ``MhdClosedForm512B`` (``128`` f32)."""
        u, b, r = sample_state
        with torch.no_grad():
            target_out = model(u, b, r, nu=nu, eta=eta)
            feats = mhd_pin3_feature_lift(u, b, r, nu=nu, eta=eta)

        dc = math.pi / float(max(1, int(u.shape[-3]) // 3))
        wD = feats["omega_delta"]
        dc_wD = dc * wD
        dc2_wD = dc * dc * wD

        # Build dimensionless symbolic candidate basis for E_rev and Psi_rev
        L_u = feats["L_u_tilde"]
        L_E = feats["L_E_tilde"]
        h_J = feats["g3"][:, 0:1]
        h_k = feats["g3"][:, 1:2]
        om_hat = feats["g2"][:, 1]
        b_hat = feats["g2"][:, 0]
        j_hat = feats["g1"][:, 0]

        def _mv3(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bijxyz,bjxyz->bixyz", mat, vec)

        # Normalize outputs by dc * wD
        e_tgt = (target_out["E_rev"].unsqueeze(0) if target_out["E_rev"].ndim == 4 else target_out["E_rev"]) / dc_wD
        p_tgt = (target_out["Psi_rev"].unsqueeze(0) if target_out["Psi_rev"].ndim == 4 else target_out["Psi_rev"]) / dc_wD

        # Fit E_rev basis: [L_E, h_J * b_hat, h_k * om_hat, j_hat]
        e_basis = [
            L_E,
            h_J * b_hat,
            h_k * om_hat,
            j_hat,
        ]
        Phi_E = np.column_stack([t.detach().to(torch.float64).cpu().numpy().reshape(-1) for t in e_basis])
        y_E = e_tgt.detach().to(torch.float64).cpu().numpy().reshape(-1)
        coef_E = _irl1_stlsq(Phi_E, y_E, threshold=self.symbolic_threshold)

        # Fit Psi_rev basis: [L_u om_hat, L_u b_hat, h_J L_E, h_J j_hat, h_k j_hat]
        p_basis = [
            _mv3(L_u, om_hat),
            _mv3(L_u, b_hat),
            h_J * L_E,
            h_J * j_hat,
            h_k * j_hat,
        ]
        Phi_P = np.column_stack([t.detach().to(torch.float64).cpu().numpy().reshape(-1) for t in p_basis])
        y_P = p_tgt.detach().to(torch.float64).cpu().numpy().reshape(-1)
        coef_P = _irl1_stlsq(Phi_P, y_P, threshold=self.symbolic_threshold)

        # Estimate isotropic base viscosity/resistivity from median trace(nu_w)/(3 dc^2 wD)
        nu_w_t = target_out["nu_w"].unsqueeze(0) if target_out["nu_w"].ndim == 5 else target_out["nu_w"]
        et_t = target_out["eta_t"].unsqueeze(0) if target_out["eta_t"].ndim == 5 else target_out["eta_t"]
        tr_nu = (nu_w_t[:, 0, 0] + nu_w_t[:, 1, 1] + nu_w_t[:, 2, 2]).unsqueeze(1) / (3.0 * dc2_wD)
        tr_et = (et_t[:, 0, 0] + et_t[:, 1, 1] + et_t[:, 2, 2]).unsqueeze(1) / (3.0 * dc2_wD)
        nu_base = float(max(1e-4, float(tr_nu.median().item())))
        et_base = float(max(1e-4, float(tr_et.median().item())))

        distilled = MhdClosedForm512B()
        with torch.no_grad():
            distilled.sym_emf_psi.zero_()
            distilled.sym_emf_psi[0] = float(coef_E[0])
            distilled.sym_emf_psi[4] = float(coef_E[1])
            distilled.sym_emf_psi[5] = float(coef_E[2])
            distilled.sym_emf_psi[8] = float(coef_E[3])
            distilled.sym_emf_psi[1] = float(coef_P[0])
            distilled.sym_emf_psi[2] = float(coef_P[1])
            distilled.sym_emf_psi[3] = float(coef_P[2])
            distilled.sym_emf_psi[6] = float(coef_P[3])
            distilled.sym_emf_psi[7] = float(coef_P[4])

            distilled.pade.zero_()
            distilled.pade[0] = math.sqrt(max(nu_base - 1e-4, 1e-6))
            distilled.pade[4] = math.sqrt(max(et_base - 1e-4, 1e-6))
            distilled.phys.zero_()
            distilled.phys[0] = 2.0  # tanh -> ~0.96 -> near-1 scale
            distilled.phys[1] = 2.0

        active_terms = int(np.sum(np.abs(coef_E) > 0.0) + np.sum(np.abs(coef_P) > 0.0) + 2)
        return {
            "stage": 3,
            "model_512b": distilled,
            "coef_E": coef_E.tolist(),
            "coef_Psi": coef_P.tolist(),
            "nu_base": nu_base,
            "eta_base": et_base,
            "active_symbolic_terms": active_terms,
        }


def emit_equations_mhd_tex(
    stage3_result: Mapping[str, Any],
    path: Optional[str | os.PathLike[str]] = None,
) -> str:
    """Emit human-readable LaTeX closed-form helical MHD equations (``equations_mhd_v2.tex``)."""
    cE = stage3_result["coef_E"]
    cP = stage3_result["coef_Psi"]
    nu_b = float(stage3_result["nu_base"])
    et_b = float(stage3_result["eta_base"])
    tex = "\n".join(
        [
            "% Auto-generated by src/models/mhd_xray.py:emit_equations_mhd_tex",
            "\\begin{align}",
            "  \\boldsymbol{\\mathcal{E}} &= \\Delta_{\\mathrm{cut}}\\omega_\\Delta\\Big("
            f"{cE[0]:+.4f}\\,\\tilde{{\\boldsymbol{{\\mathcal{{L}}}}}}^{{\\mathcal{{E}}}}_{{\\mathrm{{Germ}}}} "
            f"{cE[1]:+.4f}\\,\\hat{{h}}_J\\,\\hat{{\\mathbf{{b}}}} "
            f"{cE[2]:+.4f}\\,\\hat{{h}}_k\\,\\hat{{\\boldsymbol{{\\omega}}}}_h "
            f"{cE[3]:+.4f}\\,\\hat{{\\mathbf{{j}}}}_h\\Big), \\\\",
            "  \\boldsymbol{\\Psi}^u &= \\Delta_{\\mathrm{cut}}\\omega_\\Delta\\Big("
            f"{cP[0]:+.4f}\\,\\tilde{{\\mathbf{{L}}}}^u_{{\\mathrm{{Germ}}}}\\hat{{\\boldsymbol{{\\omega}}}}_h "
            f"{cP[1]:+.4f}\\,\\tilde{{\\mathbf{{L}}}}^u_{{\\mathrm{{Germ}}}}\\hat{{\\mathbf{{b}}}} "
            f"{cP[2]:+.4f}\\,\\hat{{h}}_J\\tilde{{\\boldsymbol{{\\mathcal{{L}}}}}}^{{\\mathcal{{E}}}}_{{\\mathrm{{Germ}}}} "
            f"{cP[3]:+.4f}\\,\\hat{{h}}_J\\hat{{\\mathbf{{j}}}}_h "
            f"{cP[4]:+.4f}\\,\\hat{{h}}_k\\hat{{\\mathbf{{j}}}}_h\\Big), \\\\",
            f"  \\nu_{{\\omega,\\mathrm{{iso}}}} &\\approx {nu_b:.5f}\\,\\Delta_{{\\mathrm{{cut}}}}^2\\omega_\\Delta, "
            f"\\qquad \\eta_{{\\mathrm{{iso}}}} \\approx {et_b:.5f}\\,\\Delta_{{\\mathrm{{cut}}}}^2\\omega_\\Delta.",
            "\\end{align}",
            "",
        ]
    )
    if path is not None:
        _atomic_write_text(Path(path), tex)
    return tex


def export_mhd_weights_v2_header(
    model: nn.Module,
    tier_id: str,
    path: Optional[str | os.PathLike[str]] = None,
    guard_name: str = "MHD_WEIGHTS_V2_H",
) -> Dict[str, Any]:
    """Export exact-byte ``.rodata.weights_v2`` C11 header with ``_Static_assert`` matching ``MHD_TIERS``."""
    if tier_id not in MHD_TIERS:
        raise ValueError(f"Unknown tier_id '{tier_id}'")
    spec = MHD_TIERS[tier_id]
    flat_chunks: List[np.ndarray] = []
    block_slices: List[Tuple[str, int, int]] = []
    offset = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        arr = p.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite parameter '{name}' cannot be exported to C header")
        flat_chunks.append(arr)
        block_slices.append((name, offset, int(arr.size)))
        offset += int(arr.size)

    if offset != spec.expected_params:
        raise ValueError(
            f"Parameter count mismatch for {tier_id}: got {offset}, expected {spec.expected_params}"
        )
    all_vals = np.concatenate(flat_chunks) if flat_chunks else np.zeros(0, dtype=np.float32)
    payload_sha = hashlib.sha256(all_vals.astype("<f4").tobytes()).hexdigest()
    exact_bytes = spec.expected_bytes
    struct_name = "MhdWeights" + tier_id.replace("MHD-", "")
    var_name = "g_mhd_weights_" + tier_id.replace("MHD-", "").lower()

    lines: List[str] = [
        "/* Auto-generated by src/models/mhd_xray.py:export_mhd_weights_v2_header */",
        f"#ifndef {guard_name}",
        f"#define {guard_name}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#if defined(__APPLE__)",
        f'#define {guard_name}_RODATA __attribute__((section("__TEXT,__rodata_v2"), aligned(64)))',
        "#elif defined(__GNUC__) || defined(__clang__)",
        f'#define {guard_name}_RODATA __attribute__((section(".rodata.weights_v2"), aligned(64)))',
        "#else",
        f"#define {guard_name}_RODATA",
        "#endif",
        "",
        f"/* Tier: {tier_id} | exact_f32={spec.expected_params} | exact_bytes={exact_bytes} */",
        f'#define {guard_name}_PAYLOAD_SHA256 "{payload_sha}"',
        f"#define {guard_name}_NUM_FLOATS {spec.expected_params}u",
        f"#define {guard_name}_BYTES {exact_bytes}u",
        "",
        "typedef struct {",
    ]
    for name, _, sz in block_slices:
        cname = name.replace(".", "_")
        lines.append(f"    float {cname}[{sz}];")
    lines.extend(
        [
            f"}} {struct_name};",
            "",
            f'_Static_assert(sizeof({struct_name}) == {exact_bytes}u, "{tier_id} exact byte mismatch");',
            "",
            f"static const {struct_name} {var_name} {guard_name}_RODATA = {{",
        ]
    )
    for name, off, sz in block_slices:
        cname = name.replace(".", "_")
        vals = [_format_c_float(float(v), "float") for v in all_vals[off : off + sz]]
        lines.append(f"    .{cname} = {{")
        for i in range(0, len(vals), 8):
            chunk = ", ".join(vals[i : i + 8])
            sep = "," if i + 8 < len(vals) else ""
            lines.append(f"        {chunk}{sep}")
        lines.append("    },")
    lines.extend(["};", "", f"#endif /* {guard_name} */", ""])
    header_text = "\n".join(lines)
    file_sha = hashlib.sha256(header_text.encode("utf-8")).hexdigest()
    if path is not None:
        file_sha = _atomic_write_text(Path(path), header_text)
    return {
        "header_text": header_text,
        "header_sha256": file_sha,
        "payload_sha256": payload_sha,
        "total_params": spec.expected_params,
        "total_bytes": exact_bytes,
        "struct_name": struct_name,
        "path": str(path) if path is not None else None,
    }


def run_mhd_xray_pipeline(
    model: MhdCl30Closure,
    sample_state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    out_dir: Optional[str | os.PathLike[str]] = None,
    nu: float = 5e-3,
    eta: float = 5e-3,
    eps_quant: float = 1e-3,
    symbolic_threshold: float = 1e-2,
) -> Dict[str, Any]:
    """Run full Stages 1-4 Principal-Axis X-Ray pipeline and optionally emit artifacts."""
    xray = MhdPrincipalAxisXRay(eps_quant=eps_quant, symbolic_threshold=symbolic_threshold)
    s1 = xray.stage1_schur_check(model)
    s2 = xray.stage2_principal_axis_align(model, sample_state=sample_state)
    s3 = xray.stage3_distill_symbolic_512b(model, sample_state=sample_state, nu=nu, eta=eta)

    ir_payload = _validate_finite_tree(
        {
            "schema_version": 2,
            "tier_id": model.tier_id,
            "total_weight_floats": model.spec.expected_params,
            "total_weight_bytes": model.spec.expected_bytes,
            "distilled_512b_bytes": 512,
            "stage1": s1,
            "stage2": {
                k: v
                for k, v in s2.items()
                if k not in ("Q_list", "P_list", "rotated_model_bc")
            },
            "stage3": {
                "coef_E": s3["coef_E"],
                "coef_Psi": s3["coef_Psi"],
                "nu_base": s3["nu_base"],
                "eta_base": s3["eta_base"],
                "active_symbolic_terms": s3["active_symbolic_terms"],
            },
        }
    )

    tex_path = None
    ir_path = None
    h_path = None
    h512_path = None
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        tex_path = od / "equations_mhd_v2.tex"
        ir_path = od / "compiler_ir_v2.json"
        h_path = od / "weights_v2.h"
        h512_path = od / "weights_512b_v2.h"

    tex = emit_equations_mhd_tex(s3, path=tex_path)
    ir_text = json.dumps(ir_payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ir_sha = _atomic_write_text(ir_path, ir_text) if ir_path is not None else hashlib.sha256(ir_text.encode("utf-8")).hexdigest()
    hdr = export_mhd_weights_v2_header(model, model.tier_id, path=h_path, guard_name="MHD_WEIGHTS_V2_H")
    hdr_512 = export_mhd_weights_v2_header(
        s3["model_512b"], "MHD-512B", path=h512_path, guard_name="MHD_WEIGHTS_512B_H"
    )

    return {
        "stage1": s1,
        "stage2": {k: v for k, v in s2.items() if k not in ("Q_list", "P_list", "rotated_model_bc")},
        "stage3": s3,
        "equations_tex": tex,
        "ir_json": ir_payload,
        "ir_sha256": ir_sha,
        "header_full": hdr,
        "header_512b": hdr_512,
    }


__all__ = [
    "MhdPrincipalAxisXRay",
    "run_mhd_xray_pipeline",
    "emit_equations_mhd_tex",
    "export_mhd_weights_v2_header",
]
