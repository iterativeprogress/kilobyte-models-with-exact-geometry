"""Comprehensive unit tests for src/models/metriplectic_v2.py & principal_axis.py.

Runs cleanly under ``python3 -m unittest`` (or ``pytest``) in NumPy/SciPy-only
environments, and automatically enables full PyTorch autograd / nn.Module /
multi-horizon equilibrium loss / phantom-gradient / Anderson tests when ``torch``
is installed.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import (  # noqa: E402
    CL13_BASIS_NAMES,
    CL13_GRADES,
    CL301_BASIS_NAMES,
    CL301_GRADES,
    CL30_BASIS_NAMES,
    CL30_GRADES,
    HAS_SCIPY,
    HAS_TORCH,
    MetriplecticCliffordV2Net,
    MetriplecticLoopV2,
    OrthogonalSparseRoutingGate,
    align_clifford_coupling_tensor,
    anderson_fixed_point_solve,
    anderson_fixed_point_solve_np,
    assert_zero_layernorm,
    cayley_rotor_rational,
    cayley_rotor_step,
    cl13_clifford_conj,
    cl13_comm,
    cl13_grade_involution,
    cl13_grade_project,
    cl13_minkowski_norm_sq,
    cl13_mul,
    cl13_rev,
    cl301_clifford_conj,
    cl301_comm,
    cl301_grade_involution,
    cl301_grade_project,
    cl301_mul,
    cl301_norm_sq,
    cl301_rev,
    cl30_anticomm,
    cl30_clifford_conj,
    cl30_comm,
    cl30_embed_even,
    cl30_extract_even,
    cl30_grade_involution,
    cl30_grade_project,
    cl30_mul,
    cl30_norm_sq,
    cl30_rev,
    clifford_comm,
    clifford_conj,
    clifford_grade_involution,
    clifford_mul_degroote,
    clifford_mul_naive,
    clifford_norm_sq,
    clifford_rev,
    conservative_bracket,
    count_params,
    dissipative_bracket,
    equilibrium_residual,
    export_rodata_header,
    export_rodata_json,
    make_quadratic_energy_np,
    metriplectic_generator,
    metriplectic_rollout_np,
    multi_horizon_equilibrium_loss,
    orthogonal_align,
    principal_svd_align,
    procrustes_align,
    project_two_generator_generic_operators,
    rodrigues_cayley_rotor_step,
    sample_haar_so,
    schur_block_decompose,
    shaw_rotation_cliff_diagnostic,
    two_generator_generic_rhs,
    verify_generic_conditions,
    verify_so_d_rotation,
    verify_two_generator_generic,
)


def _basis_vec(dim: int, idx: int, dtype: np.dtype = np.float64) -> np.ndarray:
    v = np.zeros(dim, dtype=dtype)
    v[idx] = 1.0
    return v


class TestClPlus30Algebra(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(12345)

    def test_degroote_matches_naive(self) -> None:
        for dtype, tol in ((np.float64, 1e-12), (np.float32, 5e-6)):
            a = self.rng.standard_normal((16, 8, 4)).astype(dtype)
            b = self.rng.standard_normal((16, 8, 4)).astype(dtype)
            err = float(np.max(np.abs(clifford_mul_degroote(a, b) - clifford_mul_naive(a, b))))
            self.assertLess(err, tol)

    def test_associativity_and_quaternion_basis(self) -> None:
        a = self.rng.standard_normal((10, 4))
        b = self.rng.standard_normal((10, 4))
        c = self.rng.standard_normal((10, 4))
        lhs = clifford_mul_degroote(clifford_mul_degroote(a, b), c)
        rhs = clifford_mul_degroote(a, clifford_mul_degroote(b, c))
        self.assertLess(float(np.max(np.abs(lhs - rhs))), 1e-12)

        one, i, j, k = (_basis_vec(4, idx) for idx in range(4))
        np.testing.assert_allclose(clifford_mul_degroote(i, i), -one, atol=1e-14)
        np.testing.assert_allclose(clifford_mul_degroote(j, j), -one, atol=1e-14)
        np.testing.assert_allclose(clifford_mul_degroote(k, k), -one, atol=1e-14)
        np.testing.assert_allclose(clifford_mul_degroote(clifford_mul_degroote(i, j), k), -one, atol=1e-14)
        np.testing.assert_allclose(clifford_mul_degroote(i, j), k, atol=1e-14)
        np.testing.assert_allclose(clifford_mul_degroote(j, k), i, atol=1e-14)
        np.testing.assert_allclose(clifford_mul_degroote(k, i), j, atol=1e-14)

    def test_reversion_involution_norm_and_commutator(self) -> None:
        a = self.rng.standard_normal((12, 4))
        b = self.rng.standard_normal((12, 4))
        # Reversion anti-automorphism: rev(ab) = rev(b) rev(a)
        lhs = clifford_rev(clifford_mul_degroote(a, b))
        rhs = clifford_mul_degroote(clifford_rev(b), clifford_rev(a))
        self.assertLess(float(np.max(np.abs(lhs - rhs))), 1e-12)

        # Grade involution is identity on even subalgebra; conj == rev
        np.testing.assert_allclose(clifford_grade_involution(a), a, atol=1e-14)
        np.testing.assert_allclose(clifford_conj(a), clifford_rev(a), atol=1e-14)

        # (a * rev(a))_0 == norm_sq(a) and other components == 0
        prod = clifford_mul_degroote(a, clifford_rev(a))
        np.testing.assert_allclose(prod[..., 0], clifford_norm_sq(a), atol=1e-12)
        np.testing.assert_allclose(prod[..., 1:], 0.0, atol=1e-12)

        # Commutator antisymmetry & pure bivector output
        comm_ab = clifford_comm(a, b)
        comm_ba = clifford_comm(b, a)
        np.testing.assert_allclose(comm_ab, -comm_ba, atol=1e-12)
        np.testing.assert_allclose(comm_ab[..., 0], 0.0, atol=1e-12)


class TestCl30Algebra(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026)

    def test_basis_relations_and_pseudoscalar(self) -> None:
        idx = {name: i for i, name in enumerate(CL30_BASIS_NAMES)}
        one = _basis_vec(8, idx["1"])
        e1, e2, e3 = (_basis_vec(8, idx[k]) for k in ("e1", "e2", "e3"))
        I = _basis_vec(8, idx["e123"])

        for ek in (e1, e2, e3):
            np.testing.assert_allclose(cl30_mul(ek, ek), one, atol=1e-14)
        np.testing.assert_allclose(cl30_anticomm(e1, e2), 0.0, atol=1e-14)
        np.testing.assert_allclose(cl30_anticomm(e2, e3), 0.0, atol=1e-14)
        np.testing.assert_allclose(cl30_anticomm(e3, e1), 0.0, atol=1e-14)
        np.testing.assert_allclose(cl30_mul(e1, e2), _basis_vec(8, idx["e12"]), atol=1e-14)
        np.testing.assert_allclose(cl30_mul(e2, e3), _basis_vec(8, idx["e23"]), atol=1e-14)
        np.testing.assert_allclose(cl30_mul(e3, e1), _basis_vec(8, idx["e31"]), atol=1e-14)
        np.testing.assert_allclose(cl30_mul(I, I), -one, atol=1e-14)

        # Pseudoscalar commutes with everything in Cl(3,0)
        x = self.rng.standard_normal((8, 8))
        self.assertLess(float(np.max(np.abs(cl30_comm(I, x)))), 1e-12)

    def test_associativity_involutions_and_even_embedding(self) -> None:
        a = self.rng.standard_normal((6, 8))
        b = self.rng.standard_normal((6, 8))
        c = self.rng.standard_normal((6, 8))
        lhs = cl30_mul(cl30_mul(a, b), c)
        rhs = cl30_mul(a, cl30_mul(b, c))
        self.assertLess(float(np.max(np.abs(lhs - rhs))), 1e-12)

        # Reversion anti-automorphism, grade involution automorphism, Clifford conj anti-auto
        self.assertLess(
            float(np.max(np.abs(cl30_rev(cl30_mul(a, b)) - cl30_mul(cl30_rev(b), cl30_rev(a))))),
            1e-12,
        )
        self.assertLess(
            float(
                np.max(
                    np.abs(
                        cl30_grade_involution(cl30_mul(a, b))
                        - cl30_mul(cl30_grade_involution(a), cl30_grade_involution(b))
                    )
                )
            ),
            1e-12,
        )
        self.assertLess(
            float(
                np.max(
                    np.abs(
                        cl30_clifford_conj(cl30_mul(a, b))
                        - cl30_mul(cl30_clifford_conj(b), cl30_clifford_conj(a))
                    )
                )
            ),
            1e-12,
        )

        # Grade projections partition unity
        recon = sum(cl30_grade_project(a, g) for g in range(max(CL30_GRADES) + 1))
        np.testing.assert_allclose(recon, a, atol=1e-14)
        np.testing.assert_allclose(cl30_mul(a, cl30_rev(a))[..., 0], cl30_norm_sq(a), atol=1e-12)

        # Exact isomorphism Cl+(3,0) ~= H inside Cl(3,0)
        q1 = self.rng.standard_normal((8, 4))
        q2 = self.rng.standard_normal((8, 4))
        prod_q = clifford_mul_degroote(q1, q2)
        prod_cl = cl30_extract_even(cl30_mul(cl30_embed_even(q1), cl30_embed_even(q2)))
        self.assertLess(float(np.max(np.abs(prod_q - prod_cl))), 1e-12)
        np.testing.assert_allclose(
            cl30_extract_even(cl30_rev(cl30_embed_even(q1))),
            clifford_rev(q1),
            atol=1e-14,
        )


class TestCl301Algebra(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(301)

    def test_degenerate_basis_relations_and_associativity(self) -> None:
        idx = {name: i for i, name in enumerate(CL301_BASIS_NAMES)}
        one = _basis_vec(16, idx["1"])
        e0, e1, e2, e3 = (_basis_vec(16, idx[k]) for k in ("e0", "e1", "e2", "e3"))
        I = _basis_vec(16, idx["e0123"])

        # Degenerate null basis e0^2 = 0 and I^2 = 0
        np.testing.assert_allclose(cl301_mul(e0, e0), 0.0, atol=1e-14)
        np.testing.assert_allclose(cl301_mul(I, I), 0.0, atol=1e-14)
        for ek in (e1, e2, e3):
            np.testing.assert_allclose(cl301_mul(ek, ek), one, atol=1e-14)
            np.testing.assert_allclose(cl301_mul(e0, ek) + cl301_mul(ek, e0), 0.0, atol=1e-14)
        # Ideal blades have zero PGA semi-norm
        self.assertAlmostEqual(float(cl301_norm_sq(e0)), 0.0, places=14)
        self.assertAlmostEqual(float(cl301_norm_sq(I)), 0.0, places=14)
        self.assertAlmostEqual(float(cl301_norm_sq(e1)), 1.0, places=14)

        # Full basis associativity check on a sample of random multivectors
        a = self.rng.standard_normal((5, 16))
        b = self.rng.standard_normal((5, 16))
        c = self.rng.standard_normal((5, 16))
        lhs = cl301_mul(cl301_mul(a, b), c)
        rhs = cl301_mul(a, cl301_mul(b, c))
        self.assertLess(float(np.max(np.abs(lhs - rhs))), 1e-11)

        # Exact involutions and grade decomposition
        self.assertLess(
            float(np.max(np.abs(cl301_rev(cl301_mul(a, b)) - cl301_mul(cl301_rev(b), cl301_rev(a))))),
            1e-11,
        )
        self.assertLess(
            float(
                np.max(
                    np.abs(
                        cl301_grade_involution(cl301_mul(a, b))
                        - cl301_mul(cl301_grade_involution(a), cl301_grade_involution(b))
                    )
                )
            ),
            1e-11,
        )
        self.assertLess(
            float(
                np.max(
                    np.abs(
                        cl301_clifford_conj(cl301_mul(a, b))
                        - cl301_mul(cl301_clifford_conj(b), cl301_clifford_conj(a))
                    )
                )
            ),
            1e-11,
        )
        recon = sum(cl301_grade_project(a, g) for g in range(max(CL301_GRADES) + 1))
        np.testing.assert_allclose(recon, a, atol=1e-14)
        np.testing.assert_allclose(cl301_comm(a, b), -cl301_comm(b, a), atol=1e-12)


class TestCl13Algebra(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(1300)

    def test_minkowski_basis_relations_and_associativity(self) -> None:
        idx = {name: i for i, name in enumerate(CL13_BASIS_NAMES)}
        one = _basis_vec(16, idx["1"])
        e0, e1, e2, e3 = (_basis_vec(16, idx[k]) for k in ("e0", "e1", "e2", "e3"))
        I = _basis_vec(16, idx["e0123"])

        # Mostly-minus Minkowski signature (+1, -1, -1, -1) and I^2 = -1
        np.testing.assert_allclose(cl13_mul(e0, e0), one, atol=1e-14)
        for ek in (e1, e2, e3):
            np.testing.assert_allclose(cl13_mul(ek, ek), -one, atol=1e-14)
            np.testing.assert_allclose(cl13_mul(e0, ek) + cl13_mul(ek, e0), 0.0, atol=1e-14)
        np.testing.assert_allclose(cl13_mul(I, I), -one, atol=1e-14)

        v = np.zeros(16, dtype=np.float64)
        v[idx["e0"]] = 3.0
        v[idx["e1"]] = 2.0
        v[idx["e2"]] = 1.0
        self.assertAlmostEqual(float(cl13_minkowski_norm_sq(v)), 9.0 - 4.0 - 1.0, places=13)

        a = self.rng.standard_normal((4, 16))
        b = self.rng.standard_normal((4, 16))
        c = self.rng.standard_normal((4, 16))
        lhs = cl13_mul(cl13_mul(a, b), c)
        rhs = cl13_mul(a, cl13_mul(b, c))
        self.assertLess(float(np.max(np.abs(lhs - rhs))), 1e-11)
        self.assertLess(
            float(np.max(np.abs(cl13_rev(cl13_mul(a, b)) - cl13_mul(cl13_rev(b), cl13_rev(a))))),
            1e-11,
        )
        self.assertLess(
            float(
                np.max(
                    np.abs(
                        cl13_grade_involution(cl13_mul(a, b))
                        - cl13_mul(cl13_grade_involution(a), cl13_grade_involution(b))
                    )
                )
            ),
            1e-11,
        )
        self.assertLess(
            float(
                np.max(
                    np.abs(
                        cl13_clifford_conj(cl13_mul(a, b))
                        - cl13_mul(cl13_clifford_conj(b), cl13_clifford_conj(a))
                    )
                )
            ),
            1e-11,
        )
        recon = sum(cl13_grade_project(a, g) for g in range(max(CL13_GRADES) + 1))
        np.testing.assert_allclose(recon, a, atol=1e-14)
        np.testing.assert_allclose(cl13_comm(a, b), -cl13_comm(b, a), atol=1e-12)


class TestCayleyAndMetriplectic(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(999)

    def test_cayley_rotor_norm_conservation_k100_and_k512(self) -> None:
        for dtype, tol_100, tol_512 in (
            (np.float64, 1e-12, 1e-12),
            (np.float32, 1e-5, 5e-5),
        ):
            m0 = self.rng.standard_normal((4, 8, 4)).astype(dtype)
            m0[..., 0] = 0.0
            m0[..., 1:] /= np.linalg.norm(m0[..., 1:], axis=-1, keepdims=True)
            om_list = [self.rng.standard_normal(m0.shape).astype(dtype) * dtype(1.5) for _ in range(512)]

            m_rat = m0.copy()
            m_rc = m0.copy()
            m_dg = m0.copy()
            drift_100_rat = 0.0
            drift_100_rc = 0.0
            drift_100_dg = 0.0
            for k, om in enumerate(om_list):
                m_rat = cayley_rotor_rational(m_rat, om, dtype(0.25))
                m_rc = rodrigues_cayley_rotor_step(m_rc, om, dtype(0.25))
                m_dg = cayley_rotor_step(m_dg, om, dtype(0.25))
                if k == 99:
                    drift_100_rat = float(np.max(np.abs(np.linalg.norm(m_rat, axis=-1) - 1.0)))
                    drift_100_rc = float(np.max(np.abs(np.linalg.norm(m_rc, axis=-1) - 1.0)))
                    drift_100_dg = float(np.max(np.abs(np.linalg.norm(m_dg, axis=-1) - 1.0)))
            drift_512_rat = float(np.max(np.abs(np.linalg.norm(m_rat, axis=-1) - 1.0)))
            drift_512_rc = float(np.max(np.abs(np.linalg.norm(m_rc, axis=-1) - 1.0)))
            drift_512_dg = float(np.max(np.abs(np.linalg.norm(m_dg, axis=-1) - 1.0)))
            pair_err = float(np.max(np.abs(m_rat - m_dg)))
            rc_err = float(np.max(np.abs(m_rc - m_dg)))

            self.assertLess(drift_100_rat, tol_100)
            self.assertLess(drift_100_rc, tol_100)
            self.assertLess(drift_100_dg, tol_100)
            self.assertLess(drift_512_rat, tol_512)
            self.assertLess(drift_512_rc, tol_512)
            self.assertLess(drift_512_dg, tol_512)
            self.assertLess(pair_err, tol_512)
            self.assertLess(rc_err, tol_512)

        # General multivector (nonzero scalar part) preserves scalar component identically
        m_full = self.rng.standard_normal((6, 4))
        om_full = self.rng.standard_normal((6, 4))
        out_rat = cayley_rotor_rational(m_full, om_full, 0.3)
        out_rc = rodrigues_cayley_rotor_step(m_full, om_full, 0.3)
        out_dg = cayley_rotor_step(m_full, om_full, 0.3)
        np.testing.assert_allclose(out_rat[..., 0], m_full[..., 0], atol=1e-13)
        np.testing.assert_allclose(out_rc[..., 0], m_full[..., 0], atol=1e-13)
        np.testing.assert_allclose(out_rat, out_dg, atol=1e-13)
        np.testing.assert_allclose(out_rc, out_dg, atol=1e-13)

    def test_two_generator_generic_projection_and_axioms(self) -> None:
        dim = 12
        a = self.rng.standard_normal((dim, dim))
        r = self.rng.standard_normal((dim, dim))
        l_raw = a - a.T
        m_raw = r @ r.T
        grad_e = self.rng.standard_normal(dim)
        grad_s = self.rng.standard_normal(dim)
        grad_c = self.rng.standard_normal(dim)

        l_op, m_op = project_two_generator_generic_operators(
            l_raw, m_raw, grad_e, grad_s, casimir_grads=[grad_c]
        )
        res = verify_two_generator_generic(
            l_op, m_op, grad_e, grad_s, casimir_grads=[grad_c], tol=1e-11
        )
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLess(abs(res["dE_dt"]), 1e-12)
        self.assertGreaterEqual(res["dS_dt"], 0.0)
        self.assertLess(res["casimir_dC_max"], 1e-12)

        dz, dz_rev, dz_irr = two_generator_generic_rhs(l_op, m_op, grad_e, grad_s)
        np.testing.assert_allclose(dz, dz_rev + dz_irr, atol=1e-14)

        # Violation check: raw unprojected matrices fail degeneracy
        bad = verify_two_generator_generic(l_raw, m_raw, grad_e, grad_s, tol=1e-8)
        self.assertFalse(bad["passed"])

    def test_generic_conditions_and_lyapunov_monotonic_descent(self) -> None:
        m = self.rng.standard_normal((3, 6, 4))
        m[..., 0] = 0.0
        m[..., 1:] /= np.linalg.norm(m[..., 1:], axis=-1, keepdims=True)
        h = self.rng.standard_normal((3, 6, 4))
        h[..., 0] = 0.0

        chk = verify_generic_conditions(m, h, gamma=0.8, alpha=0.6, tol=1e-12)
        self.assertTrue(chk["passed"], msg=str(chk))
        self.assertLess(chk["max_m_dot_cons"], 1e-13)
        self.assertLess(chk["max_m_dot_diss"], 1e-13)
        self.assertLess(chk["max_h_dot_cons"], 1e-13)
        self.assertGreaterEqual(chk["min_h_dot_diss"], 0.0)

        # Brackets match exact vector formulas
        dc = conservative_bracket(m, h, gamma=0.8)
        dd = dissipative_bracket(m, h, alpha=0.6)
        om = metriplectic_generator(m, h, gamma=0.8, alpha=0.6)
        np.testing.assert_allclose(dc[..., 1:], 0.8 * np.cross(h[..., 1:], m[..., 1:]), atol=1e-13)
        np.testing.assert_allclose(
            dd[..., 1:], -0.6 * np.cross(m[..., 1:], np.cross(m[..., 1:], h[..., 1:])), atol=1e-13
        )
        np.testing.assert_allclose(np.cross(om[..., 1:], m[..., 1:]), dc[..., 1:] + dd[..., 1:], atol=1e-13)

        # Multi-step Lyapunov energy descent & equilibrium contraction
        n_spinors = 8
        j_mat = self.rng.standard_normal((n_spinors, n_spinors)) / math.sqrt(n_spinors)
        h_ext = self.rng.standard_normal((2, n_spinors, 4))
        h_ext[..., 0] = 0.0
        m0 = self.rng.standard_normal((2, n_spinors, 4))
        m0[..., 0] = 0.0
        m0[..., 1:] /= np.linalg.norm(m0[..., 1:], axis=-1, keepdims=True)
        ef = make_quadratic_energy_np(j_mat, h_ext)

        m_final, diag = metriplectic_rollout_np(
            m0, ef, n_steps=120, gamma=0.5, alpha=1.0, dt=0.35, strict_lyapunov=True, use_rational=True
        )
        self.assertEqual(diag.monotone_drops, 120)
        self.assertLess(diag.energies[-1], diag.energies[0])
        self.assertLess(diag.eq_residuals[-1], diag.eq_residuals[0])
        self.assertLess(diag.max_norm_drift, 1e-12)
        self.assertEqual(m_final.shape, m0.shape)

        # Anderson fixed-point solver accelerates toward equilibrium on S^2
        def _fp_step(state: np.ndarray) -> np.ndarray:
            _, h_now = ef(state)
            om_now = metriplectic_generator(state, h_now, gamma=0.1, alpha=1.0)
            return cayley_rotor_rational(state, om_now, 0.15)

        m_aa, aa_info = anderson_fixed_point_solve_np(_fp_step, m0, max_iter=60, tol=1e-8)
        self.assertTrue(aa_info["converged"], msg=str(aa_info))
        self.assertLess(float(np.max(np.abs(np.linalg.norm(m_aa, axis=-1) - 1.0))), 1e-12)
        _, h_star = ef(m_aa)
        self.assertLess(float(np.mean(equilibrium_residual(m_aa, h_star))), 1e-6)

    def test_assert_zero_layernorm_pass_and_fail_mocks(self) -> None:
        class _CleanMod:
            def named_modules(self):
                return [("", self), ("fc", object())]

        assert_zero_layernorm(_CleanMod())

        for cls_name in ("LayerNorm", "RMSNorm", "BatchNorm1d", "GroupNorm", "InstanceNorm2d"):
            bad_cls = type(cls_name, (), {})

            class _BadMod:
                def __init__(self, target):
                    self.target = target

                def named_modules(self):
                    return [("", self), ("bad", self.target)]

            with self.assertRaises(AssertionError):
                assert_zero_layernorm(_BadMod(bad_cls()))


class TestPrincipalAxisAndCompiler(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(777)

    def test_svd_and_hosvd_reconstruction(self) -> None:
        a = self.rng.standard_normal((12, 8))
        res = principal_svd_align(a)
        self.assertLess(res["max_abs_rec_err"], 1e-12)
        self.assertLess(res["rel_fro_rec_err"], 1e-12)
        # Canonical sign: largest-abs entry of each U column is positive
        for col in range(res["U"].shape[1]):
            piv = int(np.argmax(np.abs(res["U"][:, col])))
            self.assertGreaterEqual(res["U"][piv, col], 0.0)

        t = self.rng.standard_normal((4, 3, 5))
        ht = align_clifford_coupling_tensor(t)
        self.assertLess(ht["max_abs_rec_err"], 1e-12)
        self.assertEqual(len(ht["factors"]), 3)

    @unittest.skipUnless(HAS_SCIPY, "scipy required for real Schur decomposition")
    def test_schur_block_decomposition_and_symmetry_align(self) -> None:
        # Construct operator with two 2x2 rotation blocks and two 1x1 real blocks
        t_true = np.array(
            [
                [0.2, 1.5, 0.0, 0.0, 0.0, 0.0],
                [-1.5, 0.2, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -0.4, 0.9, 0.0, 0.0],
                [0.0, 0.0, -0.9, -0.4, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        q_rand = sample_haar_so(6, seed=42)
        a_rot = q_rand @ t_true @ q_rand.T
        sch = schur_block_decompose(a_rot)
        self.assertLess(sch["max_abs_rec_err"], 1e-12)
        self.assertLess(sch["orth_err"], 1e-12)
        self.assertLess(sch["strict_lower_err"], 1e-12)
        self.assertEqual(sch["n_blocks_2x2"], 2)
        self.assertEqual(sch["n_blocks_1x1"], 2)

        # Symmetry-irrep alignment: block-diagonal matrix rotated by SO(6)
        sym_native = np.diag([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        blk_native = np.zeros((6, 6), dtype=np.float64)
        blk_native[:3, :3] = np.array([[2.0, 0.3, -0.1], [0.3, 1.0, 0.4], [-0.1, 0.4, 0.5]])
        blk_native[3:, 3:] = np.array([[-1.0, 0.2, 0.0], [0.2, -2.0, 0.5], [0.0, 0.5, -0.5]])
        sym_rot = q_rand @ sym_native @ q_rand.T
        blk_rot = q_rand @ blk_native @ q_rand.T

        al = orthogonal_align(blk_rot, symmetry_op=sym_rot, proper_so=True)
        self.assertEqual(al["mode"], "symmetric_irrep")
        self.assertEqual(al["block_sizes"], [3, 3])
        self.assertLess(al["off_block_ratio"], 1e-12)
        self.assertLess(al["max_abs_rec_err"], 1e-12)
        self.assertAlmostEqual(al["det_Q"], 1.0, places=12)

        # Procrustes exact SO(d) recovery
        src = self.rng.standard_normal((10, 6))
        tgt = src @ q_rand
        proc = procrustes_align(src, tgt, proper_so=True)
        self.assertLess(proc["fro_err"], 1e-12)
        self.assertLess(float(np.max(np.abs(proc["R"] - q_rand))), 1e-12)

    def test_shaw_rotation_cliff_recovery(self) -> None:
        d = 24
        diag_s = np.zeros(d, dtype=np.float64)
        diag_s[:3] = np.array([5.0, 3.0, 1.5], dtype=np.float64)
        m_native = np.diag(diag_s)
        q_l = sample_haar_so(d, seed=7)
        q_r = sample_haar_so(d, seed=13)
        self.assertTrue(verify_so_d_rotation(q_l)["passed"])
        self.assertTrue(verify_so_d_rotation(q_r)["passed"])

        diag = shaw_rotation_cliff_diagnostic(
            m_native,
            rotated_basis_left=q_l,
            rotated_basis_right=q_r,
            run_ista_probe=True,
            ista_steps=200,
            ista_l1=5e-2,
            ista_tol=5e-3,
        )
        self.assertLess(diag["singular_value_recovery_err"], 1e-12)
        self.assertGreater(diag["mdl_compression_rot_to_pa"], 2.0)
        self.assertGreater(diag["nnz_ratio_rot_to_pa"], 10.0)
        self.assertGreater(diag["tc_drop_bits"], 0.0)
        # Principal-axis basis yields strictly lower MSE under identical L1 penalty
        self.assertLess(
            diag["ista_probe"]["principal_axis"]["final_rel_mse"],
            diag["ista_probe"]["rotated"]["final_rel_mse"],
        )

    def test_export_rodata_json_and_c_header(self) -> None:
        params = {
            "W": np.array([[1.0, 0.0, -0.5], [0.0, 2.25, 0.0]], dtype=np.float32),
            "alpha": np.array([0.5, 0.25], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "weights.json"
            hpath = Path(tmp) / "weights.h"
            hs_path = Path(tmp) / "weights_sparse.h"

            jres = export_rodata_json(params, path=jpath, metadata={"tag": "unit_test"})
            parsed = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(parsed["total_elements"], 8)
            self.assertEqual(len(jres["sha256"]), 64)

            # NaN must be rejected strictly
            with self.assertRaises(ValueError):
                export_rodata_json({"bad": np.array([float("nan")])})
            with self.assertRaises(ValueError):
                export_rodata_header({"bad": np.array([float("inf")])})

            hres = export_rodata_header(params, path=hpath)
            hres2 = export_rodata_header(params, path=None)
            self.assertEqual(hres["header_text"], hres2["header_text"])
            self.assertEqual(hres["payload_sha256"], hres2["payload_sha256"])
            self.assertEqual(hres["total_bytes"], 8 * 4)
            self.assertIn(".rodata.cl_v2_weights", hres["header_text"])
            self.assertIn("__TEXT,__rodata_clv2", hres["header_text"])

            sres = export_rodata_header(params, sparse_threshold=1e-6, path=hs_path)
            self.assertEqual(sres["arrays"][0]["storage"], "sparse_coo")
            self.assertEqual(sres["arrays"][0]["nnz"], 3)

            # Syntax-check generated C headers if clang or gcc is available
            cc = shutil.which("clang") or shutil.which("gcc")
            if cc is not None:
                c_src = Path(tmp) / "check.c"
                c_src.write_text(
                    '#include "weights.h"\n#include "weights_sparse.h"\n'
                    "float probe(void) { return clv2_W[0] + clv2_alpha[0]; }\n",
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wno-unused-const-variable",
                     "-fsyntax-only", f"-I{tmp}", str(c_src)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPyTorchMetriplecticV2(unittest.TestCase):
    def test_torch_algebras_rotors_and_exact_field_grad(self) -> None:
        import torch

        torch.manual_seed(42)
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 5e-6)):
            a = torch.randn(4, 5, 4, dtype=dtype)
            b = torch.randn(4, 5, 4, dtype=dtype)
            self.assertLess(float((clifford_mul_degroote(a, b) - clifford_mul_naive(a, b)).abs().max()), tol)

            m = torch.randn(2, 6, 4, dtype=dtype)
            m[..., 0] = 0.0
            m[..., 1:] /= m[..., 1:].norm(dim=-1, keepdim=True)
            m_rc = m.clone()
            m_dg = m.clone()
            for _ in range(100):
                om = torch.randn_like(m) * 1.5
                m_rc = rodrigues_cayley_rotor_step(m_rc, om, 0.25)
                m_dg = cayley_rotor_step(m_dg, om, 0.25)
            drift_tol = 1e-12 if dtype == torch.float64 else 1e-5
            self.assertLess(float((m_rc.norm(dim=-1) - 1.0).abs().max()), drift_tol)
            self.assertLess(float((m_dg.norm(dim=-1) - 1.0).abs().max()), drift_tol)

        # Cl(3,0), Cl(3,0,1), Cl(1,3) autograd smoke & associativity
        for fn, dim in ((cl30_mul, 8), (cl301_mul, 16), (cl13_mul, 16)):
            x = torch.randn(2, dim, dtype=torch.float64, requires_grad=True)
            y = torch.randn(2, dim, dtype=torch.float64)
            z = torch.randn(2, dim, dtype=torch.float64)
            lhs = fn(fn(x, y), z)
            rhs = fn(x, fn(y, z))
            self.assertLess(float((lhs - rhs).detach().abs().max().item()), 1e-11)
            lhs.sum().backward()
            self.assertIsNotNone(x.grad)

        # Exact H_eff == -grad_M F(M) on MetriplecticHopfieldEnergy
        loop64 = MetriplecticLoopV2(n_spinors=6, K_default=3).to(dtype=torch.float64)
        m_t = torch.randn(2, 4, 6, 4, dtype=torch.float64)
        m_t[..., 0] = 0.0
        m_t[..., 1:] /= m_t[..., 1:].norm(dim=-1, keepdim=True)
        m_t.requires_grad_(True)
        h_t = torch.randn_like(m_t)
        h_t[..., 0] = 0.0
        f_val, h_eff = loop64.energy_module(m_t, h_t)
        grad_m = torch.autograd.grad(f_val.sum(), m_t)[0]
        self.assertLess(float((grad_m[..., 1:] + h_eff[..., 1:]).detach().abs().max().item()), 1e-12)

    def test_torch_modules_sparse_gate_and_flexible_scale(self) -> None:
        import torch

        torch.manual_seed(0)
        net = MetriplecticCliffordV2Net(
            in_dim=8,
            out_dim=4,
            n_spinors=6,
            K_default=4,
            K_schedule=8,
            strict_lyapunov=True,
            rotor_mode="rodrigues_cayley",
            phantom_grad_steps=2,
            use_anderson_eval=True,
            use_sparse_gate=True,
            d_gate=16,
            top_k=3,
        )
        assert_zero_layernorm(net)

        # Real PyTorch normalization layers must ALL be caught
        for mod in (
            torch.nn.LayerNorm(4),
            torch.nn.BatchNorm1d(4),
            torch.nn.GroupNorm(2, 4),
            torch.nn.InstanceNorm2d(4),
        ):
            with self.assertRaises(AssertionError):
                assert_zero_layernorm(mod)
        if hasattr(torch.nn, "RMSNorm"):
            with self.assertRaises(AssertionError):
                assert_zero_layernorm(torch.nn.RMSNorm(4))

        # Exact SO(d_gate) orthogonality of sparse routing gate
        orth_errs = net.sparse_gate.orthogonality_errors()
        for err in orth_errs.values():
            self.assertLess(err, 1e-5)

        x = torch.randn(2, 5, 8)
        target = torch.randn(2, 5, 4)
        out, diag = net(x, K=6, return_trajectory=True, return_diagnostics=True)
        self.assertEqual(out.shape, (2, 5, 4))
        self.assertLess(diag["max_norm_drift"], 1e-5)
        self.assertEqual(diag["monotone_drops"], 6)

        loss, metrics = multi_horizon_equilibrium_loss(
            diag["readout_trajectory"],
            target,
            torch.nn.functional.mse_loss,
            eq_residual_tensors=diag["eq_residual_tensors"],
            energy_tensors=diag["energy_tensors"],
            horizons=[3, 6],
        )
        loss.backward()
        self.assertIn("loss_total", metrics)
        self.assertIsNotNone(net.loop.alpha_raw.grad)
        self.assertIsNotNone(net.loop.dt_raw.grad)
        self.assertIsNotNone(net.sparse_gate.q_orth.A.grad)

        net.eval()
        out_eval, diag_eval = net(x, K=12, return_diagnostics=True)
        self.assertEqual(out_eval.shape, (2, 5, 4))
        self.assertIsNotNone(diag_eval["anderson"])

        # Flexible scale check: small (~4 KB) through large (>2 MB fp32) with no 548 B cap
        small_net = MetriplecticCliffordV2Net(in_dim=8, out_dim=4, n_spinors=12)
        large_net = MetriplecticCliffordV2Net(
            in_dim=32, out_dim=16, n_spinors=384, use_sparse_gate=True, d_gate=384, top_k=4
        )
        self.assertGreater(count_params(small_net) * 4, 1024)
        self.assertGreater(count_params(large_net) * 4, 2_000_000)

        # Direct test of PyTorch Anderson solver
        loop = MetriplecticLoopV2(n_spinors=4, K_default=2)
        m0 = torch.randn(1, 3, 4, 4, dtype=torch.float64)
        m0[..., 0] = 0.0
        m0[..., 1:] /= m0[..., 1:].norm(dim=-1, keepdim=True)
        h_ext = torch.randn_like(m0)
        h_ext[..., 0] = 0.0
        loop64 = loop.to(dtype=torch.float64)
        m_star, info = anderson_fixed_point_solve(
            lambda s: rodrigues_cayley_rotor_step(
                s, metriplectic_generator(s, loop64.energy_module(s, h_ext)[1], 0.1, 1.0), 0.15
            ),
            m0,
            max_iter=80,
            tol=1e-7,
        )
        self.assertEqual(m_star.shape, m0.shape)
        self.assertLess(float((m_star.norm(dim=-1) - 1.0).abs().max()), 1e-12)
        self.assertTrue(info["converged"], msg=str(info))

        # Causal gate check
        cgate = OrthogonalSparseRoutingGate(in_dim=12, out_dim=6, d_gate=16, top_k=3, causal=True)
        assert_zero_layernorm(cgate)
        xc = torch.randn(2, 6, 12)
        y1 = cgate(xc)
        xc_pert = xc.clone()
        xc_pert[:, -1, :] += 10.0
        y2 = cgate(xc_pert)
        self.assertLess(float((y1[:, :-1, :] - y2[:, :-1, :]).detach().abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
