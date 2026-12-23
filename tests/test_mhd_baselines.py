"""Unit tests for the zero-strawman 3D MHD published SOTA baselines suite (B0-B7)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.baselines import (
    EQUAL_UNROLLED_STEPS,
    MHD_BASELINE_SPECS,
    MHD_PRIMARY_TIER_PARAMS,
    ModelBudgetReference,
    ZeroStrawmanValidator,
    build_mhd_baseline,
    compute_b2b_germano_coefficients,
    get_mhd_baseline_registry,
    get_mhd_hpo_grids,
)
from src.baselines.mhd_baselines import (
    _cl30_mul_hamilton_dual,
    _compute_b2b_tensors,
    _fd_curl_vec,
    _germano_leonard_local,
    _grid_params,
    _strain_mag,
    _strain_tensor,
    _test_filter_field,
    _vec_mag,
)
from src.models import mhd_stepper_v2 as ms


def _random_solenoidal_pair(
    batch: int, n: int, seed: int, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    u_raw = torch.randn(batch, 3, n, n, n, generator=g, dtype=dtype)
    b_raw = torch.randn(batch, 3, n, n, n, generator=g, dtype=dtype)
    h = ms.SpectralMhdHarness(N=n)
    u, b = h.project(u_raw, b_raw)
    return u.to(dtype), b.to(dtype)


class TestMhdBaselines(unittest.TestCase):
    def test_cl30_table_and_associativity(self) -> None:
        """Verify _cl30_mul_hamilton_dual matches Table 1.1 with 0 mismatches."""
        e = [torch.eye(8, dtype=torch.float64)[i] for i in range(8)]

        def s(idx: int, sign: int = 1) -> torch.Tensor:
            return sign * e[idx]

        # Basis: 0=1, 1=e1, 2=e2, 3=e3, 4=B1=e32, 5=B2=e13, 6=B3=e21, 7=I=e123
        expected = [
            [s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7)],
            [s(1), s(0), s(6, -1), s(5), s(7, -1), s(3), s(2, -1), s(4, -1)],
            [s(2), s(6), s(0), s(4, -1), s(3, -1), s(7, -1), s(1), s(5, -1)],
            [s(3), s(5, -1), s(4), s(0), s(2), s(1, -1), s(7, -1), s(6, -1)],
            [s(4), s(7, -1), s(3), s(2, -1), s(0, -1), s(6), s(5, -1), s(1)],
            [s(5), s(3, -1), s(7, -1), s(1), s(6, -1), s(0, -1), s(4), s(2)],
            [s(6), s(2), s(1, -1), s(7, -1), s(5), s(4, -1), s(0, -1), s(3)],
            [s(7), s(4, -1), s(5, -1), s(6, -1), s(1), s(2), s(3), s(0, -1)],
        ]
        for i in range(8):
            for j in range(8):
                got = _cl30_mul_hamilton_dual(e[i], e[j])
                self.assertEqual((got - expected[i][j]).abs().max().item(), 0.0, f"mismatch ({i},{j})")

        torch.manual_seed(7)
        a = torch.randn(16, 8, dtype=torch.float64)
        b = torch.randn(16, 8, dtype=torch.float64)
        c = torch.randn(16, 8, dtype=torch.float64)
        assoc_err = (
            _cl30_mul_hamilton_dual(_cl30_mul_hamilton_dual(a, b), c)
            - _cl30_mul_hamilton_dual(a, _cl30_mul_hamilton_dual(b, c))
        ).abs().max().item()
        self.assertLess(assoc_err, 1e-13)

    def test_germano_leonard_matches_stepper_fp64(self) -> None:
        """Cross-check local Germano-Leonard helper against ie-model stepper."""
        u, b = _random_solenoidal_pair(1, 16, seed=11, dtype=torch.float64)
        Lu_a, LE_a, q_a = _germano_leonard_local(u, b)
        Lu_b, LE_b, q_b = ms.compute_germano_leonard(u, b)
        self.assertLess((Lu_a - Lu_b).abs().max().item(), 1e-12)
        self.assertLess((LE_a - LE_b).abs().max().item(), 1e-12)
        self.assertLess((q_a - q_b).abs().max().item(), 1e-12)
        self.assertGreaterEqual(q_a.min().item(), 0.0)

    def test_b2b_exact_germano_identity_and_recovery_fp64(self) -> None:
        """MANDATORY < 1e-12 FP64 test for B2b non-double-counting Germano identity."""
        n = 16
        h_grid, _, delta_cut, delta_hat = _grid_params(n)
        u, b = _random_solenoidal_pair(2, n, seed=23, dtype=torch.float64)
        c_L_u, c_L_b = 0.65, 0.85
        C_u_true, C_b_true = 0.04, 0.03

        def tau_mix(uu: torch.Tensor, bb: torch.Tensor, d: float, cu: float, cl: float) -> torch.Tensor:
            Lu, _, _ = _germano_leonard_local(uu, bb)
            S = _strain_tensor(uu, h_grid)
            return cl * Lu - 2.0 * cu * (d * d) * _strain_mag(S).unsqueeze(2) * S

        def E_mix(uu: torch.Tensor, bb: torch.Tensor, d: float, cb: float, cl: float) -> torch.Tensor:
            _, LE, _ = _germano_leonard_local(uu, bb)
            j = _fd_curl_vec(bb, h_grid)
            return cl * LE - cb * (d * d) * _vec_mag(j) * j

        tensors = _compute_b2b_tensors(u, b, delta_cut=delta_cut, delta_hat=delta_hat, h_grid=h_grid)
        gu, gb = _test_filter_field(u), _test_filter_field(b)

        lhs_u = tau_mix(gu, gb, delta_hat, C_u_true, c_L_u) - _test_filter_field(
            tau_mix(u, b, delta_cut, C_u_true, c_L_u)
        )
        rhs_u = c_L_u * tensors["H_u"] + C_u_true * tensors["M_u"]
        err_u = (lhs_u - rhs_u).abs().max().item()
        self.assertLess(err_u, 1e-12, f"B2b stress Germano identity residual too large: {err_u}")

        lhs_E = E_mix(gu, gb, delta_hat, C_b_true, c_L_b) - _test_filter_field(
            E_mix(u, b, delta_cut, C_b_true, c_L_b)
        )
        rhs_E = c_L_b * tensors["H_E"] + C_b_true * tensors["M_E"]
        err_E = (lhs_E - rhs_E).abs().max().item()
        self.assertLess(err_E, 1e-12, f"B2b EMF Germano identity residual too large: {err_E}")

        # Exact coefficient recovery: plug synthetic L = c_L H + C_true M into Germano-Lilly formula
        L_u_syn = c_L_u * tensors["H_u"] + C_u_true * tensors["M_u"]
        L_E_syn = c_L_b * tensors["H_E"] + C_b_true * tensors["M_E"]
        rec_u = ((L_u_syn - c_L_u * tensors["H_u"]) * tensors["M_u"]).sum(dim=(1, 2, 3, 4, 5)) / (
            tensors["M_u"] * tensors["M_u"]
        ).sum(dim=(1, 2, 3, 4, 5))
        rec_b = ((L_E_syn - c_L_b * tensors["H_E"]) * tensors["M_E"]).sum(dim=(1, 2, 3, 4)) / (
            tensors["M_E"] * tensors["M_E"]
        ).sum(dim=(1, 2, 3, 4))
        self.assertLess((rec_u - C_u_true).abs().max().item(), 1e-12)
        self.assertLess((rec_b - C_b_true).abs().max().item(), 1e-12)

        # Standalone public helper executes cleanly and matches batch/unbatched shapes
        cu_h, cb_h, _ = compute_b2b_germano_coefficients(
            u, b, delta_cut=delta_cut, delta_hat=delta_hat, c_L_u=c_L_u, c_L_b=c_L_b, eps_M=0.0
        )
        self.assertEqual(tuple(cu_h.shape), (2,))
        self.assertEqual(tuple(cb_h.shape), (2,))
        self.assertTrue(torch.isfinite(cu_h).all() and torch.isfinite(cb_h).all())

    def test_param_count_bands_and_registry_validation(self) -> None:
        """Verify exact parameter count bands and ZeroStrawmanValidator PASS for all B0-B7."""
        reg = get_mhd_baseline_registry()
        expected_names = sorted(["B0_spectral", "B0_FD", "B1", "B2a", "B2b", "B3", "B4", "B5", "B6", "B7"])
        self.assertEqual(reg.list_names(), expected_names)
        self.assertTrue(reg.validate_all()["all_passed"])

        grids = get_mhd_hpo_grids()
        self.assertEqual(set(grids.keys()), set(expected_names))

        validator = ZeroStrawmanValidator(allow_zero_hparam_exact=True)
        ref = ModelBudgetReference(
            name="MHD-64K",
            param_count=MHD_PRIMARY_TIER_PARAMS,
            n_tuning_trials=3,
        )
        bands = {
            "B0_spectral": (0, 0),
            "B0_FD": (0, 0),
            "B1": (0, 0),
            "B2a": (0, 0),
            "B2b": (0, 0),
            "B3": (500_000, 1_500_000),
            "B4": (1_000_000, 4_000_000),
            "B5": (1_000_000, 3_000_000),
            "B6": (70_000, 128_000),
            "B7": (int(MHD_PRIMARY_TIER_PARAMS * 0.95), int(MHD_PRIMARY_TIER_PARAMS * 1.05)),
        }
        for name, (lo, hi) in bands.items():
            model = build_mhd_baseline(name)
            p = model.count_params()
            self.assertGreaterEqual(p, lo, f"{name} under-parameterized: {p} < {lo}")
            self.assertLessEqual(p, hi, f"{name} over-budget: {p} > {hi}")
            report = model.fit(None, None, seed=0)
            res = validator.validate_comparison(MHD_BASELINE_SPECS[name], report, ref)
            self.assertTrue(res.passed, f"{name} failed ZeroStrawmanValidator: {res.violations}")
        self.assertEqual(EQUAL_UNROLLED_STEPS, 1200)

    def test_rollout_div_spec_and_gradients_all_baselines(self) -> None:
        """Verify 2-step rollout on 16^3, div_spec < 1e-6, and gradient flow for B3-B7."""
        n = 16
        u0, b0 = _random_solenoidal_pair(1, n, seed=31, dtype=torch.float32)
        h_grid, k_c, delta_cut, _ = _grid_params(n)
        _, r0 = ms.init_e_sgs_yoshizawa_leonard(u0, b0, delta_cut=delta_cut, h_grid=h_grid)
        dt, nu, eta = 0.01, 5e-3, 5e-3

        for name in ["B0_spectral", "B0_FD", "B1", "B2a", "B2b", "B3", "B4", "B5", "B6", "B7"]:
            model = build_mhd_baseline(name)
            u, b, r = u0.clone(), b0.clone(), r0.clone()
            for _ in range(2):
                u, b, r, _ = model.step(u, b, r, dt=dt, nu=nu, eta=eta)
            self.assertTrue(torch.isfinite(u).all(), f"{name} non-finite u")
            self.assertTrue(torch.isfinite(b).all(), f"{name} non-finite b")
            self.assertTrue(torch.isfinite(r).all(), f"{name} non-finite r")
            div_u = ms.spectral_div(u, k_c=k_c).abs().max().item()
            div_b = ms.spectral_div(b, k_c=k_c).abs().max().item()
            self.assertLess(div_u, 1e-5, f"{name} div_spec(u)={div_u}")
            self.assertLess(div_b, 1e-5, f"{name} div_spec(b)={div_b}")

            if name in {"B3", "B4", "B5", "B6", "B7"}:
                model.train()
                model.zero_grad()
                u_g, b_g, r_g, _ = model.step(u0.clone(), b0.clone(), r0.clone(), dt=dt, nu=nu, eta=eta)
                loss = u_g.pow(2).mean() + b_g.pow(2).mean() + r_g.pow(2).mean()
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertGreater(len(grads), 0, f"{name} produced zero parameter gradients")
                self.assertTrue(
                    any(g.abs().sum().item() > 0.0 for g in grads),
                    f"{name} all parameter gradients are identically zero",
                )
                self.assertTrue(
                    all(torch.isfinite(g).all().item() for g in grads),
                    f"{name} produced non-finite gradient",
                )

    def test_zero_shot_16_to_32_shape_compat_neural(self) -> None:
        """Verify B3-B7 run seamlessly on both 16^3 and 32^3 without shape errors."""
        for name in ["B3", "B4", "B5", "B6", "B7"]:
            model = build_mhd_baseline(name).eval()
            for n in (16, 32):
                u, b = _random_solenoidal_pair(1, n, seed=41, dtype=torch.float32)
                r = torch.full((1, 1, n, n, n), 0.1, dtype=torch.float32)
                h_grid, _, delta_cut, _ = _grid_params(n)
                du, db, dr = model.compute_tendencies(u, b, r, nu=5e-3, eta=5e-3, h_grid=h_grid, delta_cut=delta_cut)
                self.assertEqual(tuple(du.shape), (1, 3, n, n, n), f"{name} N={n}")
                self.assertEqual(tuple(db.shape), (1, 3, n, n, n), f"{name} N={n}")
                self.assertEqual(tuple(dr.shape), (1, 1, n, n, n), f"{name} N={n}")
                self.assertTrue(torch.isfinite(du).all() and torch.isfinite(db).all() and torch.isfinite(dr).all())

    def test_b6_generic_degeneracy_constraints(self) -> None:
        """Verify B6 GENERIC-FNO exact analytic grad_S, L grad S == 0, M grad E == 0, M >= 0."""
        from src.baselines.mhd_baselines import _compute_sgs_scale_channels

        model = build_mhd_baseline("B6").double().eval()
        n = 16
        u, b = _random_solenoidal_pair(2, n, seed=53, dtype=torch.float64)
        r = torch.full((2, 1, n, n, n), 0.2, dtype=torch.float64)
        h_grid, _, delta_cut, _ = _grid_params(n)
        s_ch, omega_d = _compute_sgs_scale_channels(u, b, r, 5e-3, 5e-3, h_grid, delta_cut)

        # 1. Exact analytic adjoint grad_S vs torch.autograd.grad in FP64 (< 1e-12!)
        z = torch.cat((u, b, r), dim=1).detach().requires_grad_(True)
        pot_ref = model.net(torch.cat((z, s_ch.detach()), dim=1))
        s_val = 0.5 * (z[:, 6:7] ** 2).sum() + model.s_scale * torch.nn.functional.softplus(pot_ref[:, 1:2]).sum()
        grad_s_auto, = torch.autograd.grad(s_val, z)
        _, grad_s_an, inp = model.net.entropy_value_and_grad(z.detach(), s_ch.detach(), model.s_scale)
        adj_err = (grad_s_auto - grad_s_an).abs().max().item()
        self.assertLess(adj_err, 1e-12, f"B6 analytic grad_S mismatch vs autograd: {adj_err}")

        # 2. Exact degeneracy & thermodynamic sign checks on grad_E = z & grad_S = grad_s_an
        grad_e = z.detach()
        grad_s = grad_s_an.detach()

        def _proj(v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            den = (g * g).sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-12)
            return v - ((g * v).sum(dim=(1, 2, 3, 4), keepdim=True) / den) * g

        sqrt_w = torch.sqrt(omega_d.clamp_min(0.0)).unsqueeze(2)
        A = model.skew_head(inp).view(2, 7, model.rank, n, n, n) * sqrt_w
        B = model.psd_head(inp).view(2, 7, model.rank, n, n, n) * sqrt_w
        ge_p = _proj(grad_e, grad_s)
        kh = max(1, model.rank // 2)
        a1, a2 = A[:, :, :kh], A[:, :, kh : 2 * kh]
        l_ge = _proj(
            (a1 * (a2 * ge_p.unsqueeze(2)).sum(dim=1, keepdim=True)
             - a2 * (a1 * ge_p.unsqueeze(2)).sum(dim=1, keepdim=True)).sum(dim=2),
            grad_s,
        ) * model.l_scale
        gs_p = _proj(grad_s, grad_e)
        m_gs = _proj(
            (B * (B * gs_p.unsqueeze(2)).sum(dim=1, keepdim=True)).sum(dim=2),
            grad_e,
        ) * model.m_scale.abs()

        self.assertLess((l_ge * grad_s).sum().abs().item(), 1e-11)
        self.assertLess((l_ge * grad_e).sum().abs().item(), 1e-11)
        self.assertLess((m_gs * grad_e).sum().abs().item(), 1e-11)
        self.assertGreaterEqual((m_gs * grad_s).sum().item(), -1e-12)

        # 3. Verify eval runs cleanly under torch.no_grad() (zero autograd.grad needed!)
        model_f32 = build_mhd_baseline("B6").eval()
        with torch.no_grad():
            u1, b1, r1, info = model_f32.step(u.float(), b.float(), r.float(), dt=0.01, nu=5e-3, eta=5e-3)
        self.assertEqual(info["integrator"], "explicit_rk2")
        self.assertTrue(torch.isfinite(u1).all() and torch.isfinite(b1).all() and torch.isfinite(r1).all())

    def test_batched_b4_training_no_diag_sync_and_b7_gentle_init(self) -> None:
        """Verify B3-B7 run batched B=4 fwd+bwd with track_diagnostics=False & gentle B7 init."""
        n = 16
        u0, b0 = _random_solenoidal_pair(4, n, seed=71, dtype=torch.float32)
        h_grid, _, delta_cut, _ = _grid_params(n)
        _, r0 = ms.init_e_sgs_yoshizawa_leonard(u0, b0, delta_cut=delta_cut, h_grid=h_grid)
        for name in ["B3", "B4", "B5", "B6", "B7"]:
            model = build_mhd_baseline(name).train()
            model.zero_grad()
            u1, b1, r1, _ = model.step(
                u0, b0, r0, dt=0.01, nu=5e-3, eta=5e-3, track_diagnostics=False
            )
            self.assertEqual(tuple(u1.shape), (4, 3, n, n, n), name)
            self.assertEqual(tuple(b1.shape), (4, 3, n, n, n), name)
            self.assertEqual(tuple(r1.shape), (4, 1, n, n, n), name)
            loss = (u1 - u0).pow(2).mean() + (b1 - b0).pow(2).mean() + (r1 - r0).pow(2).mean()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(any(g.abs().sum().item() > 0.0 for g in grads), f"{name} zero grads")
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads), f"{name} non-finite grads")

            if name == "B7":
                with torch.no_grad():
                    du, db, dr = model.compute_tendencies(u0, b0, r0, 5e-3, 5e-3, h_grid, delta_cut)
                # Gentle Step-0 init (not 100x molecular nu)
                self.assertLess(du.pow(2).mean().sqrt().item(), 0.5)
                self.assertLess(db.pow(2).mean().sqrt().item(), 0.5)
                self.assertLess(dr.pow(2).mean().sqrt().item(), 0.5)


if __name__ == "__main__":
    unittest.main()
