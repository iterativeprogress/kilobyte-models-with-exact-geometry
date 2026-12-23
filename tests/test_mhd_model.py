"""Comprehensive unit tests for 3D MHD Metriplectic Cl(3,0) v2, Pareto tiers, and X-Ray."""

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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import (  # noqa: E402
    MHD_TIERS,
    MetriplecticMhdStepperV2,
    MhdCl30Closure,
    MhdClosedForm512B,
    SafeSqrt,
    SpectralMhdHarness,
    assert_zero_layernorm,
    build_mhd_closure,
    compute_germano_leonard,
    count_params,
    craya_herring_basis,
    fd_curl,
    fd_div,
    init_e_sgs_yoshizawa_leonard,
    mhd_pin3_feature_lift,
    project_clean,
    run_mhd_xray_pipeline,
    spectral_coulomb_A,
    spectral_div,
    stage_s1_ideal_mhd,
    stage_s2a_skew_rrk2,
    stage_s3_curl_curl_psd,
)


def _make_turbulent_state(
    N: int = 16, B: int = 1, seed: int = 0, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    u_raw = torch.randn((B, 3, N, N, N), generator=g, dtype=dtype)
    b_raw = torch.randn((B, 3, N, N, N), generator=g, dtype=dtype)
    # Apply k^-2 decay for realistic turbulent spectrum (Q_filt/DeltaE_diss << 1%)
    k1 = torch.fft.fftfreq(N, d=1.0 / N, dtype=torch.float64)
    kx, ky, kz = torch.meshgrid(k1, k1, k1, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    filt = torch.where(k2 > 0, (1.0 + k2).pow(-1.5), torch.zeros_like(k2)).to(dtype=dtype)
    u_f = torch.fft.ifftn(torch.fft.fftn(u_raw, dim=(-3, -2, -1)) * filt, dim=(-3, -2, -1)).real
    b_f = torch.fft.ifftn(torch.fft.fftn(b_raw, dim=(-3, -2, -1)) * filt, dim=(-3, -2, -1)).real
    u, b = project_clean(u_f, b_f, k_c=N // 3)
    # Normalize RMS to ~1
    u = u / u.std().clamp_min(1e-6)
    b = b / b.std().clamp_min(1e-6)
    _, r0 = init_e_sgs_yoshizawa_leonard(u, b)
    return u, b, r0


class TestMhdParameterCountsAndZeroLN(unittest.TestCase):
    def test_exact_6_tier_parameter_counts_and_zero_layernorm(self) -> None:
        expected = {
            "MHD-512B": (128, 512),
            "MHD-4K": (996, 3984),
            "MHD-32K": (8043, 32172),
            "MHD-64K": (16198, 64792),
            "MHD-128K": (32297, 129188),
            "MHD-256K": (62294, 249176),
        }
        for tier_id, (exp_p, exp_b) in expected.items():
            spec = MHD_TIERS[tier_id]
            self.assertEqual(spec.expected_params, exp_p)
            self.assertEqual(spec.expected_bytes, exp_b)
            self.assertEqual(spec.breakdown()["total"], exp_p)
            model = build_mhd_closure(tier_id)
            assert_zero_layernorm(model)
            got = count_params(model)
            self.assertEqual(got, exp_p, msg=f"{tier_id}: got {got}, expected {exp_p}")
            self.assertEqual(got * 4, exp_b)

    def test_abl1_layernorm_fails_checker(self) -> None:
        m = build_mhd_closure("MHD-4K", ablation_mode="abl1_layernorm")
        with self.assertRaises(AssertionError):
            assert_zero_layernorm(m)


class TestMhdMathAndConservation(unittest.TestCase):
    def test_nyquist_checkerboard_and_zero_state_guards(self) -> None:
        N = 16
        # Checkerboard (N/2, 0, 0) and (N/2, N/2, N/2)
        idx = torch.arange(N, dtype=torch.float64)
        gx, gy, gz = torch.meshgrid(idx, idx, idx, indexing="ij")
        cb1 = ((-1.0) ** gx).view(1, 1, N, N, N).expand(1, 3, N, N, N).contiguous()
        cb2 = ((-1.0) ** (gx + gy + gz)).view(1, 1, N, N, N).expand(1, 3, N, N, N).contiguous()
        for cb in (cb1, cb2):
            a_spec = spectral_coulomb_A(cb, k_c=N // 3, use_modified_k=False)
            a_mod = spectral_coulomb_A(cb, k_c=N // 3, use_modified_k=True)
            self.assertEqual(float(a_spec.abs().max().item()), 0.0)
            self.assertEqual(float(a_mod.abs().max().item()), 0.0)

        # Zero state triggers clean zero-norm guards in (S1), (S2a), (S3)
        z0 = torch.zeros((1, 3, N, N, N), dtype=torch.float64)
        r0 = torch.zeros((1, 1, N, N, N), dtype=torch.float64)
        u1, b1, _, fb = stage_s1_ideal_mhd(z0, z0, tau=0.05)
        self.assertEqual(fb, 0)
        self.assertEqual(float(u1.abs().max().item()), 0.0)
        u2, b2, r2, s2i = stage_s2a_skew_rrk2(z0, z0, r0, z0, z0, tau=0.05)
        self.assertEqual(s2i["gamma_rev_mean"], 0.0)
        self.assertTrue(torch.all(torch.isfinite(u2) & torch.isfinite(b2) & torch.isfinite(r2)))
        eye0 = torch.zeros((1, 3, 3, N, N, N), dtype=torch.float64)
        u3, b3, r3, de, s3i = stage_s3_curl_curl_psd(z0, z0, r0, eye0, eye0, tau=0.05)
        self.assertEqual(float(de.item()), 0.0)
        self.assertEqual(s3i["rho_diss_mean"], 0.0)
        self.assertTrue(torch.all(torch.isfinite(u3) & torch.isfinite(b3) & torch.isfinite(r3)))

    def test_pole_free_craya_herring_basis(self) -> None:
        N = 8
        ch = craya_herring_basis(N, N, N, dtype=torch.float64, k_c=N // 3)
        k = ch["k"]
        e1, e2, ep = ch["e1"], ch["e2"], ch["e_plus"]
        mask = ch["mask_23_nz"]
        # Test orthogonality, unit length, helicity eigenvalue i k x e_+ = +|k| e_+
        k_dot_e1 = (k * e1).sum(dim=0)[mask].abs().max().item()
        k_dot_e2 = (k * e2).sum(dim=0)[mask].abs().max().item()
        e1_norm = ((e1 * e1).sum(dim=0)[mask] - 1.0).abs().max().item()
        e2_norm = ((e2 * e2).sum(dim=0)[mask] - 1.0).abs().max().item()
        self.assertLess(k_dot_e1, 1e-14)
        self.assertLess(k_dot_e2, 1e-14)
        self.assertLess(e1_norm, 1e-14)
        self.assertLess(e2_norm, 1e-14)

        # Explicitly check z-axis pole modes (0, 0, +1) and (0, 0, -1)
        ep_pos = ep[:, 0, 0, 1]
        ep_neg = ep[:, 0, 0, N - 1]
        self.assertLess(float((ep_neg + ep_pos.conj()).abs().max().item()), 1e-14)

        # i k x e_+ == |k| e_+
        kx, ky, kz = k[0], k[1], k[2]
        cx = 1j * (ky * ep[2] - kz * ep[1])
        cy = 1j * (kz * ep[0] - kx * ep[2])
        cz = 1j * (kx * ep[1] - ky * ep[0])
        cross = torch.stack((cx, cy, cz), dim=0)
        eig_err = (cross - ch["k_mag"].unsqueeze(0) * ep)[:, mask].abs().max().item()
        self.assertLess(eig_err, 1e-14)

    def test_germano_bounds_galilean_invariance_and_pin3(self) -> None:
        u, b, r = _make_turbulent_state(N=16, B=1, seed=7, dtype=torch.float64)
        feats = mhd_pin3_feature_lift(u, b, r, nu=5e-3, eta=5e-3)

        # Universal Cauchy-Schwarz bounds: ||L_u_tilde||_F <= 1, ||L_E_tilde||_2 <= 0.5
        lu_fro = feats["L_u_tilde"].pow(2).sum(dim=(1, 2)).sqrt().max().item()
        le_nrm = feats["L_E_tilde"].pow(2).sum(dim=1).sqrt().max().item()
        self.assertLessEqual(lu_fro, 1.0 + 1e-12)
        self.assertLessEqual(le_nrm, 0.5 + 1e-12)

        # Non-negative q_germ_sq and Galilean U_0 shift invariance
        _, _, q_sq = compute_germano_leonard(u, b)
        self.assertGreaterEqual(float(q_sq.min().item()), 0.0)
        u_shift = u + torch.tensor([100.0, -50.0, 25.0], dtype=torch.float64).view(1, 3, 1, 1, 1)
        feats_shift = mhd_pin3_feature_lift(u_shift, b, r, nu=5e-3, eta=5e-3)
        self.assertLess(float((feats["g0"] - feats_shift["g0"]).abs().max().item()), 1e-11)
        self.assertLess(float((feats["g1"] - feats_shift["g1"]).abs().max().item()), 1e-11)

        # Pin(3) parity inversion P: (u, b) -> (-u, +b) => (Psi_rev, E_rev, nu_w, eta_t) -> (+, -, +, +)
        for model in (build_mhd_closure("MHD-4K").to(torch.float64), build_mhd_closure("MHD-512B").to(torch.float64)):
            # Spatial inversion x -> -x along all 3 axes on periodic grid: roll(flip, +1)
            def _pinv(t: torch.Tensor) -> torch.Tensor:
                return torch.roll(torch.flip(t, dims=(-3, -2, -1)), shifts=(1, 1, 1), dims=(-3, -2, -1))

            u_p = -_pinv(u)
            b_p = _pinv(b)
            r_p = _pinv(r)
            with torch.no_grad():
                o1 = model(u, b, r)
                o2 = model(u_p, b_p, r_p)
            self.assertLess(float((o2["Psi_rev"] - _pinv(o1["Psi_rev"])).abs().max().item()), 1e-11)
            self.assertLess(float((o2["E_rev"] + _pinv(o1["E_rev"])).abs().max().item()), 1e-11)
            self.assertLess(float((o2["nu_w"] - _pinv(o1["nu_w"])).abs().max().item()), 1e-11)
            self.assertLess(float((o2["eta_t"] - _pinv(o1["eta_t"])).abs().max().item()), 1e-11)

        # Arbitrary continuous SO(3) rotation equivariance on forward_from_features
        m4 = build_mhd_closure("MHD-4K").to(torch.float64)
        q_rand, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
        if float(torch.linalg.det(q_rand).item()) < 0.0:
            q_rand[:, 0] = -q_rand[:, 0]
        feats_rot = dict(feats)
        feats_rot["g1"] = torch.einsum("ai,ncixyz->ncaxyz", q_rand, feats["g1"])
        feats_rot["g2"] = torch.einsum("ai,ncixyz->ncaxyz", q_rand, feats["g2"])
        feats_rot["sym_even"] = torch.einsum("ia,jb,ncabxyz->ncijxyz", q_rand, q_rand, feats["sym_even"])
        feats_rot["sym_odd"] = torch.einsum("ia,jb,ncabxyz->ncijxyz", q_rand, q_rand, feats["sym_odd"])
        dc = math.pi / float(16 // 3)
        with torch.no_grad():
            o_orig = m4.forward_from_features(feats, delta_cut=dc)
            o_rot = m4.forward_from_features(feats_rot, delta_cut=dc)
        psi_rot_exp = torch.einsum("ai,nixyz->naxyz", q_rand, o_orig["Psi_rev"])
        e_rot_exp = torch.einsum("ai,nixyz->naxyz", q_rand, o_orig["E_rev"])
        nu_rot_exp = torch.einsum("ia,jb,nabxyz->nijxyz", q_rand, q_rand, o_orig["nu_w"])
        et_rot_exp = torch.einsum("ia,jb,nabxyz->nijxyz", q_rand, q_rand, o_orig["eta_t"])
        self.assertLess(float((o_rot["Psi_rev"] - psi_rot_exp).abs().max().item()), 1e-11)
        self.assertLess(float((o_rot["E_rev"] - e_rot_exp).abs().max().item()), 1e-11)
        self.assertLess(float((o_rot["nu_w"] - nu_rot_exp).abs().max().item()), 1e-11)
        self.assertLess(float((o_rot["eta_t"] - et_rot_exp).abs().max().item()), 1e-11)

    def test_100_step_hybrid_conservation_fp64_and_fp32(self) -> None:
        # Pure-FP32 100-step fftn/ifftn accumulates ~1.3 ULP/step (~1.6e-5); for < 1e-12
        # ledger drift with an FP32 closure use MetriplecticMhdStepperV2(..., stepper_dtype=torch.float64).
        for dtype, cons_tol, div_tol in ((torch.float64, 1e-12, 1e-12), (torch.float32, 5e-5, 1e-5)):
            u, b, r = _make_turbulent_state(N=16, B=1, seed=11, dtype=dtype)
            stepper = MetriplecticMhdStepperV2(N=16)
            closure = build_mhd_closure("MHD-4K").to(dtype=dtype)
            closure.eval()
            e0 = float((stepper.harness.energy_bar(u, b) + stepper.harness.energy_sgs(r)).item())
            q_mol = 0.0
            q_filt = 0.0
            e_diss = 0.0
            fb_tot = 0
            max_err = 0.0
            max_div_spec = 0.0
            max_div_fd_inc = 0.0
            with torch.no_grad():
                for _ in range(100):
                    u, b, r, led = stepper(u, b, r, closure, tau=0.02, nu=5e-3, eta=5e-3)
                    q_mol += float(led["delta_e_mol"].item())
                    q_filt += float(led["delta_e_filt"].item())
                    e_diss += float(led["delta_e_diss"].item())
                    fb_tot += int(led["s1_fallback_count"])
                    bal = float(led["E_tot"].item()) + q_mol + q_filt
                    max_err = max(max_err, abs(bal - e0) / max(e0, 1e-12))
                    max_div_spec = max(max_div_spec, led["div_spec_max"])
                    max_div_fd_inc = max(max_div_fd_inc, led["div_fd_inc_max"])
            self.assertEqual(fb_tot, 0)
            self.assertLess(max_err, cons_tol)
            self.assertLess(max_div_spec, div_tol)
            self.assertLess(max_div_fd_inc, div_tol)
            self.assertLess(q_filt / max(e_diss, 1e-12), 0.01)  # < 1% P0 gate!
            self.assertGreaterEqual(float(r.min().item()), 0.0)

    def test_safesqrt_autograd_and_all_8_ablations(self) -> None:
        e_vals = torch.tensor([0.0, 1e-6, 1e-2, 1.0], dtype=torch.float64, requires_grad=True)
        r_vals = SafeSqrt(2.0 * e_vals, eps_r=1e-6)
        r_vals.sum().backward()
        self.assertTrue(torch.all(torch.isfinite(e_vals.grad)))
        # Exact forward value == sqrt(2*e)
        torch.testing.assert_close(r_vals.detach(), torch.sqrt(2.0 * e_vals.detach()), atol=1e-15, rtol=1e-15)
        # Relative error ~ eps_r^2 / (4*e) at e=1e-2 -> < 1e-10
        exact_grad = 1.0 / math.sqrt(2.0 * 1e-2)
        rel_err = abs(float(e_vals.grad[2].item()) - exact_grad) / exact_grad
        self.assertLess(rel_err, 1e-10)

        u, b, r = _make_turbulent_state(N=8, B=1, seed=3, dtype=torch.float32)
        modes = (
            "abl1_layernorm",
            "abl2_M_only",
            "abl3_L_only",
            "abl4_explicit_rk4",
            "abl5_cartesian_6ch",
            "abl6_transient_k3",
            "abl8_no_germano",
        )
        for mode in modes:
            cl = build_mhd_closure("MHD-4K", ablation_mode=mode)
            st = MetriplecticMhdStepperV2(N=8, ablation_mode=mode)
            st.train()
            un, bn, rn, led = st(u, b, r, cl, tau=0.01, nu=5e-3, eta=5e-3)
            loss = (un * un).mean() + (bn * bn).mean() + (rn * rn).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("E_tot", led)

    def test_xray_pipeline_and_c11_header_compile(self) -> None:
        u, b, r = _make_turbulent_state(N=8, B=1, seed=5, dtype=torch.float32)
        torch.manual_seed(1234)
        model = build_mhd_closure("MHD-4K")
        # Explicitly verify adversarial all-negative B_C sign-flip gauge (tests gamma2_chirality!)
        from src.models.mhd_xray import _apply_exact_bc_gauge
        neg_P = [
            -torch.eye(model.spec.C0).numpy(),
            -torch.eye(model.spec.C1).numpy(),
            -torch.eye(model.spec.C2).numpy(),
            -torch.eye(model.spec.C3).numpy(),
        ]
        rot_neg = _apply_exact_bc_gauge(model, neg_P)
        with torch.no_grad():
            o_orig = model(u, b, r)
            o_neg = rot_neg(u, b, r)
            for k_out in ("Psi_rev", "E_rev", "nu_w", "eta_t"):
                self.assertLess(float((o_orig[k_out] - o_neg[k_out]).abs().max().item()), 1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            res = run_mhd_xray_pipeline(model, (u, b, r), out_dir=tmp)
            self.assertTrue(res["stage1"]["pin3_block_pure"])
            self.assertLess(res["stage2"]["bc_max_output_diff"], 1e-5)
            self.assertEqual(res["header_full"]["total_bytes"], 3984)
            self.assertEqual(res["header_512b"]["total_bytes"], 512)
            self.assertGreater(res["stage3"]["active_symbolic_terms"], 0)
            self.assertTrue((Path(tmp) / "equations_mhd_v2.tex").is_file())
            # Strict JSON parse check
            ir_loaded = json.loads((Path(tmp) / "compiler_ir_v2.json").read_text(encoding="utf-8"))
            self.assertEqual(ir_loaded["total_weight_bytes"], 3984)

            cc = shutil.which("clang") or shutil.which("gcc")
            if cc is not None:
                c_src = Path(tmp) / "check_hdr.c"
                c_src.write_text(
                    '#include "weights_v2.h"\n#include "weights_512b_v2.h"\n'
                    "float probe(void) { return g_mhd_weights_4k.W_0[0] + g_mhd_weights_512b.sym_emf_psi[0]; }\n",
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-const-variable",
                     "-fsyntax-only", f"-I{tmp}", str(c_src)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_p0v2_gentle_init_live_eq_res_batched_nosync_and_fp64_stepper(self) -> None:
        # (a) Physical Step-0 viscosity + non-vanishing gradient on out_skips[4:6]
        u, b, r = _make_turbulent_state(N=16, B=1, seed=19, dtype=torch.float32)
        m64 = build_mhd_closure("MHD-64K")
        out = m64(u, b, r, nu=5e-3, eta=5e-3)
        tr_nu = (out["nu_w"][:, 0, 0] + out["nu_w"][:, 1, 1] + out["nu_w"][:, 2, 2]).mean()
        tr_et = (out["eta_t"][:, 0, 0] + out["eta_t"][:, 1, 1] + out["eta_t"][:, 2, 2]).mean()
        feats = mhd_pin3_feature_lift(u, b, r, nu=5e-3, eta=5e-3)
        dc = math.pi / float(16 // 3)
        scale_visc = float((dc * dc * feats["omega_delta"]).mean().item())
        self.assertLess(float(tr_nu.item()) / scale_visc, 0.25, msg=f"Initial dimensionless tr(nu_w) too high: {tr_nu.item()/scale_visc}")
        self.assertLess(float(tr_et.item()) / scale_visc, 0.25, msg=f"Initial dimensionless tr(eta_t) too high: {tr_et.item()/scale_visc}")
        # Verify non-vanishing gradient on out_skips[4:6] (unlike softplus(-4.5)!)
        (tr_nu + tr_et).backward(retain_graph=True)
        self.assertIsNotNone(m64.out_skips.grad)
        self.assertGreater(float(m64.out_skips.grad[4].abs().item()), 1e-2)
        self.assertGreater(float(m64.out_skips.grad[5].abs().item()), 1e-2)
        m64.zero_grad(set_to_none=True)

        # (b) eq_residual is a live differentiable tensor with finite backward gradient
        eq_res = out["eq_residual"]
        self.assertIsInstance(eq_res, torch.Tensor)
        self.assertTrue(eq_res.requires_grad)
        eq_res.backward()
        self.assertIsNotNone(m64.Wloc_1.grad)
        self.assertTrue(torch.all(torch.isfinite(m64.Wloc_1.grad)))

        # (c) Vectorized batched B=4 stage_s1 + full stepper with track_diagnostics=False
        ub, bb, rb = _make_turbulent_state(N=16, B=4, seed=23, dtype=torch.float32)
        u1, b1, tau_t, fb_t = stage_s1_ideal_mhd(ub, bb, tau=0.02, track_diagnostics=False)
        self.assertEqual(u1.shape, ub.shape)
        self.assertIsInstance(tau_t, torch.Tensor)
        self.assertEqual(tau_t.shape, (4,))
        self.assertEqual(int(fb_t.item()), 0)

        m4 = build_mhd_closure("MHD-4K")
        st_nosync = MetriplecticMhdStepperV2(N=16, stepper_dtype=torch.float64)
        st_nosync.train()
        un, bn, rn, led_ns = st_nosync(ub, bb, rb, m4, tau=0.02, nu=5e-3, eta=5e-3, track_diagnostics=False)
        loss = (un.float() ** 2).mean() + led_ns["eq_residual"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(m4.out_skips.grad)

        # (d) Hybrid fp32 closure + fp64 stepper guarantees < 1e-12 ledger drift over 100 steps
        st64 = MetriplecticMhdStepperV2(N=16, stepper_dtype=torch.float64)
        st64.eval()
        m4.eval()
        uu, bb2, rr = u.to(torch.float64), b.to(torch.float64), r.to(torch.float64)
        e0 = float((st64.harness.energy_bar(uu, bb2) + st64.harness.energy_sgs(rr)).item())
        qm = 0.0
        qf = 0.0
        max_err = 0.0
        with torch.no_grad():
            for _ in range(100):
                uu, bb2, rr, led = st64(uu, bb2, rr, m4, tau=0.02, nu=5e-3, eta=5e-3)
                qm += float(led["delta_e_mol"].item())
                qf += float(led["delta_e_filt"].item())
                max_err = max(max_err, abs(float(led["E_tot"].item()) + qm + qf - e0) / max(e0, 1e-12))
        self.assertLess(max_err, 1e-12, msg=f"fp64 stepper + fp32 closure drift {max_err}")

    def test_p0v3_separable_q_germ_and_s2b_tau_parity(self) -> None:
        from src.models.mhd_stepper_v2 import germano_test_filter, stage_s4_projection_ch_cn

        # (1) Separable FP64 q_germ_sq matches brute-force 27-roll sum-of-squares to < 1e-13
        #     and stays invariant under huge U_0 = 1e6 Galilean boost!
        u, b, r = _make_turbulent_state(N=16, B=2, seed=31, dtype=torch.float64)
        _, _, q_fast = compute_germano_leonard(u, b)
        gu = germano_test_filter(u)
        gb = germano_test_filter(b)
        q_ref = torch.zeros_like(q_fast)
        weights_1d = ((-1, 0.25), (0, 0.5), (1, 0.25))
        for sx, wx in weights_1d:
            ux = torch.roll(u, shifts=-sx, dims=-3)
            bx = torch.roll(b, shifts=-sx, dims=-3)
            for sy, wy in weights_1d:
                uxy = torch.roll(ux, shifts=-sy, dims=-2)
                bxy = torch.roll(bx, shifts=-sy, dims=-2)
                for sz, wz in weights_1d:
                    du = torch.roll(uxy, shifts=-sz, dims=-1) - gu
                    db = torch.roll(bxy, shifts=-sz, dims=-1) - gb
                    q_ref = q_ref + (wx * wy * wz) * ((du * du).sum(dim=-4, keepdim=True) + (db * db).sum(dim=-4, keepdim=True))
        self.assertLess(float((q_fast - q_ref).abs().max().item()), 1e-13)
        u_boost = u + torch.tensor([1e6, -5e5, 2.5e5], dtype=torch.float64).view(1, 3, 1, 1, 1)
        _, _, q_boost = compute_germano_leonard(u_boost, b)
        self.assertLess(float((q_boost - q_ref).abs().max().item()), 1e-9)

        # (2) (S2b) Craya-Herring: exact a_- = -a_+ parity AND strict tau time-step consistency
        for tier in ("MHD-4K", "MHD-512B"):
            cl = build_mhd_closure(tier).to(torch.float64)
            with torch.no_grad():
                if hasattr(cl, "spec_coeff"):
                    cl.spec_coeff.copy_(torch.linspace(-1.0, 1.0, cl.spec_coeff.numel(), dtype=torch.float64).view_as(cl.spec_coeff))
                else:
                    cl.shell[:4].copy_(torch.tensor([0.7, -0.5, 0.3, -0.2], dtype=torch.float64))
            out = cl(u[:1], b[:1], r[:1])
            ch_fn = out["ch_angle_fn"]
            xi_probe = torch.linspace(0.0, 1.0, 17, dtype=torch.float64)
            ap, am = ch_fn(xi_probe)
            self.assertLess(float((ap + am).abs().max().item()), 1e-15)

            # Full Pin(3) parity check through stage_s4_projection_ch_cn with non-zero spec_coeff!
            def _pinv(t: torch.Tensor) -> torch.Tensor:
                return torch.roll(torch.flip(t, dims=(-3, -2, -1)), shifts=(1, 1, 1), dims=(-3, -2, -1))

            u1_p, b1_p, _, _, _ = stage_s4_projection_ch_cn(
                u[:1], b[:1], tau=0.1, nu=0.0, eta=0.0, ch_angle_fn=ch_fn
            )
            u2_p, b2_p, _, _, _ = stage_s4_projection_ch_cn(
                -_pinv(u[:1]), _pinv(b[:1]), tau=0.1, nu=0.0, eta=0.0, ch_angle_fn=ch_fn
            )
            self.assertLess(float((u2_p + _pinv(u1_p)).abs().max().item()), 1e-12)
            self.assertLess(float((b2_p - _pinv(b1_p)).abs().max().item()), 1e-12)

            # Time-step consistency: 2 half-steps of tau/2 match 1 step of tau up to O(tau^3)
            u_big, b_big, _, _, _ = stage_s4_projection_ch_cn(
                u[:1], b[:1], tau=0.1, nu=0.0, eta=0.0, ch_angle_fn=ch_fn
            )
            u_h, b_h, _, _, _ = stage_s4_projection_ch_cn(
                u[:1], b[:1], tau=0.05, nu=0.0, eta=0.0, ch_angle_fn=ch_fn
            )
            u_h2, b_h2, _, _, _ = stage_s4_projection_ch_cn(
                u_h, b_h, tau=0.05, nu=0.0, eta=0.0, ch_angle_fn=ch_fn
            )
            self.assertLess(float((u_big - u_h2).abs().max().item()), 1e-6)
            self.assertLess(float((b_big - b_h2).abs().max().item()), 1e-6)

    def test_m7_gmix_and_spec_visc_cusp_conservation_and_grad(self) -> None:
        u, b, r = _make_turbulent_state(N=16, B=2, seed=41, dtype=torch.float32)
        m64 = build_mhd_closure("MHD-64K")
        # Non-zero cusp weights in spec_coeff[:, 2:4]
        with torch.no_grad():
            m64.spec_coeff[:, 2].fill_(1.5)
            m64.spec_coeff[:, 3].fill_(1.2)
        st = MetriplecticMhdStepperV2(N=16, stepper_dtype=torch.float64)
        st.train()
        un, bn, rn, led = st(u, b, r, m64, tau=0.05, nu=5e-3, eta=5e-3, track_diagnostics=False)
        loss = (un.float() ** 2).mean() + (bn.float() ** 2).mean()
        loss.backward()
        self.assertIsNotNone(m64.spec_coeff.grad)
        self.assertGreater(float(m64.spec_coeff.grad[:, 2].abs().max().item()), 1e-6)
        self.assertGreater(float(m64.spec_coeff.grad[:, 3].abs().max().item()), 1e-6)

        # Verify abl3_L_only disables spec_visc_fn completely (delta_e_mol == 0 when nu=eta=0)
        m4_l = build_mhd_closure("MHD-4K", ablation_mode="abl3_L_only")
        with torch.no_grad():
            m4_l.spec_coeff[:, 2:4].fill_(3.0)
        st_l = MetriplecticMhdStepperV2(N=16, ablation_mode="abl3_L_only", stepper_dtype=torch.float64)
        st_l.eval()
        with torch.no_grad():
            _, _, _, led_l = st_l(u[:1], b[:1], r[:1], m4_l, tau=0.05, nu=0.0, eta=0.0)
        self.assertEqual(float(led_l["delta_e_mol"].item()), 0.0)

        # Verify 100-step FP64 ledger conservation < 1e-12 with active spec_visc_fn + Pin(3) parity
        m4 = build_mhd_closure("MHD-4K")
        with torch.no_grad():
            m4.spec_coeff[:, 2].fill_(1.0)
            m4.spec_coeff[:, 3].fill_(1.0)
        st64 = MetriplecticMhdStepperV2(N=16, stepper_dtype=torch.float64)
        st64.eval()
        m4.eval()
        uu, bb2, rr = u[:1].to(torch.float64), b[:1].to(torch.float64), r[:1].to(torch.float64)
        e0 = float((st64.harness.energy_bar(uu, bb2) + st64.harness.energy_sgs(rr)).item())
        qm = qf = ed = max_err = 0.0
        with torch.no_grad():
            for _ in range(100):
                uu, bb2, rr, led2 = st64(uu, bb2, rr, m4, tau=0.02, nu=5e-3, eta=5e-3)
                qm += float(led2["delta_e_mol"].item())
                qf += float(led2["delta_e_filt"].item())
                ed += float(led2["delta_e_diss"].item())
                max_err = max(max_err, abs(float(led2["E_tot"].item()) + qm + qf - e0) / max(e0, 1e-12))
        self.assertLess(max_err, 1e-12, msg=f"spec_visc_fn 100-step ledger drift {max_err}")
        self.assertLess(qf / max(ed, 1e-12), 0.01)


if __name__ == "__main__":
    unittest.main()
