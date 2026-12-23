"""Unit tests for 3D MHD pseudospectral DNS, calibrated datasets, and J_LES metrics."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from src.data.mhd_datasets import (
    MHD_REGIMES,
    compute_train_floors,
    generate_mhd_dataset,
    load_mhd_trajectory_npz,
    verify_regime_resolution_table,
)
from src.data.mhd_dns import (
    BatchedSparseShellForcing,
    MhdSpectralDNS,
    abc_beltrami_ic,
    compute_invariants,
    compute_resolution_metrics,
    compute_true_sgs_tensors,
    filter_mhd_pair_3d,
    generate_ou_forcing,
    get_spectral_grid,
    orszag_tang_3d_ic,
    sample_regime_ic,
    sharp_spectral_filter_3d,
    taylor_green_ic,
)
from src.data.mhd_metrics import (
    J_LES_WEIGHTS_DEFAULT,
    J_LES_WEIGHTS_R4,
    MhdConservationVerifier,
    compute_isotropic_spectra,
    compute_j_les,
    compute_short_horizon_rel_l2,
    compute_spectral_hm_flux,
    compute_wasserstein_1d,
)
from src.data.splits import assert_zero_leakage, DisjointSplitManifest


class TestMhdSpectralDNS(unittest.TestCase):
    def test_analytic_ics_solenoidal_and_beltrami_stationary(self) -> None:
        n = 16
        for name, ic_fn in (
            ("TG", taylor_green_ic),
            ("OT", orszag_tang_3d_ic),
            ("ABC", abc_beltrami_ic),
        ):
            u, b = ic_fn(n, dtype=torch.float64)
            inv = compute_invariants(u, b)
            self.assertLess(inv["div_spec_u_max"], 1e-13, name)
            self.assertLess(inv["div_spec_b_max"], 1e-13, name)
            self.assertGreater(inv["E_tot"], 0.0, name)

        # ABC Beltrami is an exact stationary ideal equilibrium with maximal helicity.
        u_abc, b_abc = abc_beltrami_ic(n, k_wave=1, alfven_ratio=0.5, dtype=torch.float64)
        inv_abc = compute_invariants(u_abc, b_abc)
        self.assertGreater(abs(inv_abc["H_m"]), 0.1)
        solver = MhdSpectralDNS(n=n, nu=0.0, eta=0.0, dtype=torch.float64)
        u_hat = torch.fft.fftn(u_abc, dim=(-3, -2, -1))
        b_hat = torch.fft.fftn(b_abc, dim=(-3, -2, -1))
        ru, rb = solver.rhs_hat(u_hat, b_hat)
        self.assertLess(float(ru.abs().max().item()), 1e-11)
        self.assertLess(float(rb.abs().max().item()), 1e-11)

    def test_ideal_invariants_conserved_fp64_to_1e12(self) -> None:
        n = 16
        u0, b0 = sample_regime_ic("r1b", seed=77, n=n, sigma_m=0.95, dtype=torch.float64)
        # Ensure active nonlinear dynamics across modes <= k_c = 5 (smooth spectrum).
        u_ot, b_ot = orszag_tang_3d_ic(n, b0=0.8, dtype=torch.float64)
        u0 = 0.5 * u0 + 0.5 * u_ot
        b0 = 0.5 * b0 + 0.5 * b_ot

        solver = MhdSpectralDNS(n=n, nu=0.0, eta=0.0, dtype=torch.float64)
        inv0 = compute_invariants(u0, b0)
        self.assertGreater(abs(inv0["H_m"]), 1e-3)
        self.assertGreater(abs(inv0["H_c"]), 1e-3)

        # Verify exact instantaneous RHS orthogonality for E, H_c, and H_m to < 1e-13.
        g = get_spectral_grid(n, dtype=torch.float64)
        uh0 = torch.fft.fftn(u0, dim=(-3, -2, -1))
        bh0 = torch.fft.fftn(b0, dim=(-3, -2, -1))
        ah0 = 1j * torch.cross(g.k.to(bh0.dtype), bh0, dim=0) * g.inv_k2
        ru0, rb0 = solver.rhs_hat(uh0, bh0)
        pf = g.dv / (float(n) ** 3)
        dE = float((pf * ((uh0.conj() * ru0).real + (bh0.conj() * rb0).real)).sum().item())
        dHc = float((pf * ((bh0.conj() * ru0).real + (uh0.conj() * rb0).real)).sum().item())
        dHm = float((2.0 * pf * (ah0.conj() * rb0).real).sum().item())
        self.assertLess(abs(dE), 1e-13)
        self.assertLess(abs(dHc), 1e-13)
        self.assertLess(abs(dHm), 1e-13)

        # Small dt RK4 verifies ideal Lamb RHS exact conservation of E, H_c, H_m, div_spec.
        roll = solver.rollout(u0, b0, n_steps=80, dt=0.001, snapshot_steps=[0, 40, 80], method="if_rk4")
        inv_end = compute_invariants(roll["u"][-1], roll["b"][-1])

        rel_e = abs(inv_end["E_tot"] - inv0["E_tot"]) / abs(inv0["E_tot"])
        rel_hc = abs(inv_end["H_c"] - inv0["H_c"]) / max(abs(inv0["H_c"]), 1e-12)
        rel_hm = abs(inv_end["H_m"] - inv0["H_m"]) / max(abs(inv0["H_m"]), 1e-12)
        self.assertLess(rel_e, 1e-12)
        self.assertLess(rel_hc, 1e-12)
        self.assertLess(rel_hm, 1e-12)
        self.assertLess(inv_end["div_spec_u_max"], 1e-12)
        self.assertLess(inv_end["div_spec_b_max"], 1e-12)

        # Relaxation-RK4 conserves energy to machine precision even at 25x larger dt!
        roll_rrk = solver.rollout(u0, b0, n_steps=10, dt=0.05, snapshot_steps=[0, 10], method="rrk4_cn")
        inv_rrk = compute_invariants(roll_rrk["u"][-1], roll_rrk["b"][-1])
        self.assertLess(abs(inv_rrk["E_tot"] - inv0["E_tot"]) / inv0["E_tot"], 1e-13)
        self.assertLess(inv_rrk["div_spec_u_max"], 1e-13)
        self.assertLess(inv_rrk["div_spec_b_max"], 1e-13)

    def test_coulomb_potential_zero_at_dc_and_nyquist(self) -> None:
        n = 16
        grid = get_spectral_grid(n, dtype=torch.float64)
        self.assertEqual(float(grid.inv_k2[0, 0, 0].item()), 0.0)
        self.assertEqual(float(grid.inv_k2[n // 2, 0, 0].item()), 0.0)
        self.assertEqual(float(grid.inv_k2[n // 2, n // 2, n // 2].item()), 0.0)
        self.assertFalse(bool(grid.dealias_mask[n // 2, 0, 0].item()))
        self.assertFalse(bool(grid.dealias_mask[n // 2, n // 2, n // 2].item()))

    def test_sharp_spectral_filter_exact_and_sgs_diagnostics(self) -> None:
        n_dns, n_les = 24, 16
        u_tg, b_tg = taylor_green_ic(n_dns, dtype=torch.float64)
        # TG only excites |k_a| == 1 <= k_c = 5, so downsampling to 16^3 is exact!
        u_les, b_les = filter_mhd_pair_3d(u_tg, b_tg, n_les)
        u_tg_16, b_tg_16 = taylor_green_ic(n_les, dtype=torch.float64)
        self.assertLess(float((u_les - u_tg_16).abs().max().item()), 1e-13)
        self.assertLess(float((b_les - b_tg_16).abs().max().item()), 1e-13)

        # True sub-grid tensors are identically zero for a purely resolved TG field.
        sgs = compute_true_sgs_tensors(u_tg, b_tg, n_les)
        self.assertLess(float(sgs["e_sgs_true"].abs().max().item()), 1e-13)
        self.assertLess(float(sgs["E_true"].abs().max().item()), 1e-13)

        # Add high-k energy above k_c=5 and confirm f_sgs > 0 and resolution metrics finite.
        u_hi, b_hi = abc_beltrami_ic(n_dns, k_wave=7, dtype=torch.float64)
        res = compute_resolution_metrics(u_tg + 0.5 * u_hi, b_tg + 0.5 * b_hi, nu=5e-3, eta=5e-3, n_les=n_les)
        self.assertGreater(res["f_sgs"], 0.05)
        self.assertGreater(res["k_max_eta_min"], 0.0)
        self.assertGreater(res["Re_lambda_1d"], 0.0)

        # Verify scalar amplitude preservation under sharp_spectral_filter_3d.
        ones = torch.full((1, n_dns, n_dns, n_dns), 3.25, dtype=torch.float64)
        filt_ones = sharp_spectral_filter_3d(ones, n_les)
        self.assertLess(float((filt_ones - 3.25).abs().max().item()), 1e-13)

    def test_sparse_ou_forcing_identical_across_grids(self) -> None:
        forcing = generate_ou_forcing("r1a", n_steps=4, dt=0.01, seed=123, k_c_cap=10, sigma_m=-0.95)
        fu_32, fb_32 = forcing.field_at_step(2, 32, dtype=torch.float64)
        fu_64, fb_64 = forcing.field_at_step(2, 64, dtype=torch.float64)
        # Filtering exact 64^3 forcing to 32^3 reproduces 32^3 forcing to machine precision!
        fu_64_f, fb_64_f = filter_mhd_pair_3d(fu_64, fb_64, 32)
        self.assertLess(float((fu_64_f - fu_32).abs().max().item()), 1e-13)
        self.assertLess(float((fb_64_f - fb_32).abs().max().item()), 1e-13)

        # Verify helical sign: negative sigma_m yields strongly negative magnetic helicity.
        inv_f = compute_invariants(fu_32, fb_32)
        self.assertLess(inv_f["H_m"], 0.0)
        self.assertLess(inv_f["div_spec_u_max"], 1e-13)
        self.assertLess(inv_f["div_spec_b_max"], 1e-13)

    def test_r4_nonhelical_control_near_zero_helicity(self) -> None:
        u4, b4 = sample_regime_ic("r4", seed=19, n=16, dtype=torch.float64)
        inv4 = compute_invariants(u4, b4)
        self.assertLess(abs(inv4["H_m"]) / inv4["E_tot"], 1e-12)
        self.assertLess(abs(inv4["H_c"]) / inv4["E_tot"], 1e-12)
        self.assertLess(abs(inv4["H_k"]) / inv4["E_tot"], 1e-12)

    def test_batched_b4_rollout_matches_single_fp64(self) -> None:
        n = 16
        solver = MhdSpectralDNS(n=n, nu=5e-3, eta=5e-3, mu_1=0.05, dtype=torch.float64)
        u_list, b_list, f_list = [], [], []
        for i in range(4):
            sm = 0.95 if (i % 2 == 0) else -0.95
            ui, bi = sample_regime_ic("r1a" if i < 3 else "r4", seed=200 + i, n=n, sigma_m=sm, dtype=torch.float64)
            fi = generate_ou_forcing(
                "r1a" if i < 3 else "none",
                n_steps=6,
                dt=0.01,
                seed=500 + i,
                k_c_cap=n // 3,
                sigma_m=sm,
            )
            u_list.append(ui)
            b_list.append(bi)
            f_list.append(fi)

        # Single batched B=4 rollout with mixed forced + unforced entries.
        batch_roll = solver.rollout(
            torch.stack(u_list, dim=0),
            torch.stack(b_list, dim=0),
            n_steps=6,
            dt=0.01,
            forcing_list=f_list,
            snapshot_steps=[0, 3, 6],
            method="if_rk4",
            les_size_primary=n,
        )
        self.assertEqual(batch_roll["u"].shape, (3, 4, 3, n, n, n))

        # Verify bit-accurate match (< 1e-13 FP64) vs 4 independent B=1 rollouts.
        for i in range(4):
            single = solver.rollout(
                u_list[i],
                b_list[i],
                n_steps=6,
                dt=0.01,
                forcing=f_list[i] if i < 3 else None,
                snapshot_steps=[0, 3, 6],
                method="if_rk4",
                les_size_primary=n,
            )
            du = float((batch_roll["u"][:, i] - single["u"]).abs().max().item())
            db = float((batch_roll["b"][:, i] - single["b"]).abs().max().item())
            self.assertLess(du, 1e-13)
            self.assertLess(db, 1e-13)

        # Verify spectral_at_step equals fftn(field_at_step) identically.
        bf = BatchedSparseShellForcing(f_list[:2], n=n, dtype=torch.float64)
        fu_hat_b, fb_hat_b = bf.spectral_at_step(2)
        fu0, fb0 = f_list[0].field_at_step(2, n, dtype=torch.float64)
        self.assertLess(float((fu_hat_b[0] - torch.fft.fftn(fu0, dim=(-3, -2, -1))).abs().max().item()), 1e-11)
        self.assertLess(float((fb_hat_b[0] - torch.fft.fftn(fb0, dim=(-3, -2, -1))).abs().max().item()), 1e-11)

        # Verify batched dataset generation matches B=1 exactly.
        with tempfile.TemporaryDirectory() as tmp:
            ovr = {
                "n_dns": 16,
                "n_les_primary": 16,
                "n_snapshots": 3,
                "t_end": 0.04,
                "dt_dns": 0.02,
                "spinup_tau0": 0.0,
                "n_per_split": 4,
                "n_val": 1,
                "n_test": 1,
            }
            d1, r1 = Path(tmp) / "ds1", Path(tmp) / "raw1"
            d4, r4 = Path(tmp) / "ds4", Path(tmp) / "raw4"
            generate_mhd_dataset(d1, r1, master_seed=91, regime_ids=["R2"], scale_override=ovr, batch_size_128=1, resume=False)
            generate_mhd_dataset(d4, r4, master_seed=91, regime_ids=["R2"], scale_override=ovr, batch_size_128=4, resume=False)
            for p1 in sorted(d1.rglob("*.npz")):
                p4 = d4 / p1.relative_to(d1)
                t1 = load_mhd_trajectory_npz(p1)
                t4 = load_mhd_trajectory_npz(p4)
                self.assertLess(float((t1["u_les"] - t4["u_les"]).abs().max().item()), 1e-6)
                self.assertLess(float((t1["b_les"] - t4["b_les"]).abs().max().item()), 1e-6)

    def test_rfftn_matches_full_fftn_reference_forced_r1a(self) -> None:
        n = 24
        solver = MhdSpectralDNS(n=n, nu=5e-3, eta=5e-3, mu_1=0.05, dtype=torch.float64)
        u0, b0 = sample_regime_ic("r1a", seed=321, n=n, sigma_m=-0.95, dtype=torch.float64)
        forcing = generate_ou_forcing("r1a", n_steps=10, dt=0.01, seed=654, k_c_cap=n // 3, sigma_m=-0.95)

        # Verify rspectral_at_step matches field_at_step across kz<0, kz==0, kz>0 modes.
        for step_i in (0, 5, 9):
            fu_r, fb_r = forcing.rspectral_at_step(step_i, n, dtype=torch.float64)
            fu_full, fb_full = forcing.spectral_at_step(step_i, n, dtype=torch.float64)
            self.assertLess(float((torch.fft.irfftn(fu_r, s=(n, n, n), dim=(-3, -2, -1)) - torch.fft.ifftn(fu_full, dim=(-3, -2, -1)).real).abs().max().item()), 1e-13)
            self.assertLess(float((torch.fft.irfftn(fb_r, s=(n, n, n), dim=(-3, -2, -1)) - torch.fft.ifftn(fb_full, dim=(-3, -2, -1)).real).abs().max().item()), 1e-13)

        # Run full-fftn reference using step_hat vs rfftn rollout.
        uh = torch.fft.fftn(u0, dim=(-3, -2, -1))
        bh = torch.fft.fftn(b0, dim=(-3, -2, -1))
        for step_i in range(10):
            fuh, fbh = forcing.spectral_at_step(step_i, n, dtype=torch.float64)
            uh, bh = solver.step_hat(uh, bh, 0.01, fu_hat=fuh, fb_hat=fbh, method="if_rk4")
        u_ref = torch.fft.ifftn(uh, dim=(-3, -2, -1)).real
        b_ref = torch.fft.ifftn(bh, dim=(-3, -2, -1)).real

        roll = solver.rollout(u0, b0, n_steps=10, dt=0.01, forcing=forcing, snapshot_steps=[10], method="if_rk4")
        self.assertLess(float((roll["u"][-1] - u_ref).abs().max().item()), 1e-12)
        self.assertLess(float((roll["b"][-1] - b_ref).abs().max().item()), 1e-12)


class TestMhdRegimesAndDatasets(unittest.TestCase):
    def test_all_9_regime_points_clear_resolution_and_counts(self) -> None:
        table = verify_regime_resolution_table(eps_tot=0.30, u_rms=1.0)
        self.assertTrue(table["all_pass"], json.dumps(table, indent=2))
        self.assertEqual(len(table["rows"]), 10)  # R1a, R1b, R2, R3a, R3b, R3c, R4, OOD-1, OOD-2a, OOD-2b
        for row in table["rows"]:
            self.assertGreaterEqual(row["k_max_eta_min"], 1.0, row["name"])
            self.assertGreaterEqual(row["k_max_eta_B"], 1.0, row["name"])

        # Exact split counts per ARCHITECTURE_MATH_SPEC.md §7.1.
        self.assertEqual(MHD_REGIMES["R1a"].counts, (32, 8, 6))
        self.assertEqual(MHD_REGIMES["R1b"].counts, (8, 2, 4))
        self.assertEqual(MHD_REGIMES["R2"].counts, (40, 10, 10))
        self.assertEqual(MHD_REGIMES["R3"].counts, (40, 10, 10))
        self.assertEqual(MHD_REGIMES["R4"].counts, (40, 10, 10))
        self.assertEqual(MHD_REGIMES["OOD-1"].total_trajectories, 16)
        self.assertEqual(MHD_REGIMES["OOD-2"].total_trajectories, 8)
        self.assertEqual(MHD_REGIMES["OOD-3"].total_trajectories, 12)

    def test_ood_regime_metadata_passes_zero_leakage(self) -> None:
        m = DisjointSplitManifest("mhd_ood_meta_check", master_seed=2026)
        idx = 0
        for rid, cfg in MHD_REGIMES.items():
            name = f"ood_{rid.lower().replace('-', '_')}" if cfg.split_kind == "ood" else rid.lower()
            m.add_split(name, [{"id": idx}], idx + 1, cfg.to_split_regime())
            idx += 1
        cert = assert_zero_leakage(m, require_ood_regime_separation=True)
        self.assertTrue(cert["zero_leakage_verified"])
        self.assertEqual(cert["split_count"], len(MHD_REGIMES))

    def test_generate_mhd_dataset_smoke_16_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "datasets"
            raw_dir = Path(tmp) / "raw"
            summary = generate_mhd_dataset(
                datasets_dir=ds_dir,
                raw_dir=raw_dir,
                master_seed=42,
                regime_ids=["R1a", "R4", "OOD-1"],
                scale_override={
                    "n_dns": 16,
                    "n_les_primary": 16,
                    "n_les_secondary": 16,
                    "n_snapshots": 5,
                    "t_end": 0.08,
                    "dt_dns": 0.02,
                    "spinup_tau0": 0.0,
                    "n_per_split": 1,
                    "n_val": 1,
                    "n_test": 1,
                },
                device="cpu",
                dtype="float64",
                save_dtype="float32",
            )
            self.assertEqual(summary["leakage_status"], "PASS")
            self.assertGreater(summary["total_trajectories"], 0)
            self.assertTrue((raw_dir / "mhd_split_manifest.json").exists())
            self.assertTrue((raw_dir / "mhd_zero_leakage_cert.json").exists())
            self.assertTrue((raw_dir / "mhd_dataset_sha256.json").exists())
            # Ensure NO .npz arrays leaked into raw_dir.
            self.assertEqual(list(raw_dir.rglob("*.npz")), [])
            npz_files = list(ds_dir.rglob("*.npz"))
            self.assertEqual(len(npz_files), summary["total_trajectories"])

            # Load one trajectory and verify contents + floors are strictly finite.
            traj = load_mhd_trajectory_npz(npz_files[0])
            self.assertEqual(traj["u_les"].shape, (5, 3, 16, 16, 16))
            self.assertTrue(torch.isfinite(traj["u_les"]).all().item())
            json.dumps(summary["train_floors"], allow_nan=False)
            self.assertGreater(summary["train_floors"]["E_0_tr"], 0.0)

    def test_generate_mhd_dataset_resume_atomic_and_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "datasets"
            raw_dir = Path(tmp) / "raw"
            ovr = {
                "n_dns": 16,
                "n_les_primary": 16,
                "n_snapshots": 3,
                "t_end": 0.04,
                "dt_dns": 0.02,
                "spinup_tau0": 0.0,
                "n_per_split": 1,
                "n_val": 1,
                "n_test": 1,
            }
            # Simulate 2-GPU parallel shards with write_manifest=False.
            s1 = generate_mhd_dataset(
                ds_dir, raw_dir, master_seed=7, regime_ids=["R1a"],
                scale_override=ovr, resume=True, write_manifest=False,
            )
            s2 = generate_mhd_dataset(
                ds_dir, raw_dir, master_seed=7, regime_ids=["R4"],
                scale_override=ovr, resume=True, write_manifest=False,
            )
            self.assertFalse(s1["write_manifest"])
            self.assertFalse(s2["write_manifest"])
            self.assertFalse((raw_dir / "mhd_split_manifest.json").exists())
            total_expected = s1["total_trajectories"] + s2["total_trajectories"]

            npz_files = sorted(ds_dir.rglob("*.npz"))
            self.assertEqual(len(npz_files), total_expected)
            mtimes_before = {p: p.stat().st_mtime_ns for p in npz_files}

            # Unified manifest assembly pass skips 100% of existing valid files.
            merged = generate_mhd_dataset(
                ds_dir, raw_dir, master_seed=7, regime_ids=["R1a", "R4"],
                scale_override=ovr, resume=True, write_manifest=True,
            )
            self.assertEqual(merged["leakage_status"], "PASS")
            self.assertEqual(merged["skipped_existing"], total_expected)
            self.assertEqual(merged["generated_count"], 0)
            self.assertTrue((raw_dir / "mhd_split_manifest.json").exists())
            self.assertEqual({p: p.stat().st_mtime_ns for p in npz_files}, mtimes_before)

            # Corrupt 1 file; resume regenerates ONLY that 1 file atomically.
            corrupt = npz_files[0]
            corrupt.write_bytes(b"not-a-valid-npz")
            repaired = generate_mhd_dataset(
                ds_dir, raw_dir, master_seed=7, regime_ids=["R1a", "R4"],
                scale_override=ovr, resume=True, write_manifest=True,
            )
            self.assertEqual(repaired["leakage_status"], "PASS")
            self.assertEqual(repaired["generated_count"], 1)
            self.assertEqual(repaired["skipped_existing"], total_expected - 1)
            self.assertEqual(list(ds_dir.rglob("*.tmp.npz")), [])
            reloaded = load_mhd_trajectory_npz(corrupt)
            self.assertTrue(torch.isfinite(reloaded["u_les"]).all().item())

    def test_generate_mhd_dataset_sharded_4way_matches_unsharded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ovr = {
                "n_dns": 16,
                "n_les_primary": 16,
                "n_snapshots": 3,
                "t_end": 0.04,
                "dt_dns": 0.02,
                "spinup_tau0": 0.0,
                "n_per_split": 2,
                "n_val": 1,
                "n_test": 1,
            }
            regimes = ["R1a", "R4", "OOD-1"]
            ds_ref, raw_ref = Path(tmp) / "ds_ref", Path(tmp) / "raw_ref"
            ds_sh, raw_sh = Path(tmp) / "ds_sh", Path(tmp) / "raw_sh"

            # Reject illegal combination shard_world > 1 with write_manifest=True.
            with self.assertRaises(ValueError):
                generate_mhd_dataset(
                    ds_sh, raw_sh, master_seed=17, regime_ids=regimes,
                    scale_override=ovr, shard_rank=0, shard_world=4, write_manifest=True,
                )

            ref = generate_mhd_dataset(
                ds_ref, raw_ref, master_seed=17, regime_ids=regimes,
                scale_override=ovr, resume=False, write_manifest=True,
            )

            shard_counts = []
            for rank in range(4):
                sr = generate_mhd_dataset(
                    ds_sh, raw_sh, master_seed=17, regime_ids=regimes,
                    scale_override=ovr, shard_rank=rank, shard_world=4,
                    resume=True, write_manifest=False,
                )
                self.assertEqual(sr["shard_rank"], rank)
                self.assertEqual(sr["shard_world"], 4)
                shard_counts.append(sr["generated_count"])

            # Exact partition & balanced round-robin load (max - min <= 1).
            self.assertEqual(sum(shard_counts), ref["total_trajectories"])
            self.assertLessEqual(max(shard_counts) - min(shard_counts), 1)
            self.assertFalse((raw_sh / "mhd_split_manifest.json").exists())

            merged = generate_mhd_dataset(
                ds_sh, raw_sh, master_seed=17, regime_ids=regimes,
                scale_override=ovr, shard_rank=0, shard_world=1,
                resume=True, write_manifest=True,
            )
            self.assertEqual(merged["leakage_status"], "PASS")
            self.assertEqual(merged["generated_count"], 0)
            self.assertEqual(merged["skipped_existing"], ref["total_trajectories"])
            self.assertEqual(merged["train_floors"], ref["train_floors"])

            ref_idx = json.loads((raw_ref / "mhd_dataset_sha256.json").read_text(encoding="utf-8"))
            sh_idx = json.loads((raw_sh / "mhd_dataset_sha256.json").read_text(encoding="utf-8"))
            self.assertEqual(
                {f["relpath"]: f["sha256"] for f in sh_idx["files"]},
                {f["relpath"]: f["sha256"] for f in ref_idx["files"]},
            )


class TestMhdMetricsAndVerifier(unittest.TestCase):
    def _make_sample_traj(self, n: int = 16, t_len: int = 4) -> dict:
        u0, b0 = sample_regime_ic("r1a", seed=11, n=n, sigma_m=0.95, dtype=torch.float64)
        u_ot, b_ot = orszag_tang_3d_ic(n, dtype=torch.float64)
        solver = MhdSpectralDNS(n=n, nu=5e-3, eta=5e-3, dtype=torch.float64)
        roll = solver.rollout(0.5 * u0 + 0.5 * u_ot, 0.5 * b0 + 0.5 * b_ot, n_steps=t_len - 1, dt=0.05)
        return {"u": roll["u"], "b": roll["b"], "times": [float(i) for i in range(t_len)]}

    def test_isotropic_spectra_parseval_exact(self) -> None:
        u, b = orszag_tang_3d_ic(16, dtype=torch.float64)
        inv = compute_invariants(u, b)
        sp = compute_isotropic_spectra(u, b, k_c=5)
        self.assertAlmostEqual(float(sp["E_u"].sum().item()), inv["E_u"], places=12)
        self.assertAlmostEqual(float(sp["E_b"].sum().item()), inv["E_b"], places=12)
        self.assertAlmostEqual(float(sp["H_m"].sum().item()), inv["H_m"], places=12)
        self.assertAlmostEqual(float(sp["H_c"].sum().item()), inv["H_c"], places=12)

        flux = compute_spectral_hm_flux(u, b, k_c=5)
        self.assertTrue(math.isfinite(flux["T_Hm_k2_5"]))

    def test_wasserstein_1d_matches_analytic_shift(self) -> None:
        x = torch.linspace(0.0, 1.0, 100, dtype=torch.float64)
        y = x + 0.25
        self.assertAlmostEqual(compute_wasserstein_1d(x, y), 0.25, places=12)
        # Unequal sizes path.
        y2 = torch.linspace(0.25, 1.25, 137, dtype=torch.float64)
        self.assertLess(abs(compute_wasserstein_1d(x, y2) - 0.25), 0.01)

    def test_j_les_identity_r4_weights_and_log10_floors(self) -> None:
        dns = self._make_sample_traj(n=16, t_len=5)
        floors = compute_train_floors([(dns["u"][0], dns["b"][0])])

        # Exact identity LES == DNS gives J_LES == 0.0 identically.
        res_id = compute_j_les(dns, dns, floors, regime="R1a", active_window=(1.0, 4.0))
        self.assertFalse(res_id["diverged"])
        self.assertEqual(res_id["weights"], list(J_LES_WEIGHTS_DEFAULT))
        self.assertEqual(res_id["j_les"], 0.0)

        # Perturbed LES yields strictly positive J_LES, and R4 uses renormalized weights.
        les = {"u": dns["u"] * 1.15, "b": dns["b"] * 0.85}
        res_r1 = compute_j_les(les, dns, floors, regime="R1a", active_window=(1.0, 4.0))
        res_r4 = compute_j_les(les, dns, floors, regime="R4", active_window=(1.0, 4.0))
        self.assertGreater(res_r1["j_les"], 0.0)
        self.assertEqual(res_r4["weights"], list(J_LES_WEIGHTS_R4))
        expected_r4 = (
            0.35 * res_r4["E_log_Eu"]
            + 0.35 * res_r4["E_log_EB"]
            + 0.10 * res_r4["E_Hc"]
            + 0.20 * res_r4["E_PDF_j"]
        )
        self.assertAlmostEqual(res_r4["j_les"], expected_r4, places=12)

        # Zero-current field handled safely via eps_j log10 floor (strict allow_nan=False JSON!).
        zero_traj = {
            "u": torch.zeros_like(dns["u"]),
            "b": torch.zeros_like(dns["b"]),
        }
        res_zero = compute_j_les(zero_traj, zero_traj, floors, regime="R1a", active_window=(1.0, 4.0))
        self.assertEqual(res_zero["j_les"], 0.0)
        json.dumps(res_zero, allow_nan=False)

        # NaN in LES flags diverged cleanly without emitting NaN JSON.
        nan_traj = {"u": dns["u"].clone(), "b": dns["b"].clone()}
        nan_traj["u"][2, 0, 0, 0, 0] = float("nan")
        res_nan = compute_j_les(nan_traj, dns, floors, regime="R1a", active_window=(1.0, 4.0))
        self.assertTrue(res_nan["diverged"])
        self.assertIsNone(res_nan["j_les"])
        json.dumps(res_nan, allow_nan=False)

        # Secondary short-horizon rel-L2 helper.
        l2 = compute_short_horizon_rel_l2(les, dns, dns["times"], t_range=(1.0, 3.0))
        self.assertAlmostEqual(l2["rel_l2_u"], 0.15, places=12)
        self.assertAlmostEqual(l2["rel_l2_b"], 0.15, places=12)

    def test_mhd_conservation_verifier(self) -> None:
        v = MhdConservationVerifier()
        good = {
            "E_tot": [10.0, 9.5, 9.0],
            "Q_mol": [0.0, 0.4, 0.8],
            "Q_filt": [0.0, 0.1, 0.2],
            "div_spec_max": [1e-15, 2e-15, 2e-15],
            "div_fd_inc_max": [1e-15, 1e-15, 1e-15],
            "e_sgs_min": [0.0, 1e-4, 2e-4],
            "delta_e_diss_total": 100.0,
            "s1_fallback_count": 0,
        }
        cert = v.verify(good, forced=False, subject_id="good_rollout")
        self.assertTrue(cert.passed, cert.to_json())
        self.assertTrue(cert.verify_integrity())

        bad = dict(good, s1_fallback_count=1, e_sgs_min=[0.0, -1e-2, 0.0])
        cert_bad = v.verify(bad, forced=False, subject_id="bad_rollout")
        self.assertFalse(cert_bad.passed)
        json.loads(cert_bad.to_json())

        forced_ok = {
            "E_tot": [10.0, 10.5, 11.0],
            "Q_mol": [0.0, 0.1, 0.2],
            "Q_filt": [0.0, 0.0, 0.0],
            "cumulative_pin": [0.0, 0.6, 1.2],
            "s1_fallback_count": 0,
        }
        self.assertTrue(v.verify(forced_ok, forced=True).passed)


if __name__ == "__main__":
    unittest.main()
