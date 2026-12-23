"""Unit and end-to-end integration tests for mhd_stats.py and run_mhd_campaign.py."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import mhd_stats, run_mhd_campaign, stats_utils  # noqa: E402


# ---------------------------------------------------------------------------
# 1. mhd_stats: Exact permutation, Wilcoxon, 7-way Holm-Bonferroni
# ---------------------------------------------------------------------------


def _brute_force_sign_flip(diffs: List[float]) -> float:
    obs = abs(math.fsum(diffs))
    if obs == 0.0:
        return 1.0
    tol = 1.0e-12 * max(1.0, math.fsum(abs(d) for d in diffs))
    exceed = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(diffs)):
        if abs(math.fsum(s * d for s, d in zip(signs, diffs))) >= obs - tol:
            exceed += 1
    return exceed / (1 << len(diffs))


def test_paired_trajectory_inference_exact_n10_and_mc_agreement() -> None:
    # 5 seeds x 10 trajectories, ours strictly better on all 10 trajectories.
    n_seeds, n_traj = 5, 10
    base = [[1.00 + 0.05 * t + 0.01 * s for t in range(n_traj)] for s in range(n_seeds)]
    ours = [[0.65 + 0.04 * t + 0.008 * s for t in range(n_traj)] for s in range(n_seeds)]

    res = mhd_stats.paired_trajectory_inference(ours, base, lower_is_better=True, n_perm=100000, seed=2026)
    assert res["n_traj"] == 10
    assert res["permutation_method"] == "exact"
    assert res["permutation_n_trials"] == 1024
    # Exact 2 / 2^10 = 1/512 = 0.001953125 (clears 7-way Holm 0.01367 < 0.05!).
    assert res["p_perm"] == pytest.approx(2.0 / 1024.0, rel=1e-13)
    assert res["wilcoxon"]["method"] == "exact"
    assert res["wilcoxon"]["p_value"] == pytest.approx(2.0 / 1024.0, rel=1e-13)
    assert res["relative_improvement"] > 0.25
    assert res["ours_seed_survival"]["survived_seeds"] == 5
    assert res["ours_seed_survival"]["seed_summary_ddof1"]["ddof"] == 1

    # Compare exact 2^10 vs fast MC on mixed-sign differences.
    o_mix = [[1.0 + 0.1 * t for t in range(n_traj)]]
    b_mix = [[1.0 + 0.1 * t + (0.2 if t % 3 != 0 else -0.15) for t in range(n_traj)]]
    diffs = [o_mix[0][t] - b_mix[0][t] for t in range(n_traj)]
    exact_p = _brute_force_sign_flip(diffs)
    mc_p, _ = mhd_stats._fast_mc_sign_flip_pvalue(diffs, n_samples=50000, seed=123)
    exact_res = mhd_stats.paired_trajectory_inference(o_mix, b_mix, lower_is_better=True)
    assert exact_res["p_perm"] == pytest.approx(exact_p, rel=1e-13)
    assert abs(mc_p - exact_p) < 0.015


def test_paired_trajectory_n30_and_n24_holm_7way() -> None:
    # n_traj = 30 ID and n_traj = 24 OOD, strictly dominating across all trajectories.
    for n_traj in (30, 24):
        base = [[1.0 + 0.03 * t + 0.01 * s for t in range(n_traj)] for s in range(5)]
        ours = [[0.60 + 0.025 * t + 0.01 * s for t in range(n_traj)] for s in range(5)]
        res = mhd_stats.paired_trajectory_inference(
            ours, base, lower_is_better=True, n_perm=5000, seed=2026
        )
        assert res["n_traj"] == n_traj
        assert res["permutation_method"] == "monte_carlo"
        assert res["permutation_n_trials"] == 5000
        assert res["p_perm"] == pytest.approx(1.0 / 5001.0, rel=1e-13)
        assert res["wilcoxon"]["method"] == "normal_approx"
        assert res["wilcoxon"]["p_value"] < 1e-4

    # Exact 7-way Holm-Bonferroni (including conservative trailing None slot).
    p_map: Dict[str, Optional[float]] = {
        "B1": 0.001,
        "B2b": 0.002,
        "B3": 0.01,
        "B4": 0.005,
        "B5": 0.03,
        "B6": 0.004,
        "B7": None,
    }
    adj = mhd_stats.holm_bonferroni_7way(p_map)
    assert adj["B1"] == pytest.approx(0.007, rel=1e-13)
    assert adj["B2b"] == pytest.approx(0.012, rel=1e-13)
    assert adj["B6"] == pytest.approx(0.020, rel=1e-13)
    assert adj["B4"] == pytest.approx(0.020, rel=1e-13)  # monotonic step-down max
    assert adj["B3"] == pytest.approx(0.030, rel=1e-13)
    assert adj["B5"] == pytest.approx(0.060, rel=1e-13)
    assert adj["B7"] is None


def test_hierarchical_cluster_bootstrap_deterministic_and_diverged_seeds() -> None:
    base = [[1.0 + 0.05 * t + 0.02 * s for t in range(12)] for s in range(5)]
    ours = [[0.65 + 0.05 * t + 0.02 * s for t in range(12)] for s in range(5)]
    # Mark 2 baseline seeds as diverged (None).
    base[1][4] = None  # type: ignore[assignment]
    base[3][7] = float("nan")

    b1 = mhd_stats.hierarchical_cluster_bootstrap_ci(
        ours, base, lower_is_better=True, n_boot=2000, seed=2026
    )
    b2 = mhd_stats.hierarchical_cluster_bootstrap_ci(
        ours, base, lower_is_better=True, n_boot=2000, seed=2026
    )
    assert b1["ci95_lo"] == b2["ci95_lo"]
    assert b1["ci95_hi"] == b2["ci95_hi"]
    assert b1["excludes_zero_favorable"] is True
    assert b1["ci95_hi"] < 0.0
    assert b1["baseline_seed_survival"]["survived_seeds"] == 3
    assert b1["baseline_seed_survival"]["diverged_seeds"] == 2
    assert b1["ours_seed_survival"]["survived_seeds"] == 5

    # Ensure strictly JSON-safe (no NaN/Inf).
    stats_utils.sanitize_and_validate_json(b1)


# ---------------------------------------------------------------------------
# 2. mhd_stats: 4-prong Central Falsification Criterion (PASS & FAIL each prong)
# ---------------------------------------------------------------------------


def _make_passing_falsification_report() -> dict:
    def _opp(rel_imp: float, mean_base: float = 1.0, surv: int = 5, tot: int = 5) -> dict:
        return {
            "mean_ours": mean_base * (1.0 - rel_imp),
            "mean_baseline": mean_base,
            "relative_improvement": rel_imp,
            "p_perm_holm": 0.001,
            "cluster_ci95_lo": -0.40,
            "cluster_ci95_hi": -0.15,
            "baseline_survived_seeds": surv,
            "baseline_total_seeds": tot,
            "n_traj": 30,
        }

    block = {
        "B1": _opp(0.40, mean_base=1.2),
        "B2b": _opp(0.30, mean_base=1.0),
        "B3": _opp(0.25, mean_base=0.9),
        "B4": _opp(0.05, mean_base=0.9, surv=2, tot=5),  # exempt: 3/5 blow-ups!
        "B5": _opp(0.22, mean_base=0.95),
        "B6": _opp(0.35, mean_base=1.1),
        "B7": _opp(0.28, mean_base=1.05),
    }
    return {
        "primary_tier": "MHD-64K",
        "v2_blowup_count": 0,
        "v2_max_ledger_drift_fp32": 4.2e-7,
        "id_r1_r3": block,
        "ood_1_2_64": json.loads(json.dumps(block)),
        "lean_status": {
            "passed_theorems": 111,
            "total_theorems": 111,
            "kernels_passed": 4,
            "all_passed": True,
        },
    }


def test_falsification_criterion_pass_and_each_prong_fail() -> None:
    ok_rep = _make_passing_falsification_report()
    res_ok = mhd_stats.evaluate_falsification_criterion(ok_rep)
    assert res_ok["verdict"] == "PASS"
    assert res_ok["falsified"] is False
    assert all(p["passed"] for p in res_ok["prongs"].values())
    assert res_ok["prongs"]["b_neural"]["id_r1_r3"]["opponents"]["B4"]["status"] == "exempt_by_baseline_divergence"

    # Prong (a) failure: < 25% vs best classical (B2b).
    bad_a = _make_passing_falsification_report()
    bad_a["id_r1_r3"]["B2b"]["relative_improvement"] = 0.24
    res_a = mhd_stats.evaluate_falsification_criterion(bad_a)
    assert res_a["verdict"] == "FALSIFIED"
    assert res_a["prongs"]["a_classical"]["passed"] is False

    # Prong (b) failure: < 20% vs surviving neural B3.
    bad_b = _make_passing_falsification_report()
    bad_b["ood_1_2_64"]["B3"]["relative_improvement"] = 0.19
    res_b = mhd_stats.evaluate_falsification_criterion(bad_b)
    assert res_b["verdict"] == "FALSIFIED"
    assert res_b["prongs"]["b_neural"]["passed"] is False

    # Prong (c) failure: ledger drift >= 1e-5 OR v2 blow-up > 0.
    bad_c1 = _make_passing_falsification_report()
    bad_c1["v2_max_ledger_drift_fp32"] = 1.0e-5
    assert mhd_stats.evaluate_falsification_criterion(bad_c1)["prongs"]["c_stability_conservation"]["passed"] is False
    bad_c2 = _make_passing_falsification_report()
    bad_c2["v2_blowup_count"] = 1
    res_c2 = mhd_stats.evaluate_falsification_criterion(bad_c2)
    assert res_c2["prongs"]["c_stability_conservation"]["passed"] is False
    assert res_c2["prongs"]["b_neural"]["passed"] is False  # B4 no longer exempt!

    # Prong (d) failure: 110/111 Lean or < 4 kernels.
    bad_d = _make_passing_falsification_report()
    bad_d["lean_status"]["passed_theorems"] = 110
    res_d = mhd_stats.evaluate_falsification_criterion(bad_d)
    assert res_d["verdict"] == "FALSIFIED"
    assert res_d["prongs"]["d_quad_kernel_lean"]["passed"] is False


# ---------------------------------------------------------------------------
# 3. run_mhd_campaign: guards, scope-trim, GPU parser, end-to-end smoke + resume
# ---------------------------------------------------------------------------


def test_run_mhd_campaign_guards_and_helpers() -> None:
    with pytest.raises(ValueError, match="Refusing"):
        run_mhd_campaign.run_smoke_campaign(
            raw_dir=run_mhd_campaign.LOCAL_DEFAULT_RAW,
            datasets_dir=Path("/tmp/unused_ds"),
            seeds=[0],
        )
    assert run_mhd_campaign.parse_gpus("0,1") == ["0", "1"]
    assert run_mhd_campaign.parse_gpus("cpu") == []
    assert run_mhd_campaign._effective_seeds("B3", [0, 1, 2, 3, 4], scope_trim=True) == [0, 1, 2]
    assert run_mhd_campaign._effective_seeds("B2b", [0, 1, 2, 3, 4], scope_trim=True) == [0, 1, 2, 3, 4]
    assert run_mhd_campaign._effective_seeds("abl3_L_only", [0, 1, 2, 3, 4], scope_trim=True) == [0, 1, 2]
    assert run_mhd_campaign._effective_seeds("abl8_no_germano", [0, 1, 2, 3, 4], scope_trim=True) == [0, 1, 2, 3, 4]


def test_run_mhd_campaign_smoke_end_to_end_and_resume() -> None:
    with tempfile.TemporaryDirectory() as td:
        raw_dir = Path(td) / "raw"
        ds_dir = Path(td) / "datasets"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "experiments" / "run_mhd_campaign.py"),
                "--mode",
                "smoke",
                "--seeds",
                "0,1",
                "--gpus",
                "cpu",
                "--raw-dir",
                str(raw_dir),
                "--datasets-dir",
                str(ds_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

        summary_path = raw_dir / "summary_smoke.json"
        csv_path = raw_dir / "summary_smoke.csv"
        manifest_path = raw_dir / "manifest.json"
        for p in (summary_path, csv_path, manifest_path):
            assert p.is_file()

        summary = stats_utils.load_json_strict(summary_path)
        assert summary["synthetic_smoke"] is True
        assert summary["executed_count"] == 10  # 5 models x 2 seeds
        assert summary["resumed_count"] == 0
        assert summary["failed_count"] == 0
        assert summary["manifest_verification"]["ok"] is True

        csv_text = csv_path.read_text(encoding="utf-8")
        assert "nan" not in csv_text.lower()
        assert "inf" not in csv_text.lower()

        seed_files = sorted((raw_dir / "seeds").rglob("*.json"))
        mtimes_before = {p: p.stat().st_mtime_ns for p in seed_files}

        # Re-run with --resume: must skip all 10 checkpoints untouched.
        rc2, summ2 = run_mhd_campaign.run_smoke_campaign(
            raw_dir=raw_dir,
            datasets_dir=ds_dir,
            seeds=[0, 1],
            resume=True,
        )
        assert rc2 == 0
        assert summ2["executed_count"] == 0
        assert summ2["resumed_count"] == 10
        assert {p: p.stat().st_mtime_ns for p in seed_files} == mtimes_before


def test_real_pipeline_dns_baselines_main_ood_and_resume(tmp_path: Path) -> None:
    """Verify real --_worker-job execution across dns -> baselines -> main -> ood on N=16."""
    from src.data import mhd_datasets

    ds_dir = tmp_path / "datasets"
    raw_dir = tmp_path / "raw"
    # Tiny real dataset across ID (R1a, R4) and OOD-1 with disjoint SHA-256 splits.
    mhd_datasets.generate_mhd_dataset(
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        regime_ids=("R1a", "R4", "OOD-1"),
        scale_override={
            "n_dns": 16,
            "n_les_primary": 16,
            "n_per_split": 1,
            "n_val": 1,
            "n_test": 1,
            "n_snapshots": 3,
            "dt_dns": 0.01,
            "t_end": 0.02,
            "spinup_tau0": 0.0,
        },
        dtype="float32",
        save_dtype="float32",
    )
    assert (raw_dir / "mhd_split_manifest.json").is_file()

    # 1. Real classical B2b (with val-only TuningCertificate!) + neural B7.
    for cmd_extra in (
        ["--mode", "baselines", "--filter", "^(B2b|B7)$", "--seeds", "0", "--max-train-steps", "2", "--hpo-steps", "1"],
        ["--mode", "main", "--tier", "MHD-4K", "--seeds", "0", "--max-train-steps", "2", "--hpo-steps", "1"],
        ["--mode", "ood", "--tier", "MHD-4K", "--filter", "^(MHD-4K|B2b|B7)$", "--seeds", "0", "--skip-hpo", "--n-perm", "200", "--n-boot", "200"],
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "experiments" / "run_mhd_campaign.py"),
                "--datasets-dir",
                str(ds_dir),
                "--raw-dir",
                str(raw_dir),
                "--gpus",
                "cpu",
                *cmd_extra,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"cmd={cmd_extra}\nstdout={proc.stdout}\nstderr={proc.stderr}"

    # Verify TuningCertificate emitted strictly on val split.
    b2b_cert = stats_utils.load_json_strict(raw_dir / "hpo" / "B2b_tuning_cert.json")
    assert b2b_cert["selection_split"] == "val"
    assert (raw_dir / "checkpoints" / "MHD-4K_seed0.pt").is_file()
    assert (raw_dir / "checkpoints" / "B7_seed0.pt").is_file()
    for p_name in ("summary_baselines.json", "summary_main.json", "summary_ood.json", "falsification_verdict.json"):
        data = stats_utils.load_json_strict(raw_dir / p_name)
        assert data["schema_version"] == 1
    assert stats_utils.load_json_strict(raw_dir / "summary_ood.json")["manifest_verification"]["ok"] is True
    assert stats_utils.load_json_strict(raw_dir / "falsification_verdict.json")["verdict"] == "FALSIFIED"

    # Verify worker-job --resume returns status=resumed without touching checkpoint mtime.
    mhd_ckpt = raw_dir / "seeds" / "main_MHD-4K" / "seed_0.json"
    mtime_before = mhd_ckpt.stat().st_mtime_ns
    res = run_mhd_campaign.execute_worker_job(
        "main",
        "MHD-4K",
        0,
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        tier="MHD-4K",
        max_train_steps=2,
        skip_hpo=True,
        device_str="cpu",
        resume=True,
    )
    assert res["status"] == "resumed"
    assert mhd_ckpt.stat().st_mtime_ns == mtime_before


def test_physics_aligned_loss_and_batched_b4_training() -> None:
    """Verify P0-v2 physics-aligned loss, exact 0 at GT, scale invariance & B=4 training."""
    import torch

    from src.data import mhd_dns
    from src.models import mhd_cl30_closure, mhd_stepper_v2

    assert run_mhd_campaign.DEFAULT_CURRICULUM == ((1, 0.30), (2, 0.35), (4, 0.35))

    n = 16
    k_c = n // 3
    u_gt, b_gt = mhd_dns.abc_beltrami_ic(n, dtype=torch.float32)
    u_gt = u_gt.unsqueeze(0).repeat(4, 1, 1, 1, 1)
    b_gt = b_gt.unsqueeze(0).repeat(4, 1, 1, 1, 1)
    floors = {"E_0_tr": 100.0, "k_0": 2.0, "eps_E": 1e-8, "eps_H": 5e-9}

    # Exact zero at ground truth.
    loss0 = run_mhd_campaign.compute_physics_aligned_loss(u_gt, b_gt, u_gt, b_gt, k_c=k_c, floors=floors)
    assert float(loss0.item()) == pytest.approx(0.0, abs=1e-6)

    # Non-zero loss + finite non-zero gradients w.r.t. (u_pred, b_pred).
    torch.manual_seed(0)
    u_p = (u_gt + 0.1 * torch.randn_like(u_gt)).detach().requires_grad_(True)
    b_p = (b_gt + 0.1 * torch.randn_like(b_gt)).detach().requires_grad_(True)
    loss = run_mhd_campaign.compute_physics_aligned_loss(u_p, b_p, u_gt, b_gt, k_c=k_c, floors=floors)
    assert math.isfinite(float(loss.item())) and float(loss.item()) > 0.0
    loss.backward()
    assert u_p.grad is not None and torch.isfinite(u_p.grad).all() and float(u_p.grad.abs().max()) > 0.0
    assert b_p.grad is not None and torch.isfinite(b_p.grad).all() and float(b_p.grad.abs().max()) > 0.0

    # Scale invariance: scaling both pred & GT by 0.1x (with scaled floors) keeps loss invariant.
    floors_s = {"E_0_tr": 1.0, "k_0": 2.0, "eps_E": 1e-10, "eps_H": 5e-11}
    loss_s = run_mhd_campaign.compute_physics_aligned_loss(
        0.1 * u_p.detach(), 0.1 * b_p.detach(), 0.1 * u_gt, 0.1 * b_gt, k_c=k_c, floors=floors_s
    )
    assert float(loss_s.item()) == pytest.approx(float(loss.detach().item()), rel=1e-4)

    # Batched B=4 training step with balanced regime sampling + live eq_res.
    trajs, t_floors = run_mhd_campaign._generate_tiny_smoke_trajs(
        n_grid=n, n_trajs=4, n_steps=3, dt=0.01, nu=0.02, eta=0.02, seed=7, dns_mod=mhd_dns, stepper_mod=mhd_stepper_v2
    )
    for i, tr in enumerate(trajs):
        tr["regime_id"] = "R1a" if i < 2 else "R1b"
    model = mhd_cl30_closure.build_mhd_closure("MHD-4K")
    adapter = run_mhd_campaign._make_stepper_adapter(
        is_v2=True, stepper_mod=mhd_stepper_v2, floors=t_floors, track_diagnostics=False
    )
    info = run_mhd_campaign.train_mhd_closure(
        model,
        adapter,
        trajs,
        seed=0,
        total_steps=2,
        enable_stage0_warmstart=True,
        stage0_frac=0.5,
        batch_size=4,
        floors=t_floors,
        use_bf16_autocast=False,
        use_checkpointing=False,
        device=torch.device("cpu"),
    )
    assert info["diverged"] is False
    assert info["batch_size"] == 4
    assert info["loss_type"] == "physics_aligned_multiscale"
    assert info["steps_completed"] == 2


def test_pt_resume_without_retrain_and_checkpoint_policy(tmp_path: Path) -> None:
    """Verify --resume loads existing .pt checkpoint without retraining when eval JSON is absent."""
    import torch
    from src.data import mhd_datasets

    assert run_mhd_campaign.DEFAULT_BATCH_SIZE == 2
    assert run_mhd_campaign.DEFAULT_MAX_SUB_DT == 0.125
    assert run_mhd_campaign.DEFAULT_TOTAL_STEPS == 800
    assert run_mhd_campaign._should_checkpoint_model("MHD-64K", "MHD-64K", torch.device("cuda")) is False
    assert run_mhd_campaign._should_checkpoint_model("MHD-128K", "MHD-64K", torch.device("cuda")) is False
    assert run_mhd_campaign._should_checkpoint_model("MHD-256K", "MHD-64K", torch.device("cuda")) is True
    assert run_mhd_campaign._should_checkpoint_model("abl2_M_only", "MHD-64K", torch.device("cuda")) is False
    assert run_mhd_campaign._should_checkpoint_model("MHD-4K", "MHD-4K", torch.device("cuda")) is False
    assert run_mhd_campaign._should_checkpoint_model("MHD-64K", "MHD-64K", torch.device("cpu")) is False

    ds_dir = tmp_path / "ds"
    raw_dir = tmp_path / "raw"
    mhd_datasets.generate_mhd_dataset(
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        regime_ids=("R1a",),
        scale_override={
            "n_dns": 16,
            "n_les_primary": 16,
            "n_per_split": 1,
            "n_val": 1,
            "n_test": 1,
            "n_snapshots": 3,
            "dt_dns": 0.01,
            "t_end": 0.02,
            "spinup_tau0": 0.0,
        },
        dtype="float32",
        save_dtype="float32",
    )
    res1 = run_mhd_campaign.execute_worker_job(
        "main",
        "MHD-4K",
        0,
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        tier="MHD-4K",
        max_train_steps=2,
        batch_size=2,
        skip_hpo=True,
        device_str="cpu",
        resume=False,
    )
    assert res1["status"] == "ok"
    pt_path = raw_dir / "checkpoints" / "MHD-4K_seed0.pt"
    eval_json = raw_dir / "seeds" / "main_MHD-4K" / "seed_0.json"
    assert pt_path.is_file() and eval_json.is_file()
    pt_mtime = pt_path.stat().st_mtime_ns

    # Delete eval JSON only; --resume MUST load .pt and skip retraining (pt mtime unchanged).
    eval_json.unlink()
    res2 = run_mhd_campaign.execute_worker_job(
        "main",
        "MHD-4K",
        0,
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        tier="MHD-4K",
        max_train_steps=2,
        batch_size=2,
        skip_hpo=True,
        device_str="cpu",
        resume=True,
    )
    assert res2["status"] == "ok"
    assert pt_path.stat().st_mtime_ns == pt_mtime
    pl = stats_utils.load_json_strict(eval_json)["payload"]
    assert pl["train"]["status"] == "resumed_from_pt"


def test_8gpu_sharding_interleave_thread_cap_and_dns_shard_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify #421 8-GPU CLI flags, round-robin interleaving, thread cap, and --_dns-shard routing."""
    parser = run_mhd_campaign.build_arg_parser()
    parsed = parser.parse_args(
        ["--mode", "dns", "--gpus", "0,1,2,3,4,5,6,7", "--shard-rank", "3", "--shard-world", "8"]
    )
    assert run_mhd_campaign.parse_gpus(parsed.gpus) == [str(i) for i in range(8)]
    assert parsed.shard_rank == 3
    assert parsed.shard_world == 8

    # Seed-major interleaving spreads targets round-robin before repeating any target.
    interleaved = run_mhd_campaign._interleave_seed_major(
        [("B0_spectral", [0]), ("B3", [0, 1, 2]), ("B7", [0, 1, 2, 3, 4])]
    )
    assert interleaved == [
        ("B0_spectral", 0),
        ("B3", 0),
        ("B7", 0),
        ("B3", 1),
        ("B7", 1),
        ("B3", 2),
        ("B7", 2),
        ("B7", 3),
        ("B7", 4),
    ]

    # 8-GPU thread cap formula returns 4; smaller counts scale cleanly.
    assert run_mhd_campaign._threads_per_worker(8, cpu_count=128) == 4
    assert run_mhd_campaign._threads_per_worker(16, cpu_count=256) == 4
    assert run_mhd_campaign._threads_per_worker(2, cpu_count=16) == 8
    assert run_mhd_campaign._threads_per_worker(4, cpu_count=12) == 3

    # Verify --_dns-shard routes --shard-rank / --shard-world cleanly to generate_mhd_dataset.
    import types

    captured: dict = {}

    def _fake_generate(
        datasets_dir: Path,
        raw_dir: Path,
        *,
        regime_ids=None,
        device="cpu",
        resume=True,
        write_manifest=True,
        shard_rank=0,
        shard_world=1,
    ) -> dict:
        captured.update(
            {
                "datasets_dir": datasets_dir,
                "raw_dir": raw_dir,
                "regime_ids": list(regime_ids),
                "device": device,
                "resume": resume,
                "write_manifest": write_manifest,
                "shard_rank": shard_rank,
                "shard_world": shard_world,
            }
        )
        return {"total_trajectories": 7}

    fake_ds = types.SimpleNamespace(generate_mhd_dataset=_fake_generate)
    orig_req = run_mhd_campaign._require_module
    monkeypatch.setattr(
        run_mhd_campaign,
        "_require_module",
        lambda name: fake_ds if name == "src.data.mhd_datasets" else orig_req(name),
    )
    rc = run_mhd_campaign.main(
        [
            "--_dns-shard",
            "R1a,OOD-1",
            "--shard-rank",
            "5",
            "--shard-world",
            "8",
            "--datasets-dir",
            str(tmp_path / "ds"),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--resume",
        ]
    )
    assert rc == 0
    assert captured["regime_ids"] == ["R1a", "OOD-1"]
    assert captured["write_manifest"] is False
    assert captured["resume"] is True
    assert captured["shard_rank"] == 5
    assert captured["shard_world"] == 8
    out_json = json.loads(capsys.readouterr().out.strip())
    assert out_json["shard_rank"] == 5 and out_json["shard_world"] == 8


def test_xray_mode_uses_real_train_snapshots_and_saves_512b(tmp_path: Path) -> None:
    """Verify #450: --mode xray fails loudly if ckpt missing, loads wrapped state_dict,
    uses real train turbulent snapshots, and saves MHD-512B_xray.pt + valid xray_summary.json."""
    import torch
    from src.data import mhd_datasets
    from src.models import mhd_cl30_closure

    ds_dir = tmp_path / "ds"
    raw_dir = tmp_path / "raw"
    mhd_datasets.generate_mhd_dataset(
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        regime_ids=("R1a", "R2"),
        scale_override={
            "n_dns": 16,
            "n_les_primary": 16,
            "n_per_split": 2,
            "n_val": 1,
            "n_test": 1,
            "n_snapshots": 3,
            "dt_dns": 0.01,
            "t_end": 0.02,
            "spinup_tau0": 0.0,
        },
        dtype="float32",
        save_dtype="float32",
    )

    # 1. Missing checkpoint when manifest exists MUST raise FileNotFoundError!
    parser = run_mhd_campaign.build_arg_parser()
    args = parser.parse_args(
        ["--mode", "xray", "--tier", "MHD-4K", "--datasets-dir", str(ds_dir), "--raw-dir", str(raw_dir), "--gpus", "cpu"]
    )
    with pytest.raises(FileNotFoundError, match="trained checkpoint"):
        run_mhd_campaign._run_campaign_mode("xray", args, raw_dir, ds_dir, [0], [])

    # 2. Save wrapped {"state_dict": ...} checkpoint and run --mode xray end-to-end.
    m4 = mhd_cl30_closure.build_mhd_closure("MHD-4K")
    ckpt_path = raw_dir / "checkpoints" / "MHD-4K_seed0.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in m4.state_dict().items()}}, str(ckpt_path))

    rc = run_mhd_campaign._run_campaign_mode("xray", args, raw_dir, ds_dir, [0], [])
    assert rc == 0
    assert (raw_dir / "checkpoints" / "MHD-512B_xray.pt").is_file()
    assert (raw_dir / "equations_mhd_v2.tex").is_file()
    assert (raw_dir / "compiler_ir_v2.json").is_file()
    assert (raw_dir / "weights_512b_v2.h").is_file()
    summ = stats_utils.load_json_strict(raw_dir / "xray_summary.json")
    assert summ["xray_snapshot_source"] == "train_turbulent_mid_rollout"
    assert summ["xray_snapshot_count"] >= 4
    assert "model_512b" not in summ
    assert "model_512b" not in summ.get("stage3", {})


def test_p4_handoff_blockers_ledger_lean_ood_abl7_and_tier_lock(tmp_path: Path) -> None:
    """Verify all 5 #457/#458/#460 fixes:
    1) True cumulative unforced ledger drift (> 0, ~1e-14) and Q_filt/dEdiss (> 0) on real 10-step rollout
    2) Real audits/triple_kernel_audit.json schema maps to 111/111, 4/4, all_passed=True
    3) --mode ood raises FileNotFoundError on missing neural .pt (no silent random weights)
    4) abl7_xray_pareto requires MHD-512B_xray.pt and evaluates with 0 retrain overwrite
    5) hw_bench_v2.json -> tier_lock.json latency loading works cleanly
    """
    import torch
    from src.data import mhd_datasets, mhd_dns, mhd_metrics
    from src.models import mhd_cl30_closure, mhd_stepper_v2

    # 1. Real 10-step unforced rollout computes true non-zero ~1e-14 ledger drift & Q_filt/dEdiss > 0!
    trajs, floors = run_mhd_campaign._generate_tiny_smoke_trajs(
        n_grid=16, n_trajs=1, n_steps=10, dt=0.02, nu=5e-3, eta=5e-3, seed=13,
        dns_mod=mhd_dns, stepper_mod=mhd_stepper_v2,
    )
    trajs[0]["is_forced"] = False
    m4 = mhd_cl30_closure.build_mhd_closure("MHD-4K")
    eval_adapter = run_mhd_campaign._make_stepper_adapter(
        is_v2=True,
        stepper_mod=mhd_stepper_v2,
        floors=floors,
        track_diagnostics=True,
        stepper_dtype=torch.float64,
    )
    ev = run_mhd_campaign._eval_traj_with_stepper(
        eval_adapter, m4, trajs[0], floors, "R1b", 16 // 3, mhd_metrics, torch.device("cpu")
    )
    assert ev["diverged"] is False
    assert ev["max_ledger_drift"] is not None and 0.0 < ev["max_ledger_drift"] < 1e-12
    assert ev["max_q_filt_ratio"] is not None and 0.0 < ev["max_q_filt_ratio"] < 0.05

    # 2. Real audits/triple_kernel_audit.json schema normalizes to 111/111, 4/4, all_passed=True
    audit_path = REPO_ROOT / "audits" / "triple_kernel_audit.json"
    if audit_path.is_file():
        norm = run_mhd_campaign._normalize_lean_audit_report(stats_utils.load_json_strict(audit_path))
        assert norm["passed_theorems"] == 111
        assert norm["total_theorems"] == 111
        assert norm["kernels_passed"] == 4
        assert norm["all_passed"] is True

    # 3 & 4. Missing OOD .pt and missing abl7 MHD-512B_xray.pt raise FileNotFoundError;
    #        with MHD-512B_xray.pt present, abl7_xray_pareto runs zero-retrain eval cleanly!
    ds_dir = tmp_path / "ds"
    raw_dir = tmp_path / "raw"
    mhd_datasets.generate_mhd_dataset(
        datasets_dir=ds_dir,
        raw_dir=raw_dir,
        regime_ids=("R1a",),
        scale_override={
            "n_dns": 16,
            "n_les_primary": 16,
            "n_per_split": 1,
            "n_val": 1,
            "n_test": 1,
            "n_snapshots": 3,
            "dt_dns": 0.01,
            "t_end": 0.02,
            "spinup_tau0": 0.0,
        },
        dtype="float32",
        save_dtype="float32",
    )
    with pytest.raises(FileNotFoundError, match="MHD-512B_xray.pt"):
        run_mhd_campaign._build_model_instance("abl7_xray_pareto", "MHD-4K", {}, raw_dir)

    with pytest.raises(FileNotFoundError, match="--mode ood requires trained checkpoint"):
        run_mhd_campaign.execute_worker_job(
            "ood", "MHD-4K", 0, datasets_dir=ds_dir, raw_dir=raw_dir, tier="MHD-4K", device_str="cpu"
        )

    m512 = mhd_cl30_closure.build_mhd_closure("MHD-512B")
    with torch.no_grad():
        m512.sym_emf_psi[0].fill_(0.777)
    xray_pt = raw_dir / "checkpoints" / "MHD-512B_xray.pt"
    run_mhd_campaign._atomic_save_state_dict(xray_pt, m512)
    res_abl7 = run_mhd_campaign.execute_worker_job(
        "ablations", "abl7_xray_pareto", 0, datasets_dir=ds_dir, raw_dir=raw_dir, tier="MHD-4K",
        max_train_steps=10, skip_hpo=False, device_str="cpu",
    )
    assert res_abl7["status"] == "ok"
    abl7_pl = stats_utils.load_json_strict(raw_dir / "seeds" / "ablations_abl7_xray_pareto" / "seed_0.json")["payload"]
    assert abl7_pl["train"]["status"] == "xray_distilled_zero_retrain"
    assert abl7_pl["train"]["steps_completed"] == 0
    saved_sd = torch.load(str(raw_dir / "checkpoints" / "abl7_xray_pareto_seed0.pt"), map_location="cpu", weights_only=True)
    assert float(saved_sd["sym_emf_psi"][0].item()) == pytest.approx(0.777, rel=1e-6)

    # 5. hw_bench_v2.json -> _load_sm90_32_latency_map
    stats_utils.dump_json_strict(
        raw_dir / "hw_bench_v2.json",
        {
            "full_grid_closure_only": [
                {"grid_N": 32, "backend": "cuda_sm90", "tier": "MHD-64K", "median_us": 6.2},
                {"grid_N": 32, "backend": "cuda_sm90", "tier": "MHD-128K", "median_us": 11.4},
            ]
        },
    )
    lm = run_mhd_campaign._load_sm90_32_latency_map(raw_dir)
    assert lm["MHD-64K"] == pytest.approx(6.2)
    assert lm["MHD-128K"] == pytest.approx(11.4)

    # 6. #478 causal wave-speed CFL substepping + honest None ledger drift for non-metriplectic baselines
    from src.baselines import mhd_baselines

    b0 = mhd_baselines.build_mhd_baseline("B0_spectral")
    b0_adapter = run_mhd_campaign._make_stepper_adapter(
        is_v2=False, stepper_mod=mhd_stepper_v2, floors=floors, track_diagnostics=True
    )
    ev_b0 = run_mhd_campaign._eval_traj_with_stepper(
        b0_adapter, b0, trajs[0], floors, "R1b", 16 // 3, mhd_metrics, torch.device("cpu")
    )
    assert ev_b0["diverged"] is False
    assert ev_b0["max_ledger_drift"] is None

    # High wave-speed R2-like state (v_max ~ 6.5, k_c = 10, dt_total = 0.215) MUST auto-substep (n_sub >= 9)!
    u_fast = trajs[0]["u"][0] * (3.2 / max(float(trajs[0]["u"][0].abs().max().item()), 1e-6))
    b_fast = trajs[0]["b"][0] * (3.3 / max(float(trajs[0]["b"][0].abs().max().item()), 1e-6))
    r_fast = trajs[0]["r"][0]
    fast_meta = dict(trajs[0])
    fast_meta["k_c"] = 10
    fast_meta["times"] = torch.tensor([0.0, 0.2154], dtype=torch.float64)
    out_fast = b0_adapter(b0, u_fast, b_fast, r_fast, fast_meta, 0, False)
    assert int(out_fast["info"]["n_substeps"]) >= 9
    assert bool(torch.isfinite(out_fast["u"]).all().item())


def test_batched_eval_parity_nan_isolation_ablation_hpo_and_scope_trim(tmp_path: Path) -> None:
    """Verify #485:
    1) _eval_trajs_batched matches B=1 _eval_traj_with_stepper (<1e-5 j_les, exact ~1e-14 drift)
       for BOTH v2 (MHD-4K, unforced R1b) AND baselines (B1), preserving exact input order.
    2) NaN isolation fallback cleanly recovers healthy batchmates when 1 traj has NaN IC.
    3) Controlled ablation HPO inheritance copies MHD-64K_tuning_cert.json cleanly.
    4) Updated --scope-trim keeps 5 seeds on MHD-64K/128K/B6/B7/Abl-1,2,5,7,8 and 3 seeds on
       B3/B4/B5, abl3/4/6, and non-primary Pareto 512B/4K/32K/256K.
    """
    import torch
    from src.baselines import mhd_baselines
    from src.data import mhd_dns, mhd_metrics
    from src.models import mhd_cl30_closure, mhd_stepper_v2

    # 1. Exact B=4 batched vs B=1 parity on unforced R1b (v2 + B1 baseline)
    trajs, floors = run_mhd_campaign._generate_tiny_smoke_trajs(
        n_grid=16, n_trajs=4, n_steps=6, dt=0.02, nu=5e-3, eta=5e-3, seed=17,
        dns_mod=mhd_dns, stepper_mod=mhd_stepper_v2,
    )
    for ti, tr in enumerate(trajs):
        tr["regime_id"] = "R1b"
        tr["sub_regime"] = "R1b_pos"
        tr["is_forced"] = False
        tr["traj_id"] = f"r1b_t{ti}"

    m4 = mhd_cl30_closure.build_mhd_closure("MHD-4K")
    v2_ad = run_mhd_campaign._make_stepper_adapter(
        is_v2=True, stepper_mod=mhd_stepper_v2, floors=floors, track_diagnostics=True, stepper_dtype=torch.float64
    )
    ref_v2 = [
        run_mhd_campaign._eval_traj_with_stepper(
            v2_ad, m4, tr, floors, "R1b", 16 // 3, mhd_metrics, torch.device("cpu")
        )
        for tr in trajs
    ]
    bat_v2 = run_mhd_campaign._eval_trajs_batched(
        v2_ad, m4, trajs, floors, mhd_metrics, torch.device("cpu"), max_batch_32=4
    )
    assert [r["traj_id"] for r in bat_v2] == [r["traj_id"] for r in ref_v2]
    for rb, r1 in zip(bat_v2, ref_v2):
        assert rb["diverged"] is False
        assert rb["j_les"] == pytest.approx(r1["j_les"], abs=1e-5, rel=1e-4)
        assert rb["max_ledger_drift"] is not None and 0.0 < rb["max_ledger_drift"] < 1e-12
        assert rb["max_q_filt_ratio"] == pytest.approx(r1["max_q_filt_ratio"], rel=1e-3, abs=1e-6)

    b1 = mhd_baselines.build_mhd_baseline("B1")
    b1_ad = run_mhd_campaign._make_stepper_adapter(
        is_v2=False, stepper_mod=mhd_stepper_v2, floors=floors, track_diagnostics=True
    )
    ref_b1 = [
        run_mhd_campaign._eval_traj_with_stepper(
            b1_ad, b1, tr, floors, "R1b", 16 // 3, mhd_metrics, torch.device("cpu")
        )
        for tr in trajs
    ]
    bat_b1 = run_mhd_campaign._eval_trajs_batched(
        b1_ad, b1, trajs, floors, mhd_metrics, torch.device("cpu"), max_batch_32=4
    )
    for rb, r1 in zip(bat_b1, ref_b1):
        assert rb["diverged"] is False
        assert rb["max_ledger_drift"] is None
        assert rb["j_les"] == pytest.approx(r1["j_les"], abs=1e-5, rel=1e-4)

    # 2. Strict NaN isolation fallback: poison traj[1], verify trajs[0,2,3] survive untouched!
    poisoned = [dict(tr) for tr in trajs]
    u_bad = poisoned[1]["u"].clone()
    u_bad[0].fill_(float("nan"))
    poisoned[1]["u"] = u_bad
    bat_iso = run_mhd_campaign._eval_trajs_batched(
        v2_ad, m4, poisoned, floors, mhd_metrics, torch.device("cpu"), max_batch_32=4
    )
    assert bat_iso[1]["diverged"] is True
    for ok_i in (0, 2, 3):
        assert bat_iso[ok_i]["diverged"] is False
        assert bat_iso[ok_i]["j_les"] == pytest.approx(ref_v2[ok_i]["j_les"], abs=1e-5, rel=1e-4)

    # 3. Ablation HPO inheritance from MHD-64K_tuning_cert.json
    raw_dir = tmp_path / "raw_hpo"
    hpo_dir = raw_dir / "hpo"
    hpo_dir.mkdir(parents=True, exist_ok=True)
    stats_utils.dump_json_strict(
        hpo_dir / "MHD-64K_tuning_cert.json",
        {"baseline_name": "MHD-64K", "best_hparams": {"lr": 1.5e-3, "weight_decay": 1.0e-4}},
    )
    inh = run_mhd_campaign._run_or_load_val_hpo(
        "abl2_M_only",
        "MHD-64K",
        trajs[:2],
        trajs[2:],
        floors,
        raw_dir,
        hpo_steps=1,
        seed=0,
        batch_size=2,
        dev=torch.device("cpu"),
        skip_hpo=False,
    )
    assert inh == {"lr": 1.5e-3, "weight_decay": 1.0e-4}
    abl_cert = stats_utils.load_json_strict(hpo_dir / "abl2_M_only_tuning_cert.json")
    assert abl_cert["inherited_from"] == "MHD-64K"

    # 4. Updated --scope-trim seed counts
    s5 = [0, 1, 2, 3, 4]
    for keep5 in ("MHD-64K", "MHD-128K", "B6", "B7", "abl1_layernorm", "abl2_M_only", "abl5_cartesian_6ch", "abl7_xray_pareto", "abl8_no_germano"):
        assert run_mhd_campaign._effective_seeds(keep5, s5, scope_trim=True) == [0, 1, 2, 3, 4]
    for trim3 in ("B3", "B4", "B5", "abl3_L_only", "abl4_explicit_rk4", "abl6_transient_k3", "MHD-512B", "MHD-4K", "MHD-32K", "MHD-256K"):
        assert run_mhd_campaign._effective_seeds(trim3, s5, scope_trim=True) == [0, 1, 2]








