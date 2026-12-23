"""Unit and end-to-end tests for the resumable multi-seed experiment runner scaffold."""

from __future__ import annotations

import csv
import decimal
import hashlib
import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import checkpoint, run_all, stats_utils  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _brute_force_sign_flip_p(diffs: List[float]) -> float:
    obs = abs(math.fsum(diffs))
    if obs == 0.0:
        return 1.0
    tol = 1.0e-12 * max(1.0, math.fsum(abs(d) for d in diffs))
    total = 1 << len(diffs)
    exceed = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(diffs)):
        val = abs(math.fsum(s * d for s, d in zip(signs, diffs)))
        if val >= obs - tol:
            exceed += 1
    return exceed / total


# ---------------------------------------------------------------------------
# 1. stats_utils: strict JSON validation & atomic persistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_obj",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        {"a": {"b": [1.0, float("nan")]}},
        {"a": (1, 2, float("inf"))},
        {"a": decimal.Decimal("NaN")},
        {"a": decimal.Decimal("Infinity")},
        {"a": complex(1.0, 2.0)},
        {float("nan"): 1.0},
        {123: "non_string_key"},
        {"a": object()},
    ],
)
def test_dump_json_strict_rejects_invalid_and_non_finite(tmp_path: Path, bad_obj: object) -> None:
    out = tmp_path / "bad.json"
    with pytest.raises(ValueError):
        stats_utils.sanitize_and_validate_json(bad_obj)
    with pytest.raises(ValueError):
        stats_utils.dump_json_strict(out, bad_obj)
    assert not out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_sanitize_rejects_circular_reference() -> None:
    a: dict = {}
    a["self"] = a
    with pytest.raises(ValueError, match="Circular"):
        stats_utils.sanitize_and_validate_json(a)


def test_dump_json_strict_atomic_and_sha256(tmp_path: Path) -> None:
    payload = {
        "b": [1, 2.5, -0.0, True, None, "infinity_norm"],
        "a": {"nested": (3, 4)},
    }
    target = tmp_path / "nested" / "result.json"
    digest = stats_utils.dump_json_strict(target, payload)
    raw = target.read_bytes()
    assert digest == hashlib.sha256(raw).hexdigest()
    assert list(target.parent.glob("*.tmp")) == []
    loaded = stats_utils.load_json_strict(target)
    assert loaded == {"a": {"nested": [3, 4]}, "b": [1, 2.5, 0.0, True, None, "infinity_norm"]}
    assert math.copysign(1.0, loaded["b"][2]) > 0.0


def test_load_json_strict_rejects_raw_nan_token(tmp_path: Path) -> None:
    p = tmp_path / "nan.json"
    p.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        stats_utils.load_json_strict(p)


# ---------------------------------------------------------------------------
# 2. stats_utils: Student-t distribution & summarize_seeds (ddof=1)
# ---------------------------------------------------------------------------


def test_student_t_exact_identities_and_table() -> None:
    # Analytical closed forms for df=1 (Cauchy) and df=2.
    assert stats_utils.student_t_critical_95(1) == pytest.approx(
        math.tan(0.5 * math.pi * 0.95), rel=1e-13
    )
    assert stats_utils.student_t_critical_95(2) == pytest.approx(
        0.95 * math.sqrt(2.0 / (1.0 - 0.95**2)), rel=1e-13
    )
    # Quadrature-verified exact critical values (two-sided alpha=0.05).
    assert stats_utils.student_t_critical_95(4) == pytest.approx(2.7764451051977872, rel=1e-13)
    assert stats_utils.student_t_critical_95(10) == pytest.approx(2.2281388519862801, rel=1e-13)
    assert stats_utils.student_t_critical_95(30) == pytest.approx(2.0422724563012409, rel=1e-13)
    assert stats_utils.student_t_critical_95(100) == pytest.approx(1.9839715185235534, rel=1e-13)
    # Beyond table (df > 100) converges toward Z_95 = 1.959963984540054.
    assert stats_utils.Z_95 < stats_utils.student_t_critical_95(500) < stats_utils.student_t_critical_95(100)
    assert stats_utils.student_t_critical_95(10000) == pytest.approx(stats_utils.Z_95, rel=5e-4)

    # Exact two-sided p-value round-trip: P(|T_df| >= t_crit) == 0.05.
    for df in (1, 2, 3, 4, 9, 25, 100, 250):
        t_crit = stats_utils.student_t_critical_95(df)
        assert stats_utils.student_t_two_sided_p(t_crit, float(df)) == pytest.approx(0.05, abs=1e-11)
        assert stats_utils.student_t_two_sided_p(-t_crit, float(df)) == pytest.approx(0.05, abs=1e-11)
    # Exact df=1 and df=2 p-value closed forms.
    assert stats_utils.student_t_two_sided_p(1.0, 1.0) == pytest.approx(0.5, rel=1e-13)
    assert stats_utils.student_t_two_sided_p(math.sqrt(2.0), 2.0) == pytest.approx(
        1.0 - 1.0 / math.sqrt(2.0), rel=1e-13
    )


def test_summarize_seeds_exact_ddof1_and_ci95() -> None:
    vals = [10.0, 12.0, 14.0, 16.0, 18.0]
    s = stats_utils.summarize_seeds(vals)
    # Mean = 14.0, sum((x-14)^2) = 40, ddof=1 var = 10, std = sqrt(10) != sqrt(8).
    expected_std_ddof1 = math.sqrt(10.0)
    expected_std_ddof0 = math.sqrt(8.0)
    expected_sem = expected_std_ddof1 / math.sqrt(5.0)
    expected_t = 2.7764451051977987
    expected_hw = expected_t * expected_sem

    assert s["n"] == 5
    assert s["ddof"] == 1
    assert s["mean"] == pytest.approx(14.0, rel=1e-13)
    assert s["std"] == pytest.approx(expected_std_ddof1, rel=1e-13)
    assert abs(s["std"] - expected_std_ddof0) > 0.3
    assert s["sem"] == pytest.approx(expected_sem, rel=1e-13)
    assert s["t_crit_95"] == pytest.approx(expected_t, rel=1e-11)
    assert s["ci95_halfwidth"] == pytest.approx(expected_hw, rel=1e-11)
    assert s["ci95_low"] == pytest.approx(14.0 - expected_hw, rel=1e-11)
    assert s["ci95_high"] == pytest.approx(14.0 + expected_hw, rel=1e-11)
    assert s["median"] == pytest.approx(14.0, rel=1e-13)
    assert s["q25"] == pytest.approx(12.0, rel=1e-13)
    assert s["q75"] == pytest.approx(16.0, rel=1e-13)
    assert s["iqr"] == pytest.approx(4.0, rel=1e-13)
    assert s["min"] == 10.0
    assert s["max"] == 18.0


def test_summarize_seeds_edge_cases() -> None:
    single = stats_utils.summarize_seeds([3.5])
    assert single["n"] == 1
    assert single["mean"] == 3.5
    assert single["std"] is None
    assert single["sem"] is None
    assert single["ci95_halfwidth"] is None
    assert single["iqr"] == 0.0

    const = stats_utils.summarize_seeds([2.0, 2.0, 2.0])
    assert const["std"] == 0.0
    assert const["sem"] == 0.0
    assert const["ci95_halfwidth"] == 0.0
    assert const["ci95_low"] == 2.0
    assert const["ci95_high"] == 2.0

    for bad in ([], [1.0, float("nan")], [1.0, float("inf")], [True, 2.0]):
        with pytest.raises(ValueError):
            stats_utils.summarize_seeds(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. stats_utils: paired comparisons, permutation p-value, Holm-Bonferroni
# ---------------------------------------------------------------------------


def test_compare_paired_seeds_exact_permutation_and_effects() -> None:
    # All 5 differences strictly negative (ours < baseline, lower_is_better=True).
    ours = [0.80, 0.78, 0.75, 0.72, 0.70]
    base = [1.00, 1.01, 0.99, 1.02, 1.05]
    diffs = [o - b for o, b in zip(ours, base)]

    res = stats_utils.compare_paired_seeds(ours, base, lower_is_better=True)
    assert res["permutation_method"] == "exact"
    assert res["permutation_n_trials"] == 32
    assert res["p_perm"] == pytest.approx(2.0 / 32.0, rel=1e-13)
    assert res["p_perm"] == pytest.approx(_brute_force_sign_flip_p(diffs), rel=1e-13)
    assert res["relative_improvement"] > 0.0
    assert res["n_wins"] == 5 and res["n_losses"] == 0 and res["n_ties"] == 0

    mean_d = math.fsum(diffs) / 5
    std_d = math.sqrt(math.fsum((d - mean_d) ** 2 for d in diffs) / 4)
    expected_d = mean_d / std_d
    expected_j = math.exp(math.lgamma(2.0) - 0.5 * math.log(2.0) - math.lgamma(1.5))
    expected_t = mean_d / (std_d / math.sqrt(5))
    assert res["cohens_d_paired"] == pytest.approx(expected_d, rel=1e-12)
    assert res["hedges_g_paired"] == pytest.approx(expected_j * expected_d, rel=1e-12)
    assert res["hedges_g_improvement"] == pytest.approx(-expected_j * expected_d, rel=1e-12)
    assert res["paired_t_stat"] == pytest.approx(expected_t, rel=1e-12)
    assert res["paired_df"] == 4
    assert res["paired_t_pvalue"] == pytest.approx(
        stats_utils.student_t_two_sided_p(expected_t, 4.0), rel=1e-12
    )
    assert res["welch_t_stat"] is not None
    assert res["welch_df"] is not None
    assert res["welch_t_pvalue"] is not None

    # Mixed signs with an exact tie verified against brute-force 2^6 enumeration.
    o2 = [1.0, 2.5, 3.0, 4.2, 5.0, 6.9]
    b2 = [1.0, 2.0, 3.4, 4.0, 4.3, 6.0]
    d2 = [o - b for o, b in zip(o2, b2)]
    r2 = stats_utils.compare_paired_seeds(o2, b2, lower_is_better=False)
    assert r2["permutation_method"] == "exact"
    assert r2["permutation_n_trials"] == 64
    assert r2["p_perm"] == pytest.approx(_brute_force_sign_flip_p(d2), rel=1e-13)
    assert r2["n_ties"] == 1


def test_compare_paired_seeds_zero_diff_constant_diff_and_mc() -> None:
    eq = stats_utils.compare_paired_seeds([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert eq["p_perm"] == 1.0
    assert eq["paired_t_stat"] == 0.0
    assert eq["paired_t_pvalue"] == 1.0

    # Constant nonzero diffs: exact permutation still 2/2^4 = 0.125, t/d are None (no Inf!).
    const_diff = stats_utils.compare_paired_seeds([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    assert const_diff["zero_variance_diffs"] is True
    assert const_diff["cohens_d_paired"] is None
    assert const_diff["paired_t_stat"] is None
    assert const_diff["p_perm"] == pytest.approx(2.0 / 16.0, rel=1e-13)

    # n > 16 triggers deterministic Monte Carlo.
    n = 18
    ours = [float(i) + 1.0 for i in range(n)]
    base = [float(i) for i in range(n)]
    mc1 = stats_utils.compare_paired_seeds(ours, base, lower_is_better=False, mc_samples=500, mc_seed=42)
    mc2 = stats_utils.compare_paired_seeds(ours, base, lower_is_better=False, mc_samples=500, mc_seed=42)
    assert mc1["permutation_method"] == "monte_carlo"
    assert mc1["permutation_n_trials"] == 500
    assert mc1["p_perm"] == mc2["p_perm"]
    assert 0.0 < mc1["p_perm"] < 0.05

    with pytest.raises(ValueError):
        stats_utils.compare_paired_seeds([1.0, 2.0], [1.0])


def test_holm_bonferroni() -> None:
    assert stats_utils.holm_bonferroni([]) == []
    adj = stats_utils.holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], rel=1e-13)

    clamped = stats_utils.holm_bonferroni([0.4, 0.6, 0.9])
    assert clamped == pytest.approx([1.0, 1.0, 1.0], rel=1e-13)

    for bad in ([-0.01], [1.01], [float("nan")]):
        with pytest.raises(ValueError):
            stats_utils.holm_bonferroni(bad)


# ---------------------------------------------------------------------------
# 4. CheckpointManager: atomic save, resume, tamper/missing/orphan detection
# ---------------------------------------------------------------------------


def test_checkpoint_manager_save_resume_and_tamper_detection(tmp_path: Path) -> None:
    mgr = checkpoint.CheckpointManager(tmp_path / "ckpt")
    assert not mgr.is_complete("exp_a", 0)

    entry0 = mgr.save_result("exp_a", 0, {"metrics": {"loss": 0.5}}, metadata={"tag": "test"})
    entry1 = mgr.save_result("exp_a", 1, {"metrics": {"loss": 0.4}})
    assert mgr.is_complete("exp_a", 0)
    assert mgr.is_complete("exp_a", 1)
    assert mgr.load_result("exp_a", 0) == {"metrics": {"loss": 0.5}}
    assert entry0["sha256"] != entry1["sha256"]

    manifest = mgr.get_manifest()
    assert "created_utc" in manifest and manifest["created_utc"].endswith("Z")
    assert "updated_utc" in manifest and manifest["updated_utc"].endswith("Z")
    assert "code_hash" in manifest and len(manifest["code_hash"]["combined_sha256"]) == 64
    assert "hardware" in manifest

    v_ok = mgr.verify_manifest()
    assert v_ok["ok"] is True
    assert v_ok["checked"] == 2 and v_ok["valid"] == 2
    assert v_ok["missing"] == [] and v_ok["corrupted"] == [] and v_ok["orphaned"] == []

    # Reject non-finite save without corrupting manifest.
    with pytest.raises(ValueError):
        mgr.save_result("exp_a", 2, {"metrics": {"loss": float("nan")}})
    assert not mgr.is_complete("exp_a", 2)
    assert mgr.verify_manifest()["ok"] is True

    # Tamper a single byte in seed_0.json.
    s0_path = mgr.seed_path("exp_a", 0)
    raw = bytearray(s0_path.read_bytes())
    raw[0] = ord(" ") if raw[0] != ord(" ") else ord("\t")
    s0_path.write_bytes(bytes(raw))
    assert not mgr.is_complete("exp_a", 0)
    with pytest.raises(ValueError, match="integrity"):
        mgr.load_result("exp_a", 0)
    v_tamper = mgr.verify_manifest()
    assert v_tamper["ok"] is False
    assert len(v_tamper["corrupted"]) == 1

    # Delete seed_1.json -> missing.
    mgr.seed_path("exp_a", 1).unlink()
    assert not mgr.is_complete("exp_a", 1)
    v_missing = mgr.verify_manifest()
    assert v_missing["ok"] is False
    assert len(v_missing["missing"]) == 1

    # Orphaned unrecorded file under seeds/.
    orphan = mgr.seed_path("exp_a", 99)
    orphan.write_text('{"orphan": true}\n', encoding="utf-8")
    v_orphan = mgr.verify_manifest()
    assert any("seed_99.json" in p for p in v_orphan["orphaned"])

    # Reject path traversal exp_id.
    for bad_id in ("../evil", "a/b", "", ".."):
        with pytest.raises(ValueError):
            mgr.seed_path(bad_id, 0)


# ---------------------------------------------------------------------------
# 5. run_all.py: end-to-end smoke, resume, filter, fail-fast, raw guard
# ---------------------------------------------------------------------------


def test_run_all_smoke_refuses_default_raw_dir() -> None:
    with pytest.raises(ValueError, match="Refusing"):
        run_all.run_experiments(
            mode="smoke",
            seeds=[0, 1],
            out_dir=run_all.DEFAULT_OUT_DIR,
        )
    with pytest.raises(ValueError, match="Refusing"):
        run_all.run_experiments(
            mode="smoke",
            seeds=[0, 1],
            out_dir=run_all.DEFAULT_OUT_DIR / "subdir",
        )


def test_run_all_smoke_end_to_end_and_resume() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "smoke_out"
        # First run via standalone CLI subprocess to validate script entrypoint.
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "experiments" / "run_all.py"),
                "--mode",
                "smoke",
                "--seeds",
                "0,1,2,3,4",
                "--out-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

        summary_path = out_dir / "summary_smoke.json"
        csv_path = out_dir / "summary_smoke.csv"
        meta_path = out_dir / "run_metadata.json"
        manifest_path = out_dir / "manifest.json"
        for p in (summary_path, csv_path, meta_path, manifest_path):
            assert p.is_file()

        summary = stats_utils.load_json_strict(summary_path)
        assert summary["synthetic_only"] is True
        assert summary["ddof"] == 1
        assert summary["total_planned"] == 10
        assert summary["executed_count"] == 10
        assert summary["resumed_count"] == 0
        assert summary["failed_count"] == 0
        assert summary["manifest_verification"]["ok"] is True
        assert len(summary["paired_comparisons"]) == 3
        for comp in summary["paired_comparisons"]:
            assert comp["permutation_method"] == "exact"
            assert 0.0 <= comp["p_perm"] <= comp["p_perm_holm"] <= 1.0

        # Check CSV contents and zero NaN/Inf tokens.
        csv_text = csv_path.read_text(encoding="utf-8")
        assert "nan" not in csv_text.lower()
        assert "inf" not in csv_text.lower()
        rows = list(csv.DictReader(csv_text.splitlines()))
        assert len(rows) == 6
        assert all(r["is_synthetic"] == "true" for r in rows)

        # Check run_metadata completeness and artifact hashes.
        meta = stats_utils.load_json_strict(meta_path)
        assert meta["seeds"] == [0, 1, 2, 3, 4]
        assert meta["artifacts"]["summary_smoke.json"] == stats_utils.sha256_file(summary_path)
        assert meta["artifacts"]["summary_smoke.csv"] == stats_utils.sha256_file(csv_path)
        assert meta["artifacts"]["manifest.json"] == stats_utils.sha256_file(manifest_path)

        # Record mtimes of all seed files before --resume.
        seed_files = sorted((out_dir / "seeds").rglob("*.json"))
        assert len(seed_files) == 10
        mtimes_before = {p: p.stat().st_mtime_ns for p in seed_files}

        # Second run with --resume must skip all 10 seeds untouched.
        code2, summary2 = run_all.run_experiments(
            mode="smoke",
            seeds=[0, 1, 2, 3, 4],
            out_dir=out_dir,
            resume=True,
        )
        assert code2 == 0
        assert summary2["executed_count"] == 0
        assert summary2["resumed_count"] == 10
        assert {p: p.stat().st_mtime_ns for p in seed_files} == mtimes_before

        # Delete exactly one seed file -> --resume re-executes ONLY that 1 seed.
        victim = out_dir / "seeds" / "smoke_synthetic_method" / "seed_2.json"
        victim.unlink()
        code3, summary3 = run_all.run_experiments(
            mode="smoke",
            seeds=[0, 1, 2, 3, 4],
            out_dir=out_dir,
            resume=True,
        )
        assert code3 == 0
        assert summary3["executed_count"] == 1
        assert summary3["resumed_count"] == 9
        assert summary3["manifest_verification"]["ok"] is True


def test_run_all_filter_and_fail_fast(tmp_path: Path) -> None:
    calls: List[int] = []

    def flaky_fn(seed: int, config: dict, work_dir: Path) -> dict:
        calls.append(seed)
        if seed == 1:
            raise RuntimeError("boom on seed 1")
        return {"metrics": {"loss": 1.0 + 0.1 * seed}}

    reg = {
        "custom_ok": run_all.ExperimentSpec(
            exp_id="custom_ok",
            modes=("pilot",),
            fn=lambda sd, cfg, wd: {"metrics": {"loss": 2.0 + 0.1 * sd}},
            primary_metrics=("loss",),
        ),
        "custom_flaky": run_all.ExperimentSpec(
            exp_id="custom_flaky",
            modes=("pilot",),
            fn=flaky_fn,
            primary_metrics=("loss",),
        ),
    }

    # Filter selects only custom_ok.
    code, summ = run_all.run_experiments(
        mode="pilot",
        seeds=[0, 1],
        out_dir=tmp_path / "filt",
        filter_regex="^custom_ok$",
        registry=reg,
    )
    assert code == 0
    assert list(summ["experiments"].keys()) == ["custom_ok"]

    # Without fail-fast: runs all seeds of custom_flaky (0, 1, 2), records 1 failure.
    calls.clear()
    code_cont, summ_cont = run_all.run_experiments(
        mode="pilot",
        seeds=[0, 1, 2],
        out_dir=tmp_path / "cont",
        filter_regex="flaky",
        fail_fast=False,
        registry=reg,
    )
    assert code_cont == 1
    assert calls == [0, 1, 2]
    assert summ_cont["failed_count"] == 1
    assert summ_cont["executed_count"] == 2

    # With fail-fast: aborts on seed 1 without running seed 2.
    calls.clear()
    code_ff, summ_ff = run_all.run_experiments(
        mode="pilot",
        seeds=[0, 1, 2],
        out_dir=tmp_path / "ff",
        filter_regex="flaky",
        fail_fast=True,
        registry=reg,
    )
    assert code_ff == 1
    assert calls == [0, 1]
    assert summ_ff["failed_count"] == 1
