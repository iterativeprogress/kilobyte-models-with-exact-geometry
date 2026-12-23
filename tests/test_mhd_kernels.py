"""Verification suite for 3D MHD bare-metal C11/AVX-512 & Hopper sm_90 CUDA kernels."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "src" / "kernels"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kernels import mhd_parity_bench as mpb  # noqa: E402


@pytest.fixture(scope="module")
def built_mhd_lib():
    res = subprocess.run(
        ["make", "-C", str(KERNELS_DIR), "mhd_cpu_shared", "mhd_cpu_obj"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"MHD kernel build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "warning:" not in res.stderr.lower(), f"Unexpected compiler warning:\n{res.stderr}"
    return mpb.load_mhd_cpu_lib()


def test_mhd_tier_sizes_exact_zero_residual(built_mhd_lib) -> None:
    got = tuple(int(built_mhd_lib.mhd_cl30_tier_bytes(t)) for t in range(6))
    assert got == (512, 3984, 32172, 64792, 129188, 249176)
    assert int(built_mhd_lib.mhd_cl30_tier_bytes(6)) == -1


def test_mhd_elf_macho_audit_rodata_and_zero_alloc(built_mhd_lib) -> None:
    res = subprocess.run(
        ["make", "-C", str(KERNELS_DIR), "mhd_elf_check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"mhd_elf_check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert '"status": "PASS"' in res.stdout
    assert '"weights_section_bytes": 4496' in res.stdout
    assert '"weights_section_readonly": true' in res.stdout
    assert '"writable_data_bss_total_bytes": 0' in res.stdout
    assert '"forbidden_alloc_undef_hits": []' in res.stdout
    assert '"forbidden_alloc_disasm_hits": []' in res.stdout
    assert '"rational_hot_sqrt_insns": 0' in res.stdout


def test_mhd_gate0_bitwise_and_nyquist_zeros(built_mhd_lib) -> None:
    g0 = mpb.run_mhd_gate0(built_mhd_lib)
    assert g0["status"] == "PASS", json.dumps(g0, indent=2)
    assert g0["wrap_mismatches"] == 0
    assert g0["xi_norm_f32_bit_mismatches"] == 0
    assert g0["coulomb_nyquist_nonzero_hits"] == 0
    assert g0["pytorch_coulomb_nyquist_max_abs"] == 0.0
    assert g0["z_zero_ok"] is True
    assert g0["s1_zero_ok"] is True


def test_mhd_5tier_parity_overflow_boost_and_conservation(built_mhd_lib) -> None:
    parity = mpb.run_mhd_parity_suite(built_mhd_lib, cuda_lib=None, seed=2026, tol_f32=1e-5)
    assert parity["status"] == "PASS", json.dumps(parity, indent=2, allow_nan=False)
    assert parity["single_point"]["mhd_512b_1t_max_abs_err"] < 1e-5
    assert parity["single_point"]["mhd_512b_mt_max_abs_err"] < 1e-5
    assert parity["single_point"]["mhd_4k_1t_max_abs_err"] < 1e-5
    assert parity["single_point"]["mhd_4k_mt_max_abs_err"] < 1e-5
    assert parity["variant_c_cayley_rodrigues"]["all_finite"] is True
    assert parity["variant_c_cayley_rodrigues"]["max_abs_err"] < 1e-5
    assert parity["variant_c_cayley_rodrigues"]["max_rel_norm_drift"] < 1e-5
    assert parity["germano_boost_U1e3_B1e3"]["q2_min"] >= 0.0
    assert parity["s2a_s3_from_phaseA"]["quiet_nu_1e5"]["diss_rel_err"] < 1e-5
    assert parity["s2a_s3_from_phaseA"]["r0_dt_ratio_big_over_small"] > 1000.0
    assert parity["rollout_100step_fp32"]["max_rel_E_total_drift"] < 1e-6
    assert parity["rollout_100step_fp32"]["max_div_fd_inc"] < 1e-6
    assert parity["pin3_parity_4k_max_abs_err"] < 1e-5
    assert parity["lambda_max_ratio_32_over_16_err"] < 1e-6


def test_mhd_cuda_sm90_static_audit() -> None:
    res = mpb.audit_cuda_sm90_source()
    assert res["status"] == "PASS", json.dumps(res, indent=2)
    assert res["delimiters_balanced"] is True
    assert res["forbidden_alloc_hits"] == []
    assert res["varc_forbidden_math_hits"] == []
    assert res["weights_512b_match"] is True
    assert res["weights_4k_match"] is True
    assert res["has_step_from_phaseA"] is True
    assert res["has_tier_512b_guard"] is True


def test_mhd_smoke_bench_json_and_csv(built_mhd_lib, tmp_path: Path) -> None:
    bench_json = tmp_path / "mhd_bench.json"
    bench_csv = tmp_path / "mhd_bench.csv"
    parity_json = tmp_path / "parity_cert_v2.json"
    rc = mpb.main([
        "--batches", "1,16,256",
        "--grids", "16",
        "--warmup", "2",
        "--iters", "5",
        "--parity-json", str(parity_json),
        "--bench-json", str(bench_json),
        "--bench-csv", str(bench_csv),
    ])
    assert rc == 0
    cert = json.loads(parity_json.read_text(encoding="utf-8"))
    bench = json.loads(bench_json.read_text(encoding="utf-8"))
    assert cert["status"] == "PASS"
    expected_sp = 12 if bench.get("cuda_available") else 9  # 3 batches x (3 CPU + optional cuda_sm90)
    assert len(bench["single_point"]) == expected_sp
    assert len(bench["full_grid_closure_only"]) == 3
    for row in bench["single_point"] + bench["full_grid_closure_only"]:
        assert np.isfinite(row["median_us"]) and row["median_us"] > 0.0
    with bench_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == expected_sp + 3
