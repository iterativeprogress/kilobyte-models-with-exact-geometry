"""Scaffold verification suite for bare-metal Metriplectic Clifford v2 kernels.

Tests:
  1. Clean compilation of cl30_v2_avx512.c via Makefile (-Wall -Wextra -Werror).
  2. ELF / Mach-O audit via elf_audit.py on both .o (0 writable bytes) and shared lib.
  3. Exact numerical parity (< 1e-5) and norm conservation (< 1e-5) across K = 1, 4, 16, 64.
  4. Fast smoke bench_sweep.py on B = [1, 16, 256] with strict no-NaN JSON + CSV output.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "src" / "kernels"

if str(KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(KERNELS_DIR))

from bench_sweep import run_sweep, write_csv  # noqa: E402
from elf_audit import audit_binary  # noqa: E402
from parity_harness import PARAMS_BYTES, run_parity_suite  # noqa: E402


def _reject_non_standard_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant disallowed: {token}")


def _cpu_lib_path() -> Path:
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    return KERNELS_DIR / f"libcl30_v2{ext}"


class TestKernelsScaffold(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            ["make", "-C", str(KERNELS_DIR), "clean", "cpu_shared", "cpu_obj"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Kernel build failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        cls.cpu_lib = _cpu_lib_path()
        cls.cpu_obj = KERNELS_DIR / "cl30_v2_avx512.o"

    def test_01_artifacts_exist(self) -> None:
        self.assertTrue(self.cpu_lib.is_file(), f"Missing {self.cpu_lib}")
        self.assertTrue(self.cpu_obj.is_file(), f"Missing {self.cpu_obj}")

    def test_02_elf_macho_audit_object_and_shared(self) -> None:
        obj_report = audit_binary(self.cpu_obj, expected_weights_bytes=PARAMS_BYTES, max_writable_bytes=0)
        json.loads(json.dumps(obj_report, allow_nan=False), parse_constant=_reject_non_standard_json_constant)
        self.assertEqual(obj_report["status"], "PASS", f"Object audit failed: {obj_report}")
        self.assertEqual(obj_report["weights_section_bytes"], PARAMS_BYTES)
        self.assertTrue(obj_report["weights_section_readonly"])
        self.assertEqual(obj_report["writable_data_bss_total_bytes"], 0)
        self.assertEqual(obj_report["forbidden_alloc_undef_hits"], [])
        self.assertEqual(obj_report["forbidden_alloc_disasm_hits"], [])
        self.assertEqual(obj_report["simd_stats"]["rational_hot_sqrt_insns"], 0)
        self.assertGreater(obj_report["simd_stats"]["hot_kernel_insn_lines"], 0)

        lib_report = audit_binary(self.cpu_lib, expected_weights_bytes=PARAMS_BYTES, max_writable_bytes=256)
        json.loads(json.dumps(lib_report, allow_nan=False), parse_constant=_reject_non_standard_json_constant)
        self.assertEqual(lib_report["status"], "PASS", f"Shared lib audit failed: {lib_report}")
        self.assertEqual(lib_report["weights_section_bytes"], PARAMS_BYTES)
        self.assertTrue(lib_report["weights_section_readonly"])
        self.assertLessEqual(lib_report["writable_data_bss_total_bytes"], 256)
        self.assertEqual(lib_report["forbidden_alloc_undef_hits"], [])
        self.assertEqual(lib_report["forbidden_alloc_disasm_hits"], [])
        self.assertEqual(lib_report["simd_stats"]["rational_hot_sqrt_insns"], 0)

    def test_03_parity_and_norm_conservation(self) -> None:
        cert = run_parity_suite(
            cpu_lib_path=self.cpu_lib,
            cuda_lib_path=None,
            k_values=(1, 4, 16, 64),
            tol_err=1e-5,
            tol_norm_drift=1e-5,
            seed=2026,
        )
        json.loads(json.dumps(cert, allow_nan=False), parse_constant=_reject_non_standard_json_constant)
        self.assertEqual(cert["status"], "PASS", f"Parity failed: {cert['failures']} {cert['summary_errors']}")
        self.assertLess(cert["summary_errors"]["degroote8_vs_hamilton"], 1e-5)
        self.assertLess(cert["summary_errors"]["cpu_c_vs_numpy_fp32"], 1e-5)
        self.assertLess(cert["summary_errors"]["cpu_c_vs_numpy_fp64"], 1e-5)
        self.assertLess(cert["summary_errors"]["max_rel_norm_drift_all"], 1e-5)
        self.assertLess(cert["summary_errors"]["max_rel_scalar_component_drift"], 1e-5)

    def test_04_bench_sweep_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_json = tmp_path / "bench_smoke.json"
            out_csv = tmp_path / "bench_smoke.csv"
            res = run_sweep(
                cpu_lib_path=self.cpu_lib,
                cuda_lib_path=None,
                batch_sizes=[1, 16, 256],
                K=4,
                target_time_s=0.02,
                warmup_iters=4,
                min_samples=8,
                max_samples=50,
                seed=2026,
            )
            encoded = json.dumps(res, indent=2, allow_nan=False)
            out_json.write_text(encoded + "\n", encoding="utf-8")
            write_csv(res["measurements"], out_csv)

            parsed = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject_non_standard_json_constant)
            self.assertIn("c_cpu_1t", parsed["backends_run"])
            self.assertGreaterEqual(len(parsed["measurements"]), 3)
            for row in parsed["measurements"]:
                for key in ("median_us", "p95_us", "p99_us", "mean_us", "std_us", "samples_per_s"):
                    self.assertTrue(math.isfinite(row[key]), f"Non-finite {key} in {row}")
                self.assertGreater(row["median_us"], 0.0)
                self.assertGreaterEqual(row["std_us"], 0.0)
                self.assertGreater(row["samples_per_s"], 0.0)

            with out_csv.open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), len(parsed["measurements"]))

    def test_05_elf_audit_custom_section_cli(self) -> None:
        is_macos = platform.system() == "Darwin"
        custom_sec = "__TEXT,__rodata_v2" if is_macos else ".rodata.weights_v2"
        default_sec = "__TEXT,__rodata_clv2" if is_macos else ".rodata.cl_v2_weights"

        # Default section via --section CLI succeeds on compiled object
        proc_ok = subprocess.run(
            [
                sys.executable,
                str(KERNELS_DIR / "elf_audit.py"),
                "--binary",
                str(self.cpu_obj),
                "--expected-weights-bytes",
                str(PARAMS_BYTES),
                "--max-writable-bytes",
                "0",
                "--section",
                default_sec,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr or proc_ok.stdout)
        rep_ok = json.loads(proc_ok.stdout, parse_constant=_reject_non_standard_json_constant)
        self.assertEqual(rep_ok["status"], "PASS")
        self.assertEqual(rep_ok["weights_section_name"], default_sec)

        # Absent section fails closed cleanly
        proc_miss = subprocess.run(
            [
                sys.executable,
                str(KERNELS_DIR / "elf_audit.py"),
                "--binary",
                str(self.cpu_obj),
                "--expected-weights-bytes",
                "512",
                "--max-writable-bytes",
                "0",
                "--section",
                ".rodata.weights_v2",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_miss.returncode, 1)
        rep_miss = json.loads(proc_miss.stdout, parse_constant=_reject_non_standard_json_constant)
        self.assertEqual(rep_miss["status"], "FAIL")
        self.assertIn("weights_section_found", rep_miss["failures"])

        # Custom .rodata.weights_v2 / __TEXT,__rodata_v2 C fixture compiles & passes audit
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_c = tmp_path / "weights_v2_fixture.c"
            obj_o = tmp_path / "weights_v2_fixture.o"
            src_c.write_text(
                '#if defined(__APPLE__)\n'
                '__attribute__((section("__TEXT,__rodata_v2"), aligned(64)))\n'
                '#else\n'
                '__attribute__((section(".rodata.weights_v2"), aligned(64)))\n'
                '#endif\n'
                'const float weights_v2[128] = {1.0f};\n'
                'float cl30_v2_dummy(int i) { return weights_v2[i & 127]; }\n',
                encoding="utf-8",
            )
            cc = "clang" if is_macos else "gcc"
            comp = subprocess.run(
                [cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", str(src_c), "-o", str(obj_o)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            proc_custom = subprocess.run(
                [
                    sys.executable,
                    str(KERNELS_DIR / "elf_audit.py"),
                    "--binary",
                    str(obj_o),
                    "--expected-weights-bytes",
                    "512",
                    "--max-writable-bytes",
                    "0",
                    "--section",
                    custom_sec,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_custom.returncode, 0, proc_custom.stderr or proc_custom.stdout)
            rep_custom = json.loads(proc_custom.stdout, parse_constant=_reject_non_standard_json_constant)
            self.assertEqual(rep_custom["status"], "PASS")
            self.assertEqual(rep_custom["weights_section_bytes"], 512)
            self.assertEqual(rep_custom["weights_section_name"], custom_sec)
            self.assertTrue(rep_custom["weights_section_readonly"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
