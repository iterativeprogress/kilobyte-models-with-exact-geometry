"""Unit tests for Phase 1 domain-agnostic src.data scaffolding."""

from __future__ import annotations

import array
import dataclasses
import enum
import hashlib
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from src.data import (
    UINT32_MAX,
    DataLeakageError,
    DisjointSplitManifest,
    ExactGroundTruthSimulator,
    ExactVerifier,
    HarmonicRotorReferenceSimulator,
    RegimeSpec,
    VerificationCertificate,
    VerificationCheck,
    assert_zero_leakage,
    check_exact_error_bounds,
    check_finite_no_nan,
    check_invariant_conservation,
    check_monotonic_lyapunov,
    check_norm_conservation,
    compute_convergence_orders,
    derive_seed_sequence,
    derive_split_seed,
    fingerprint_sample,
    set_global_seed,
)

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None


class _SampleColor(enum.Enum):
    RED = "red"
    BLUE = "blue"


@dataclasses.dataclass
class _DummyRecord:
    alpha: float
    tag: str
    values: tuple[int, ...]


class _RotorTestVerifier(ExactVerifier):
    def verify(
        self,
        prediction: Any,
        reference: Any,
        *,
        subject_id: str = "sample",
        **kwargs: Any,
    ) -> VerificationCertificate:
        checks = [
            self.check_finite_no_nan(prediction["trajectory"], name="traj_finite"),
            self.check_norm_conservation(prediction["norms"], target=1.0, tol=1e-12),
            self.check_invariant_conservation(prediction["invariants"], tol=1e-12),
            self.check_exact_error_bounds(
                prediction["trajectory"],
                reference["trajectory"],
                metrics={"mse": 1e-24, "mae": 1e-12, "rel_l2": 1e-12, "max_abs": 1e-12},
            ),
        ]
        return self.build_certificate(checks, subject_id=subject_id, metadata={"test_only": True})


class TestSeeding(unittest.TestCase):
    def test_set_global_seed_reproducible(self) -> None:
        old_env = os.environ.get("PYTHONHASHSEED")
        try:
            s1 = set_global_seed(12345)
            seq1 = [random.random() for _ in range(8)]
            np1 = np.random.random(5).tolist() if np is not None else None

            s2 = set_global_seed(12345)
            seq2 = [random.random() for _ in range(8)]
            np2 = np.random.random(5).tolist() if np is not None else None

            self.assertEqual(seq1, seq2)
            self.assertEqual(os.environ.get("PYTHONHASHSEED"), "12345")
            self.assertTrue(s1["python_random"])
            self.assertEqual(s1["seed"], s2["seed"])
            if np is not None:
                self.assertTrue(s1["numpy"])
                self.assertEqual(np1, np2)
        finally:
            if old_env is None:
                os.environ.pop("PYTHONHASHSEED", None)
            else:
                os.environ["PYTHONHASHSEED"] = old_env

    def test_set_global_seed_validation(self) -> None:
        for bad in (-1, UINT32_MAX + 1):
            with self.assertRaises(ValueError):
                set_global_seed(bad)
        for bad_type in (True, False, 1.5, "42"):
            with self.assertRaises(TypeError):
                set_global_seed(bad_type)  # type: ignore[arg-type]

    def test_derive_split_seed_independence_and_framing(self) -> None:
        master = 2026
        names = ["train", "val", "id_test", "ood_test_a", "ood_test_b"]
        seeds_forward = [derive_split_seed(master, n, 0) for n in names]
        seeds_reverse = [derive_split_seed(master, n, 0) for n in reversed(names)]
        self.assertEqual(seeds_forward, list(reversed(seeds_reverse)))
        self.assertEqual(len(set(seeds_forward)), len(names))
        for s in seeds_forward:
            self.assertIsInstance(s, int)
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(s, UINT32_MAX)

        # Length-prefixed framing prevents boundary collisions.
        self.assertNotEqual(
            derive_split_seed(master, "a:1", 2),
            derive_split_seed(master, "a", 12),
        )
        self.assertNotEqual(
            derive_split_seed(master, "train", 0),
            derive_split_seed(master + 1, "train", 0),
        )
        self.assertNotEqual(
            derive_split_seed(master, "train", 0),
            derive_split_seed(master, "train", 1),
        )

        seq = derive_seed_sequence(master, "train", 10)
        self.assertEqual(len(seq), 10)
        self.assertEqual(len(set(seq)), 10)
        self.assertEqual(seq[3], derive_split_seed(master, "train", 3))


class TestSplitsAndFingerprinting(unittest.TestCase):
    def test_fingerprint_canonicalization_stdlib(self) -> None:
        fp_a = fingerprint_sample({"b": [1, 2.0], "a": "x"})
        fp_b = fingerprint_sample({"a": "x", "b": [1, 2.0]})
        self.assertEqual(fp_a, fp_b)
        self.assertEqual(len(fp_a), 64)

        # -0.0 and +0.0 normalize identically.
        self.assertEqual(fingerprint_sample(0.0), fingerprint_sample(-0.0))
        self.assertEqual(fingerprint_sample([0.0, {"z": -0.0}]), fingerprint_sample([-0.0, {"z": 0.0}]))

        # NaN canonicalizes without throwing.
        self.assertEqual(fingerprint_sample(float("nan")), fingerprint_sample(float("nan")))
        self.assertNotEqual(fingerprint_sample(float("inf")), fingerprint_sample(float("-inf")))

        # Type and structural boundary safety.
        self.assertNotEqual(fingerprint_sample(True), fingerprint_sample(1))
        self.assertNotEqual(fingerprint_sample([1, 2]), fingerprint_sample((1, 2)))
        self.assertNotEqual(fingerprint_sample(["ab", "c"]), fingerprint_sample(["a", "bc"]))
        self.assertNotEqual(fingerprint_sample(1), fingerprint_sample(1.0))

        # Mixed-type dict keys, sets, array.array, dataclass, Enum, Path.
        self.assertEqual(
            fingerprint_sample({1: "one", "1": "str_one"}),
            fingerprint_sample({"1": "str_one", 1: "one"}),
        )
        self.assertEqual(fingerprint_sample({1, 2, 3}), fingerprint_sample({3, 1, 2}))
        self.assertEqual(
            fingerprint_sample(array.array("d", [0.0, 1.5])),
            fingerprint_sample(array.array("d", [-0.0, 1.5])),
        )
        self.assertEqual(
            fingerprint_sample(_DummyRecord(1.25, "ok", (1, 2))),
            fingerprint_sample(_DummyRecord(1.25, "ok", (1, 2))),
        )
        self.assertNotEqual(fingerprint_sample(_SampleColor.RED), fingerprint_sample(_SampleColor.BLUE))
        self.assertEqual(fingerprint_sample(Path("a/b/c")), fingerprint_sample(Path("a/b/c")))

        # Unsupported arbitrary objects must raise rather than hash memory addresses.
        class _Opaque:
            pass

        with self.assertRaises(TypeError):
            fingerprint_sample(_Opaque())

    @unittest.skipIf(np is None, "numpy not installed")
    def test_fingerprint_numpy_normalization(self) -> None:
        a = np.array([[0.0, 1.5], [2.5, 3.5]], dtype="<f8")
        b = np.asfortranarray(np.array([[-0.0, 1.5], [2.5, 3.5]], dtype=">f8"))
        self.assertEqual(fingerprint_sample(a), fingerprint_sample(b))
        self.assertNotEqual(fingerprint_sample(a), fingerprint_sample(a.astype("<f4")))
        self.assertEqual(fingerprint_sample(np.float64(2.5)), fingerprint_sample(2.5))
        self.assertEqual(fingerprint_sample(np.int64(7)), fingerprint_sample(7))

        nan_arr_1 = np.array([np.nan, 1.0], dtype=np.float64)
        nan_arr_2 = np.array([float("nan"), 1.0], dtype=np.float64)
        self.assertEqual(fingerprint_sample(nan_arr_1), fingerprint_sample(nan_arr_2))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_fingerprint_torch_normalization(self) -> None:
        t1 = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64, requires_grad=True)
        t2 = torch.tensor([[-0.0, 1.0], [2.0, 3.0]], dtype=torch.float64).t().t()
        self.assertEqual(fingerprint_sample(t1), fingerprint_sample(t2))

    def _build_clean_manifest(self) -> DisjointSplitManifest:
        id_regime = RegimeSpec(
            name="id_base",
            split_kind="id",
            parameters={"omega_range": [0.5, 2.0], "horizon": 1.0},
        )
        ood_fast = RegimeSpec(
            name="ood_high_omega",
            split_kind="ood",
            parameters={"omega_range": [3.0, 6.0], "horizon": 1.0},
            ood_axes=["omega_range"],
        )
        ood_long = RegimeSpec(
            name="ood_long_horizon",
            split_kind="ood",
            parameters={"omega_range": [0.5, 2.0], "horizon": 4.0},
            ood_axes=["horizon"],
        )

        manifest = DisjointSplitManifest("test_manifest", master_seed=99)
        manifest.add_split("train", [{"x": i, "s": "tr"} for i in range(6)], derive_split_seed(99, "train"), id_regime)
        manifest.add_split("val", [{"x": i, "s": "va"} for i in range(3)], derive_split_seed(99, "val"), id_regime)
        manifest.add_split("id_test", [{"x": i, "s": "id"} for i in range(3)], derive_split_seed(99, "id_test"), id_regime)
        manifest.add_split("ood_fast", [{"x": i, "s": "of"} for i in range(3)], derive_split_seed(99, "ood_fast"), ood_fast)
        manifest.add_split("ood_long", [{"x": i, "s": "ol"} for i in range(3)], derive_split_seed(99, "ood_long"), ood_long)
        return manifest

    def test_manifest_clean_and_roundtrip_certificate(self) -> None:
        manifest = self._build_clean_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            cert_path = Path(tmp) / "leakage_cert.json"
            manifest_path = Path(tmp) / "manifest.json"
            cert = assert_zero_leakage(
                manifest,
                require_standard_splits=True,
                certificate_path=cert_path,
            )
            self.assertEqual(cert["status"], "PASS")
            self.assertTrue(cert["zero_leakage_verified"])
            self.assertEqual(cert["split_count"], 5)
            self.assertEqual(cert["total_samples"], 18)
            self.assertEqual(len(cert["pairwise_checks"]), 10)  # C(5, 2)
            self.assertEqual(len(cert["ood_regime_checks"]), 6)  # 3 ID x 2 OOD

            raw_bytes = cert_path.read_bytes()
            self.assertEqual(hashlib.sha256(raw_bytes).hexdigest(), cert["certificate_file_sha256"])
            loaded_cert = json.loads(raw_bytes.decode("utf-8"))
            self.assertTrue(loaded_cert["zero_leakage_verified"])

            # Save/load manifest round-trip.
            manifest.save_json(manifest_path)
            reloaded = DisjointSplitManifest.load_json(manifest_path)
            cert2 = assert_zero_leakage(reloaded, require_standard_splits=True)
            self.assertEqual(cert2["total_samples"], 18)

    def test_injected_single_sample_leak_raises(self) -> None:
        id_regime = {"omega_range": [0.5, 2.0]}
        leaked = {"x": [1.0, 2.0], "y": -0.0}
        leaked_copy = {"y": 0.0, "x": [1.0, 2.0]}  # normalized identical!

        m1 = DisjointSplitManifest("leak_id", master_seed=7)
        m1.add_split("train", [{"x": [0.0, 0.0]}, leaked], derive_split_seed(7, "train"), id_regime)
        m1.add_split("id_test", [{"x": [9.0, 9.0]}, leaked_copy], derive_split_seed(7, "id_test"), id_regime)
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m1)

        m2 = DisjointSplitManifest("leak_ood", master_seed=7)
        m2.add_split("train", [leaked], derive_split_seed(7, "train"), id_regime)
        m2.add_split("ood_shift", [{"x": [5.0, 5.0]}, leaked], derive_split_seed(7, "ood_shift"), {"omega_range": [4.0, 5.0]})
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m2)

    def test_intra_split_duplicate_and_ood_separation_checks(self) -> None:
        id_regime = {"omega_range": [0.5, 2.0], "horizon": 1.0}
        m_dup = DisjointSplitManifest("dup", master_seed=1)
        m_dup.add_split("train", [{"a": 1}, {"a": 1}], derive_split_seed(1, "train"), id_regime)
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m_dup)
        cert_ok = assert_zero_leakage(m_dup, check_intra_split_duplicates=False)
        self.assertTrue(cert_ok["zero_leakage_verified"])

        # Identical OOD regime rejected.
        m_same = DisjointSplitManifest("same_regime", master_seed=1)
        m_same.add_split("train", [{"a": 1}], derive_split_seed(1, "train"), id_regime)
        m_same.add_split("ood_fake", [{"a": 2}], derive_split_seed(1, "ood_fake"), dict(id_regime))
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m_same)

        # Overlapping OOD range rejected (both implicit and explicit ood_axes).
        m_ov = DisjointSplitManifest("overlap_range", master_seed=1)
        m_ov.add_split("train", [{"a": 1}], derive_split_seed(1, "train"), id_regime)
        m_ov.add_split("ood_ov", [{"a": 2}], derive_split_seed(1, "ood_ov"), {"omega_range": [1.5, 4.0], "horizon": 1.0})
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m_ov)

        m_ov_axes = DisjointSplitManifest("overlap_axes", master_seed=1)
        m_ov_axes.add_split("train", [{"a": 1}], derive_split_seed(1, "train"), id_regime)
        m_ov_axes.add_split(
            "ood_ov",
            [{"a": 2}],
            derive_split_seed(1, "ood_ov"),
            RegimeSpec("ood_ov", "ood", {"omega_range": [1.5, 4.0], "horizon": 1.0}, ood_axes=["omega_range"]),
        )
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m_ov_axes)

        # Empty OOD regime rejected.
        m_empty_ood = DisjointSplitManifest("empty_ood_regime", master_seed=1)
        m_empty_ood.add_split("train", [{"a": 1}], derive_split_seed(1, "train"), id_regime)
        m_empty_ood.add_split("ood_bare", [{"a": 2}], derive_split_seed(1, "ood_bare"), {})
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m_empty_ood)

    def test_manifest_tampered_size_raises(self) -> None:
        m = DisjointSplitManifest("tampered", master_seed=1)
        rec = m.add_split("train", [{"a": 1}], derive_split_seed(1, "train"), {"x": 1})
        rec.size = 99
        with self.assertRaises(DataLeakageError):
            assert_zero_leakage(m)


class TestHarmonicRotorSimulator(unittest.TestCase):
    def test_test_only_marker_and_conservation(self) -> None:
        sim = HarmonicRotorReferenceSimulator()
        self.assertIsInstance(sim, ExactGroundTruthSimulator)
        self.assertTrue(sim.TEST_ONLY)

        regime = {"omega_range": [1.0, 3.0], "horizon": 2.5, "n_steps": 50}
        s1 = sim.generate_sample(seed=42, regime=regime)
        s2 = sim.generate_sample(seed=42, regime=regime)
        self.assertEqual(s1, s2)
        self.assertTrue(s1["test_only"])
        self.assertEqual(s1["dtype"], "float64")
        self.assertEqual(len(s1["trajectory"]), 51)

        # Exact Rodrigues float64 conservation checks.
        norm_chk = check_norm_conservation(s1["norms"], target=1.0, tol=1e-13)
        inv_chk = check_invariant_conservation(s1["invariants"], tol=1e-13)
        self.assertTrue(norm_chk.passed, norm_chk.to_json())
        self.assertTrue(inv_chk.passed, inv_chk.to_json())

    def test_step_convergence_rk4_fourth_order(self) -> None:
        sim = HarmonicRotorReferenceSimulator()
        sample = sim.generate_sample(seed=101, regime={"omega_range": [1.5, 2.5], "horizon": 2.0, "n_steps": 20})
        conv = sim.step_convergence_check(sample, dt_list=[0.2, 0.1, 0.05, 0.025])
        self.assertTrue(conv["converged"], conv)
        self.assertTrue(conv["monotone_decreasing"])
        self.assertGreaterEqual(conv["estimated_order"], 3.8)
        self.assertLessEqual(conv["estimated_order"], 4.2)
        self.assertLess(max(conv["max_norm_drifts"]), 1e-4)
        # Strict JSON serialization check.
        json.dumps(conv, allow_nan=False)

    def test_generate_split_disjoint_and_order_independent(self) -> None:
        sim = HarmonicRotorReferenceSimulator()
        id_regime = {"omega_range": [0.5, 2.0], "horizon": 1.0, "n_steps": 10}
        ood_regime = {"omega_range": [3.5, 5.0], "horizon": 1.0, "n_steps": 10}

        train_a = sim.generate_split(314, "train", 4, id_regime)
        val_a = sim.generate_split(314, "val", 3, id_regime)
        id_test_a = sim.generate_split(314, "id_test", 3, id_regime)
        ood_a = sim.generate_split(314, "ood_fast", 3, ood_regime)

        # Reverse generation order yields bit-identical samples.
        ood_b = sim.generate_split(314, "ood_fast", 3, ood_regime)
        train_b = sim.generate_split(314, "train", 4, id_regime)
        self.assertEqual(train_a, train_b)
        self.assertEqual(ood_a, ood_b)

        manifest = DisjointSplitManifest("rotor_test_only", master_seed=314)
        manifest.add_split("train", train_a, derive_split_seed(314, "train"), id_regime)
        manifest.add_split("val", val_a, derive_split_seed(314, "val"), id_regime)
        manifest.add_split("id_test", id_test_a, derive_split_seed(314, "id_test"), id_regime)
        manifest.add_split("ood_fast", ood_a, derive_split_seed(314, "ood_fast"), ood_regime)
        cert = assert_zero_leakage(manifest, require_standard_splits=True)
        self.assertTrue(cert["zero_leakage_verified"])

    def test_compute_convergence_orders_validation(self) -> None:
        with self.assertRaises(ValueError):
            compute_convergence_orders([0.1], [1e-4])
        with self.assertRaises(ValueError):
            compute_convergence_orders([0.1, 0.1], [1e-4, 1e-4])
        with self.assertRaises(ValueError):
            compute_convergence_orders([0.1, -0.05], [1e-4, 1e-5])


class TestVerifierBase(unittest.TestCase):
    def test_check_finite_no_nan_and_strict_json(self) -> None:
        ok = check_finite_no_nan([[1.0, -2.5], [0.0, 3.14]])
        self.assertTrue(ok.passed)
        self.assertEqual(ok.metric_value, 0.0)

        bad = check_finite_no_nan([1.0, float("nan"), float("inf"), float("-inf")])
        self.assertFalse(bad.passed)
        self.assertEqual(bad.details["nan_count"], 1)
        self.assertEqual(bad.details["pos_inf_count"], 1)
        self.assertEqual(bad.details["neg_inf_count"], 1)
        parsed = json.loads(bad.to_json())
        self.assertFalse(parsed["passed"])

        empty = check_finite_no_nan([])
        self.assertFalse(empty.passed)

    def test_check_norm_conservation(self) -> None:
        self.assertTrue(check_norm_conservation([1.0, 1.0 + 5e-7, 1.0 - 5e-7], target=1.0, tol=1e-6).passed)
        drift = check_norm_conservation([1.0, 1.002, 0.999], target=1.0, tol=1e-6)
        self.assertFalse(drift.passed)
        self.assertAlmostEqual(drift.metric_value or 0.0, 0.002, places=12)
        self.assertEqual(drift.details["worst_index"], 1)

        nan_chk = check_norm_conservation([1.0, float("nan")])
        self.assertFalse(nan_chk.passed)
        self.assertIsNone(nan_chk.metric_value)
        json.loads(nan_chk.to_json())  # strict allow_nan=False verified

    def test_check_monotonic_lyapunov(self) -> None:
        ok = check_monotonic_lyapunov([10.0, 8.0, 8.0 + 5e-8, 5.0, 1.0], tol=1e-7)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.details["violation_count"], 0)

        bad = check_monotonic_lyapunov([10.0, 8.0, 8.5, 4.0, 4.2], tol=1e-7)
        self.assertFalse(bad.passed)
        self.assertEqual(bad.details["violation_count"], 2)
        self.assertEqual(bad.details["violation_indices_sample"], [1, 3])
        self.assertAlmostEqual(bad.metric_value or 0.0, 0.5, places=12)

        self.assertTrue(check_monotonic_lyapunov([3.0]).passed)
        self.assertFalse(check_monotonic_lyapunov([]).passed)
        nan_chk = check_monotonic_lyapunov([2.0, float("nan"), 1.0])
        self.assertFalse(nan_chk.passed)
        json.loads(nan_chk.to_json())

    def test_check_invariant_conservation(self) -> None:
        ok = check_invariant_conservation([2.5, 2.5 + 1e-9, 2.5 - 1e-9], tol=1e-6)
        self.assertTrue(ok.passed)

        bad_ref = check_invariant_conservation([2.5, 2.5, 2.5], tol=1e-6, reference=2.0)
        self.assertFalse(bad_ref.passed)
        self.assertAlmostEqual(bad_ref.metric_value or 0.0, 0.5, places=12)

    def test_check_exact_error_bounds(self) -> None:
        pred = [1.0, 2.0, 3.0, 5.0]
        target = [1.0, 2.0, 3.0, 4.0]
        chk = check_exact_error_bounds(
            pred,
            target,
            metrics={"mse": 0.3, "mae": 0.3, "rel_l2": 0.2, "max_abs": 1.0, "exact_match_rate": 0.75},
        )
        self.assertTrue(chk.passed, chk.to_json())
        m = chk.details["metrics"]
        self.assertAlmostEqual(m["mse"], 0.25, places=12)
        self.assertAlmostEqual(m["mae"], 0.25, places=12)
        self.assertAlmostEqual(m["max_abs"], 1.0, places=12)
        self.assertAlmostEqual(m["rel_l2"], 1.0 / math.sqrt(30.0), places=12)
        self.assertAlmostEqual(m["exact_match_rate"], 0.75, places=12)

        fail_upper = check_exact_error_bounds(pred, target, metrics={"max_abs": 0.5})
        self.assertFalse(fail_upper.passed)
        fail_lower = check_exact_error_bounds(pred, target, metrics={"exact_match_rate": 0.9})
        self.assertFalse(fail_lower.passed)

        # Zero target edge cases never emit Inf.
        zero_exact = check_exact_error_bounds([0.0, 0.0], [0.0, 0.0], metrics={"rel_l2": 0.0})
        self.assertTrue(zero_exact.passed)
        zero_nonzero = check_exact_error_bounds([0.0, 1.0], [0.0, 0.0], metrics={"rel_l2": 0.1})
        self.assertFalse(zero_nonzero.passed)
        self.assertIsNone(zero_nonzero.details["metrics"]["rel_l2"])
        json.loads(zero_nonzero.to_json())

        # NaN fails cleanly with strict JSON.
        nan_err = check_exact_error_bounds([1.0, float("nan")], [1.0, 2.0], metrics={"mse": 1.0})
        self.assertFalse(nan_err.passed)
        json.loads(nan_err.to_json())

        # Shape mismatch and unknown metric raise ValueError.
        with self.assertRaises(ValueError):
            check_exact_error_bounds([[1.0, 2.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            check_exact_error_bounds([1.0], [1.0], metrics={"bogus_metric": 1.0})

    def test_exact_verifier_certificate_signing_and_tamper(self) -> None:
        sim = HarmonicRotorReferenceSimulator()
        sample = sim.generate_sample(seed=55, regime={"omega_range": [1.0, 2.0], "horizon": 1.0, "n_steps": 15})
        verifier = _RotorTestVerifier()
        cert = verifier.verify(sample, sample, subject_id="rotor_55")
        self.assertTrue(cert.passed, cert.to_json())
        self.assertTrue(cert.verify_integrity())

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cert.json"
            sha = cert.save_json(out)
            self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), sha)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(loaded["passed"])
            self.assertEqual(loaded["certificate_sha256"], cert.certificate_sha256)

        # Tampering invalidates certificate SHA-256.
        cert.passed = False
        self.assertFalse(cert.verify_integrity())

        # VerificationCheck rejects NaN/Inf directly.
        with self.assertRaises(ValueError):
            VerificationCheck(name="bad", passed=False, metric_value=float("nan"))


if __name__ == "__main__":
    unittest.main()
