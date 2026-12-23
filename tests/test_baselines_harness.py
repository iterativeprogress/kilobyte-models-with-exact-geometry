"""Unit tests for the domain-agnostic, zero-strawman SOTA baselines harness."""

from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import (  # noqa: E402
    BaseBaseline,
    BaselineRegistry,
    BaselineSpec,
    Citation,
    ContractViolationError,
    ExternalPackageSpec,
    FitReport,
    MatchedLoopedTransformer,
    MatchedStandardTransformer,
    MissingCitationError,
    MissingDependencyError,
    ModelBudgetReference,
    StrawmanViolationError,
    TORCH_AVAILABLE,
    TestSetLeakageError,
    TuningBudget,
    ValidationTuner,
    ZeroStrawmanValidator,
    apply_rope,
    assert_strict_json_finite,
    build_adamw_cosine_optimizer,
    build_looped_transformer_spec,
    build_standard_transformer_spec,
    count_parameters,
    count_params,
    derive_trial_seed,
    estimate_attention_flops,
    estimate_flops,
    estimate_linear_flops,
    estimate_transformer_flops,
    measure_latency_and_memory,
    profile_baseline,
)


def _valid_citation() -> Citation:
    return Citation(
        authors="Vaswani, A., Shazeer, N., Parmar, N.",
        title="Attention Is All You Need",
        venue="NeurIPS",
        year=2017,
        identifier="arXiv:1706.03762",
    )


def _valid_spec(
    name: str = "demo_transformer",
    *,
    family: str = "transformer",
    n_trials: int = 8,
    bounds: tuple[float, Optional[float]] = (0.5, 2.0),
    is_classical_exact: bool = False,
    citation: Any = None,
    reference_impl: str = "official_repo/model.py",
) -> BaselineSpec:
    return BaselineSpec(
        name=name,
        family=family,
        citation=_valid_citation() if citation is None else citation,
        reference_impl=reference_impl,
        param_budget_ratio_bounds=bounds,
        tuning_budget=TuningBudget(n_trials=n_trials, metric_name="val_loss", higher_is_better=False),
        is_classical_exact=is_classical_exact,
    )


def _valid_report(
    name: str = "demo_transformer",
    *,
    param_count: int = 1000,
    trainable_param_count: Optional[int] = None,
    flops_per_sample: Optional[int] = 50000,
    n_tuning_trials: int = 8,
    train_wall_clock_sec: float = 1.25,
    inference_latency_ms: float = 0.42,
    best_val_score: float = 0.123,
    selection_split: str = "val",
    selection_metric: str = "val_loss",
    tuning_certificate: Optional[Dict[str, Any]] = None,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> FitReport:
    tpc = param_count if trainable_param_count is None else trainable_param_count
    return FitReport(
        baseline_name=name,
        seed=0,
        train_wall_clock_sec=train_wall_clock_sec,
        inference_latency_ms=inference_latency_ms,
        param_count=param_count,
        trainable_param_count=tpc,
        flops_per_sample=flops_per_sample,
        best_val_score=best_val_score,
        n_tuning_trials=n_tuning_trials,
        selection_split=selection_split,
        selection_metric=selection_metric,
        tuning_certificate=tuning_certificate,
        extra_metrics={} if extra_metrics is None else extra_metrics,
    )


class _DummyBaseline(BaseBaseline):
    def __init__(self, n_params: int = 1000, scale: float = 2.0) -> None:
        self._n_params = n_params
        self.scale = scale
        self._fitted = False

    def fit(
        self,
        train_data: Any,
        val_data: Any,
        seed: int,
        budget: Optional[TuningBudget] = None,
    ) -> FitReport:
        del train_data, val_data
        self._fitted = True
        trials = budget.n_trials if budget is not None else self.spec.tuning_budget.n_trials
        return _valid_report(
            name=self.spec.name,
            param_count=self._n_params,
            flops_per_sample=1024,
            n_tuning_trials=trials,
            best_val_score=0.05 + 1e-4 * seed,
        )

    def predict(self, x: Any) -> Any:
        return [v * self.scale for v in x]

    def count_params(self) -> int:
        return self._n_params

    def estimate_flops(self, sample_input: Any) -> Optional[int]:
        return 2 * len(sample_input) * max(1, self._n_params)

    def state_dict_export(self) -> Dict[str, Any]:
        return {"n_params": self._n_params, "scale": self.scale, "fitted": self._fitted}


class TestZeroStrawmanContract(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = ZeroStrawmanValidator()
        self.ref = ModelBudgetReference(
            name="metriplectic_v2",
            param_count=1000,
            n_tuning_trials=8,
            tuning_wall_clock_sec=10.0,
            flops_per_sample=20000,
        )

    def test_valid_matched_and_larger_sota_pass(self) -> None:
        matched_res = self.validator.validate_comparison(
            _valid_spec(), _valid_report(param_count=1000), self.ref
        )
        self.assertTrue(matched_res.passed)
        self.assertAlmostEqual(matched_res.param_ratio or 0.0, 1.0)

        # Larger published SOTA baseline allowed when upper bound is None
        large_spec = _valid_spec("huge_sota", bounds=(0.5, None))
        large_res = self.validator.validate_comparison(
            large_spec, _valid_report("huge_sota", param_count=500_000), self.ref
        )
        self.assertTrue(large_res.passed)
        self.assertAlmostEqual(large_res.param_ratio or 0.0, 500.0)

    def test_missing_or_placeholder_citation_caught(self) -> None:
        for bad_cit in ["", "TBD", "N/A", "none", "short text", "No venue 2024", "NeurIPS no year"]:
            spec = _valid_spec(citation=bad_cit)
            with self.assertRaises(MissingCitationError, msg=f"Should reject {bad_cit!r}"):
                self.validator.validate_spec(spec)
        bad_struct = Citation(authors="A", title="B", venue="NeurIPS", year=2024, identifier="TODO")
        with self.assertRaises(MissingCitationError):
            self.validator.validate_spec(_valid_spec(citation=bad_struct))
        # Empty reference_impl also rejected
        with self.assertRaises(MissingCitationError):
            self.validator.validate_spec(_valid_spec(reference_impl="TBD"))

    def test_string_citation_with_year_and_arxiv_passes(self) -> None:
        spec = _valid_spec(
            citation="Vaswani et al., Attention Is All You Need, NeurIPS 2017, arXiv:1706.03762"
        )
        res = self.validator.validate_spec(spec)
        self.assertTrue(res.passed)

    def test_test_split_leakage_raises_immediately(self) -> None:
        for bad_split in ("test", "id_test", "ood_test", "holdout", "train"):
            with self.assertRaises(TestSetLeakageError, msg=f"split={bad_split}"):
                self.validator.validate_comparison(
                    _valid_spec(),
                    _valid_report(selection_split=bad_split),
                    self.ref,
                    raise_on_error=False,
                )
        for bad_metric in ("test_loss", "id_test_acc", "ood_test_mse", "holdout_err"):
            with self.assertRaises(TestSetLeakageError, msg=f"metric={bad_metric}"):
                self.validator.validate_comparison(
                    _valid_spec(),
                    _valid_report(selection_metric=bad_metric),
                    self.ref,
                    raise_on_error=False,
                )
        # Leakage inside nested tuning_certificate
        bad_cert = {
            "selection_split": "val",
            "metric_name": "val_loss",
            "n_trials_completed": 8,
            "trials": [{"extra_metrics": {"test_acc": 0.99}}],
        }
        with self.assertRaises(TestSetLeakageError):
            self.validator.validate_comparison(
                _valid_spec(),
                _valid_report(tuning_certificate=bad_cert),
                self.ref,
                raise_on_error=False,
            )

    def test_unequal_hpo_trials_rejected(self) -> None:
        with self.assertRaises(StrawmanViolationError) as ctx:
            self.validator.validate_comparison(
                _valid_spec(n_trials=8),
                _valid_report(n_tuning_trials=4),
                self.ref,
            )
        self.assertIn("Unequal HPO tuning budget", str(ctx.exception))

    def test_under_parameterized_strawman_rejected_but_classical_exact_exempt(self) -> None:
        with self.assertRaises(StrawmanViolationError) as ctx:
            self.validator.validate_comparison(
                _valid_spec(bounds=(0.5, 2.0)),
                _valid_report(param_count=100),
                self.ref,
            )
        self.assertIn("Under-parameterized baseline", str(ctx.exception))

        # Exact published classical solver exempt from parameter parity
        classical_spec = _valid_spec(
            name="exact_mwpm",
            family="classical_solver",
            bounds=(0.0, None),
            is_classical_exact=True,
            n_trials=0,
        )
        # Default validator still checks HPO parity unless allow_zero_hparam_exact=True
        with self.assertRaises(StrawmanViolationError):
            self.validator.validate_comparison(
                classical_spec,
                _valid_report(name="exact_mwpm", param_count=0, flops_per_sample=500, n_tuning_trials=0),
                self.ref,
            )
        strict_exact = ZeroStrawmanValidator(allow_zero_hparam_exact=True)
        res = strict_exact.validate_comparison(
            classical_spec,
            _valid_report(
                name="exact_mwpm",
                param_count=0,
                flops_per_sample=500,
                n_tuning_trials=0,
                train_wall_clock_sec=0.0,
            ),
            self.ref,
        )
        self.assertTrue(res.passed)

    def test_missing_profiling_and_nan_metrics_caught(self) -> None:
        with self.assertRaises(StrawmanViolationError):
            self.validator.validate_comparison(
                _valid_spec(), _valid_report(flops_per_sample=None), self.ref
            )
        with self.assertRaises(StrawmanViolationError):
            self.validator.validate_comparison(
                _valid_spec(), _valid_report(inference_latency_ms=0.0), self.ref
            )
        with self.assertRaises(StrawmanViolationError):
            self.validator.validate_comparison(
                _valid_spec(), _valid_report(best_val_score=float("nan")), self.ref
            )
        with self.assertRaises(StrawmanViolationError):
            self.validator.validate_comparison(
                _valid_spec(), _valid_report(extra_metrics={"err": float("inf")}), self.ref
            )

    def test_external_package_check_and_suite_json(self) -> None:
        ok_pkg = ExternalPackageSpec(name="json", min_version="1.0")
        self.assertTrue(ok_pkg.check()["available"])
        missing_pkg = ExternalPackageSpec(name="definitely_not_a_real_pkg_xyz_999")
        status = missing_pkg.check(raise_on_missing=False)
        self.assertFalse(status["available"])
        with self.assertRaises(MissingDependencyError):
            missing_pkg.check(raise_on_missing=True)

        suite = self.validator.validate_suite(
            [(_valid_spec("b1"), _valid_report("b1")), (_valid_spec("b2"), _valid_report("b2"))],
            self.ref,
        )
        self.assertTrue(suite["all_passed"])
        encoded = json.dumps(suite, allow_nan=False)
        self.assertEqual(json.loads(encoded)["n_baselines"], 2)


class TestBaselineRegistry(unittest.TestCase):
    def test_register_lookup_duplicate_override_and_manifest(self) -> None:
        reg = BaselineRegistry()
        spec = _valid_spec("dummy_net", family="mlp")

        @reg.register(spec)
        class RegisteredDummy(_DummyBaseline):
            pass

        self.assertEqual(reg.list_names(), ["dummy_net"])
        self.assertEqual(reg.list_names(family="mlp"), ["dummy_net"])
        self.assertEqual(reg.list_names(family="gnn"), [])
        self.assertIs(reg.get_class("dummy_net"), RegisteredDummy)
        self.assertEqual(reg.get_spec("dummy_net").name, "dummy_net")

        with self.assertRaises(ContractViolationError):
            reg.register(spec)(_DummyBaseline)

        # Override allowed explicitly
        reg.register(spec, override=True)(_DummyBaseline)

        inst = reg.build("dummy_net", n_params=1000, scale=3.0)
        report = inst.fit([1, 2], [3], seed=0)
        self.assertEqual(inst.predict([1.0, 2.0]), [3.0, 6.0])
        self.assertEqual(inst.count_params(), 1000)
        self.assertEqual(inst.estimate_flops([1.0, 2.0]), 4000)
        self.assertTrue(inst.state_dict_export()["fitted"])

        val_res = ZeroStrawmanValidator().validate_comparison(
            spec,
            report,
            ModelBudgetReference(name="cand", param_count=1000, n_tuning_trials=8),
        )
        self.assertTrue(val_res.passed)

        self.assertTrue(reg.validate_all()["all_passed"])
        manifest_json = reg.export_manifest_json()
        self.assertIn("dummy_net", json.loads(manifest_json)["baselines"])

    def test_registry_rejects_bad_spec_and_non_subclass(self) -> None:
        reg = BaselineRegistry()
        with self.assertRaises(MissingCitationError):
            reg.register(_valid_spec("bad", citation="TBD"))

        class NotABaseline:
            pass

        with self.assertRaises(TypeError):
            reg.register(_valid_spec("valid_spec"))(NotABaseline)  # type: ignore[arg-type]

    def test_transformer_spec_builders_and_torch_guard(self) -> None:
        s1 = build_standard_transformer_spec()
        s2 = build_looped_transformer_spec()
        v = ZeroStrawmanValidator()
        self.assertTrue(v.validate_spec(s1).passed)
        self.assertTrue(v.validate_spec(s2).passed)
        if not TORCH_AVAILABLE:
            with self.assertRaises(ImportError):
                MatchedStandardTransformer(4, 4, 16, 2)
            with self.assertRaises(ImportError):
                MatchedLoopedTransformer(4, 4, 16, 2)
            with self.assertRaises(ImportError):
                build_adamw_cosine_optimizer(None)
            with self.assertRaises(ImportError):
                apply_rope(None, None, None)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed in this environment")
    def test_pytorch_transformers_and_optimizer(self) -> None:
        import torch

        torch.manual_seed(0)
        x = torch.randn(2, 6, 8)
        std_model = MatchedStandardTransformer(
            in_dim=8, out_dim=4, d_model=16, n_heads=4, n_layers=2, pos_mode="rope", ffn_type="swiglu"
        )
        out_s, diag_s = std_model(x, return_diagnostics=True)
        self.assertEqual(tuple(out_s.shape), (2, 6, 4))
        self.assertEqual(len(diag_s["hidden_norms"]), 3)
        self.assertGreater(std_model.count_params(), 0)
        self.assertGreater(std_model.estimate_flops(x), 0)

        loop_model = MatchedLoopedTransformer(
            in_dim=8,
            out_dim=4,
            d_model=16,
            n_heads=4,
            K_default=3,
            pos_mode="rope",
            ffn_type="gelu",
            use_step_emb=True,
            input_injection=True,
        )
        out_l, diag_l = loop_model(x, K=5, return_diagnostics=True)
        self.assertEqual(tuple(out_l.shape), (2, 6, 4))
        self.assertEqual(diag_l["n_steps"], 5)
        self.assertEqual(len(diag_l["norm_drift_per_step"]), 5)

        opt, sched = build_adamw_cosine_optimizer(std_model, total_steps=10, warmup_steps=2)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        out_s.pow(2).mean().backward()
        opt.step()
        sched.step()

        # Verify PyTorch profiling paths (tied weights, FlopCounterMode, hook fallback, latency)
        tied = torch.nn.Sequential(torch.nn.Linear(8, 8))
        tied_stats = count_parameters(tied)
        self.assertEqual(tied_stats["trainable"], 72)
        # Share parameter reference in a container to verify no double counting
        class _TiedMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = torch.nn.Linear(8, 8)
                self.b = self.a

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return self.b(self.a(t))

        tm = _TiedMod()
        self.assertEqual(count_parameters(tm)["trainable"], 72)
        fc_est = estimate_flops(tm, x)
        self.assertGreater(fc_est.flops, 0)
        self.assertIn(fc_est.method, {"torch_flop_counter", "module_hook"})
        hook_est = estimate_flops(tm, x, use_torch_counter=False)
        # 2 linear calls * (2*12*8*8 + 12*8) = 2 * (1536 + 96) = 3264
        self.assertEqual(hook_est.flops, 3264)
        self.assertEqual(hook_est.method, "module_hook")
        lat = measure_latency_and_memory(lambda inp: std_model(inp)[0], x, batch_size=2, warmup=2, iters=5)
        self.assertGreater(lat.median_ms, 0.0)
        self.assertGreaterEqual(lat.peak_memory_bytes, 0)
        assert_strict_json_finite(lat.to_dict())


class TestValidationTuner(unittest.TestCase):
    def test_grid_search_exact_and_certificate_integrity(self) -> None:
        tuner = ValidationTuner(
            baseline_name="grid_demo",
            param_space={"lr": [0.1, 0.01, 0.001], "wd": [0.0, 0.1]},
            metric_name="val_loss",
            higher_is_better=False,
            strategy="grid",
            seed=42,
        )

        def eval_fn(hp: Dict[str, Any], train_s: Any, val_s: Any, trial_seed: int) -> Dict[str, Any]:
            self.assertEqual(train_s, "TRAIN")
            self.assertEqual(val_s, "VAL")
            self.assertIsInstance(trial_seed, int)
            loss = abs(hp["lr"] - 0.01) + abs(hp["wd"] - 0.1)
            return {"val_loss": loss, "val_acc": 1.0 - loss}

        cert = tuner.tune(
            eval_fn,
            "TRAIN",
            "VAL",
            train_fingerprint="sha_train",
            val_fingerprint="sha_val",
        )
        self.assertEqual(cert.n_trials_completed, 6)
        self.assertEqual(cert.best_hparams, {"lr": 0.01, "wd": 0.1})
        self.assertAlmostEqual(cert.best_val_score, 0.0)
        self.assertTrue(cert.verify_integrity())

        # Strict JSON without NaN
        parsed = json.loads(cert.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertEqual(parsed["selection_split"], "val")

        # Tampering fails verification
        tampered = type(cert)(**{**cert.__dict__, "best_val_score": 999.0})
        self.assertFalse(tampered.verify_integrity())

    def test_random_search_determinism(self) -> None:
        space = {"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40]}
        fn = lambda hp, tr, va, s: {"val_score": float(hp["a"] * 100 + hp["b"] + (s % 7))}

        t1 = ValidationTuner(
            baseline_name="rand_demo",
            param_space=space,
            metric_name="val_score",
            higher_is_better=True,
            strategy="random",
            n_trials=6,
            seed=123,
        )
        t2 = ValidationTuner(
            baseline_name="rand_demo",
            param_space=space,
            metric_name="val_score",
            higher_is_better=True,
            strategy="random",
            n_trials=6,
            seed=123,
        )
        t3 = ValidationTuner(
            baseline_name="rand_demo",
            param_space=space,
            metric_name="val_score",
            higher_is_better=True,
            strategy="random",
            n_trials=6,
            seed=999,
        )
        c1 = t1.tune(fn, [1], [2])
        c2 = t2.tune(fn, [1], [2])
        c3 = t3.tune(fn, [1], [2])
        self.assertEqual([t.hparams for t in c1.trials], [t.hparams for t in c2.trials])
        self.assertEqual([t.trial_seed for t in c1.trials], [t.trial_seed for t in c2.trials])
        self.assertEqual([t.val_score for t in c1.trials], [t.val_score for t in c2.trials])
        self.assertNotEqual([t.hparams for t in c1.trials], [t.hparams for t in c3.trials])
        self.assertEqual(derive_trial_seed(7, 2), derive_trial_seed(7, 2))
        self.assertNotEqual(derive_trial_seed(7, 2), derive_trial_seed(7, 3))

    def test_tuner_leakage_and_nan_guards(self) -> None:
        with self.assertRaises(TestSetLeakageError):
            ValidationTuner(baseline_name="x", param_space={"lr": [0.1]}, metric_name="test_loss")

        tuner = ValidationTuner(baseline_name="x", param_space={"lr": [0.1, 0.2]}, metric_name="val_loss")
        with self.assertRaises(TestSetLeakageError):
            tuner.tune(lambda hp, tr, va, s: 0.1, [1], [2], test_split=[3])
        with self.assertRaises(TestSetLeakageError):
            tuner.tune(lambda hp, tr, va, s: 0.1, [1], [2], id_test=[3])
        with self.assertRaises(TestSetLeakageError):
            tuner.tune(lambda hp, tr, va, s: 0.1, [1], [2], split_name="test")
        with self.assertRaises(TestSetLeakageError):
            tuner.tune(lambda hp, tr, va, s: 0.1, [1], [2], train_fingerprint="abc", val_fingerprint="abc")
        with self.assertRaises(TestSetLeakageError):
            tuner.tune(lambda hp, tr, va, s: {"val_loss": 0.1, "test_loss": 0.2}, [1], [2])

        # NaN and Inf rejected immediately
        with self.assertRaises(ValueError):
            tuner.tune(lambda hp, tr, va, s: float("nan"), [1], [2])
        with self.assertRaises(ValueError):
            tuner.tune(lambda hp, tr, va, s: float("inf"), [1], [2])

    def test_wall_clock_cap_stops_cleanly(self) -> None:
        tuner = ValidationTuner(
            baseline_name="slow",
            param_space={"k": list(range(10))},
            strategy="grid",
            max_wall_clock_sec=0.02,
        )

        def slow_fn(hp: Dict[str, Any], tr: Any, va: Any, s: int) -> float:
            time.sleep(0.015)
            return float(hp["k"])

        cert = tuner.tune(slow_fn, [], [])
        self.assertGreaterEqual(cert.n_trials_completed, 1)
        self.assertLess(cert.n_trials_completed, 10)
        self.assertTrue(cert.verify_integrity())


class TestProfiling(unittest.TestCase):
    def test_analytic_flops_exact(self) -> None:
        # Linear: 2 * 4 * 3 * 5 + 4 * 5 = 120 + 20 = 140
        self.assertEqual(estimate_linear_flops(3, 5, batch_elements=4, bias=True), 140)
        self.assertEqual(estimate_linear_flops(3, 5, batch_elements=4, bias=False), 120)

        # Attention non-causal vs causal: B=1, N=4, D=8, H=2 (d_h=4), bias=False
        # qkv + out = 4 * (2 * 4 * 8 * 8) = 2048
        # non-causal pairs=16 -> qk=2*1*2*16*4=256, av=256, softmax=3*1*2*16=96 -> total=2656
        # causal pairs=10 -> qk=2*1*2*10*4=160, av=160, softmax=3*1*2*10=60 -> total=2428
        self.assertEqual(
            estimate_attention_flops(seq_len=4, d_model=8, n_heads=2, batch_size=1, causal=False, bias=False),
            2656,
        )
        self.assertEqual(
            estimate_attention_flops(seq_len=4, d_model=8, n_heads=2, batch_size=1, causal=True, bias=False),
            2428,
        )

        gelu_flops = estimate_transformer_flops(
            seq_len=4, d_model=8, n_layers=2, d_ff=16, in_dim=6, out_dim=3, n_heads=2, swiglu=False, bias=False
        )
        swiglu_flops = estimate_transformer_flops(
            seq_len=4, d_model=8, n_layers=2, d_ff=16, in_dim=6, out_dim=3, n_heads=2, swiglu=True, bias=False
        )
        # SwiGLU adds one extra d_model -> d_ff projection per layer: 2 * (2 * 4 * 8 * 16) = 2048
        self.assertEqual(swiglu_flops - gelu_flops, 2048)

    def test_count_params_and_estimate_flops_hook(self) -> None:
        base = _DummyBaseline(n_params=250)
        stats = count_parameters(base)
        self.assertEqual(stats["total"], 250)
        self.assertEqual(stats["trainable"], 250)
        self.assertEqual(count_params(base), 250)

        est = estimate_flops(base, [1.0, 2.0, 3.0])
        self.assertEqual(est.flops, 1500)
        self.assertEqual(est.macs, 750)
        self.assertEqual(est.method, "analytic_hook")

        custom_est = estimate_flops(base, [1.0], custom_fn=lambda m, x: 777)
        self.assertEqual(custom_est.flops, 777)
        self.assertEqual(custom_est.method, "custom_fn")

    def test_measure_latency_and_profile_baseline(self) -> None:
        calls = {"count": 0}

        def work(x: list[float]) -> list[float]:
            calls["count"] += 1
            # Deterministic small allocation + compute
            return [math.sin(v) + v * v for v in x]

        sample = [float(i) for i in range(64)]
        lat = measure_latency_and_memory(work, sample, batch_size=8, warmup=4, iters=12, device="cpu")
        # 4 warmup + 1 peak memory pass + 12 timed iters = 17 calls
        self.assertEqual(calls["count"], 17)
        self.assertGreater(lat.median_ms, 0.0)
        self.assertLessEqual(lat.min_ms, lat.median_ms)
        self.assertLessEqual(lat.median_ms, lat.p95_ms)
        self.assertLessEqual(lat.p95_ms, lat.p99_ms)
        self.assertLessEqual(lat.p99_ms, lat.max_ms)
        self.assertGreater(lat.throughput_samples_per_sec, 0.0)
        self.assertGreaterEqual(lat.peak_memory_bytes, 0)
        self.assertFalse(lat.cuda_synchronized)
        self.assertEqual(lat.timer_backend, "perf_counter_ns")
        assert_strict_json_finite(lat.to_dict())

        prof = profile_baseline(_DummyBaseline(n_params=512), sample, batch_size=4, warmup=2, iters=5)
        self.assertEqual(prof["params"]["trainable"], 512)
        self.assertEqual(prof["flops"]["flops"], 2 * len(sample) * 512)
        assert_strict_json_finite(prof)
        _ = json.dumps(prof, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
