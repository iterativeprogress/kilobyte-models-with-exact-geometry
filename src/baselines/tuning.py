"""Deterministic, leak-free validation-only hyperparameter tuning harness.

Guarantees:
  * Accepts ONLY ``(train_split, val_split)``; passing ``test_split`` or any
    test/holdout keyword argument or metric key immediately raises
    ``TestSetLeakageError``.
  * Logs every trial's validation score and wall-clock time strictly with
    ``allow_nan=False`` (rejecting NaN/Inf immediately by default).
  * Deterministic SHA-256 trial seeding and canonical sorted grid/random
    sampling ensure exact reproducibility.
  * Emits a tamper-evident ``TuningCertificate`` with embedded SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .contract import (
    ContractViolationError,
    TestSetLeakageError,
    assert_no_test_leakage,
    assert_strict_json_finite,
    contains_test_token,
)


def derive_trial_seed(base_seed: int, trial_index: int, scope: str = "hpo") -> int:
    """Derive a deterministic, order-independent 31-bit trial seed via SHA-256."""
    msg = f"{scope}:{int(base_seed)}:{int(trial_index)}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _canonical_json(obj: Any) -> str:
    assert_strict_json_finite(obj)
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _compute_certificate_sha256(payload_without_hash: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload_without_hash).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrialRecord:
    """Audit record for a single validation-only hyperparameter trial."""

    trial_index: int
    trial_seed: int
    hparams: Dict[str, Any]
    val_score: float
    wall_clock_sec: float
    extra_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "trial_index": int(self.trial_index),
            "trial_seed": int(self.trial_seed),
            "hparams": dict(self.hparams),
            "val_score": float(self.val_score),
            "wall_clock_sec": float(self.wall_clock_sec),
            "extra_metrics": dict(self.extra_metrics),
        }
        assert_strict_json_finite(payload)
        return payload


@dataclass(frozen=True)
class TuningCertificate:
    """Tamper-evident JSON-serializable audit certificate for validation HPO."""

    baseline_name: str
    strategy: str
    seed: int
    selection_split: str
    metric_name: str
    higher_is_better: bool
    n_trials_requested: int
    n_trials_completed: int
    total_wall_clock_sec: float
    best_trial_index: int
    best_val_score: float
    best_hparams: Dict[str, Any]
    trials: Tuple[TrialRecord, ...]
    split_fingerprints: Dict[str, str]
    certificate_sha256: str

    def _unsigned_payload(self) -> Dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "strategy": self.strategy,
            "seed": int(self.seed),
            "selection_split": self.selection_split,
            "metric_name": self.metric_name,
            "higher_is_better": bool(self.higher_is_better),
            "n_trials_requested": int(self.n_trials_requested),
            "n_trials_completed": int(self.n_trials_completed),
            "total_wall_clock_sec": float(self.total_wall_clock_sec),
            "best_trial_index": int(self.best_trial_index),
            "best_val_score": float(self.best_val_score),
            "best_hparams": dict(self.best_hparams),
            "trials": [t.to_dict() for t in self.trials],
            "split_fingerprints": dict(self.split_fingerprints),
        }

    def to_dict(self) -> Dict[str, Any]:
        payload = self._unsigned_payload()
        payload["certificate_sha256"] = self.certificate_sha256
        assert_strict_json_finite(payload)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, indent=2, sort_keys=True)

    def verify_integrity(self) -> bool:
        """Verify zero test leakage, strict JSON finiteness, and SHA-256 digest."""
        try:
            assert_no_test_leakage(
                split_name=self.selection_split,
                metric_name=self.metric_name,
                context="TuningCertificate.verify_integrity",
            )
            for t in self.trials:
                assert_no_test_leakage(
                    metric_keys=list(t.extra_metrics.keys()),
                    context="TuningCertificate.verify_integrity",
                )
            expected = _compute_certificate_sha256(self._unsigned_payload())
            return expected == self.certificate_sha256
        except Exception:
            return False


EvalReturn = Union[float, int, Mapping[str, Any]]
EvalFn = Callable[[Dict[str, Any], Any, Any, int], EvalReturn]


class ValidationTuner:
    """Deterministic, leak-free grid/random search strictly on ``(train, val)``."""

    def __init__(
        self,
        *,
        baseline_name: str,
        param_space: Mapping[str, Sequence[Any]],
        metric_name: str = "val_loss",
        higher_is_better: bool = False,
        strategy: str = "grid",
        n_trials: Optional[int] = None,
        seed: int = 0,
        max_wall_clock_sec: Optional[float] = None,
    ) -> None:
        if not baseline_name or not isinstance(baseline_name, str):
            raise ContractViolationError("baseline_name must be a non-empty string.")
        assert_no_test_leakage(metric_name=metric_name, context="ValidationTuner")
        if strategy not in {"grid", "random"}:
            raise ValueError(f"Unsupported tuning strategy '{strategy}'; use 'grid' or 'random'.")
        if not param_space:
            raise ValueError("param_space must be a non-empty mapping.")
        normalized_space: Dict[str, Tuple[Any, ...]] = {}
        for k in sorted(param_space.keys()):
            vals = param_space[k]
            if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence) or len(vals) == 0:
                raise ValueError(f"param_space['{k}'] must be a non-empty sequence of candidate values.")
            # Verify all hyperparameter values are strictly JSON-safe (no NaN/Inf)
            for idx, v in enumerate(vals):
                assert_strict_json_finite(v, f"param_space.{k}[{idx}]")
            normalized_space[k] = tuple(vals)
        if n_trials is not None and (isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials <= 0):
            raise ValueError(f"n_trials must be a positive int when set, got {n_trials!r}.")
        if max_wall_clock_sec is not None and (
            isinstance(max_wall_clock_sec, bool)
            or not isinstance(max_wall_clock_sec, (int, float))
            or not math.isfinite(float(max_wall_clock_sec))
            or float(max_wall_clock_sec) <= 0.0
        ):
            raise ValueError(f"max_wall_clock_sec must be finite > 0, got {max_wall_clock_sec!r}.")

        self.baseline_name = baseline_name
        self.param_space = normalized_space
        self.metric_name = metric_name
        self.higher_is_better = bool(higher_is_better)
        self.strategy = strategy
        self.n_trials = n_trials
        self.seed = int(seed)
        self.max_wall_clock_sec = None if max_wall_clock_sec is None else float(max_wall_clock_sec)

    def _enumerate_grid(self) -> List[Dict[str, Any]]:
        keys = sorted(self.param_space.keys())
        value_lists = [self.param_space[k] for k in keys]
        return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]

    def sample_configs(self) -> List[Dict[str, Any]]:
        """Generate deterministic ordered hyperparameter configurations."""
        keys = sorted(self.param_space.keys())
        total_grid = 1
        for k in keys:
            total_grid *= len(self.param_space[k])

        if self.strategy == "grid":
            grid = self._enumerate_grid()
            if self.n_trials is not None:
                return grid[: self.n_trials]
            return grid

        # Random search with isolated deterministic RNG
        rng = random.Random(self.seed)
        target = self.n_trials if self.n_trials is not None else min(total_grid, 16)
        if target <= total_grid and total_grid <= 50_000:
            # Sample unique combinations deterministically without replacement
            grid = self._enumerate_grid()
            indices = list(range(len(grid)))
            rng.shuffle(indices)
            return [grid[i] for i in indices[:target]]

        configs: List[Dict[str, Any]] = []
        for _ in range(target):
            configs.append({k: rng.choice(self.param_space[k]) for k in keys})
        return configs

    def _parse_eval_output(self, raw: EvalReturn, trial_index: int) -> Tuple[float, Dict[str, Any]]:
        if isinstance(raw, Mapping):
            assert_no_test_leakage(
                metric_keys=list(raw.keys()),
                context=f"ValidationTuner.trial[{trial_index}]",
            )
            if self.metric_name not in raw:
                raise KeyError(
                    f"eval_fn output dict missing metric '{self.metric_name}' "
                    f"(got keys {sorted(raw.keys())})."
                )
            score_raw = raw[self.metric_name]
            extra = {str(k): v for k, v in raw.items() if k != self.metric_name}
            assert_strict_json_finite(extra, f"trial[{trial_index}].extra_metrics")
        else:
            score_raw = raw
            extra = {}

        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            raise TypeError(
                f"Trial {trial_index} metric '{self.metric_name}' must be float/int, "
                f"got {type(score_raw).__name__}."
            )
        score = float(score_raw)
        if not math.isfinite(score):
            raise ValueError(
                f"Non-finite validation score {score!r} in trial {trial_index} "
                f"for '{self.baseline_name}' (allow_nan=False)."
            )
        return score, extra

    def tune(
        self,
        eval_fn: EvalFn,
        train_split: Any,
        val_split: Any,
        *,
        split_name: str = "val",
        train_fingerprint: Optional[str] = None,
        val_fingerprint: Optional[str] = None,
        **forbidden_kwargs: Any,
    ) -> TuningCertificate:
        """Run validation-only search; strictly forbids any test split input.

        ``eval_fn`` receives ``(hparams, train_split, val_split, trial_seed)``
        and must return either a finite scalar validation score or a dict of
        validation metrics containing ``self.metric_name``.
        """
        # Guard 1: validate split_name is strictly validation
        assert_no_test_leakage(split_name=split_name, context="ValidationTuner.tune")

        # Guard 2: forbid any test/holdout keyword argument (e.g. test_split=...)
        for kw in forbidden_kwargs:
            if contains_test_token(kw) or kw in {"test", "test_data", "test_split", "eval_test"}:
                raise TestSetLeakageError(
                    f"Forbidden argument '{kw}' passed to ValidationTuner.tune(); "
                    "test splits must NEVER enter hyperparameter selection."
                )
        if forbidden_kwargs:
            raise TypeError(
                f"Unexpected keyword arguments to ValidationTuner.tune(): {sorted(forbidden_kwargs)}"
            )

        # Guard 3: if split fingerprints provided, reject identical train/val
        split_fps: Dict[str, str] = {}
        if train_fingerprint is not None:
            split_fps["train"] = str(train_fingerprint)
        if val_fingerprint is not None:
            split_fps["val"] = str(val_fingerprint)
        if (
            train_fingerprint is not None
            and val_fingerprint is not None
            and str(train_fingerprint) == str(val_fingerprint)
        ):
            raise TestSetLeakageError(
                "train_fingerprint equals val_fingerprint: validation split overlaps training split."
            )

        configs = self.sample_configs()
        if not configs:
            raise RuntimeError("No hyperparameter configurations generated.")

        trials: List[TrialRecord] = []
        t_total_start = time.perf_counter()

        best_idx = 0
        best_score = -math.inf if self.higher_is_better else math.inf
        best_hparams: Dict[str, Any] = {}

        for idx, hparams in enumerate(configs):
            if (
                self.max_wall_clock_sec is not None
                and idx > 0
                and (time.perf_counter() - t_total_start) >= self.max_wall_clock_sec
            ):
                break
            trial_seed = derive_trial_seed(self.seed, idx, scope=f"hpo:{self.baseline_name}")
            t0 = time.perf_counter()
            raw_out = eval_fn(dict(hparams), train_split, val_split, trial_seed)
            elapsed = max(0.0, time.perf_counter() - t0)
            score, extra = self._parse_eval_output(raw_out, idx)
            record = TrialRecord(
                trial_index=idx,
                trial_seed=trial_seed,
                hparams=dict(hparams),
                val_score=score,
                wall_clock_sec=elapsed,
                extra_metrics=extra,
            )
            trials.append(record)

            is_better = (score > best_score) if self.higher_is_better else (score < best_score)
            if is_better:
                best_score = score
                best_idx = idx
                best_hparams = dict(hparams)

        total_elapsed = max(0.0, time.perf_counter() - t_total_start)
        unsigned = {
            "baseline_name": self.baseline_name,
            "strategy": self.strategy,
            "seed": int(self.seed),
            "selection_split": "val",
            "metric_name": self.metric_name,
            "higher_is_better": bool(self.higher_is_better),
            "n_trials_requested": len(configs),
            "n_trials_completed": len(trials),
            "total_wall_clock_sec": float(total_elapsed),
            "best_trial_index": int(best_idx),
            "best_val_score": float(best_score),
            "best_hparams": dict(best_hparams),
            "trials": [t.to_dict() for t in trials],
            "split_fingerprints": dict(split_fps),
        }
        digest = _compute_certificate_sha256(unsigned)
        cert = TuningCertificate(
            baseline_name=self.baseline_name,
            strategy=self.strategy,
            seed=self.seed,
            selection_split="val",
            metric_name=self.metric_name,
            higher_is_better=self.higher_is_better,
            n_trials_requested=len(configs),
            n_trials_completed=len(trials),
            total_wall_clock_sec=total_elapsed,
            best_trial_index=best_idx,
            best_val_score=best_score,
            best_hparams=best_hparams,
            trials=tuple(trials),
            split_fingerprints=split_fps,
            certificate_sha256=digest,
        )
        # Final strict JSON serialization self-check
        _ = cert.to_json()
        return cert
