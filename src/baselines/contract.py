"""Zero-strawman baseline contract, metadata specs, and strict validator.

Enforces programmatic fairness guarantees whenever a published baseline is
compared against a candidate model:
  (a) explicit, non-empty published citation and reference implementation,
  (b) equal or greater HPO tuning budget strictly on the validation split
      (raises ``TestSetLeakageError`` if test-split metrics/names appear in
      selection or tuning certificates),
  (c) logged parameter counts, estimated FLOPs/op-counts, training wall-clock
      time, and inference latency (all finite, strictly ``allow_nan=False``),
  (d) parameter/compute parity checks (flagging under-parameterized baselines
      unless explicitly marked as exact classical/analytical algorithms).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ContractViolationError(ValueError):
    """Base error raised when a baseline spec or comparison violates contract."""


class MissingCitationError(ContractViolationError):
    """Raised when a baseline lacks a valid published citation/reference."""


class TestSetLeakageError(ContractViolationError):
    """Raised when test-split data or metrics leak into model/HPO selection."""

    __test__ = False


class StrawmanViolationError(ContractViolationError):
    """Raised when a baseline comparison fails zero-strawman validation."""

    def __init__(self, baseline_name: str, violations: Sequence[str]) -> None:
        self.baseline_name = baseline_name
        self.violations = list(violations)
        joined = "; ".join(self.violations)
        super().__init__(
            f"Zero-strawman validation failed for baseline '{baseline_name}': {joined}"
        )


class MissingDependencyError(RuntimeError):
    """Raised when an external package required by a baseline is unavailable."""


# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

VALID_FAMILIES = frozenset(
    {
        "classical_solver",
        "analytical",
        "neural_operator",
        "transformer",
        "looped_transformer",
        "gnn",
        "qec_decoder",
        "vmc_nqs",
        "diffusion",
        "ssm",
        "mlp",
        "hybrid",
        "other",
    }
)

EXACT_CLASSICAL_FAMILIES = frozenset({"classical_solver", "analytical"})

ALLOWED_SELECTION_SPLITS = frozenset({"val", "valid", "validation"})

_PLACEHOLDER_TOKENS = frozenset(
    {
        "",
        "none",
        "null",
        "n/a",
        "na",
        "tbd",
        "todo",
        "unknown",
        "unpublished",
        "internal",
        "custom",
        "placeholder",
        "-",
        "?",
    }
)

_TEST_TOKEN_RE = re.compile(
    r"(?:^|[_\-\s./])(test|testing|holdout|heldout|id_test|ood_test|eval_test|blind)(?:$|[_\-\s./])",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_ID_HINT_RE = re.compile(
    r"(arxiv|doi|10\.\d{4,}/|isbn|http://|https://|eq\.|equation|alg\.|algorithm|proceedings|neurips|icml|iclr|cvpr|prl|prx|pra|prb|nature|science|pnas|j\.|siam|ieee|acm|phys\.)",
    re.IGNORECASE,
)


def _is_finite_real(value: Any) -> bool:
    """Return True iff ``value`` is an int/float (not bool) and finite."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def assert_strict_json_finite(obj: Any, path: str = "$") -> Any:
    """Recursively verify that ``obj`` contains no NaN, +Inf, or -Inf values.

    Also verifies the structure is serializable via ``json.dumps(..., allow_nan=False)``.
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} encountered at {path}")
        return obj
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object key must be str at {path}, got {type(k).__name__}")
            assert_strict_json_finite(v, f"{path}.{k}")
        return obj
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_strict_json_finite(item, f"{path}[{idx}]")
        return obj
    raise TypeError(
        f"Unsupported non-JSON type {type(obj).__name__} encountered at {path}"
    )


def _is_placeholder(text: str) -> bool:
    return text.strip().lower() in _PLACEHOLDER_TOKENS


def contains_test_token(name: str) -> bool:
    """Return True if a split/metric/key name references a test/holdout split."""
    if not isinstance(name, str):
        return False
    return bool(_TEST_TOKEN_RE.search(name))


def assert_no_test_leakage(
    *,
    split_name: Optional[str] = None,
    metric_name: Optional[str] = None,
    metric_keys: Optional[Sequence[str]] = None,
    context: str = "selection",
) -> None:
    """Raise ``TestSetLeakageError`` if any split or metric references test data."""
    if split_name is not None:
        normalized = split_name.strip().lower()
        if contains_test_token(normalized) or normalized not in ALLOWED_SELECTION_SPLITS:
            raise TestSetLeakageError(
                f"Forbidden split '{split_name}' used in {context}; "
                f"allowed splits are {sorted(ALLOWED_SELECTION_SPLITS)}."
            )
    if metric_name is not None and contains_test_token(metric_name):
        raise TestSetLeakageError(
            f"Forbidden test-split metric '{metric_name}' used in {context}; "
            "HPO/model selection must use validation metrics ONLY."
        )
    if metric_keys is not None:
        for key in metric_keys:
            if contains_test_token(str(key)):
                raise TestSetLeakageError(
                    f"Forbidden test-split metric key '{key}' detected in {context}; "
                    "remove test metrics from validation selection."
                )


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    """Extract leading numeric version tuple (stdlib-only, PEP-440 prefix)."""
    parts = re.findall(r"\d+", version_str.split("+", 1)[0].split("-", 1)[0])
    if not parts:
        return (0,)
    return tuple(int(p) for p in parts[:4])


def _version_at_least(installed: str, minimum: str) -> bool:
    inst = list(_parse_version_tuple(installed))
    req = list(_parse_version_tuple(minimum))
    width = max(len(inst), len(req))
    inst.extend([0] * (width - len(inst)))
    req.extend([0] * (width - len(req)))
    return tuple(inst) >= tuple(req)


# ---------------------------------------------------------------------------
# Core contract dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Citation:
    """Structured bibliographic citation for a published baseline."""

    authors: str
    title: str
    venue: str
    year: int
    identifier: str  # arXiv ID, DOI, ISBN, or canonical URL
    url: str = ""

    def validate(self) -> None:
        for fname in ("authors", "title", "venue", "identifier"):
            val = getattr(self, fname)
            if not isinstance(val, str) or _is_placeholder(val):
                raise MissingCitationError(
                    f"Citation field '{fname}' must be a non-empty published value, got {val!r}."
                )
        if isinstance(self.year, bool) or not isinstance(self.year, int) or not (1900 <= self.year <= 2030):
            raise MissingCitationError(
                f"Citation year must be an integer in [1900, 2030], got {self.year!r}."
            )

    def format_short(self) -> str:
        first_author = self.authors.split(",")[0].strip()
        suffix = " et al." if "," in self.authors or " and " in self.authors else ""
        return f"{first_author}{suffix} ({self.year}), {self.venue} [{self.identifier}]"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "authors": self.authors,
            "title": self.title,
            "venue": self.venue,
            "year": self.year,
            "identifier": self.identifier,
            "url": self.url,
        }


def validate_citation_value(citation: Union[Citation, str, Mapping[str, Any]]) -> Citation | str:
    """Validate structured or formatted-string citation, rejecting placeholders."""
    if isinstance(citation, Citation):
        citation.validate()
        return citation
    if isinstance(citation, Mapping):
        cit = Citation(
            authors=str(citation.get("authors", "")),
            title=str(citation.get("title", "")),
            venue=str(citation.get("venue", "")),
            year=int(citation.get("year", 0)),
            identifier=str(citation.get("identifier", "")),
            url=str(citation.get("url", "")),
        )
        cit.validate()
        return cit
    if isinstance(citation, str):
        text = citation.strip()
        if _is_placeholder(text) or len(text) < 12:
            raise MissingCitationError(
                f"Baseline citation is missing or too short: {citation!r}."
            )
        if not _YEAR_RE.search(text):
            raise MissingCitationError(
                f"String citation must include publication year: {citation!r}."
            )
        if not _ID_HINT_RE.search(text):
            raise MissingCitationError(
                "String citation must include a venue, arXiv ID, DOI, or URL "
                f"(or use Citation dataclass): {citation!r}."
            )
        return text
    raise MissingCitationError(
        f"Citation must be Citation, mapping, or str, got {type(citation).__name__}."
    )


@dataclass(frozen=True)
class TuningBudget:
    """Declared validation-only hyperparameter tuning budget."""

    n_trials: int
    max_wall_clock_sec: Optional[float] = None
    max_epochs_per_trial: Optional[int] = None
    metric_name: str = "val_loss"
    higher_is_better: bool = False

    def validate(self) -> None:
        if isinstance(self.n_trials, bool) or not isinstance(self.n_trials, int) or self.n_trials < 0:
            raise ContractViolationError(
                f"TuningBudget.n_trials must be a non-negative int, got {self.n_trials!r}."
            )
        if self.max_wall_clock_sec is not None:
            if not _is_finite_real(self.max_wall_clock_sec) or float(self.max_wall_clock_sec) <= 0.0:
                raise ContractViolationError(
                    "TuningBudget.max_wall_clock_sec must be finite and > 0, "
                    f"got {self.max_wall_clock_sec!r}."
                )
        if self.max_epochs_per_trial is not None:
            if (
                isinstance(self.max_epochs_per_trial, bool)
                or not isinstance(self.max_epochs_per_trial, int)
                or self.max_epochs_per_trial <= 0
            ):
                raise ContractViolationError(
                    "TuningBudget.max_epochs_per_trial must be a positive int, "
                    f"got {self.max_epochs_per_trial!r}."
                )
        if not isinstance(self.metric_name, str) or _is_placeholder(self.metric_name):
            raise ContractViolationError(
                f"TuningBudget.metric_name must be a non-empty string, got {self.metric_name!r}."
            )
        assert_no_test_leakage(metric_name=self.metric_name, context="TuningBudget")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_trials": self.n_trials,
            "max_wall_clock_sec": (
                None if self.max_wall_clock_sec is None else float(self.max_wall_clock_sec)
            ),
            "max_epochs_per_trial": self.max_epochs_per_trial,
            "metric_name": self.metric_name,
            "higher_is_better": bool(self.higher_is_better),
        }


@dataclass(frozen=True)
class ExternalPackageSpec:
    """Optional external package dependency and minimum version check."""

    name: str
    min_version: Optional[str] = None
    import_name: Optional[str] = None
    install_hint: str = ""

    def check(self, *, raise_on_missing: bool = False) -> Dict[str, Any]:
        """Inspect whether package is installed and satisfies ``min_version``."""
        mod_name = self.import_name or self.name.replace("-", "_")
        installed_version: Optional[str] = None
        available = False
        error: Optional[str] = None

        try:
            installed_version = importlib.metadata.version(self.name)
            available = True
        except importlib.metadata.PackageNotFoundError:
            try:
                mod = importlib.import_module(mod_name)
                if mod_name in sys.stdlib_module_names:
                    installed_version = platform.python_version()
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        installed_version = str(getattr(mod, "__version__", "0.0.0"))
                available = True
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        version_ok = available
        if available and self.min_version is not None:
            if installed_version is None or not _version_at_least(installed_version, self.min_version):
                version_ok = False
                error = (
                    f"Package '{self.name}' version {installed_version!r} "
                    f"is below required minimum {self.min_version!r}."
                )

        result = {
            "name": self.name,
            "import_name": mod_name,
            "min_version": self.min_version,
            "installed_version": installed_version,
            "available": available,
            "version_ok": version_ok,
            "install_hint": self.install_hint,
            "error": error,
        }
        if raise_on_missing and not (available and version_ok):
            hint = f" Install via: {self.install_hint}" if self.install_hint else ""
            raise MissingDependencyError(
                f"External package check failed for '{self.name}': {error or 'not installed'}.{hint}"
            )
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "min_version": self.min_version,
            "import_name": self.import_name,
            "install_hint": self.install_hint,
        }


@dataclass(frozen=True)
class BaselineSpec:
    """Declarative metadata contract for any baseline registered in the harness."""

    name: str
    family: str
    citation: Union[Citation, str]
    reference_impl: str
    tuning_budget: TuningBudget
    param_budget_ratio_bounds: Tuple[float, Optional[float]] = (0.5, None)
    requires_external_pkg: Optional[
        Union[ExternalPackageSpec, Tuple[ExternalPackageSpec, ...], Sequence[ExternalPackageSpec]]
    ] = None
    is_classical_exact: bool = False
    notes: str = ""

    def normalized_external_pkgs(self) -> Tuple[ExternalPackageSpec, ...]:
        if self.requires_external_pkg is None:
            return ()
        if isinstance(self.requires_external_pkg, ExternalPackageSpec):
            return (self.requires_external_pkg,)
        return tuple(self.requires_external_pkg)

    def validate(self) -> None:
        if not isinstance(self.name, str) or _is_placeholder(self.name):
            raise ContractViolationError(
                f"BaselineSpec.name must be a non-empty string, got {self.name!r}."
            )
        if self.family not in VALID_FAMILIES:
            raise ContractViolationError(
                f"BaselineSpec.family '{self.family}' not in valid families: {sorted(VALID_FAMILIES)}."
            )
        validate_citation_value(self.citation)
        if not isinstance(self.reference_impl, str) or _is_placeholder(self.reference_impl):
            raise MissingCitationError(
                f"BaselineSpec.reference_impl must name an official package, repo, or equation "
                f"reference, got {self.reference_impl!r}."
            )
        if not isinstance(self.tuning_budget, TuningBudget):
            raise ContractViolationError("BaselineSpec.tuning_budget must be a TuningBudget instance.")
        self.tuning_budget.validate()

        if len(self.param_budget_ratio_bounds) != 2:
            raise ContractViolationError(
                "param_budget_ratio_bounds must be a 2-tuple (min_ratio, max_ratio_or_None)."
            )
        low, high = self.param_budget_ratio_bounds
        if not self.is_classical_exact:
            if not _is_finite_real(low) or float(low) <= 0.0:
                raise ContractViolationError(
                    f"param_budget_ratio_bounds[0] must be finite and > 0, got {low!r}."
                )
            if high is not None:
                if not _is_finite_real(high) or float(high) < float(low):
                    raise ContractViolationError(
                        f"param_budget_ratio_bounds[1] must be None or finite >= low ({low}), "
                        f"got {high!r}."
                    )
        else:
            if not _is_finite_real(low) or float(low) < 0.0:
                raise ContractViolationError(
                    f"param_budget_ratio_bounds[0] must be finite and >= 0, got {low!r}."
                )
            if high is not None and (not _is_finite_real(high) or float(high) < float(low)):
                raise ContractViolationError(
                    f"param_budget_ratio_bounds[1] must be None or finite >= low ({low}), got {high!r}."
                )
            if self.family not in EXACT_CLASSICAL_FAMILIES:
                raise ContractViolationError(
                    f"is_classical_exact=True requires family in {sorted(EXACT_CLASSICAL_FAMILIES)}, "
                    f"got '{self.family}'."
                )

    def check_external_deps(self, *, raise_on_missing: bool = False) -> Dict[str, Any]:
        checks = [pkg.check(raise_on_missing=raise_on_missing) for pkg in self.normalized_external_pkgs()]
        all_ok = all(c["available"] and c["version_ok"] for c in checks)
        return {"all_ok": all_ok, "packages": checks}

    def to_dict(self) -> Dict[str, Any]:
        cit = self.citation.to_dict() if isinstance(self.citation, Citation) else self.citation
        low, high = self.param_budget_ratio_bounds
        payload = {
            "name": self.name,
            "family": self.family,
            "citation": cit,
            "reference_impl": self.reference_impl,
            "tuning_budget": self.tuning_budget.to_dict(),
            "param_budget_ratio_bounds": [float(low), None if high is None else float(high)],
            "requires_external_pkg": [p.to_dict() for p in self.normalized_external_pkgs()],
            "is_classical_exact": bool(self.is_classical_exact),
            "notes": self.notes,
        }
        assert_strict_json_finite(payload)
        return payload


@dataclass
class FitReport:
    """Standardized, audit-ready record returned by ``BaseBaseline.fit()``."""

    baseline_name: str
    seed: int
    train_wall_clock_sec: float
    inference_latency_ms: float
    param_count: int
    trainable_param_count: int
    flops_per_sample: Optional[int]
    best_val_score: float
    n_tuning_trials: int
    selection_split: str = "val"
    selection_metric: str = "val_loss"
    tuning_wall_clock_sec: Optional[float] = None
    best_hparams: Dict[str, Any] = field(default_factory=dict)
    tuning_certificate: Optional[Dict[str, Any]] = None
    peak_memory_bytes: Optional[int] = None
    op_count_label: str = "FLOPs"
    hardware: Dict[str, Any] = field(default_factory=dict)
    extra_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "baseline_name": self.baseline_name,
            "seed": int(self.seed),
            "train_wall_clock_sec": self.train_wall_clock_sec,
            "inference_latency_ms": self.inference_latency_ms,
            "param_count": self.param_count,
            "trainable_param_count": self.trainable_param_count,
            "flops_per_sample": self.flops_per_sample,
            "op_count_label": self.op_count_label,
            "best_val_score": self.best_val_score,
            "n_tuning_trials": self.n_tuning_trials,
            "selection_split": self.selection_split,
            "selection_metric": self.selection_metric,
            "tuning_wall_clock_sec": self.tuning_wall_clock_sec,
            "best_hparams": self.best_hparams,
            "tuning_certificate": self.tuning_certificate,
            "peak_memory_bytes": self.peak_memory_bytes,
            "hardware": self.hardware,
            "extra_metrics": self.extra_metrics,
        }
        assert_strict_json_finite(payload)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, indent=2, sort_keys=True)


@dataclass(frozen=True)
class ModelBudgetReference:
    """Budget snapshot of our candidate model used for parity enforcement."""

    name: str
    param_count: int
    n_tuning_trials: int
    tuning_wall_clock_sec: Optional[float] = None
    flops_per_sample: Optional[int] = None

    def validate(self) -> None:
        if not isinstance(self.name, str) or _is_placeholder(self.name):
            raise ContractViolationError(f"Reference model name must be non-empty, got {self.name!r}.")
        if isinstance(self.param_count, bool) or not isinstance(self.param_count, int) or self.param_count <= 0:
            raise ContractViolationError(
                f"Reference model param_count must be positive int, got {self.param_count!r}."
            )
        if (
            isinstance(self.n_tuning_trials, bool)
            or not isinstance(self.n_tuning_trials, int)
            or self.n_tuning_trials < 0
        ):
            raise ContractViolationError(
                f"Reference model n_tuning_trials must be non-negative int, got {self.n_tuning_trials!r}."
            )
        if self.tuning_wall_clock_sec is not None:
            if not _is_finite_real(self.tuning_wall_clock_sec) or float(self.tuning_wall_clock_sec) < 0.0:
                raise ContractViolationError(
                    "Reference tuning_wall_clock_sec must be finite >= 0."
                )
        if self.flops_per_sample is not None:
            if (
                isinstance(self.flops_per_sample, bool)
                or not isinstance(self.flops_per_sample, int)
                or self.flops_per_sample < 0
            ):
                raise ContractViolationError(
                    "Reference flops_per_sample must be non-negative int."
                )


@dataclass
class ValidationResult:
    """Structured result emitted by ``ZeroStrawmanValidator``."""

    baseline_name: str
    passed: bool
    violations: List[str]
    warnings: List[str]
    checks: Dict[str, bool]
    param_ratio: Optional[float] = None
    compute_ratio: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "baseline_name": self.baseline_name,
            "passed": self.passed,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
            "checks": dict(self.checks),
            "param_ratio": self.param_ratio,
            "compute_ratio": self.compute_ratio,
        }
        assert_strict_json_finite(payload)
        return payload


# ---------------------------------------------------------------------------
# Zero-Strawman Validator
# ---------------------------------------------------------------------------

class ZeroStrawmanValidator:
    """Programmatically audits baselines and FitReports for fairness.

    By default:
      * Citations and official reference implementations are strictly required.
      * Any test-split name or metric appearing in selection or tuning metadata
        immediately raises ``TestSetLeakageError``.
      * Baseline HPO trial count must be ``>= reference.n_tuning_trials``
        (unless ``allow_zero_hparam_exact=True`` AND the baseline is an exact
        parameter-free classical/analytical algorithm).
      * Parameter count, FLOPs/op-count, train wall-clock time, and inference
        latency must all be logged and strictly finite.
      * Under-parameterized baselines (below ``param_budget_ratio_bounds[0]``)
        are flagged unless ``spec.is_classical_exact`` is True.
    """

    def __init__(
        self,
        *,
        enforce_wall_clock_parity: bool = False,
        min_compute_ratio: Optional[float] = None,
        allow_zero_hparam_exact: bool = False,
    ) -> None:
        self.enforce_wall_clock_parity = enforce_wall_clock_parity
        self.min_compute_ratio = min_compute_ratio
        self.allow_zero_hparam_exact = allow_zero_hparam_exact

    def validate_spec(self, spec: BaselineSpec) -> ValidationResult:
        """Validate a baseline declaration before registration or execution."""
        violations: List[str] = []
        warnings: List[str] = []
        checks = {
            "citation_valid": False,
            "no_test_leakage_spec": False,
            "schema_valid": False,
        }
        try:
            spec.validate()
            checks["citation_valid"] = True
            checks["no_test_leakage_spec"] = True
            checks["schema_valid"] = True
        except MissingCitationError as exc:
            violations.append(str(exc))
            raise
        except TestSetLeakageError as exc:
            violations.append(str(exc))
            raise
        except ContractViolationError as exc:
            violations.append(str(exc))
            raise

        dep_status = spec.check_external_deps(raise_on_missing=False)
        if not dep_status["all_ok"]:
            missing = [p["name"] for p in dep_status["packages"] if not (p["available"] and p["version_ok"])]
            warnings.append(f"Optional/external dependencies not satisfied locally: {missing}")

        return ValidationResult(
            baseline_name=spec.name,
            passed=(len(violations) == 0),
            violations=violations,
            warnings=warnings,
            checks=checks,
        )

    def _audit_tuning_certificate(self, cert: Mapping[str, Any]) -> None:
        """Check nested tuning certificate dict for test-split leakage."""
        split = cert.get("selection_split")
        if split is not None:
            assert_no_test_leakage(split_name=str(split), context="tuning_certificate")
        metric = cert.get("metric_name")
        if metric is not None:
            assert_no_test_leakage(metric_name=str(metric), context="tuning_certificate")
        trials = cert.get("trials")
        if isinstance(trials, Sequence) and not isinstance(trials, (str, bytes)):
            for idx, trial in enumerate(trials):
                if isinstance(trial, Mapping):
                    extra = trial.get("extra_metrics")
                    if isinstance(extra, Mapping):
                        assert_no_test_leakage(
                            metric_keys=list(extra.keys()),
                            context=f"tuning_certificate.trials[{idx}].extra_metrics",
                        )
                    if "test_score" in trial or "test_loss" in trial or "test_acc" in trial:
                        raise TestSetLeakageError(
                            f"tuning_certificate.trials[{idx}] contains forbidden test-split score."
                        )
        # Also catch top-level forbidden keys such as 'test_split' or 'test_score'
        for key in cert.keys():
            if contains_test_token(str(key)):
                raise TestSetLeakageError(
                    f"tuning_certificate contains forbidden key '{key}'."
                )

    def validate_comparison(
        self,
        spec: BaselineSpec,
        report: FitReport,
        reference: ModelBudgetReference,
        *,
        raise_on_error: bool = True,
    ) -> ValidationResult:
        """Validate a fitted baseline ``report`` against ``reference`` model budget."""
        reference.validate()
        violations: List[str] = []
        warnings: List[str] = []
        checks = {
            "citation_present": False,
            "val_only_selection": False,
            "hpo_budget_parity": False,
            "profiling_logged": False,
            "param_compute_parity": False,
            "finite_json_clean": False,
        }
        param_ratio: Optional[float] = None
        compute_ratio: Optional[float] = None

        # (a) Citation & reference implementation
        try:
            spec.validate()
            checks["citation_present"] = True
        except TestSetLeakageError:
            raise
        except ContractViolationError as exc:
            violations.append(f"[citation/spec] {exc}")

        # (b1) STRICT validation-only selection check (ALWAYS raises on leakage!)
        assert_no_test_leakage(
            split_name=report.selection_split,
            metric_name=report.selection_metric,
            context=f"FitReport({spec.name})",
        )
        if report.tuning_certificate is not None:
            if not isinstance(report.tuning_certificate, Mapping):
                violations.append("[tuning] tuning_certificate must be a mapping when provided.")
            else:
                self._audit_tuning_certificate(report.tuning_certificate)
        checks["val_only_selection"] = True

        # Name match sanity
        if report.baseline_name != spec.name:
            violations.append(
                f"[spec] FitReport.baseline_name '{report.baseline_name}' != spec.name '{spec.name}'."
            )

        # (b2) HPO tuning budget parity
        hpo_ok = True
        exempt_exact_zero_hparam = (
            self.allow_zero_hparam_exact
            and spec.is_classical_exact
            and spec.family in EXACT_CLASSICAL_FAMILIES
        )
        if (
            isinstance(report.n_tuning_trials, bool)
            or not isinstance(report.n_tuning_trials, int)
            or report.n_tuning_trials < 0
        ):
            violations.append(f"[hpo] n_tuning_trials must be non-negative int, got {report.n_tuning_trials!r}.")
            hpo_ok = False
        elif not exempt_exact_zero_hparam:
            if report.n_tuning_trials < reference.n_tuning_trials:
                violations.append(
                    f"[hpo] Unequal HPO tuning budget: baseline ran {report.n_tuning_trials} trials "
                    f"< reference model's {reference.n_tuning_trials} trials."
                )
                hpo_ok = False
            if report.n_tuning_trials < spec.tuning_budget.n_trials:
                violations.append(
                    f"[hpo] Baseline ran {report.n_tuning_trials} trials < its declared spec "
                    f"budget {spec.tuning_budget.n_trials}."
                )
                hpo_ok = False
        if report.tuning_certificate is not None and isinstance(report.tuning_certificate, Mapping):
            cert_trials = report.tuning_certificate.get("n_trials_completed")
            if isinstance(cert_trials, int) and cert_trials != report.n_tuning_trials:
                violations.append(
                    f"[hpo] FitReport.n_tuning_trials ({report.n_tuning_trials}) does not match "
                    f"tuning_certificate.n_trials_completed ({cert_trials})."
                )
                hpo_ok = False
        if (
            reference.tuning_wall_clock_sec is not None
            and report.tuning_wall_clock_sec is not None
            and _is_finite_real(report.tuning_wall_clock_sec)
        ):
            if float(report.tuning_wall_clock_sec) < float(reference.tuning_wall_clock_sec):
                msg = (
                    f"[hpo] Baseline tuning wall-clock {report.tuning_wall_clock_sec:.2f}s "
                    f"< reference {reference.tuning_wall_clock_sec:.2f}s."
                )
                if self.enforce_wall_clock_parity and not exempt_exact_zero_hparam:
                    violations.append(msg)
                    hpo_ok = False
                else:
                    warnings.append(msg)
        elif self.enforce_wall_clock_parity and reference.tuning_wall_clock_sec is not None and not exempt_exact_zero_hparam:
            violations.append("[hpo] tuning_wall_clock_sec must be logged when wall-clock parity is enforced.")
            hpo_ok = False
        checks["hpo_budget_parity"] = hpo_ok

        # (c) Required profiling metrics & strict JSON finiteness
        prof_ok = True
        if (
            isinstance(report.trainable_param_count, bool)
            or not isinstance(report.trainable_param_count, int)
            or report.trainable_param_count < 0
        ):
            violations.append(
                f"[profiling] trainable_param_count must be non-negative int, got {report.trainable_param_count!r}."
            )
            prof_ok = False
        if (
            isinstance(report.param_count, bool)
            or not isinstance(report.param_count, int)
            or report.param_count < 0
        ):
            violations.append(
                f"[profiling] param_count must be non-negative int, got {report.param_count!r}."
            )
            prof_ok = False
        if prof_ok and report.trainable_param_count > report.param_count:
            violations.append(
                f"[profiling] trainable_param_count ({report.trainable_param_count}) "
                f"exceeds total param_count ({report.param_count})."
            )
            prof_ok = False

        if report.flops_per_sample is None:
            violations.append("[profiling] flops_per_sample (or op-count) must be logged (got None).")
            prof_ok = False
        elif (
            isinstance(report.flops_per_sample, bool)
            or not isinstance(report.flops_per_sample, int)
            or report.flops_per_sample < 0
        ):
            violations.append(
                f"[profiling] flops_per_sample must be non-negative int, got {report.flops_per_sample!r}."
            )
            prof_ok = False
        elif report.flops_per_sample == 0 and not spec.is_classical_exact:
            violations.append(
                "[profiling] flops_per_sample must be > 0 for learned/iterative baselines."
            )
            prof_ok = False

        if not _is_finite_real(report.train_wall_clock_sec) or float(report.train_wall_clock_sec) < 0.0:
            violations.append(
                f"[profiling] train_wall_clock_sec must be finite >= 0, got {report.train_wall_clock_sec!r}."
            )
            prof_ok = False
        elif float(report.train_wall_clock_sec) == 0.0 and not spec.is_classical_exact:
            violations.append(
                "[profiling] train_wall_clock_sec must be > 0 for trained baselines."
            )
            prof_ok = False

        if not _is_finite_real(report.inference_latency_ms) or float(report.inference_latency_ms) <= 0.0:
            violations.append(
                f"[profiling] inference_latency_ms must be finite > 0, got {report.inference_latency_ms!r}."
            )
            prof_ok = False

        if not _is_finite_real(report.best_val_score):
            violations.append(
                f"[profiling] best_val_score must be finite (no NaN/Inf), got {report.best_val_score!r}."
            )
            prof_ok = False
        checks["profiling_logged"] = prof_ok

        # Strict JSON finiteness audit over entire report
        try:
            report.to_dict()
            checks["finite_json_clean"] = True
        except (ValueError, TypeError) as exc:
            violations.append(f"[json] Report failed strict allow_nan=False validation: {exc}")

        # (d) Parameter & compute parity check
        parity_ok = True
        if spec.is_classical_exact and spec.family in EXACT_CLASSICAL_FAMILIES:
            # Exempt from parameter parity by design
            parity_ok = True
        else:
            low, high = spec.param_budget_ratio_bounds
            if (
                isinstance(report.trainable_param_count, int)
                and not isinstance(report.trainable_param_count, bool)
                and report.trainable_param_count >= 0
            ):
                param_ratio = float(report.trainable_param_count) / float(reference.param_count)
                if report.trainable_param_count == 0:
                    violations.append(
                        "[parity] Learned baseline has 0 trainable parameters (not marked is_classical_exact)."
                    )
                    parity_ok = False
                elif param_ratio < float(low):
                    violations.append(
                        f"[parity] Under-parameterized baseline: trainable_param_count="
                        f"{report.trainable_param_count} vs reference={reference.param_count} "
                        f"(ratio={param_ratio:.4f} < min_bound={float(low):.4f})."
                    )
                    parity_ok = False
                elif high is not None and param_ratio > float(high):
                    violations.append(
                        f"[parity] Over-budget baseline outside declared bounds: "
                        f"ratio={param_ratio:.4f} > max_bound={float(high):.4f}."
                    )
                    parity_ok = False
            else:
                parity_ok = False

            if (
                reference.flops_per_sample is not None
                and reference.flops_per_sample > 0
                and isinstance(report.flops_per_sample, int)
                and not isinstance(report.flops_per_sample, bool)
                and report.flops_per_sample >= 0
            ):
                compute_ratio = float(report.flops_per_sample) / float(reference.flops_per_sample)
                if self.min_compute_ratio is not None and compute_ratio < self.min_compute_ratio:
                    violations.append(
                        f"[parity] Under-compute baseline: flops_per_sample={report.flops_per_sample} "
                        f"vs reference={reference.flops_per_sample} "
                        f"(ratio={compute_ratio:.4f} < min_compute_ratio={self.min_compute_ratio:.4f})."
                    )
                    parity_ok = False
                elif compute_ratio < 0.25:
                    warnings.append(
                        f"[parity] Baseline FLOPs ratio ({compute_ratio:.4f}) is notably lower than reference."
                    )
        checks["param_compute_parity"] = parity_ok

        passed = len(violations) == 0
        result = ValidationResult(
            baseline_name=spec.name,
            passed=passed,
            violations=violations,
            warnings=warnings,
            checks=checks,
            param_ratio=param_ratio,
            compute_ratio=compute_ratio,
        )
        if raise_on_error and not passed:
            raise StrawmanViolationError(spec.name, violations)
        return result

    def validate_suite(
        self,
        entries: Sequence[Tuple[BaselineSpec, FitReport]],
        reference: ModelBudgetReference,
        *,
        raise_on_error: bool = True,
    ) -> Dict[str, Any]:
        """Validate a full suite of baselines and return an audit-ready JSON dict."""
        if not entries:
            raise ContractViolationError("Cannot validate an empty baseline suite.")
        results: List[Dict[str, Any]] = []
        all_passed = True
        for spec, report in entries:
            res = self.validate_comparison(spec, report, reference, raise_on_error=raise_on_error)
            all_passed = all_passed and res.passed
            results.append(res.to_dict())
        payload = {
            "reference": {
                "name": reference.name,
                "param_count": reference.param_count,
                "n_tuning_trials": reference.n_tuning_trials,
                "tuning_wall_clock_sec": reference.tuning_wall_clock_sec,
                "flops_per_sample": reference.flops_per_sample,
            },
            "all_passed": all_passed,
            "n_baselines": len(results),
            "results": results,
        }
        assert_strict_json_finite(payload)
        return payload
