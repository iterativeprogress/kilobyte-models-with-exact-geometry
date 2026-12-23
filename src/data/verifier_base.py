"""Exact mathematical/physical verification certificates and reusable checks."""

from __future__ import annotations

import abc
import array
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_MAX_REPORTED_INDICES = 20
_UPPER_BOUND_METRICS = frozenset({"mse", "mae", "rel_l2", "max_abs"})
_LOWER_BOUND_METRICS = frozenset({"exact_match_rate"})
_ALL_ERROR_METRICS = _UPPER_BOUND_METRICS | _LOWER_BOUND_METRICS
_METRIC_ALIASES = {
    "mse": "mse",
    "mae": "mae",
    "rel_l2": "rel_l2",
    "rel_l2_error": "rel_l2",
    "max_abs": "max_abs",
    "max_abs_error": "max_abs",
    "exact_match_rate": "exact_match_rate",
    "exact_match": "exact_match_rate",
}


def _utc_now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key at {path} must be str, got {type(k).__qualname__}")
            _assert_json_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_json_finite(item, f"{path}[{i}]")
        return
    raise TypeError(f"Unsupported JSON value type at {path}: {type(obj).__qualname__}")


def _canonical_json(obj: Any) -> str:
    _assert_json_finite(obj)
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json_strict_atomic(path: Union[str, Path], payload: Any) -> str:
    _assert_json_finite(payload)
    encoded = (json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return hashlib.sha256(encoded).hexdigest()


def _extract_shape_and_flat_floats(values: Any) -> Tuple[Optional[Tuple[int, ...]], List[float]]:
    """Flatten scalars, nested sequences, NumPy arrays, or Torch tensors to float list."""
    np = sys.modules.get("numpy")
    if np is not None and isinstance(values, np.ndarray):
        return (
            tuple(int(d) for d in values.shape),
            [float(x) for x in values.ravel().tolist()],
        )

    torch = sys.modules.get("torch")
    if torch is not None and isinstance(values, torch.Tensor):
        cpu_t = values.detach().cpu().contiguous()
        shape = tuple(int(d) for d in cpu_t.shape)
        vals = cpu_t.reshape(-1).tolist()
        return shape, [float(x) for x in vals]

    if isinstance(values, array.array):
        return (len(values),), [float(x) for x in values]

    if isinstance(values, bool):
        return (), [float(values)]
    if isinstance(values, (int, float)):
        return (), [float(values)]
    if np is not None and isinstance(values, (np.bool_, np.integer, np.floating)):
        return (), [float(values)]

    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"Expected numeric values/sequence/array, got {type(values).__qualname__}")

    if isinstance(values, Sequence):
        if len(values) == 0:
            return (0,), []
        sub_results = [_extract_shape_and_flat_floats(v) for v in values]
        first_shape = sub_results[0][0]
        uniform = first_shape is not None and all(s == first_shape for s, _ in sub_results)
        shape: Optional[Tuple[int, ...]] = (len(values),) + first_shape if uniform else None
        flat: List[float] = []
        for _, part in sub_results:
            flat.extend(part)
        return shape, flat

    # Generic iterable fallback (e.g., generator)
    items = list(values)
    return _extract_shape_and_flat_floats(items)


def _flatten_floats(values: Any) -> List[float]:
    _, flat = _extract_shape_and_flat_floats(values)
    return flat


def _validate_finite_float_param(val: Any, name: str, *, non_negative: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__qualname__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if non_negative and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval}")
    return fval


def _non_finite_stats(vals: Sequence[float]) -> Dict[str, Any]:
    nan_count = 0
    pos_inf_count = 0
    neg_inf_count = 0
    bad_indices: List[int] = []
    for idx, x in enumerate(vals):
        if math.isnan(x):
            nan_count += 1
            if len(bad_indices) < _MAX_REPORTED_INDICES:
                bad_indices.append(idx)
        elif math.isinf(x):
            if x > 0:
                pos_inf_count += 1
            else:
                neg_inf_count += 1
            if len(bad_indices) < _MAX_REPORTED_INDICES:
                bad_indices.append(idx)
    total_bad = nan_count + pos_inf_count + neg_inf_count
    return {
        "total_count": len(vals),
        "finite_count": len(vals) - total_bad,
        "non_finite_count": total_bad,
        "nan_count": nan_count,
        "pos_inf_count": pos_inf_count,
        "neg_inf_count": neg_inf_count,
        "non_finite_indices_sample": bad_indices,
    }


@dataclasses.dataclass
class VerificationCheck:
    """Result of a single exact verification check, strictly JSON-finite."""

    name: str
    passed: bool
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    details: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("VerificationCheck.name must be a non-empty string")
        self.passed = bool(self.passed)
        if self.metric_value is not None:
            self.metric_value = _validate_finite_float_param(self.metric_value, "metric_value")
        if self.threshold is not None:
            self.threshold = _validate_finite_float_param(self.threshold, "threshold")
        _assert_json_finite(self.details, path=f"VerificationCheck({self.name}).details")

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": self.name,
            "passed": self.passed,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "details": self.details,
        }
        _assert_json_finite(payload)
        return payload

    def to_json(self) -> str:
        payload = self.to_dict()
        return json.dumps(payload, allow_nan=False, indent=2, sort_keys=True)


@dataclasses.dataclass
class VerificationCertificate:
    """Signed strict-JSON certificate aggregating one or more verification checks."""

    verifier_name: str
    subject_id: str
    passed: bool
    checks: List[VerificationCheck]
    created_utc: str = dataclasses.field(default_factory=_utc_now_iso)
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)
    certificate_sha256: str = ""
    schema_version: str = "1.0"

    def _core_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "verifier_name": self.verifier_name,
            "subject_id": self.subject_id,
            "passed": bool(self.passed),
            "created_utc": self.created_utc,
            "metadata": self.metadata,
            "checks": [c.to_dict() for c in self.checks],
        }
        _assert_json_finite(payload)
        return payload

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)
        _assert_json_finite(self.metadata, path="VerificationCertificate.metadata")
        if not self.certificate_sha256:
            self.certificate_sha256 = _sha256_text(_canonical_json(self._core_dict()))

    def verify_integrity(self) -> bool:
        return self.certificate_sha256 == _sha256_text(_canonical_json(self._core_dict()))

    def to_dict(self) -> Dict[str, Any]:
        payload = self._core_dict()
        payload["certificate_sha256"] = self.certificate_sha256
        _assert_json_finite(payload)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, indent=2, sort_keys=True)

    def save_json(self, path: Union[str, Path]) -> str:
        return _write_json_strict_atomic(path, self.to_dict())


def check_finite_no_nan(values: Any, name: str = "finite_no_nan") -> VerificationCheck:
    """Verify that every element in ``values`` is finite (no NaN, +Inf, or -Inf)."""
    flat = _flatten_floats(values)
    if not flat:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=0.0,
            details={"error": "empty input", "total_count": 0},
        )
    stats = _non_finite_stats(flat)
    bad = stats["non_finite_count"]
    return VerificationCheck(
        name=name,
        passed=(bad == 0),
        metric_value=float(bad),
        threshold=0.0,
        details=stats,
    )


def check_norm_conservation(
    norms: Any,
    target: float = 1.0,
    tol: float = 1e-6,
    name: str = "norm_conservation",
) -> VerificationCheck:
    """Verify ``max_k |norms[k] - target| <= tol`` with zero non-finite entries."""
    target_val = _validate_finite_float_param(target, "target")
    tol_val = _validate_finite_float_param(tol, "tol", non_negative=True)
    flat = _flatten_floats(norms)
    if not flat:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=tol_val,
            details={"error": "empty input", "target": target_val},
        )
    nf = _non_finite_stats(flat)
    if nf["non_finite_count"] > 0:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=tol_val,
            details={"error": "non-finite values detected", "target": target_val, **nf},
        )

    max_drift = -1.0
    worst_idx = 0
    sum_drift = 0.0
    for idx, val in enumerate(flat):
        drift = abs(val - target_val)
        sum_drift += drift
        if drift > max_drift:
            max_drift = drift
            worst_idx = idx
    return VerificationCheck(
        name=name,
        passed=(max_drift <= tol_val),
        metric_value=max_drift,
        threshold=tol_val,
        details={
            "target": target_val,
            "count": len(flat),
            "mean_abs_drift": sum_drift / len(flat),
            "min_norm": min(flat),
            "max_norm": max(flat),
            "worst_index": worst_idx,
        },
    )


def check_monotonic_lyapunov(
    energies: Any,
    tol: float = 1e-7,
    name: str = "monotonic_lyapunov",
) -> VerificationCheck:
    """Verify Lyapunov monotonicity: ``E_{k+1} <= E_k + tol`` for all ``k``."""
    tol_val = _validate_finite_float_param(tol, "tol", non_negative=True)
    flat = _flatten_floats(energies)
    if not flat:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=tol_val,
            details={"error": "empty input"},
        )
    nf = _non_finite_stats(flat)
    if nf["non_finite_count"] > 0:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=tol_val,
            details={"error": "non-finite values detected", **nf},
        )

    if len(flat) == 1:
        return VerificationCheck(
            name=name,
            passed=True,
            metric_value=0.0,
            threshold=tol_val,
            details={
                "steps": 0,
                "violation_count": 0,
                "violation_indices_sample": [],
                "energy_start": flat[0],
                "energy_end": flat[0],
            },
        )

    max_delta: Optional[float] = None
    worst_step = 0
    violations: List[int] = []
    violation_count = 0
    for k in range(len(flat) - 1):
        delta = flat[k + 1] - flat[k]
        if max_delta is None or delta > max_delta:
            max_delta = delta
            worst_step = k
        if delta > tol_val:
            violation_count += 1
            if len(violations) < _MAX_REPORTED_INDICES:
                violations.append(k)

    assert max_delta is not None
    return VerificationCheck(
        name=name,
        passed=(violation_count == 0),
        metric_value=max_delta,
        threshold=tol_val,
        details={
            "steps": len(flat) - 1,
            "violation_count": violation_count,
            "violation_indices_sample": violations,
            "worst_step": worst_step,
            "energy_start": flat[0],
            "energy_end": flat[-1],
            "net_change": flat[-1] - flat[0],
        },
    )


def check_invariant_conservation(
    values: Any,
    tol: float = 1e-6,
    *,
    reference: Optional[float] = None,
    name: str = "invariant_conservation",
) -> VerificationCheck:
    """Verify conservation of a scalar invariant (energy, Casimir, helicity, etc.)."""
    tol_val = _validate_finite_float_param(tol, "tol", non_negative=True)
    ref_override = None
    if reference is not None:
        ref_override = _validate_finite_float_param(reference, "reference")

    flat = _flatten_floats(values)
    if not flat:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=tol_val,
            details={"error": "empty input"},
        )
    nf = _non_finite_stats(flat)
    if nf["non_finite_count"] > 0:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=tol_val,
            details={"error": "non-finite values detected", **nf},
        )

    ref_val = flat[0] if ref_override is None else ref_override
    max_drift = -1.0
    worst_idx = 0
    for idx, val in enumerate(flat):
        drift = abs(val - ref_val)
        if drift > max_drift:
            max_drift = drift
            worst_idx = idx
    denom = max(abs(ref_val), 1e-12)
    rel_max_drift = max_drift / denom
    return VerificationCheck(
        name=name,
        passed=(max_drift <= tol_val),
        metric_value=max_drift,
        threshold=tol_val,
        details={
            "reference": ref_val,
            "count": len(flat),
            "min_value": min(flat),
            "max_value": max(flat),
            "span": max(flat) - min(flat),
            "rel_max_drift": rel_max_drift,
            "worst_index": worst_idx,
        },
    )


def _normalize_metric_bounds(
    metrics: Optional[Union[Mapping[str, Any], Sequence[str]]],
) -> Tuple[Dict[str, float], List[str]]:
    if metrics is None:
        return {}, sorted(_ALL_ERROR_METRICS)
    if isinstance(metrics, Mapping):
        bounds: Dict[str, float] = {}
        for raw_key, raw_bound in metrics.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"metric key must be str, got {type(raw_key).__qualname__}")
            norm_key = raw_key.lower().strip().replace("-", "_")
            canon = _METRIC_ALIASES.get(norm_key)
            if canon is None:
                raise ValueError(
                    f"Unknown metric {raw_key!r}; supported: {sorted(_ALL_ERROR_METRICS)}"
                )
            bval = _validate_finite_float_param(raw_bound, f"metrics[{raw_key!r}]", non_negative=True)
            if canon == "exact_match_rate" and bval > 1.0:
                raise ValueError(f"exact_match_rate bound must be in [0, 1], got {bval}")
            bounds[canon] = bval
        return bounds, sorted(_ALL_ERROR_METRICS)
    if isinstance(metrics, Sequence) and not isinstance(metrics, (str, bytes)):
        requested: List[str] = []
        for raw_key in metrics:
            norm_key = str(raw_key).lower().strip().replace("-", "_")
            canon = _METRIC_ALIASES.get(norm_key)
            if canon is None:
                raise ValueError(
                    f"Unknown metric {raw_key!r}; supported: {sorted(_ALL_ERROR_METRICS)}"
                )
            if canon not in requested:
                requested.append(canon)
        return {}, requested
    raise TypeError(f"metrics must be a Mapping, Sequence[str], or None, got {type(metrics).__qualname__}")


def check_exact_error_bounds(
    pred: Any,
    target: Any,
    metrics: Optional[Union[Mapping[str, Any], Sequence[str]]] = None,
    *,
    exact_tol: float = 0.0,
    name: str = "exact_error_bounds",
) -> VerificationCheck:
    """Compute MSE, MAE, rel-L2, max-abs, and exact-match rate against bounds.

    ``metrics`` may be a dict of thresholds (upper bounds for ``mse``, ``mae``,
    ``rel_l2``, ``max_abs``; lower bound for ``exact_match_rate``), a sequence of
    metric names to compute without thresholds, or ``None`` to report all five.
    """
    exact_tol_val = _validate_finite_float_param(exact_tol, "exact_tol", non_negative=True)
    bounds, report_keys = _normalize_metric_bounds(metrics)

    pred_shape, pred_flat = _extract_shape_and_flat_floats(pred)
    target_shape, target_flat = _extract_shape_and_flat_floats(target)

    if pred_shape is not None and target_shape is not None and pred_shape != target_shape:
        raise ValueError(f"Shape mismatch: pred has shape {pred_shape}, target has shape {target_shape}")
    if len(pred_flat) != len(target_flat):
        raise ValueError(f"Length mismatch: pred has {len(pred_flat)} elements, target has {len(target_flat)}")
    if not pred_flat:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=None,
            details={"error": "empty input"},
        )

    nf_pred = _non_finite_stats(pred_flat)
    nf_target = _non_finite_stats(target_flat)
    if nf_pred["non_finite_count"] > 0 or nf_target["non_finite_count"] > 0:
        return VerificationCheck(
            name=name,
            passed=False,
            metric_value=None,
            threshold=None,
            details={
                "error": "non-finite values detected",
                "pred_non_finite": nf_pred,
                "target_non_finite": nf_target,
            },
        )

    n = len(pred_flat)
    sq_err_sum = 0.0
    abs_err_sum = 0.0
    target_sq_sum = 0.0
    max_abs = 0.0
    exact_matches = 0

    for p, t in zip(pred_flat, target_flat):
        diff = p - t
        abs_diff = abs(diff)
        sq_err_sum += diff * diff
        abs_err_sum += abs_diff
        target_sq_sum += t * t
        if abs_diff > max_abs:
            max_abs = abs_diff
        if abs_diff <= exact_tol_val:
            exact_matches += 1

    mse = sq_err_sum / n
    mae = abs_err_sum / n
    exact_match_rate = exact_matches / n
    diff_norm = math.sqrt(sq_err_sum)
    target_norm = math.sqrt(target_sq_sum)

    rel_l2: Optional[float]
    rel_l2_zero_target = False
    if target_norm == 0.0:
        if diff_norm == 0.0:
            rel_l2 = 0.0
        else:
            rel_l2 = None
            rel_l2_zero_target = True
    else:
        rel_l2 = diff_norm / target_norm

    all_computed: Dict[str, Optional[float]] = {
        "mse": mse,
        "mae": mae,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "exact_match_rate": exact_match_rate,
    }

    bound_results: Dict[str, Dict[str, Any]] = {}
    all_passed = True
    for key, bound in bounds.items():
        val = all_computed[key]
        if key in _LOWER_BOUND_METRICS:
            ok = val is not None and val >= bound
            op = ">="
        else:
            ok = val is not None and val <= bound
            op = "<="
        bound_results[key] = {
            "value": val,
            "op": op,
            "bound": bound,
            "passed": ok,
        }
        if not ok:
            all_passed = False

    reported = {k: all_computed[k] for k in report_keys}
    primary_threshold = bounds.get("max_abs")
    details: Dict[str, Any] = {
        "count": n,
        "exact_tol": exact_tol_val,
        "metrics": reported,
        "bounds": bound_results,
        "rel_l2_undefined_zero_target": rel_l2_zero_target,
    }
    if pred_shape is not None:
        details["shape"] = list(pred_shape)

    return VerificationCheck(
        name=name,
        passed=all_passed,
        metric_value=max_abs,
        threshold=primary_threshold,
        details=details,
    )


class ExactVerifier(abc.ABC):
    """Abstract base verifier bundling reusable exact conservation/error checks."""

    @property
    def name(self) -> str:
        return type(self).__name__

    check_finite_no_nan = staticmethod(check_finite_no_nan)
    check_norm_conservation = staticmethod(check_norm_conservation)
    check_monotonic_lyapunov = staticmethod(check_monotonic_lyapunov)
    check_invariant_conservation = staticmethod(check_invariant_conservation)
    check_exact_error_bounds = staticmethod(check_exact_error_bounds)

    def build_certificate(
        self,
        checks: Sequence[VerificationCheck],
        *,
        subject_id: str = "sample",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> VerificationCertificate:
        check_list = list(checks)
        passed = bool(check_list) and all(c.passed for c in check_list)
        meta = dict(metadata) if metadata is not None else {}
        return VerificationCertificate(
            verifier_name=self.name,
            subject_id=subject_id,
            passed=passed,
            checks=check_list,
            metadata=meta,
        )

    @abc.abstractmethod
    def verify(
        self,
        prediction: Any,
        reference: Any,
        *,
        subject_id: str = "sample",
        **kwargs: Any,
    ) -> VerificationCertificate:
        """Run domain-specific verification and return a signed certificate."""
