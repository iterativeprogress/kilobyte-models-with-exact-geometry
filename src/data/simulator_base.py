"""Abstract float64 ground-truth simulator interface and TEST_ONLY rotor."""

from __future__ import annotations

import abc
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Tuple

from .seeding import derive_split_seed

Vec3 = Tuple[float, float, float]


def compute_convergence_orders(
    dt_list: Sequence[float],
    errors: Sequence[float],
) -> Dict[str, Any]:
    """Estimate numerical convergence order from paired ``(dt, error)`` samples."""
    if len(dt_list) != len(errors):
        raise ValueError(f"dt_list length ({len(dt_list)}) != errors length ({len(errors)})")
    if len(dt_list) < 2:
        raise ValueError("Need at least 2 step sizes to compute convergence order")

    pairs: List[Tuple[float, float]] = []
    for dt_raw, err_raw in zip(dt_list, errors):
        dt = float(dt_raw)
        err = float(err_raw)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Step size dt must be finite and > 0, got {dt_raw!r}")
        if not math.isfinite(err) or err < 0.0:
            raise ValueError(f"Error must be finite and >= 0, got {err_raw!r}")
        pairs.append((dt, err))

    pairs.sort(key=lambda pair: pair[0], reverse=True)
    dts = [p[0] for p in pairs]
    errs = [p[1] for p in pairs]
    for i in range(len(dts) - 1):
        if dts[i] == dts[i + 1]:
            raise ValueError(f"Duplicate step size dt={dts[i]} in dt_list")

    pairwise_orders: List[OptionalFloat] = []
    for i in range(len(pairs) - 1):
        if errs[i] > 0.0 and errs[i + 1] > 0.0:
            order = math.log(errs[i] / errs[i + 1]) / math.log(dts[i] / dts[i + 1])
            pairwise_orders.append(order if math.isfinite(order) else None)
        else:
            pairwise_orders.append(None)

    positive = [(math.log(dt), math.log(err)) for dt, err in pairs if err > 0.0]
    estimated_order: OptionalFloat = None
    if len(positive) >= 2:
        xs = [p[0] for p in positive]
        ys = [p[1] for p in positive]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom > 0.0:
            slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
            if math.isfinite(slope):
                estimated_order = slope

    monotone_decreasing = all(errs[i + 1] <= errs[i] for i in range(len(errs) - 1))
    return {
        "dt_sorted_desc": dts,
        "errors_sorted_desc": errs,
        "pairwise_orders": pairwise_orders,
        "estimated_order": estimated_order,
        "monotone_decreasing": monotone_decreasing,
    }


OptionalFloat = float | None


class ExactGroundTruthSimulator(abc.ABC):
    """Abstract interface for deterministic float64 reference ground-truth solvers."""

    dtype: str = "float64"
    TEST_ONLY: bool = False

    @property
    def name(self) -> str:
        return type(self).__name__

    @abc.abstractmethod
    def generate_sample(self, seed: int, regime: Mapping[str, Any]) -> Dict[str, Any]:
        """Generate one deterministic float64 ground-truth sample for ``(seed, regime)``."""

    def generate_split(
        self,
        master_seed: int,
        split_name: str,
        n_samples: int,
        regime: Mapping[str, Any],
    ) -> List[Dict[str, Any]]:
        """Generate a split using independent SHA-256 derived seeds per sample.

        Returned sample dicts contain only the pure generated payload so
        fingerprinting detects duplicates independent of split labels.
        """
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 0:
            raise ValueError(f"n_samples must be a non-negative int, got {n_samples!r}")
        samples: List[Dict[str, Any]] = []
        for idx in range(n_samples):
            sample_seed = derive_split_seed(master_seed, split_name, index=idx)
            samples.append(self.generate_sample(sample_seed, regime))
        return samples

    @abc.abstractmethod
    def step_convergence_check(
        self,
        sample: Mapping[str, Any],
        dt_list: Sequence[float],
    ) -> Dict[str, Any]:
        """Verify numerical convergence of the ground-truth solver across ``dt_list``."""


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm3(a: Vec3) -> float:
    return math.sqrt(_dot3(a, a))


def _add3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale3(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _sub3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _normalize3(a: Vec3) -> Vec3:
    n = _norm3(a)
    if n == 0.0 or not math.isfinite(n):
        raise ValueError(f"Cannot normalize degenerate vector {a!r}")
    return (a[0] / n, a[1] / n, a[2] / n)


def _rodrigues_rotate(r0: Vec3, omega: Vec3, t: float) -> Vec3:
    """Exact analytical solution to dr/dt = omega x r via Rodrigues' formula."""
    w_norm = _norm3(omega)
    if w_norm == 0.0:
        return r0
    k = _scale3(omega, 1.0 / w_norm)
    theta = w_norm * t
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    k_cross_r = _cross3(k, r0)
    k_dot_r = _dot3(k, r0)
    return (
        r0[0] * cos_t + k_cross_r[0] * sin_t + k[0] * k_dot_r * (1.0 - cos_t),
        r0[1] * cos_t + k_cross_r[1] * sin_t + k[1] * k_dot_r * (1.0 - cos_t),
        r0[2] * cos_t + k_cross_r[2] * sin_t + k[2] * k_dot_r * (1.0 - cos_t),
    )


def _rk4_step(r: Vec3, omega: Vec3, dt: float) -> Vec3:
    k1 = _cross3(omega, r)
    k2 = _cross3(omega, _add3(r, _scale3(k1, 0.5 * dt)))
    k3 = _cross3(omega, _add3(r, _scale3(k2, 0.5 * dt)))
    k4 = _cross3(omega, _add3(r, _scale3(k3, dt)))
    return (
        r[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        r[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        r[2] + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
    )


def _sample_unit_vec(rng: random.Random) -> Vec3:
    while True:
        v = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
        n = _norm3(v)
        if n > 1e-12:
            return (v[0] / n, v[1] / n, v[2] / n)


class HarmonicRotorReferenceSimulator(ExactGroundTruthSimulator):
    """TEST_ONLY pure-Python harmonic precession rotor on S^2.

    Solves ``dr/dt = omega x r`` on ``S^2`` using exact float64 Rodrigues
    rotation for ground-truth trajectories, conserving ``||r||_2 = 1`` and the
    projection invariant ``omega . r`` to machine precision. Used exclusively for
    Phase 1 scaffolding unit tests.
    """

    TEST_ONLY: bool = True
    dtype: str = "float64"

    def generate_sample(self, seed: int, regime: Mapping[str, Any]) -> Dict[str, Any]:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")

        omega_range = regime.get("omega_range", (0.5, 2.0))
        if len(omega_range) != 2:
            raise ValueError(f"omega_range must have length 2, got {omega_range!r}")
        w_min = float(omega_range[0])
        w_max = float(omega_range[1])
        if not (math.isfinite(w_min) and math.isfinite(w_max)) or w_min < 0.0 or w_min > w_max:
            raise ValueError(f"Invalid omega_range: {omega_range!r}")

        horizon = float(regime.get("horizon", 1.0))
        n_steps = int(regime.get("n_steps", 20))
        if not math.isfinite(horizon) or horizon <= 0.0:
            raise ValueError(f"horizon must be finite and > 0, got {horizon!r}")
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")

        rng = random.Random(seed)
        r0 = _sample_unit_vec(rng)
        axis = _sample_unit_vec(rng)
        omega_mag = rng.uniform(w_min, w_max)
        omega = _scale3(axis, omega_mag)

        dt = horizon / float(n_steps)
        times: List[float] = []
        trajectory: List[List[float]] = []
        norms: List[float] = []
        invariants: List[float] = []

        for step in range(n_steps + 1):
            t = horizon if step == n_steps else step * dt
            r_t = _rodrigues_rotate(r0, omega, t)
            times.append(t)
            trajectory.append([r_t[0], r_t[1], r_t[2]])
            norms.append(_norm3(r_t))
            invariants.append(_dot3(omega, r_t))

        return {
            "test_only": True,
            "dtype": self.dtype,
            "r0": [r0[0], r0[1], r0[2]],
            "omega": [omega[0], omega[1], omega[2]],
            "omega_magnitude": omega_mag,
            "horizon": horizon,
            "n_steps": n_steps,
            "dt": dt,
            "times": times,
            "trajectory": trajectory,
            "norms": norms,
            "invariants": invariants,
        }

    def step_convergence_check(
        self,
        sample: Mapping[str, Any],
        dt_list: Sequence[float],
    ) -> Dict[str, Any]:
        """Verify 4th-order RK4 convergence against the exact Rodrigues solution."""
        r0_raw = sample["r0"]
        omega_raw = sample["omega"]
        horizon = float(sample["horizon"])
        if not math.isfinite(horizon) or horizon <= 0.0:
            raise ValueError(f"horizon must be finite and > 0, got {horizon!r}")

        r0 = _normalize3((float(r0_raw[0]), float(r0_raw[1]), float(r0_raw[2])))
        omega: Vec3 = (float(omega_raw[0]), float(omega_raw[1]), float(omega_raw[2]))
        r_exact = _rodrigues_rotate(r0, omega, horizon)
        inv0 = _dot3(omega, r0)

        sorted_dts = sorted((float(dt) for dt in dt_list), reverse=True)
        if len(sorted_dts) < 2:
            raise ValueError("dt_list must contain at least 2 step sizes")
        for dt in sorted_dts:
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError(f"Step size dt must be finite and > 0, got {dt!r}")

        errors: List[float] = []
        max_norm_drifts: List[float] = []
        max_invariant_drifts: List[float] = []

        for dt in sorted_dts:
            r = r0
            t = 0.0
            max_norm_drift = 0.0
            max_inv_drift = 0.0
            while t < horizon:
                h = min(dt, horizon - t)
                if h <= 0.0:
                    break
                r = _rk4_step(r, omega, h)
                t += h
                max_norm_drift = max(max_norm_drift, abs(_norm3(r) - 1.0))
                max_inv_drift = max(max_inv_drift, abs(_dot3(omega, r) - inv0))
            errors.append(_norm3(_sub3(r, r_exact)))
            max_norm_drifts.append(max_norm_drift)
            max_invariant_drifts.append(max_inv_drift)

        order_stats = compute_convergence_orders(sorted_dts, errors)
        est = order_stats["estimated_order"]
        converged = bool(
            order_stats["monotone_decreasing"]
            and est is not None
            and est >= 3.5
        )
        return {
            "simulator": self.name,
            "test_only": True,
            "integrator": "rk4_vs_exact_rodrigues",
            "expected_order": 4.0,
            "horizon": horizon,
            **order_stats,
            "max_norm_drifts": max_norm_drifts,
            "max_invariant_drifts": max_invariant_drifts,
            "converged": converged,
        }
