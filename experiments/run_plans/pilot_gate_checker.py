#!/usr/bin/env python3
"""Automated 5-minute H100 pilot & parity gate checker (stdlib only).

Ingests a pilot telemetry JSON file (--input) and enforces hard PASS/FAIL gates:
  (a) Environment, H100 SXM hardware health, AVX-512 flags & SHA-256 sync
  (b) Recursive allow_nan=False NaN/Inf scan, zero-LayerNorm, norm/invariant
      drift (< 1e-6 fp32 / < 1e-12 fp64), and monotonic Lyapunov descent
  (c) Bare-metal C/AVX-512 & fused sm_90 CUDA vs PyTorch parity
      (max_abs_err < 1e-5, max_rel_err < 1e-4) + ELF .rodata/.bss LUT audit
  (d) Independent domain verifier positive/adversarial self-tests & SOTA
      baseline execution / compute-memory logging / zero-leakage checks
  (e) NVML GPU utilization health (sawtooth host-starvation detection), ETA
      extrapolation, and ORX dollar-cost projection against $35 warn / $50 cap

Exit codes:
  0: PASS (or PASS_WITH_WARNINGS unless --strict-warn is set)
  2: FAIL (hard gate failure, literal NaN/Infinity in JSON, or WARN under --strict-warn)
  1: CLI / I/O / malformed JSON structure error
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Default hard thresholds (aligned with 01_pilot_parity_gate.md)
REQUIRED_AVX512_FLAGS: Tuple[str, ...] = (
    "avx512f",
    "avx512dq",
    "avx512bw",
    "avx512vl",
)
DEFAULT_REQUIRED_BACKENDS: Tuple[str, ...] = ("c_avx512", "cuda_sm90_fused")
MAX_ABS_ERR_LIMIT = 1e-5
MAX_REL_ERR_LIMIT = 1e-4
NORM_DRIFT_FP32_LIMIT = 1e-6
NORM_DRIFT_FP64_LIMIT = 1e-12
LYAPUNOV_TOL_FP32 = 1e-6
LYAPUNOV_TOL_FP64 = 1e-12
UTIL_FAIL_BELOW_PCT = 20.0
UTIL_WARN_BELOW_PCT = 60.0
SAWTOOTH_SWING_PCT = 35.0
SAWTOOTH_DIR_MIN_DIFF_PCT = 25.0
PILOT_WALL_TARGET_SEC = 300.0
PILOT_WALL_HARD_LIMIT_SEC = 900.0
BUDGET_WARN_USD = 35.0
BUDGET_HARD_CAP_USD = 50.0
MIN_RERUN_HEADROOM_WARN_FRAC = 0.25
MIN_RERUN_HEADROOM_TARGET_FRAC = 0.30
EXPECTED_MAIN_MIN_SEEDS = 5


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _scan_nonfinite(obj: Any, path: str = "$") -> List[str]:
    """Recursively scan parsed JSON-like data for NaN or +/-Infinity."""
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_scan_nonfinite(v, f"{path}[{i}]"))
    return bad


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def load_strict_json(raw_text: str) -> Tuple[Optional[Any], Optional[str]]:
    """Parse JSON strictly rejecting NaN/Infinity tokens."""
    try:
        data = json.loads(raw_text, parse_constant=_reject_nonfinite_constant)
    except ValueError as exc:
        msg = str(exc)
        if "Non-finite JSON constant rejected" in msg:
            return None, msg
        return None, f"JSON_PARSE_ERROR: {msg}"
    return data, None


def _make_check(
    name: str,
    status: str,
    observed: Any = None,
    threshold: Any = None,
    detail: str = "",
) -> Dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "observed": observed,
        "threshold": threshold,
        "detail": detail,
    }


def _aggregate_status(checks: Sequence[Dict[str, Any]]) -> str:
    statuses = {c["status"] for c in checks}
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _evaluate_env_gate(data: Dict[str, Any], require_sxm: bool) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    env = data.get("env_hardware_sync")
    if not isinstance(env, dict):
        checks.append(_make_check("env_section_present", "FAIL", type(env).__name__, "dict", "Missing env_hardware_sync"))
        return {"gate": "a_env_hardware_sync", "status": "FAIL", "checks": checks}

    gpu_name = str(env.get("gpu_name", ""))
    gpu_ok = "H100" in gpu_name.upper() and (not require_sxm or "SXM" in gpu_name.upper())
    checks.append(
        _make_check(
            "gpu_model",
            "PASS" if gpu_ok else "FAIL",
            gpu_name,
            "H100 SXM" if require_sxm else "H100",
            "" if gpu_ok else "Expected allocated H100 SXM GPU",
        )
    )

    cc = env.get("compute_capability")
    if isinstance(cc, list) and len(cc) == 2 and all(_is_int(x) for x in cc):
        cc_str = f"{cc[0]}.{cc[1]}"
    else:
        cc_str = str(cc) if cc is not None else ""
    cc_ok = cc_str == "9.0"
    checks.append(
        _make_check(
            "compute_capability",
            "PASS" if cc_ok else "FAIL",
            cc_str,
            "9.0",
            "" if cc_ok else "Expected Hopper sm_90 (9.0)",
        )
    )

    ecc = env.get("ecc_uncorrectable_errors")
    ecc_ok = _is_int(ecc) and ecc == 0
    checks.append(
        _make_check(
            "ecc_uncorrectable_errors",
            "PASS" if ecc_ok else "FAIL",
            ecc,
            0,
            "" if ecc_ok else "Uncorrectable ECC errors must be strictly 0",
        )
    )

    rogue = env.get("rogue_processes_count")
    rogue_ok = _is_int(rogue) and rogue == 0
    checks.append(
        _make_check(
            "rogue_processes_count",
            "PASS" if rogue_ok else "FAIL",
            rogue,
            0,
            "" if rogue_ok else "Pre-existing rogue GPU compute processes detected",
        )
    )

    raw_flags = env.get("cpu_avx512_flags")
    if isinstance(raw_flags, list) and all(isinstance(f, str) for f in raw_flags):
        flag_set = {f.lower().strip() for f in raw_flags}
        missing = [f for f in REQUIRED_AVX512_FLAGS if f not in flag_set]
        flags_ok = len(missing) == 0
        checks.append(
            _make_check(
                "cpu_avx512_flags",
                "PASS" if flags_ok else "FAIL",
                sorted(flag_set.intersection(REQUIRED_AVX512_FLAGS)),
                list(REQUIRED_AVX512_FLAGS),
                "" if flags_ok else f"Missing required AVX-512 flags: {missing}",
            )
        )
    else:
        checks.append(
            _make_check("cpu_avx512_flags", "FAIL", raw_flags, list(REQUIRED_AVX512_FLAGS), "Must be list of CPU flags")
        )

    for tool_key in ("nvcc_version", "gcc_version"):
        val = env.get(tool_key)
        ok = isinstance(val, str) and len(val.strip()) > 0
        checks.append(
            _make_check(tool_key, "PASS" if ok else "FAIL", val, "non-empty version string", "" if ok else f"Missing {tool_key}")
        )

    cuda_ok = env.get("torch_cuda_available") is True
    checks.append(
        _make_check("torch_cuda_available", "PASS" if cuda_ok else "FAIL", env.get("torch_cuda_available"), True)
    )

    sync_ok = env.get("sha256_sync_verified") is True
    mismatches = env.get("sha256_mismatches")
    mm_ok = _is_int(mismatches) and mismatches == 0
    checks.append(
        _make_check(
            "sha256_sync",
            "PASS" if (sync_ok and mm_ok) else "FAIL",
            {"verified": env.get("sha256_sync_verified"), "mismatches": mismatches},
            {"verified": True, "mismatches": 0},
            "" if (sync_ok and mm_ok) else "Code/data SHA-256 sync mismatch or unverified",
        )
    )

    return {"gate": "a_env_hardware_sync", "status": _aggregate_status(checks), "checks": checks}


def _evaluate_smoke_gate(data: Dict[str, Any], nonfinite_hits: List[str]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    checks.append(
        _make_check(
            "recursive_json_finite_scan",
            "PASS" if not nonfinite_hits else "FAIL",
            {"count": len(nonfinite_hits), "hits": nonfinite_hits[:10]},
            {"count": 0},
            "" if not nonfinite_hits else "Detected NaN or Inf values in pilot telemetry payload",
        )
    )

    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    precision = str(meta.get("precision", "fp32")).lower()
    if precision not in ("fp32", "fp64"):
        checks.append(_make_check("precision_mode", "FAIL", precision, "fp32 or fp64", "Unsupported precision mode"))
        precision = "fp32"
    else:
        checks.append(_make_check("precision_mode", "PASS", precision, "fp32 or fp64"))

    smoke = data.get("smoke_numerics_conservation")
    if not isinstance(smoke, dict):
        checks.append(_make_check("smoke_section_present", "FAIL", type(smoke).__name__, "dict", "Missing smoke_numerics_conservation"))
        return {"gate": "b_smoke_numerics_conservation", "status": "FAIL", "checks": checks}

    for flag_key in ("forward_finite", "backward_finite", "zero_nan_inf"):
        val = smoke.get(flag_key)
        checks.append(_make_check(flag_key, "PASS" if val is True else "FAIL", val, True))

    ln_count = smoke.get("layer_norm_count")
    ln_ok = _is_int(ln_count) and ln_count == 0
    checks.append(
        _make_check(
            "zero_layer_norm",
            "PASS" if ln_ok else "FAIL",
            ln_count,
            0,
            "" if ln_ok else "LayerNorm is forbidden in Metriplectic Clifford v2 modules",
        )
    )

    # Check fp32 and fp64 norm/invariant drifts (require the active precision drift field).
    drift_specs = [
        ("norm_drift_fp32", NORM_DRIFT_FP32_LIMIT, precision == "fp32"),
        ("norm_drift_fp64", NORM_DRIFT_FP64_LIMIT, precision == "fp64"),
        ("invariant_drift_fp32", NORM_DRIFT_FP32_LIMIT, False),
        ("invariant_drift_fp64", NORM_DRIFT_FP64_LIMIT, False),
    ]
    for key, limit, required in drift_specs:
        if key not in smoke or smoke[key] is None:
            if required:
                checks.append(_make_check(key, "FAIL", None, f"< {limit:.0e}", f"Missing required {key}"))
            continue
        val = smoke[key]
        if _is_real_number(val) and math.isfinite(float(val)):
            fval = float(val)
            ok = 0.0 <= fval < limit
            checks.append(
                _make_check(
                    key,
                    "PASS" if ok else "FAIL",
                    fval,
                    f"[0, {limit:.0e})",
                    "" if ok else f"Drift {fval:.3e} violates limit < {limit:.0e}",
                )
            )
        else:
            checks.append(_make_check(key, "FAIL", val, f"[0, {limit:.0e})", "Non-numeric or non-finite drift"))

    # Monotonic Lyapunov descent check (supports explicit sequence, boolean flag, or both).
    lyap_tol_raw = smoke.get("lyapunov_tol")
    if lyap_tol_raw is None:
        lyap_tol = LYAPUNOV_TOL_FP64 if precision == "fp64" else LYAPUNOV_TOL_FP32
    elif _is_real_number(lyap_tol_raw) and math.isfinite(float(lyap_tol_raw)) and float(lyap_tol_raw) >= 0.0:
        lyap_tol = float(lyap_tol_raw)
    else:
        checks.append(_make_check("lyapunov_tol", "FAIL", lyap_tol_raw, ">= 0 finite", "Invalid Lyapunov tolerance"))
        lyap_tol = LYAPUNOV_TOL_FP32

    max_allowed_tol = LYAPUNOV_TOL_FP64 * 10.0 if precision == "fp64" else LYAPUNOV_TOL_FP32 * 10.0
    if lyap_tol > max_allowed_tol:
        checks.append(
            _make_check(
                "lyapunov_tol_sane",
                "FAIL",
                lyap_tol,
                f"<= {max_allowed_tol:.0e}",
                "Lyapunov monotonicity tolerance is too loose",
            )
        )

    has_seq = "lyapunov_values" in smoke and smoke["lyapunov_values"] is not None
    has_flag = "lyapunov_monotone" in smoke and smoke["lyapunov_monotone"] is not None
    if not has_seq and not has_flag:
        checks.append(_make_check("lyapunov_monotonicity", "FAIL", None, "lyapunov_values or lyapunov_monotone", "Missing Lyapunov check data"))
    else:
        if has_seq:
            seq = smoke["lyapunov_values"]
            if (
                isinstance(seq, list)
                and len(seq) >= 2
                and all(_is_real_number(x) and math.isfinite(float(x)) for x in seq)
            ):
                fseq = [float(x) for x in seq]
                max_increase = max(fseq[i + 1] - fseq[i] for i in range(len(fseq) - 1))
                violations = [
                    {"step": i, "prev": fseq[i], "next": fseq[i + 1], "delta": fseq[i + 1] - fseq[i]}
                    for i in range(len(fseq) - 1)
                    if (fseq[i + 1] - fseq[i]) > lyap_tol
                ]
                seq_ok = len(violations) == 0
                checks.append(
                    _make_check(
                        "lyapunov_sequence_monotone",
                        "PASS" if seq_ok else "FAIL",
                        {"steps": len(fseq), "max_delta": max_increase, "violations": len(violations)},
                        f"all deltas <= {lyap_tol:.0e}",
                        "" if seq_ok else f"First violation: {violations[0]}",
                    )
                )
            else:
                checks.append(
                    _make_check(
                        "lyapunov_sequence_monotone",
                        "FAIL",
                        seq,
                        "list of >= 2 finite numbers",
                        "Invalid Lyapunov trajectory",
                    )
                )
        if has_flag:
            flag_val = smoke["lyapunov_monotone"]
            checks.append(
                _make_check(
                    "lyapunov_monotone_flag",
                    "PASS" if flag_val is True else "FAIL",
                    flag_val,
                    True,
                    "" if flag_val is True else "lyapunov_monotone reported False",
                )
            )

    return {"gate": "b_smoke_numerics_conservation", "status": _aggregate_status(checks), "checks": checks}


def _evaluate_parity_gate(
    data: Dict[str, Any],
    required_backends: Sequence[str],
    abs_limit: float,
    rel_limit: float,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    parity_section = data.get("parity_and_elf")
    if not isinstance(parity_section, dict):
        checks.append(_make_check("parity_section_present", "FAIL", type(parity_section).__name__, "dict", "Missing parity_and_elf"))
        return {"gate": "c_parity_and_elf", "status": "FAIL", "checks": checks}

    backends = parity_section.get("backends")
    if not isinstance(backends, dict) or not backends:
        checks.append(_make_check("parity_backends_present", "FAIL", backends, list(required_backends), "No backends recorded"))
        return {"gate": "c_parity_and_elf", "status": "FAIL", "checks": checks}

    missing = [b for b in required_backends if b not in backends]
    checks.append(
        _make_check(
            "required_backends_present",
            "PASS" if not missing else "FAIL",
            sorted(backends.keys()),
            list(required_backends),
            "" if not missing else f"Missing required backend parity entries: {missing}",
        )
    )

    for bname, binfo in sorted(backends.items()):
        if not isinstance(binfo, dict):
            checks.append(_make_check(f"{bname}.entry", "FAIL", type(binfo).__name__, "dict"))
            continue

        abs_err = binfo.get("max_abs_err")
        if _is_real_number(abs_err) and math.isfinite(float(abs_err)):
            val = float(abs_err)
            ok = 0.0 <= val < abs_limit
            checks.append(
                _make_check(
                    f"{bname}.max_abs_err",
                    "PASS" if ok else "FAIL",
                    val,
                    f"[0, {abs_limit:.0e})",
                    "" if ok else f"Parity abs error {val:.3e} >= {abs_limit:.0e}",
                )
            )
        else:
            checks.append(_make_check(f"{bname}.max_abs_err", "FAIL", abs_err, f"[0, {abs_limit:.0e})"))

        rel_err = binfo.get("max_rel_err")
        if _is_real_number(rel_err) and math.isfinite(float(rel_err)):
            val = float(rel_err)
            ok = 0.0 <= val < rel_limit
            checks.append(
                _make_check(
                    f"{bname}.max_rel_err",
                    "PASS" if ok else "FAIL",
                    val,
                    f"[0, {rel_limit:.0e})",
                    "" if ok else f"Parity rel error {val:.3e} >= {rel_limit:.0e}",
                )
            )
        else:
            checks.append(_make_check(f"{bname}.max_rel_err", "FAIL", rel_err, f"[0, {rel_limit:.0e})"))

        elf_ok = binfo.get("elf_audit_passed") is True
        checks.append(_make_check(f"{bname}.elf_audit_passed", "PASS" if elf_ok else "FAIL", binfo.get("elf_audit_passed"), True))

        lut_flag = binfo.get("hidden_lut_detected")
        checks.append(
            _make_check(
                f"{bname}.hidden_lut_detected",
                "PASS" if lut_flag is False else "FAIL",
                lut_flag,
                False,
                "" if lut_flag is False else "Hidden LUT detected or flag missing in ELF audit",
            )
        )

        for size_key, budget_key in (
            ("rodata_bytes", "rodata_budget_bytes"),
            ("bss_bytes", "bss_budget_bytes"),
        ):
            sval = binfo.get(size_key)
            if not (_is_int(sval) and sval >= 0):
                checks.append(_make_check(f"{bname}.{size_key}", "FAIL", sval, "non-negative int"))
                continue
            bval = binfo.get(budget_key)
            if bval is None:
                checks.append(_make_check(f"{bname}.{size_key}", "PASS", sval, "recorded (no budget cap set)"))
            elif _is_int(bval) and bval >= 0:
                ok = sval <= bval
                checks.append(
                    _make_check(
                        f"{bname}.{size_key}",
                        "PASS" if ok else "FAIL",
                        sval,
                        f"<= {bval}",
                        "" if ok else f"ELF section {size_key}={sval} exceeds budget {bval}",
                    )
                )
            else:
                checks.append(_make_check(f"{bname}.{budget_key}", "FAIL", bval, "non-negative int"))

    return {"gate": "c_parity_and_elf", "status": _aggregate_status(checks), "checks": checks}


def _evaluate_verifier_baselines_gate(data: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    vb = data.get("verifier_and_baselines")
    if not isinstance(vb, dict):
        checks.append(_make_check("verifier_baselines_section", "FAIL", type(vb).__name__, "dict"))
        return {"gate": "d_verifier_and_baselines", "status": "FAIL", "checks": checks}

    verifier = vb.get("verifier")
    if not isinstance(verifier, dict):
        checks.append(_make_check("verifier_present", "FAIL", verifier, "dict"))
    else:
        pos = verifier.get("positive_selftest_passed")
        neg = verifier.get("negative_selftest_passed")
        adv_n = verifier.get("adversarial_cases_tested")
        checks.append(_make_check("verifier.positive_selftest_passed", "PASS" if pos is True else "FAIL", pos, True))
        checks.append(
            _make_check(
                "verifier.negative_selftest_passed",
                "PASS" if neg is True else "FAIL",
                neg,
                True,
                "" if neg is True else "Verifier failed to reject adversarial/bad input",
            )
        )
        adv_ok = _is_int(adv_n) and adv_n >= 1
        checks.append(_make_check("verifier.adversarial_cases_tested", "PASS" if adv_ok else "FAIL", adv_n, ">= 1"))

    baselines = vb.get("baselines")
    if not isinstance(baselines, dict) or not baselines:
        checks.append(_make_check("baselines_present", "FAIL", baselines, "non-empty dict of real SOTA baselines"))
    else:
        for name, b in sorted(baselines.items()):
            if not isinstance(b, dict):
                checks.append(_make_check(f"baseline.{name}.entry", "FAIL", type(b).__name__, "dict"))
                continue
            for req_true in (
                "executed_cleanly",
                "compute_logged",
                "memory_logged",
                "split_disjoint_verified",
                "val_only_tuning_verified",
            ):
                val = b.get(req_true)
                checks.append(_make_check(f"baseline.{name}.{req_true}", "PASS" if val is True else "FAIL", val, True))
            leak = b.get("data_leakage_detected")
            checks.append(
                _make_check(
                    f"baseline.{name}.data_leakage_detected",
                    "PASS" if leak is False else "FAIL",
                    leak,
                    False,
                    "" if leak is False else "Data leakage detected or unverified",
                )
            )

    return {"gate": "d_verifier_and_baselines", "status": _aggregate_status(checks), "checks": checks}


def _compute_bucket_hours(bucket_name: str, cfg: Any) -> Tuple[Optional[float], str]:
    if not isinstance(cfg, dict):
        return None, f"{bucket_name}: bucket config must be a dict"

    explicit_hours = cfg.get("estimated_hours")
    has_explicit = explicit_hours is not None
    if has_explicit and not (_is_real_number(explicit_hours) and math.isfinite(float(explicit_hours)) and float(explicit_hours) >= 0.0):
        return None, f"{bucket_name}: invalid estimated_hours={explicit_hours!r}"

    has_timing = all(cfg.get(k) is not None for k in ("measured_sec_per_step", "steps_per_seed", "n_seeds"))
    extrap_hours: Optional[float] = None
    if has_timing:
        sec_per_step = cfg["measured_sec_per_step"]
        steps = cfg["steps_per_seed"]
        seeds = cfg["n_seeds"]
        if (
            _is_real_number(sec_per_step)
            and float(sec_per_step) >= 0.0
            and _is_int(steps)
            and steps >= 0
            and _is_int(seeds)
            and seeds >= 0
        ):
            extrap_hours = (float(sec_per_step) * steps * seeds) / 3600.0
        else:
            return None, f"{bucket_name}: invalid timing extrapolation fields"

    if has_explicit and extrap_hours is not None:
        # Use conservative max if both are present and report difference.
        eh = float(explicit_hours)
        if max(eh, extrap_hours) > 0.0 and abs(eh - extrap_hours) / max(eh, extrap_hours) > 0.10:
            return max(eh, extrap_hours), f"timing_extrap={extrap_hours:.4f}h vs explicit={eh:.4f}h (>10% delta, using max)"
        return max(eh, extrap_hours), f"timing_extrap={extrap_hours:.4f}h matches explicit={eh:.4f}h"
    if extrap_hours is not None:
        return extrap_hours, f"extrapolated={extrap_hours:.4f}h"
    if has_explicit:
        return float(explicit_hours), f"explicit={float(explicit_hours):.4f}h"
    return None, f"{bucket_name}: provide estimated_hours or (measured_sec_per_step, steps_per_seed, n_seeds)"


def _analyze_nvml_util(util_cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    throttle = util_cfg.get("thermal_throttle_detected")
    checks.append(
        _make_check(
            "thermal_throttle_detected",
            "PASS" if throttle is False else "FAIL",
            throttle,
            False,
            "" if throttle is False else "GPU thermal/power throttling detected or unverified",
        )
    )

    samples_raw = util_cfg.get("gpu_util_samples_pct")
    mean_util: Optional[float] = None
    sawtooth = util_cfg.get("host_starvation_detected") is True

    if samples_raw is not None:
        if (
            isinstance(samples_raw, list)
            and len(samples_raw) >= 1
            and all(_is_real_number(x) and math.isfinite(float(x)) and 0.0 <= float(x) <= 100.0 for x in samples_raw)
        ):
            samples = [float(x) for x in samples_raw]
            s_sorted = sorted(samples)
            mean_util = statistics.fmean(samples)
            p10 = _percentile(s_sorted, 10.0)
            p90 = _percentile(s_sorted, 90.0)
            spread = p90 - p10
            std_util = statistics.stdev(samples) if len(samples) >= 2 else 0.0

            # Count alternating large jumps indicative of host-starvation sawtooth.
            diffs = [samples[i + 1] - samples[i] for i in range(len(samples) - 1)]
            nontrivial = [d for d in diffs if abs(d) >= SAWTOOTH_DIR_MIN_DIFF_PCT]
            sign_flips = sum(
                1 for i in range(len(nontrivial) - 1) if (nontrivial[i] > 0) != (nontrivial[i + 1] > 0)
            )
            large_swings = sum(1 for d in diffs if abs(d) >= SAWTOOTH_SWING_PCT)
            if len(samples) >= 4 and spread >= SAWTOOTH_SWING_PCT and sign_flips >= max(2, (len(samples) - 2) // 2):
                sawtooth = True

            summary.update(
                {
                    "sample_count": len(samples),
                    "mean_util_pct": round(mean_util, 2),
                    "std_util_pct": round(std_util, 2),
                    "min_util_pct": round(s_sorted[0], 2),
                    "max_util_pct": round(s_sorted[-1], 2),
                    "p10_util_pct": round(p10, 2),
                    "p90_util_pct": round(p90, 2),
                    "p90_p10_spread_pct": round(spread, 2),
                    "large_swings": large_swings,
                    "sign_flips": sign_flips,
                    "host_starvation_sawtooth": sawtooth,
                }
            )
        else:
            checks.append(
                _make_check("gpu_util_samples_pct", "FAIL", samples_raw, "non-empty list in [0, 100]")
            )
    elif util_cfg.get("mean_util_pct") is not None:
        mu = util_cfg["mean_util_pct"]
        if _is_real_number(mu) and math.isfinite(float(mu)) and 0.0 <= float(mu) <= 100.0:
            mean_util = float(mu)
            summary["mean_util_pct"] = round(mean_util, 2)
            summary["host_starvation_sawtooth"] = sawtooth
        else:
            checks.append(_make_check("mean_util_pct", "FAIL", mu, "[0, 100]"))
    else:
        checks.append(_make_check("gpu_utilization_present", "FAIL", None, "gpu_util_samples_pct or mean_util_pct"))

    if mean_util is not None:
        if mean_util < UTIL_FAIL_BELOW_PCT:
            util_status = "FAIL"
            util_detail = f"Severe GPU underutilization ({mean_util:.1f}% < {UTIL_FAIL_BELOW_PCT:.0f}%)"
        elif mean_util < UTIL_WARN_BELOW_PCT:
            util_status = "WARN"
            util_detail = f"Low GPU utilization ({mean_util:.1f}% < {UTIL_WARN_BELOW_PCT:.0f}%); inspect data/host pipeline"
        else:
            util_status = "PASS"
            util_detail = ""
        checks.append(
            _make_check(
                "nvml_mean_gpu_util_pct",
                util_status,
                round(mean_util, 2),
                f">= {UTIL_WARN_BELOW_PCT:.0f}% (FAIL < {UTIL_FAIL_BELOW_PCT:.0f}%)",
                util_detail,
            )
        )

        checks.append(
            _make_check(
                "nvml_sawtooth_check",
                "WARN" if sawtooth else "PASS",
                sawtooth,
                False,
                "Host-starvation sawtooth detected in NVML utilization trace; fix CPU/IO sync before full launch"
                if sawtooth
                else "",
            )
        )

    return checks, summary


def _evaluate_cost_eta_gate(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    forecast: Dict[str, Any] = {}

    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    pilot_wall = meta.get("pilot_wall_seconds")
    if _is_real_number(pilot_wall) and math.isfinite(float(pilot_wall)) and float(pilot_wall) > 0.0:
        pw = float(pilot_wall)
        if pw <= PILOT_WALL_TARGET_SEC:
            pstatus, pdetail = "PASS", ""
        elif pw <= PILOT_WALL_HARD_LIMIT_SEC:
            pstatus, pdetail = "WARN", f"Pilot exceeded 5-minute target ({pw:.1f}s > {PILOT_WALL_TARGET_SEC:.0f}s)"
        else:
            pstatus, pdetail = "FAIL", f"Pilot exceeded hard cap ({pw:.1f}s > {PILOT_WALL_HARD_LIMIT_SEC:.0f}s)"
        checks.append(_make_check("pilot_wall_seconds", pstatus, round(pw, 2), f"<= {PILOT_WALL_TARGET_SEC:.0f}s", pdetail))
        forecast["pilot_wall_seconds"] = round(pw, 2)
    else:
        checks.append(_make_check("pilot_wall_seconds", "FAIL", pilot_wall, f"(0, {PILOT_WALL_TARGET_SEC:.0f}]"))
        pw = 0.0

    uc = data.get("utilization_eta_cost")
    if not isinstance(uc, dict):
        checks.append(_make_check("utilization_eta_cost_section", "FAIL", type(uc).__name__, "dict"))
        return {"gate": "e_utilization_eta_cost", "status": "FAIL", "checks": checks}, forecast

    util_checks, util_summary = _analyze_nvml_util(uc)
    checks.extend(util_checks)
    forecast["utilization"] = util_summary

    rate = uc.get("orx_hourly_rate_usd")
    if not (_is_real_number(rate) and math.isfinite(float(rate)) and float(rate) > 0.0):
        checks.append(_make_check("orx_hourly_rate_usd", "FAIL", rate, "> 0"))
        return {"gate": "e_utilization_eta_cost", "status": "FAIL", "checks": checks}, forecast
    rate_f = float(rate)

    prior_spend = uc.get("prior_spend_usd", 0.0)
    if not (_is_real_number(prior_spend) and math.isfinite(float(prior_spend)) and float(prior_spend) >= 0.0):
        checks.append(_make_check("prior_spend_usd", "FAIL", prior_spend, ">= 0"))
        return {"gate": "e_utilization_eta_cost", "status": "FAIL", "checks": checks}, forecast
    prior_f = float(prior_spend)

    pilot_included = uc.get("pilot_included_in_prior", False) is True
    pilot_cost_raw = uc.get("pilot_cost_usd")
    if pilot_cost_raw is not None:
        if not (_is_real_number(pilot_cost_raw) and math.isfinite(float(pilot_cost_raw)) and float(pilot_cost_raw) >= 0.0):
            checks.append(_make_check("pilot_cost_usd", "FAIL", pilot_cost_raw, ">= 0"))
            return {"gate": "e_utilization_eta_cost", "status": "FAIL", "checks": checks}, forecast
        pilot_cost = float(pilot_cost_raw)
    else:
        pilot_cost = (pw / 3600.0) * rate_f

    buckets = uc.get("campaign_buckets")
    if not isinstance(buckets, dict):
        checks.append(_make_check("campaign_buckets", "FAIL", type(buckets).__name__, "dict"))
        return {"gate": "e_utilization_eta_cost", "status": "FAIL", "checks": checks}, forecast

    bucket_hours: Dict[str, float] = {}
    bucket_costs: Dict[str, float] = {}
    for bname in ("main", "baselines", "ablations_ood", "rerun_headroom"):
        hrs, note = _compute_bucket_hours(bname, buckets.get(bname))
        if hrs is None:
            checks.append(_make_check(f"bucket.{bname}", "FAIL", None, "valid hours or timing", note))
            continue
        bucket_hours[bname] = hrs
        bucket_costs[bname] = hrs * rate_f
        checks.append(_make_check(f"bucket.{bname}", "PASS", {"hours": round(hrs, 4), "usd": round(hrs * rate_f, 4)}, "recorded", note))

    # Warn if main campaign specifies fewer than 5 seeds.
    main_cfg = buckets.get("main") if isinstance(buckets.get("main"), dict) else {}
    if "n_seeds" in main_cfg and main_cfg["n_seeds"] is not None:
        ms = main_cfg["n_seeds"]
        ms_ok = _is_int(ms) and ms >= EXPECTED_MAIN_MIN_SEEDS
        checks.append(
            _make_check(
                "main_n_seeds",
                "PASS" if ms_ok else "FAIL",
                ms,
                f">= {EXPECTED_MAIN_MIN_SEEDS}",
                "" if ms_ok else "Main campaign requires >= 5 seeds",
            )
        )

    if len(bucket_hours) == 4:
        base_hours = bucket_hours["main"] + bucket_hours["baselines"] + bucket_hours["ablations_ood"]
        rerun_hours = bucket_hours["rerun_headroom"]
        remaining_hours = base_hours + rerun_hours
        base_usd = base_hours * rate_f
        rerun_usd = rerun_hours * rate_f
        effective_pilot_usd = 0.0 if pilot_included else pilot_cost
        total_usd = prior_f + effective_pilot_usd + base_usd + rerun_usd

        if base_hours > 0.0:
            headroom_frac = rerun_hours / base_hours
            if headroom_frac < MIN_RERUN_HEADROOM_WARN_FRAC:
                checks.append(
                    _make_check(
                        "rerun_headroom_fraction",
                        "WARN",
                        round(headroom_frac, 4),
                        f">= {MIN_RERUN_HEADROOM_WARN_FRAC:.2f} (target {MIN_RERUN_HEADROOM_TARGET_FRAC:.2f})",
                        "R1/R2 fix/re-run contingency reserve is below 25% of base campaign",
                    )
                )
            else:
                checks.append(
                    _make_check(
                        "rerun_headroom_fraction",
                        "PASS",
                        round(headroom_frac, 4),
                        f">= {MIN_RERUN_HEADROOM_WARN_FRAC:.2f} (target {MIN_RERUN_HEADROOM_TARGET_FRAC:.2f})",
                    )
                )

        if total_usd <= BUDGET_WARN_USD:
            band, bstatus, bdetail = "GREEN", "PASS", ""
        elif total_usd <= BUDGET_HARD_CAP_USD:
            band, bstatus, bdetail = (
                "AMBER",
                "WARN",
                f"Projected spend ${total_usd:.2f} is between ${BUDGET_WARN_USD:.2f} warning and ${BUDGET_HARD_CAP_USD:.2f} cap",
            )
        else:
            band, bstatus, bdetail = (
                "RED",
                "FAIL",
                f"Projected spend ${total_usd:.2f} exceeds hard ORX cap ${BUDGET_HARD_CAP_USD:.2f}",
            )

        checks.append(
            _make_check(
                "orx_budget_projection_usd",
                bstatus,
                round(total_usd, 4),
                f"<= ${BUDGET_WARN_USD:.2f} GREEN | <= ${BUDGET_HARD_CAP_USD:.2f} AMBER | > ${BUDGET_HARD_CAP_USD:.2f} FAIL",
                bdetail,
            )
        )

        forecast.update(
            {
                "orx_hourly_rate_usd": round(rate_f, 4),
                "prior_spend_usd": round(prior_f, 4),
                "pilot_cost_usd": round(pilot_cost, 4),
                "pilot_included_in_prior": pilot_included,
                "base_campaign_hours": round(base_hours, 4),
                "rerun_headroom_hours": round(rerun_hours, 4),
                "remaining_eta_hours": round(remaining_hours, 4),
                "base_campaign_usd": round(base_usd, 4),
                "rerun_headroom_usd": round(rerun_usd, 4),
                "projected_total_usd": round(total_usd, 4),
                "budget_band": band,
                "bucket_hours": {k: round(v, 4) for k, v in bucket_hours.items()},
                "bucket_costs_usd": {k: round(v, 4) for k, v in bucket_costs.items()},
            }
        )

    return {"gate": "e_utilization_eta_cost", "status": _aggregate_status(checks), "checks": checks}, forecast


def evaluate_pilot_data(
    data: Any,
    *,
    require_sxm: bool = True,
    required_backends: Sequence[str] = DEFAULT_REQUIRED_BACKENDS,
    abs_limit: float = MAX_ABS_ERR_LIMIT,
    rel_limit: float = MAX_REL_ERR_LIMIT,
    strict_warn: bool = False,
) -> Dict[str, Any]:
    """Evaluate parsed pilot telemetry payload and return strict JSON-serializable report."""
    nonfinite_hits = _scan_nonfinite(data)
    if not isinstance(data, dict):
        return {
            "overall_status": "FAIL",
            "exit_code": 2,
            "strict_warn": strict_warn,
            "nonfinite_hits": nonfinite_hits,
            "gates": [
                {
                    "gate": "root_schema",
                    "status": "FAIL",
                    "checks": [_make_check("root_is_dict", "FAIL", type(data).__name__, "dict")],
                }
            ],
            "forecast": {},
        }

    gate_a = _evaluate_env_gate(data, require_sxm=require_sxm)
    gate_b = _evaluate_smoke_gate(data, nonfinite_hits=nonfinite_hits)
    gate_c = _evaluate_parity_gate(data, required_backends=required_backends, abs_limit=abs_limit, rel_limit=rel_limit)
    gate_d = _evaluate_verifier_baselines_gate(data)
    gate_e, forecast = _evaluate_cost_eta_gate(data)

    gates = [gate_a, gate_b, gate_c, gate_d, gate_e]
    statuses = {g["status"] for g in gates}
    if "FAIL" in statuses:
        overall_status = "FAIL"
        exit_code = 2
    elif "WARN" in statuses:
        overall_status = "FAIL" if strict_warn else "PASS_WITH_WARNINGS"
        exit_code = 2 if strict_warn else 0
    else:
        overall_status = "PASS"
        exit_code = 0

    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    return {
        "overall_status": overall_status,
        "exit_code": exit_code,
        "strict_warn": strict_warn,
        "run_id": meta.get("run_id"),
        "domain": meta.get("domain"),
        "budget_band": forecast.get("budget_band", "UNKNOWN"),
        "projected_total_usd": forecast.get("projected_total_usd"),
        "remaining_eta_hours": forecast.get("remaining_eta_hours"),
        "nonfinite_count": len(nonfinite_hits),
        "gates": gates,
        "forecast": forecast,
    }


def build_passing_template() -> Dict[str, Any]:
    """Return a clean canonical passing pilot telemetry payload."""
    return {
        "meta": {
            "run_id": "pilot-template-001",
            "domain": "qec_decoder",
            "precision": "fp32",
            "seed": 42,
            "pilot_wall_seconds": 185.0,
            "timestamp_utc": "2026-12-22T05:00:00Z",
        },
        "env_hardware_sync": {
            "gpu_name": "NVIDIA H100 80GB HBM3 SXM5",
            "compute_capability": [9, 0],
            "ecc_uncorrectable_errors": 0,
            "rogue_processes_count": 0,
            "cpu_avx512_flags": ["avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"],
            "nvcc_version": "12.6.77",
            "gcc_version": "12.3.0",
            "torch_cuda_available": True,
            "sha256_sync_verified": True,
            "sha256_mismatches": 0,
        },
        "smoke_numerics_conservation": {
            "forward_finite": True,
            "backward_finite": True,
            "zero_nan_inf": True,
            "layer_norm_count": 0,
            "norm_drift_fp32": 2.4e-7,
            "norm_drift_fp64": 3.1e-14,
            "invariant_drift_fp32": 1.8e-7,
            "lyapunov_tol": 1e-6,
            "lyapunov_values": [1.000000, 0.812340, 0.654210, 0.512000, 0.409120, 0.331050],
            "lyapunov_monotone": True,
        },
        "parity_and_elf": {
            "backends": {
                "c_avx512": {
                    "max_abs_err": 1.2e-6,
                    "max_rel_err": 8.5e-6,
                    "rodata_bytes": 4096,
                    "rodata_budget_bytes": 16384,
                    "bss_bytes": 1024,
                    "bss_budget_bytes": 8192,
                    "hidden_lut_detected": False,
                    "elf_audit_passed": True,
                },
                "cuda_sm90_fused": {
                    "max_abs_err": 2.1e-6,
                    "max_rel_err": 1.4e-5,
                    "rodata_bytes": 4096,
                    "rodata_budget_bytes": 16384,
                    "bss_bytes": 0,
                    "bss_budget_bytes": 8192,
                    "hidden_lut_detected": False,
                    "elf_audit_passed": True,
                },
            }
        },
        "verifier_and_baselines": {
            "verifier": {
                "positive_selftest_passed": True,
                "negative_selftest_passed": True,
                "adversarial_cases_tested": 4,
            },
            "baselines": {
                "sota_baseline_1": {
                    "executed_cleanly": True,
                    "compute_logged": True,
                    "memory_logged": True,
                    "data_leakage_detected": False,
                    "split_disjoint_verified": True,
                    "val_only_tuning_verified": True,
                },
                "sota_baseline_2": {
                    "executed_cleanly": True,
                    "compute_logged": True,
                    "memory_logged": True,
                    "data_leakage_detected": False,
                    "split_disjoint_verified": True,
                    "val_only_tuning_verified": True,
                },
            },
        },
        "utilization_eta_cost": {
            "gpu_util_samples_pct": [88, 91, 90, 92, 89, 91, 90, 93, 89, 91],
            "thermal_throttle_detected": False,
            "orx_hourly_rate_usd": 2.50,
            "prior_spend_usd": 0.50,
            "pilot_included_in_prior": False,
            "campaign_buckets": {
                "main": {
                    "measured_sec_per_step": 0.12,
                    "steps_per_seed": 10000,
                    "n_seeds": 5,
                },
                "baselines": {
                    "estimated_hours": 1.5,
                },
                "ablations_ood": {
                    "estimated_hours": 2.0,
                },
                "rerun_headroom": {
                    "estimated_hours": 2.0,
                },
            },
        },
    }


def _dump_strict(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


def _evaluate_raw_text(
    raw_text: str,
    *,
    require_sxm: bool = True,
    required_backends: Sequence[str] = DEFAULT_REQUIRED_BACKENDS,
    abs_limit: float = MAX_ABS_ERR_LIMIT,
    rel_limit: float = MAX_REL_ERR_LIMIT,
    strict_warn: bool = False,
) -> Tuple[Dict[str, Any], int]:
    parsed, err = load_strict_json(raw_text)
    if err is not None:
        if err.startswith("JSON_PARSE_ERROR:"):
            report = {
                "overall_status": "ERROR",
                "exit_code": 1,
                "error": err,
                "gates": [],
                "forecast": {},
            }
            return report, 1
        # Literal NaN / Infinity token in JSON is a hard gate FAIL (exit 2).
        report = {
            "overall_status": "FAIL",
            "exit_code": 2,
            "strict_warn": strict_warn,
            "nonfinite_count": 1,
            "gates": [
                {
                    "gate": "b_smoke_numerics_conservation",
                    "status": "FAIL",
                    "checks": [_make_check("strict_json_parse_no_nan", "FAIL", err, "finite JSON only")],
                }
            ],
            "forecast": {},
        }
        return report, 2

    report = evaluate_pilot_data(
        parsed,
        require_sxm=require_sxm,
        required_backends=required_backends,
        abs_limit=abs_limit,
        rel_limit=rel_limit,
        strict_warn=strict_warn,
    )
    return report, int(report["exit_code"])


def _find_check(report: Dict[str, Any], gate_name: str, check_name: str) -> Dict[str, Any]:
    for g in report["gates"]:
        if g["gate"] == gate_name:
            for c in g["checks"]:
                if c["name"] == check_name:
                    return c
    raise AssertionError(f"Check {gate_name}.{check_name} not found")


def run_self_test() -> int:
    """Run positive and adversarial self-tests covering all gates."""
    cases: List[Tuple[str, bool, str]] = []

    def assert_case(name: str, cond: bool, detail: str = "") -> None:
        cases.append((name, cond, detail))

    base = build_passing_template()

    # 1. Clean GREEN passing case
    raw_pass = _dump_strict(base)
    rep, code = _evaluate_raw_text(raw_pass)
    assert_case(
        "green_pass",
        code == 0 and rep["overall_status"] == "PASS" and rep["budget_band"] == "GREEN",
        f"code={code} status={rep['overall_status']} band={rep.get('budget_band')} usd={rep.get('projected_total_usd')}",
    )
    # Cross-check step timing math: main = 0.12*10000*5/3600 = 1.6667h; total_hrs = 1.6667+1.5+2.0+2.0 = 7.1667h
    # usd = 0.50 + (185/3600)*2.5 + 7.1667*2.5 = 18.5451
    expected_usd = 0.50 + (185.0 / 3600.0) * 2.50 + ((0.12 * 10000 * 5) / 3600.0 + 1.5 + 2.0 + 2.0) * 2.50
    assert_case(
        "cost_projection_exact",
        abs(rep["projected_total_usd"] - round(expected_usd, 4)) <= 1e-3,
        f"got={rep['projected_total_usd']} expected={round(expected_usd, 4)}",
    )
    # Verify report serializes cleanly with allow_nan=False and re-parses strictly
    _parsed_rep, _rep_err = load_strict_json(_dump_strict(rep))
    assert_case("report_strict_json", _rep_err is None and _parsed_rep is not None, str(_rep_err))

    # 2. AMBER budget ($35 < total <= $50)
    amber = copy.deepcopy(base)
    amber["utilization_eta_cost"]["campaign_buckets"]["ablations_ood"]["estimated_hours"] = 10.0
    rep_amb, code_amb = _evaluate_raw_text(_dump_strict(amber))
    rep_amb_strict, code_amb_strict = _evaluate_raw_text(_dump_strict(amber), strict_warn=True)
    assert_case(
        "amber_budget_warn",
        code_amb == 0
        and rep_amb["overall_status"] == "PASS_WITH_WARNINGS"
        and rep_amb["budget_band"] == "AMBER"
        and code_amb_strict == 2
        and rep_amb_strict["overall_status"] == "FAIL",
        f"usd={rep_amb['projected_total_usd']} code={code_amb} strict_code={code_amb_strict}",
    )

    # 3. Budget overflow (> $50) -> hard FAIL
    overflow = copy.deepcopy(base)
    overflow["utilization_eta_cost"]["campaign_buckets"]["ablations_ood"]["estimated_hours"] = 20.0
    rep_ov, code_ov = _evaluate_raw_text(_dump_strict(overflow))
    assert_case(
        "budget_overflow_fail",
        code_ov == 2 and rep_ov["overall_status"] == "FAIL" and rep_ov["budget_band"] == "RED",
        f"usd={rep_ov['projected_total_usd']} band={rep_ov['budget_band']}",
    )

    # 4. Literal NaN in JSON text -> FAIL (exit 2)
    nan_json = raw_pass.replace("2.4e-07", "NaN").replace("2.4e-7", "NaN")
    assert_case("nan_fixture_mutated", "NaN" in nan_json, "" if "NaN" in nan_json else "Failed to inject literal NaN")
    rep_nan, code_nan = _evaluate_raw_text(nan_json)
    assert_case(
        "literal_nan_rejected",
        code_nan == 2 and rep_nan["overall_status"] == "FAIL",
        f"code={code_nan} status={rep_nan['overall_status']}",
    )

    # 5. Literal Infinity in JSON text -> FAIL (exit 2)
    inf_json = raw_pass.replace("0.81234", "Infinity")
    assert_case("inf_fixture_mutated", "Infinity" in inf_json, "" if "Infinity" in inf_json else "Failed to inject literal Infinity")
    rep_inf, code_inf = _evaluate_raw_text(inf_json)
    assert_case(
        "literal_inf_rejected",
        code_inf == 2 and rep_inf["overall_status"] == "FAIL",
        f"code={code_inf} status={rep_inf['overall_status']}",
    )

    # 6. In-memory float NaN caught by recursive scanner
    mem_nan = copy.deepcopy(base)
    mem_nan["smoke_numerics_conservation"]["lyapunov_values"][2] = float("nan")
    rep_mnan = evaluate_pilot_data(mem_nan)
    assert_case(
        "in_memory_nan_scan_fail",
        rep_mnan["exit_code"] == 2 and rep_mnan["nonfinite_count"] == 1,
        f"nonfinite_count={rep_mnan['nonfinite_count']}",
    )

    # 7. LayerNorm present -> FAIL
    ln = copy.deepcopy(base)
    ln["smoke_numerics_conservation"]["layer_norm_count"] = 2
    rep_ln = evaluate_pilot_data(ln)
    assert_case(
        "layernorm_fail",
        rep_ln["exit_code"] == 2 and _find_check(rep_ln, "b_smoke_numerics_conservation", "zero_layer_norm")["status"] == "FAIL",
    )

    # 8. Norm drift >= 1e-6 (fp32) & >= 1e-12 (fp64) -> FAIL
    df32 = copy.deepcopy(base)
    df32["smoke_numerics_conservation"]["norm_drift_fp32"] = 1.5e-6
    rep_df32 = evaluate_pilot_data(df32)
    assert_case(
        "norm_drift_fp32_fail",
        rep_df32["exit_code"] == 2 and _find_check(rep_df32, "b_smoke_numerics_conservation", "norm_drift_fp32")["status"] == "FAIL",
    )
    df64 = copy.deepcopy(base)
    df64["meta"]["precision"] = "fp64"
    df64["smoke_numerics_conservation"]["norm_drift_fp64"] = 5.0e-12
    rep_df64 = evaluate_pilot_data(df64)
    assert_case(
        "norm_drift_fp64_fail",
        rep_df64["exit_code"] == 2 and _find_check(rep_df64, "b_smoke_numerics_conservation", "norm_drift_fp64")["status"] == "FAIL",
    )

    # 9. Non-monotonic Lyapunov descent -> FAIL
    lyap_bad = copy.deepcopy(base)
    lyap_bad["smoke_numerics_conservation"]["lyapunov_values"] = [1.0, 0.8, 0.85, 0.7]
    rep_lyap = evaluate_pilot_data(lyap_bad)
    assert_case(
        "lyapunov_nonmonotone_fail",
        rep_lyap["exit_code"] == 2
        and _find_check(rep_lyap, "b_smoke_numerics_conservation", "lyapunov_sequence_monotone")["status"] == "FAIL",
    )

    # 10. Parity failure (abs >= 1e-5 and rel >= 1e-4) -> FAIL
    par_abs = copy.deepcopy(base)
    par_abs["parity_and_elf"]["backends"]["cuda_sm90_fused"]["max_abs_err"] = 2.0e-5
    rep_pabs = evaluate_pilot_data(par_abs)
    assert_case(
        "parity_abs_fail",
        rep_pabs["exit_code"] == 2
        and _find_check(rep_pabs, "c_parity_and_elf", "cuda_sm90_fused.max_abs_err")["status"] == "FAIL",
    )
    par_rel = copy.deepcopy(base)
    par_rel["parity_and_elf"]["backends"]["c_avx512"]["max_rel_err"] = 2.0e-4
    rep_prel = evaluate_pilot_data(par_rel)
    assert_case(
        "parity_rel_fail",
        rep_prel["exit_code"] == 2
        and _find_check(rep_prel, "c_parity_and_elf", "c_avx512.max_rel_err")["status"] == "FAIL",
    )

    # 11. Hidden LUT & ELF .rodata budget exceeded -> FAIL
    elf_bad = copy.deepcopy(base)
    elf_bad["parity_and_elf"]["backends"]["c_avx512"]["hidden_lut_detected"] = True
    elf_bad["parity_and_elf"]["backends"]["c_avx512"]["rodata_bytes"] = 65536
    rep_elf = evaluate_pilot_data(elf_bad)
    assert_case(
        "elf_lut_and_rodata_fail",
        rep_elf["exit_code"] == 2
        and _find_check(rep_elf, "c_parity_and_elf", "c_avx512.hidden_lut_detected")["status"] == "FAIL"
        and _find_check(rep_elf, "c_parity_and_elf", "c_avx512.rodata_bytes")["status"] == "FAIL",
    )

    # 12. Verifier adversarial self-test failure -> FAIL
    ver_bad = copy.deepcopy(base)
    ver_bad["verifier_and_baselines"]["verifier"]["negative_selftest_passed"] = False
    rep_ver = evaluate_pilot_data(ver_bad)
    assert_case(
        "verifier_negative_fail",
        rep_ver["exit_code"] == 2
        and _find_check(rep_ver, "d_verifier_and_baselines", "verifier.negative_selftest_passed")["status"] == "FAIL",
    )

    # 13. Baseline data leakage -> FAIL
    leak = copy.deepcopy(base)
    leak["verifier_and_baselines"]["baselines"]["sota_baseline_1"]["data_leakage_detected"] = True
    rep_leak = evaluate_pilot_data(leak)
    assert_case(
        "baseline_leakage_fail",
        rep_leak["exit_code"] == 2
        and _find_check(rep_leak, "d_verifier_and_baselines", "baseline.sota_baseline_1.data_leakage_detected")["status"] == "FAIL",
    )

    # 14. Host-starvation sawtooth GPU util -> WARN; severe idle (<20%) -> FAIL
    saw = copy.deepcopy(base)
    saw["utilization_eta_cost"]["gpu_util_samples_pct"] = [15, 95, 12, 96, 18, 94, 10, 95]
    rep_saw = evaluate_pilot_data(saw)
    assert_case(
        "nvml_sawtooth_warn",
        rep_saw["exit_code"] == 0
        and rep_saw["overall_status"] == "PASS_WITH_WARNINGS"
        and _find_check(rep_saw, "e_utilization_eta_cost", "nvml_sawtooth_check")["status"] == "WARN",
    )
    idle = copy.deepcopy(base)
    idle["utilization_eta_cost"]["gpu_util_samples_pct"] = [10, 12, 8, 15, 11]
    rep_idle = evaluate_pilot_data(idle)
    assert_case(
        "nvml_severe_idle_fail",
        rep_idle["exit_code"] == 2
        and _find_check(rep_idle, "e_utilization_eta_cost", "nvml_mean_gpu_util_pct")["status"] == "FAIL",
    )

    # 15. Hardware ECC & SHA-256 sync mismatch -> FAIL
    hw_bad = copy.deepcopy(base)
    hw_bad["env_hardware_sync"]["ecc_uncorrectable_errors"] = 1
    hw_bad["env_hardware_sync"]["sha256_mismatches"] = 2
    rep_hw = evaluate_pilot_data(hw_bad)
    assert_case(
        "hw_ecc_and_sync_fail",
        rep_hw["exit_code"] == 2
        and _find_check(rep_hw, "a_env_hardware_sync", "ecc_uncorrectable_errors")["status"] == "FAIL"
        and _find_check(rep_hw, "a_env_hardware_sync", "sha256_sync")["status"] == "FAIL",
    )

    # 16. End-to-end CLI temp file round-trip
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "pilot.json"
        out_path = Path(tmpdir) / "report.json"
        in_path.write_text(raw_pass, encoding="utf-8")
        cli_rc = main(["--input", str(in_path), "--output", str(out_path), "--quiet"])
        written, w_err = load_strict_json(out_path.read_text(encoding="utf-8"))
        assert_case(
            "cli_file_roundtrip",
            cli_rc == 0 and w_err is None and isinstance(written, dict) and written.get("overall_status") == "PASS",
            f"rc={cli_rc} err={w_err}",
        )

    failed = [c for c in cases if not c[1]]
    for name, ok, detail in cases:
        tag = "PASS" if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[self-test] {tag:4s} {name}{suffix}")
    print(f"[self-test] Summary: {len(cases) - len(failed)}/{len(cases)} passed")
    return 0 if not failed else 2


def _print_summary(report: Dict[str, Any]) -> None:
    print(
        f"PILOT GATE OVERALL: {report['overall_status']} "
        f"(budget_band={report.get('budget_band', 'N/A')}, "
        f"projected_usd={report.get('projected_total_usd')}, "
        f"remaining_eta_h={report.get('remaining_eta_hours')})"
    )
    for gate in report.get("gates", []):
        print(f"  [{gate['status']:4s}] {gate['gate']}")
        for chk in gate.get("checks", []):
            if chk["status"] != "PASS":
                detail = f" — {chk['detail']}" if chk.get("detail") else ""
                print(f"         [{chk['status']:4s}] {chk['name']}: observed={chk['observed']} threshold={chk['threshold']}{detail}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate 5-minute H100 pilot & parity gate telemetry JSON.")
    parser.add_argument("--input", type=Path, help="Path to pilot telemetry JSON file.")
    parser.add_argument("--output", type=Path, help="Optional path to write strict JSON gate report.")
    parser.add_argument("--strict-warn", action="store_true", help="Exit 2 on WARN (e.g., AMBER budget or sawtooth util).")
    parser.add_argument("--allow-non-sxm", action="store_true", help="Allow non-SXM H100 (for debugging only).")
    parser.add_argument(
        "--required-backends",
        default=",".join(DEFAULT_REQUIRED_BACKENDS),
        help="Comma-separated parity backends required (default: c_avx512,cuda_sm90_fused).",
    )
    parser.add_argument("--abs-limit", type=float, default=MAX_ABS_ERR_LIMIT, help="Parity max_abs_err limit (default: 1e-5).")
    parser.add_argument("--rel-limit", type=float, default=MAX_REL_ERR_LIMIT, help="Parity max_rel_err limit (default: 1e-4).")
    parser.add_argument("--print-template", action="store_true", help="Print a canonical passing telemetry JSON template.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in positive and adversarial self-tests.")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable stdout summary.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.print_template:
        sys.stdout.write(_dump_strict(build_passing_template()))
        return 0

    if args.input is None:
        parser.error("Provide --input <pilot_telemetry.json>, --print-template, or --self-test")

    if not args.input.is_file():
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        return 1

    try:
        raw_text = args.input.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"ERROR: Could not read {args.input}: {exc}", file=sys.stderr)
        return 1

    backends = tuple(b.strip() for b in args.required_backends.split(",") if b.strip())
    if not backends:
        print("ERROR: --required-backends must not be empty", file=sys.stderr)
        return 1

    report, exit_code = _evaluate_raw_text(
        raw_text,
        require_sxm=not args.allow_non_sxm,
        required_backends=backends,
        abs_limit=args.abs_limit,
        rel_limit=args.rel_limit,
        strict_warn=args.strict_warn,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp_path.write_text(_dump_strict(report), encoding="utf-8")
        os.replace(tmp_path, args.output)

    if not args.quiet:
        if exit_code == 1:
            print(f"ERROR: {report.get('error')}", file=sys.stderr)
        else:
            _print_summary(report)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
