#!/usr/bin/env python3
"""ORX GPU budget monitor, manifest manager, and hard-cap guard.

Tracks owned ORX sandbox instances strictly within the authorized budget
(default warn: $35.00, hard cap: $48.00, emergency cap: $49.50; strictly
<= $50.00 total), refuses any operation touching untouchable pre-existing
instance IDs, optionally probes live GPU metrics via SSH nvidia-smi, alerts
on sustained idle-GPU stalls (<10% for >10 min), supports optional periodic
results sync, and performs sync-before-teardown with automatic emergency
fallback so billing can never cross $50.00.

NOTE: `hourly_rate_usd` MUST be the TOTAL hourly rate for the sandbox
instance INCLUDING any separately billed disk (e.g., for 2x H100_SXM +
200 GB disk on vast: $3.2022 + $0.0556 = $3.2578/hr).

Pure Python 3 standard library; zero external dependencies.

Subcommands:
  init          Initialize orx_active_instances.json manifest.
  register      Register a newly created owned instance (refuses untouchable IDs).
  mark-deleted  Mark an owned instance deleted with UTC timestamp (refuses untouchable IDs).
  status        Compute elapsed time/cost, alert state, optional GPU probe, write telemetry JSON.
  watch         Continuous polling loop with [BUDGET-WARN], [BUDGET-HARD-STOP],
                [GPU-STALL-WARN], optional periodic sync, and sync-before-teardown.
  self-test     Deterministic offline test suite using temporary files only.

Exit codes:
  0  Success (status always exits 0 on valid manifest; watch exits 0 on clean stop/--max-iterations)
  2  Safety/validation refusal (untouchable ID violation, duplicate ID, invalid input, non-finite float)
  3  Budget hard-stop triggered in watch mode (after optional sync + teardown / emergency fallback)
  4  Sustained GPU stall abort triggered in watch mode (when --auto-teardown-on-stall is set)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_ORG_ID = "01a19e77-33f5-7a11-9ae9-984cff718ca5"
DEFAULT_WARN_USD = 35.0
DEFAULT_HARD_CAP_USD = 48.0
DEFAULT_EMERGENCY_CAP_USD = 49.5
DEFAULT_MANIFEST = Path("/Users/gavin/Desktop/deducing/audits/orx_active_instances.json")
DEFAULT_TELEMETRY_OUT = Path("/Users/gavin/Desktop/deducing/audits/orx_budget_telemetry.json")
DEFAULT_TEARDOWN_SCRIPT = Path("/Users/gavin/Desktop/deducing/scripts/orx_teardown_verify.sh")
DEFAULT_SYNC_SCRIPT = Path("/Users/gavin/Desktop/deducing/scripts/orx_sync_pull.sh")
DEFAULT_SYNC_TIMEOUT_SEC = 120.0
DEFAULT_SYNC_REMOTE_DIR = "/root/frontier_exp/raw"
DEFAULT_SYNC_LOCAL_DIR = Path("/Users/gavin/Desktop/deducing/experiments/raw")
DEFAULT_STALL_UTIL_PCT = 10.0
DEFAULT_STALL_MINUTES = 10.0
DEFAULT_SYNC_INTERVAL_MIN = 0.0
DEFAULT_SSH_TIMEOUT = 8

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_HARD_STOP = 3
EXIT_STALL_STOP = 4

NVIDIA_SMI_QUERY = (
    "index,name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,power.draw,power.limit"
)
NVIDIA_SMI_CMD = f"nvidia-smi --query-gpu={NVIDIA_SMI_QUERY} --format=csv,noheader,nounits"


class BudgetError(Exception):
    """Safety or validation refusal mapped to exit code 2."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    if dt.microsecond:
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(value: str, field_name: str = "timestamp") -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise BudgetError(f"Invalid empty {field_name}")
    text = value.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise BudgetError(f"Invalid ISO-8601 {field_name} {value!r}: {exc}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def require_finite_float(
    val: Any,
    field_name: str,
    min_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool):
        raise BudgetError(f"{field_name} must be a number, got boolean")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"{field_name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(num):
        raise BudgetError(f"{field_name} must be finite (no NaN/Inf), got {val!r}")
    if strictly_positive and num <= 0.0:
        raise BudgetError(f"{field_name} must be > 0, got {num}")
    if min_value is not None and num < min_value:
        raise BudgetError(f"{field_name} must be >= {min_value}, got {num}")
    return num


def _reject_json_constant(token: str) -> Any:
    raise BudgetError(f"Non-finite JSON constant rejected: {token}")


def dumps_strict_json(payload: Any, indent: Optional[int] = 2) -> str:
    try:
        return json.dumps(payload, indent=indent, allow_nan=False, sort_keys=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"Strict JSON serialization failed (allow_nan=False): {exc}") from exc


def write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = dumps_strict_json(payload, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_json_strict(path: Path) -> Any:
    if not path.is_file():
        raise BudgetError(f"File not found: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw, parse_constant=_reject_json_constant)
    except BudgetError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise BudgetError(f"Failed to parse JSON from {path}: {exc}") from exc


def _extract_ids_from_obj(obj: Any) -> list[str]:
    """Extract sandbox/instance IDs from common snapshot JSON shapes."""
    found: list[str] = []
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    found.append(s)
            elif isinstance(item, dict):
                for id_key in ("sandbox_id", "sandboxId", "instance_id", "instanceId", "id"):
                    val = item.get(id_key)
                    if isinstance(val, str) and val.strip():
                        found.append(val.strip())
                        break
    elif isinstance(obj, dict):
        preferred_keys = (
            "untouchable_preexisting_ids",
            "preexisting_instance_ids",
            "preexisting_instances",
            "existing_instances",
            "active_instances",
            "instances",
            "sandboxes",
            "items",
            "results",
            "data",
        )
        matched_any = False
        for key in preferred_keys:
            if key in obj:
                matched_any = True
                found.extend(_extract_ids_from_obj(obj[key]))
        if not matched_any:
            for id_key in ("sandbox_id", "sandboxId", "instance_id", "instanceId", "id"):
                val = obj.get(id_key)
                if isinstance(val, str) and val.strip():
                    found.append(val.strip())
                    break
    return found


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def parse_untouchable_arg(raw_arg: Optional[str]) -> list[str]:
    if not raw_arg or not raw_arg.strip():
        return []
    val = raw_arg.strip()
    candidate = Path(val)
    looks_like_path = val.endswith(".json") or os.sep in val or (os.altsep is not None and os.altsep in val)
    if candidate.is_file():
        data = load_json_strict(candidate)
        return _dedupe_preserve_order(_extract_ids_from_obj(data))
    if looks_like_path:
        raise BudgetError(f"Untouchable JSON file not found: {val}")
    return _dedupe_preserve_order([part for part in val.split(",") if part.strip()])


def validate_manifest(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise BudgetError("Manifest root must be a JSON object")
    required_keys = (
        "org_id",
        "budget_warn_usd",
        "budget_hard_cap_usd",
        "untouchable_preexisting_ids",
        "owned_instances",
    )
    for key in required_keys:
        if key not in data:
            raise BudgetError(f"Manifest missing required key: {key}")
    if not isinstance(data["org_id"], str) or not data["org_id"].strip():
        raise BudgetError("Manifest org_id must be a non-empty string")
    warn = require_finite_float(data["budget_warn_usd"], "budget_warn_usd", strictly_positive=True)
    hard = require_finite_float(data["budget_hard_cap_usd"], "budget_hard_cap_usd", min_value=0.0)
    if hard < warn:
        raise BudgetError(f"budget_hard_cap_usd ({hard}) must be >= budget_warn_usd ({warn})")

    if "budget_emergency_cap_usd" in data and data["budget_emergency_cap_usd"] is not None:
        emergency = require_finite_float(
            data["budget_emergency_cap_usd"], "budget_emergency_cap_usd", min_value=0.0
        )
        if emergency < hard:
            raise BudgetError(
                f"budget_emergency_cap_usd ({emergency}) must be >= budget_hard_cap_usd ({hard})"
            )
    else:
        emergency = max(hard, DEFAULT_EMERGENCY_CAP_USD)

    untouchable = data["untouchable_preexisting_ids"]
    if not isinstance(untouchable, list) or not all(isinstance(x, str) for x in untouchable):
        raise BudgetError("untouchable_preexisting_ids must be a list of strings")
    untouchable_clean = _dedupe_preserve_order(untouchable)
    untouchable_set = set(untouchable_clean)

    owned = data["owned_instances"]
    if not isinstance(owned, list):
        raise BudgetError("owned_instances must be a list")

    seen_owned: set[str] = set()
    for idx, inst in enumerate(owned):
        if not isinstance(inst, dict):
            raise BudgetError(f"owned_instances[{idx}] must be an object")
        sid = inst.get("sandbox_id")
        if not isinstance(sid, str) or not sid.strip():
            raise BudgetError(f"owned_instances[{idx}].sandbox_id must be a non-empty string")
        sid = sid.strip()
        if sid in untouchable_set:
            raise BudgetError(
                f"SAFETY VIOLATION: owned instance {sid!r} is in untouchable_preexisting_ids"
            )
        if sid in seen_owned:
            raise BudgetError(f"Duplicate sandbox_id in owned_instances: {sid!r}")
        seen_owned.add(sid)
        require_finite_float(inst.get("hourly_rate_usd"), f"owned_instances[{idx}].hourly_rate_usd", min_value=0.0)
        count = inst.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise BudgetError(f"owned_instances[{idx}].count must be an integer >= 1, got {count!r}")
        dt_created = parse_utc(str(inst.get("created_utc", "")), f"owned_instances[{idx}].created_utc")
        deleted_utc = inst.get("deleted_utc")
        if deleted_utc is not None:
            dt_deleted = parse_utc(str(deleted_utc), f"owned_instances[{idx}].deleted_utc")
            if dt_deleted < dt_created:
                raise BudgetError(
                    f"owned_instances[{idx}] ({sid}) has deleted_utc < created_utc"
                )

    data["untouchable_preexisting_ids"] = untouchable_clean
    data["budget_warn_usd"] = warn
    data["budget_hard_cap_usd"] = hard
    data["budget_emergency_cap_usd"] = emergency
    return data


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    return validate_manifest(load_json_strict(manifest_path))


def _parse_optional_metric(raw: str) -> Optional[float]:
    text = raw.strip()
    if not text or text.upper() in ("N/A", "NA", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED"):
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def parse_nvidia_smi_csv(stdout_text: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(stdout_text.strip()))
    for row in reader:
        if not row or len(row) < 9:
            continue
        idx_val = _parse_optional_metric(row[0])
        gpus.append(
            {
                "index": int(idx_val) if idx_val is not None else None,
                "name": row[1].strip() or None,
                "utilization_gpu_pct": _parse_optional_metric(row[2]),
                "utilization_mem_pct": _parse_optional_metric(row[3]),
                "memory_used_mib": _parse_optional_metric(row[4]),
                "memory_total_mib": _parse_optional_metric(row[5]),
                "temperature_c": _parse_optional_metric(row[6]),
                "power_draw_w": _parse_optional_metric(row[7]),
                "power_limit_w": _parse_optional_metric(row[8]),
            }
        )
    return gpus


def probe_gpu_via_ssh(
    host: str,
    port: int,
    user: str,
    connect_timeout: int = DEFAULT_SSH_TIMEOUT,
    identity: Optional[str] = None,
) -> dict[str, Any]:
    target = f"{user}@{host}"
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(connect_timeout)}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-p",
        str(int(port)),
    ]
    if identity:
        cmd.extend(["-i", identity])
    cmd.extend([target, NVIDIA_SMI_CMD])
    probed_utc = format_utc(utc_now())
    timeout_sec = max(int(connect_timeout) + 7, 10)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ssh_ok": False,
            "probed_utc": probed_utc,
            "command": shlex.join(cmd),
            "gpus": [],
            "error": f"SSH probe timed out after {timeout_sec}s",
        }
    except OSError as exc:
        return {
            "ssh_ok": False,
            "probed_utc": probed_utc,
            "command": shlex.join(cmd),
            "gpus": [],
            "error": f"SSH invocation error: {exc}",
        }

    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip().splitlines()
        summary = err_msg[-1] if err_msg else f"ssh exited with code {proc.returncode}"
        return {
            "ssh_ok": False,
            "probed_utc": probed_utc,
            "returncode": proc.returncode,
            "gpus": [],
            "error": summary[:300],
        }

    gpus = parse_nvidia_smi_csv(proc.stdout)
    return {
        "ssh_ok": True,
        "probed_utc": probed_utc,
        "returncode": 0,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "error": None if gpus else "nvidia-smi returned no parseable GPU rows",
    }


class GpuStallTracker:
    """Tracks sustained low GPU utilization (< threshold for >= stall_minutes) per active sandbox."""

    def __init__(self, util_pct_threshold: float, stall_minutes: float) -> None:
        self.util_pct_threshold = require_finite_float(
            util_pct_threshold, "--stall-util-pct", min_value=0.0
        )
        self.stall_minutes = require_finite_float(
            stall_minutes, "--stall-minutes", strictly_positive=True
        )
        self._low_since: dict[str, datetime] = {}

    def update(self, telemetry: dict[str, Any], now_dt: datetime) -> dict[str, Any]:
        active_ids: set[str] = set()
        stalled: list[dict[str, Any]] = []
        max_idle_minutes = 0.0

        for inst in telemetry.get("instances", []):
            if inst.get("status") != "active":
                continue
            sid = str(inst["sandbox_id"])
            active_ids.add(sid)
            gt = inst.get("gpu_telemetry")
            if not gt or not gt.get("ssh_ok"):
                continue
            utils = [
                float(g["utilization_gpu_pct"])
                for g in gt.get("gpus", [])
                if g.get("utilization_gpu_pct") is not None
                and math.isfinite(float(g["utilization_gpu_pct"]))
            ]
            if not utils:
                continue
            max_util = max(utils)
            if max_util < self.util_pct_threshold:
                if sid not in self._low_since:
                    self._low_since[sid] = now_dt
                idle_min = max(0.0, (now_dt - self._low_since[sid]).total_seconds() / 60.0)
                max_idle_minutes = max(max_idle_minutes, idle_min)
                if idle_min >= self.stall_minutes:
                    stalled.append(
                        {
                            "sandbox_id": sid,
                            "max_gpu_util_pct": round(max_util, 2),
                            "threshold_pct": round(self.util_pct_threshold, 2),
                            "low_util_since_utc": format_utc(self._low_since[sid]),
                            "idle_minutes": round(idle_min, 3),
                        }
                    )
            else:
                self._low_since.pop(sid, None)

        # Drop state for instances no longer active.
        for stale_sid in list(self._low_since.keys()):
            if stale_sid not in active_ids:
                self._low_since.pop(stale_sid, None)

        alert = bool(stalled)
        banner = None
        if alert:
            parts = [
                f"{s['sandbox_id']}({s['max_gpu_util_pct']:.1f}% for {s['idle_minutes']:.1f}m)"
                for s in stalled
            ]
            banner = (
                f"[GPU-STALL-WARN] Sustained GPU util < {self.util_pct_threshold:.1f}% "
                f"for >= {self.stall_minutes:.1f} min: {', '.join(parts)}"
            )
        return {
            "gpu_stall_alert": alert,
            "gpu_stall_banner": banner,
            "gpu_stall_threshold_pct": round(self.util_pct_threshold, 2),
            "gpu_stall_minutes_threshold": round(self.stall_minutes, 3),
            "gpu_stall_max_idle_minutes": round(max_idle_minutes, 3),
            "gpu_stall_instances": stalled,
        }


def compute_telemetry(
    manifest: dict[str, Any],
    now: Optional[datetime] = None,
    probe_gpu: bool = False,
    ssh_identity: Optional[str] = None,
    ssh_timeout: int = DEFAULT_SSH_TIMEOUT,
    emergency_cap_override: Optional[float] = None,
) -> dict[str, Any]:
    validated = validate_manifest(json.loads(dumps_strict_json(manifest, indent=None)))
    now_dt = (
        utc_now()
        if now is None
        else (now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc))
    )

    warn_usd = validated["budget_warn_usd"]
    hard_cap_usd = validated["budget_hard_cap_usd"]
    emergency_cap_usd = (
        require_finite_float(emergency_cap_override, "--emergency-cap-usd", min_value=hard_cap_usd)
        if emergency_cap_override is not None
        else validated["budget_emergency_cap_usd"]
    )

    total_cost_usd = 0.0
    total_elapsed_seconds = 0.0
    active_burn_rate = 0.0
    active_count = 0
    terminated_count = 0
    clock_skew_warning = False
    instance_reports: list[dict[str, Any]] = []

    for inst in validated["owned_instances"]:
        created_dt = parse_utc(inst["created_utc"], "created_utc")
        deleted_raw = inst.get("deleted_utc")
        status_str = str(inst.get("status", "active"))
        is_terminated = deleted_raw is not None or status_str == "deleted"

        if is_terminated:
            if deleted_raw is None:
                raise BudgetError(
                    f"Instance {inst['sandbox_id']!r} has status='deleted' but missing deleted_utc"
                )
            end_dt = parse_utc(deleted_raw, "deleted_utc")
            raw_seconds = (end_dt - created_dt).total_seconds()
            if raw_seconds < 0:
                raise BudgetError(
                    f"Instance {inst['sandbox_id']!r} has negative duration ({raw_seconds}s)"
                )
            elapsed_seconds = raw_seconds
            terminated_count += 1
            effective_status = "deleted"
        else:
            raw_seconds = (now_dt - created_dt).total_seconds()
            if raw_seconds < 0:
                clock_skew_warning = True
                elapsed_seconds = 0.0
            else:
                elapsed_seconds = raw_seconds
            active_count += 1
            effective_status = "active"

        hourly_rate = require_finite_float(inst["hourly_rate_usd"], "hourly_rate_usd", min_value=0.0)
        elapsed_hours = elapsed_seconds / 3600.0
        cost_usd = elapsed_hours * hourly_rate
        require_finite_float(cost_usd, "cost_usd", min_value=0.0)

        if effective_status == "active":
            active_burn_rate += hourly_rate

        total_cost_usd += cost_usd
        total_elapsed_seconds += elapsed_seconds

        report: dict[str, Any] = {
            "sandbox_id": inst["sandbox_id"],
            "gpu": inst.get("gpu", "unknown"),
            "count": inst.get("count", 1),
            "provider": inst.get("provider", "unknown"),
            "status": effective_status,
            "hourly_rate_usd": round(hourly_rate, 6),
            "created_utc": format_utc(created_dt),
            "deleted_utc": format_utc(parse_utc(deleted_raw)) if deleted_raw is not None else None,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "elapsed_hours": round(elapsed_hours, 6),
            "cost_usd": round(cost_usd, 6),
            "ssh_host": inst.get("ssh_host"),
            "ssh_port": inst.get("ssh_port", 22),
            "ssh_user": inst.get("ssh_user", "root"),
        }

        if probe_gpu and effective_status == "active" and inst.get("ssh_host"):
            report["gpu_telemetry"] = probe_gpu_via_ssh(
                host=str(inst["ssh_host"]),
                port=int(inst.get("ssh_port", 22)),
                user=str(inst.get("ssh_user", "root")),
                connect_timeout=ssh_timeout,
                identity=ssh_identity,
            )
        instance_reports.append(report)

    require_finite_float(total_cost_usd, "total_cost_usd", min_value=0.0)
    require_finite_float(active_burn_rate, "active_burn_rate_usd_per_hr", min_value=0.0)

    at_emergency_cap = total_cost_usd >= emergency_cap_usd
    if total_cost_usd >= hard_cap_usd:
        alert_status = "HARD_STOP"
        if at_emergency_cap:
            alert_banner = (
                f"[BUDGET-HARD-STOP] [BUDGET-EMERGENCY] Cumulative spend ${total_cost_usd:.4f} "
                f">= emergency cap ${emergency_cap_usd:.2f} (hard cap ${hard_cap_usd:.2f})"
            )
        else:
            alert_banner = (
                f"[BUDGET-HARD-STOP] Cumulative spend ${total_cost_usd:.4f} "
                f">= hard cap ${hard_cap_usd:.2f} (emergency cap ${emergency_cap_usd:.2f})"
            )
    elif total_cost_usd >= warn_usd:
        alert_status = "WARNING"
        alert_banner = (
            f"[BUDGET-WARN] Cumulative spend ${total_cost_usd:.4f} >= warn threshold ${warn_usd:.2f} "
            f"(hard cap ${hard_cap_usd:.2f}, emergency cap ${emergency_cap_usd:.2f})"
        )
    else:
        alert_status = "OK"
        alert_banner = None

    remaining_to_warn = max(0.0, warn_usd - total_cost_usd)
    remaining_to_hard_cap = max(0.0, hard_cap_usd - total_cost_usd)
    remaining_to_emergency_cap = max(0.0, emergency_cap_usd - total_cost_usd)
    est_min_to_hard_cap: Optional[float] = None
    if active_burn_rate > 0.0 and remaining_to_hard_cap > 0.0:
        est_min_to_hard_cap = round((remaining_to_hard_cap / active_burn_rate) * 60.0, 2)
    elif remaining_to_hard_cap == 0.0:
        est_min_to_hard_cap = 0.0

    telemetry: dict[str, Any] = {
        "timestamp_utc": format_utc(now_dt),
        "org_id": validated["org_id"],
        "rate_basis": "total_instance_usd_per_hr_including_billed_disk",
        "budget_warn_usd": round(warn_usd, 6),
        "budget_hard_cap_usd": round(hard_cap_usd, 6),
        "budget_emergency_cap_usd": round(emergency_cap_usd, 6),
        "at_emergency_cap": at_emergency_cap,
        "alert_status": alert_status,
        "alert_banner": alert_banner,
        "total_cost_usd": round(total_cost_usd, 6),
        "total_elapsed_seconds": round(total_elapsed_seconds, 3),
        "total_elapsed_hours": round(total_elapsed_seconds / 3600.0, 6),
        "active_burn_rate_usd_per_hr": round(active_burn_rate, 6),
        "remaining_to_warn_usd": round(remaining_to_warn, 6),
        "remaining_to_hard_cap_usd": round(remaining_to_hard_cap, 6),
        "remaining_to_emergency_cap_usd": round(remaining_to_emergency_cap, 6),
        "estimated_minutes_to_hard_cap": est_min_to_hard_cap,
        "owned_count": len(instance_reports),
        "active_count": active_count,
        "terminated_count": terminated_count,
        "untouchable_preexisting_count": len(validated["untouchable_preexisting_ids"]),
        "clock_skew_warning": clock_skew_warning,
        "instances": instance_reports,
    }
    return telemetry


def format_human_summary(telemetry: dict[str, Any]) -> str:
    lines: list[str] = []
    if telemetry.get("alert_banner"):
        lines.append(telemetry["alert_banner"])
    if telemetry.get("gpu_stall_banner"):
        lines.append(telemetry["gpu_stall_banner"])
    lines.append(
        f"ORX Budget Status: {telemetry['alert_status']} | "
        f"org={telemetry['org_id']} | "
        f"cost=${telemetry['total_cost_usd']:.4f} / ${telemetry['budget_hard_cap_usd']:.2f} "
        f"(warn=${telemetry['budget_warn_usd']:.2f}, emerg=${telemetry['budget_emergency_cap_usd']:.2f}) | "
        f"burn=${telemetry['active_burn_rate_usd_per_hr']:.2f}/hr | "
        f"active={telemetry['active_count']} terminated={telemetry['terminated_count']} "
        f"untouchable={telemetry['untouchable_preexisting_count']}"
    )
    if telemetry.get("estimated_minutes_to_hard_cap") is not None:
        lines.append(
            f"  remaining_to_hard_cap=${telemetry['remaining_to_hard_cap_usd']:.4f} "
            f"(~{telemetry['estimated_minutes_to_hard_cap']:.1f} min at current burn)"
        )
    for inst in telemetry.get("instances", []):
        gpu_note = ""
        gt = inst.get("gpu_telemetry")
        if gt:
            if gt.get("ssh_ok") and gt.get("gpus"):
                g0 = gt["gpus"][0]
                gpu_note = (
                    f" | gpu_util={g0.get('utilization_gpu_pct')}% "
                    f"mem={g0.get('memory_used_mib')}/{g0.get('memory_total_mib')}MiB "
                    f"temp={g0.get('temperature_c')}C pwr={g0.get('power_draw_w')}W"
                )
            else:
                gpu_note = f" | gpu_probe_err={gt.get('error')}"
        lines.append(
            f"  - {inst['sandbox_id']} [{inst['status']}] {inst['gpu']}x{inst['count']} "
            f"({inst['provider']}) {inst['elapsed_hours']:.4f}h "
            f"@ ${inst['hourly_rate_usd']:.4f}/hr = ${inst['cost_usd']:.4f}{gpu_note}"
        )
    return "\n".join(lines)


def _script_cmd(script_path: Path) -> list[str]:
    if script_path.suffix == ".sh":
        return ["bash", str(script_path)]
    if os.access(script_path, os.X_OK):
        return [str(script_path)]
    return ["bash", str(script_path)]


def _run_sync_pull(
    sync_script: Path,
    active_instances: list[dict[str, Any]],
    sync_remote_dir: str,
    sync_local_dir: Path,
    sync_timeout_sec: float,
    sync_identity: Optional[str] = None,
) -> dict[str, Any]:
    """Run bounded-timeout results-only sync pull for active owned instances."""
    hosts = [inst for inst in active_instances if str(inst.get("ssh_host") or "").strip()]
    if not hosts:
        return {
            "sync_attempted": False,
            "sync_ok": False,
            "sync_rc": None,
            "sync_timed_out": False,
            "reason": "no_ssh_host",
            "sync_results": [],
        }
    if not sync_script.is_file():
        return {
            "sync_attempted": False,
            "sync_ok": False,
            "sync_rc": 127,
            "sync_timed_out": False,
            "reason": f"sync_script_missing: {sync_script}",
            "sync_results": [],
        }

    deadline = time.monotonic() + max(float(sync_timeout_sec), 0.1)
    results: list[dict[str, Any]] = []
    all_ok = True
    any_timed_out = False
    overall_rc = 0

    for inst in hosts:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            all_ok = False
            any_timed_out = True
            overall_rc = 124
            results.append(
                {
                    "sandbox_id": inst["sandbox_id"],
                    "ssh_host": inst["ssh_host"],
                    "rc": 124,
                    "timed_out": True,
                    "error": "sync budget deadline exhausted",
                }
            )
            continue

        cmd = _script_cmd(sync_script) + [
            "--host", str(inst["ssh_host"]).strip(),
            "--port", str(int(inst.get("ssh_port", 22))),
            "--user", str(inst.get("ssh_user", "root")).strip(),
            "--remote-dir", str(sync_remote_dir),
            "--local-dir", str(sync_local_dir),
        ]
        if sync_identity:
            cmd.extend(["--identity", str(sync_identity)])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=remaining,
                check=False,
            )
            entry = {
                "sandbox_id": inst["sandbox_id"],
                "ssh_host": inst["ssh_host"],
                "command": shlex.join(cmd),
                "rc": proc.returncode,
                "timed_out": False,
                "stdout_tail": proc.stdout[-1000:],
                "stderr_tail": proc.stderr[-1000:],
            }
            if proc.returncode != 0:
                all_ok = False
                overall_rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            all_ok = False
            any_timed_out = True
            overall_rc = 124
            entry = {
                "sandbox_id": inst["sandbox_id"],
                "ssh_host": inst["ssh_host"],
                "command": shlex.join(cmd),
                "rc": 124,
                "timed_out": True,
                "stdout_tail": (exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else "",
                "stderr_tail": (exc.stderr or "")[-1000:] if isinstance(exc.stderr, str) else "",
                "error": f"sync timed out after {sync_timeout_sec:.1f}s budget",
            }
        except OSError as exc:
            all_ok = False
            overall_rc = 127
            entry = {
                "sandbox_id": inst["sandbox_id"],
                "ssh_host": inst["ssh_host"],
                "command": shlex.join(cmd),
                "rc": 127,
                "timed_out": False,
                "error": f"sync invocation error: {exc}",
            }
        results.append(entry)

    return {
        "sync_attempted": True,
        "sync_ok": all_ok,
        "sync_rc": overall_rc,
        "sync_timed_out": any_timed_out,
        "reason": None if all_ok else ("sync_timed_out" if any_timed_out else "sync_failed"),
        "sync_results": results,
    }


def _invoke_teardown(
    teardown_script: Path,
    manifest: dict[str, Any],
    manifest_path: Path,
    total_cost_usd: float,
    emergency_cap_usd: float,
    sync_script: Path = DEFAULT_SYNC_SCRIPT,
    sync_timeout_sec: float = DEFAULT_SYNC_TIMEOUT_SEC,
    sync_remote_dir: str = DEFAULT_SYNC_REMOTE_DIR,
    sync_local_dir: Path = DEFAULT_SYNC_LOCAL_DIR,
    sync_identity: Optional[str] = None,
    allow_empty_artifacts: bool = False,
) -> dict[str, Any]:
    validated = validate_manifest(manifest)
    untouchable = set(validated["untouchable_preexisting_ids"])
    active_instances = [
        inst
        for inst in validated["owned_instances"]
        if inst.get("deleted_utc") is None and inst.get("status", "active") != "deleted"
    ]
    active_owned_ids = [inst["sandbox_id"] for inst in active_instances]
    overlap = untouchable.intersection(active_owned_ids)
    if overlap:
        raise BudgetError(
            f"SAFETY VIOLATION before teardown: overlap with untouchable IDs: {sorted(overlap)}"
        )

    if not active_owned_ids:
        return {
            "invoked": False,
            "reason": "no_active_owned_instances",
            "sync_attempted": False,
            "sync_rc": None,
            "sync_timed_out": False,
            "teardown_rc": 0,
            "normal_teardown_rc": None,
            "used_emergency_fallback": False,
            "emergency_fallback_reason": None,
            "owned_ids_targeted": [],
            "returncode": 0,
        }

    # Step (a): Bounded results-only sync BEFORE teardown if still below emergency cap.
    at_emergency = total_cost_usd >= emergency_cap_usd
    if at_emergency:
        sync_info: dict[str, Any] = {
            "sync_attempted": False,
            "sync_ok": False,
            "sync_rc": None,
            "sync_timed_out": False,
            "reason": "at_or_above_emergency_cap",
            "sync_results": [],
        }
    else:
        sync_info = _run_sync_pull(
            sync_script=sync_script,
            active_instances=active_instances,
            sync_remote_dir=sync_remote_dir,
            sync_local_dir=sync_local_dir,
            sync_timeout_sec=sync_timeout_sec,
            sync_identity=sync_identity,
        )

    if not teardown_script.is_file():
        return {
            "invoked": False,
            "reason": f"teardown_script_missing: {teardown_script}",
            "sync_attempted": sync_info["sync_attempted"],
            "sync_rc": sync_info["sync_rc"],
            "sync_timed_out": sync_info["sync_timed_out"],
            "sync_results": sync_info["sync_results"],
            "teardown_rc": 127,
            "normal_teardown_rc": None,
            "used_emergency_fallback": False,
            "emergency_fallback_reason": sync_info["reason"],
            "owned_ids_targeted": active_owned_ids,
            "returncode": 127,
        }

    base_cmd = _script_cmd(teardown_script) + [
        "--org-id", validated["org_id"],
        "--manifest", str(manifest_path),
        "--local-dir", str(sync_local_dir),
    ]

    normal_teardown_rc: Optional[int] = None
    used_emergency_fallback = False
    emergency_fallback_reason: Optional[str] = None
    normal_cmd_str: Optional[str] = None
    emergency_cmd_str: Optional[str] = None
    stdout_tail = ""
    stderr_tail = ""

    # Step (b): Normal verified teardown if sync succeeded.
    if sync_info["sync_ok"]:
        cmd = list(base_cmd)
        if allow_empty_artifacts:
            cmd.append("--allow-empty-artifacts")
        normal_cmd_str = shlex.join(cmd)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        normal_teardown_rc = proc.returncode
        teardown_rc = proc.returncode
        stdout_tail = proc.stdout[-2000:]
        stderr_tail = proc.stderr[-2000:]
        if proc.returncode == 3:
            used_emergency_fallback = True
            emergency_fallback_reason = "teardown_rc_3_checksum_guard"
    else:
        used_emergency_fallback = True
        emergency_fallback_reason = sync_info["reason"] or "sync_failed"
        teardown_rc = -1

    # Step (c): Automatic emergency fallback (preserves untouchable-ID guard in both scripts!).
    if used_emergency_fallback:
        em_cmd = list(base_cmd) + ["--allow-empty-artifacts", "--emergency-skip-checksum"]
        emergency_cmd_str = shlex.join(em_cmd)
        em_proc = subprocess.run(em_cmd, capture_output=True, text=True, check=False)
        teardown_rc = em_proc.returncode
        stdout_tail = em_proc.stdout[-2000:]
        stderr_tail = em_proc.stderr[-2000:]

    return {
        "invoked": True,
        "command": emergency_cmd_str if used_emergency_fallback else normal_cmd_str,
        "normal_command": normal_cmd_str,
        "emergency_command": emergency_cmd_str,
        "sync_attempted": sync_info["sync_attempted"],
        "sync_rc": sync_info["sync_rc"],
        "sync_timed_out": sync_info["sync_timed_out"],
        "sync_results": sync_info["sync_results"],
        "normal_teardown_rc": normal_teardown_rc,
        "teardown_rc": teardown_rc,
        "used_emergency_fallback": used_emergency_fallback,
        "emergency_fallback_reason": emergency_fallback_reason,
        "owned_ids_targeted": active_owned_ids,
        "returncode": teardown_rc,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }


def cmd_init(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    warn_usd = require_finite_float(args.warn_usd, "--warn-usd", strictly_positive=True)
    hard_cap_usd = require_finite_float(args.hard_cap_usd, "--hard-cap-usd", min_value=0.0)
    emergency_cap_usd = require_finite_float(
        args.emergency_cap_usd, "--emergency-cap-usd", min_value=0.0
    )
    if hard_cap_usd < warn_usd:
        raise BudgetError(f"--hard-cap-usd ({hard_cap_usd}) must be >= --warn-usd ({warn_usd})")
    if emergency_cap_usd < hard_cap_usd:
        raise BudgetError(
            f"--emergency-cap-usd ({emergency_cap_usd}) must be >= --hard-cap-usd ({hard_cap_usd})"
        )
    org_id = args.org_id.strip()
    if not org_id:
        raise BudgetError("--org-id must be non-empty")

    if manifest_path.exists() and not args.force:
        existing = load_json_strict(manifest_path)
        if isinstance(existing, dict) and existing.get("owned_instances"):
            raise BudgetError(
                f"Refusing to overwrite {manifest_path} containing "
                f"{len(existing['owned_instances'])} owned_instances (pass --force to override)"
            )

    untouchable_ids = parse_untouchable_arg(args.untouchable)
    manifest: dict[str, Any] = {
        "org_id": org_id,
        "budget_warn_usd": warn_usd,
        "budget_hard_cap_usd": hard_cap_usd,
        "budget_emergency_cap_usd": emergency_cap_usd,
        "untouchable_preexisting_ids": untouchable_ids,
        "owned_instances": [],
    }
    write_json_atomic(manifest_path, manifest)
    print(
        f"Initialized {manifest_path} | org={org_id} | "
        f"warn=${warn_usd:.2f} | hard_cap=${hard_cap_usd:.2f} | "
        f"emergency_cap=${emergency_cap_usd:.2f} | untouchable={len(untouchable_ids)}"
    )
    return EXIT_OK


def cmd_register(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)

    sid = args.sandbox_id.strip()
    if not sid:
        raise BudgetError("--sandbox-id must be non-empty")
    if sid in set(manifest["untouchable_preexisting_ids"]):
        raise BudgetError(
            f"REFUSED: sandbox_id {sid!r} is listed in untouchable_preexisting_ids"
        )
    if any(inst["sandbox_id"] == sid for inst in manifest["owned_instances"]):
        raise BudgetError(f"REFUSED: sandbox_id {sid!r} is already registered in owned_instances")

    if isinstance(args.count, bool) or args.count < 1:
        raise BudgetError(f"--count must be >= 1, got {args.count}")
    if not (1 <= args.ssh_port <= 65535):
        raise BudgetError(f"--ssh-port must be 1..65535, got {args.ssh_port}")
    hourly_rate = require_finite_float(args.hourly_rate, "--hourly-rate", min_value=0.0)
    created_dt = parse_utc(args.created_utc, "--created-utc") if args.created_utc else utc_now()

    entry: dict[str, Any] = {
        "sandbox_id": sid,
        "gpu": args.gpu.strip(),
        "count": int(args.count),
        "provider": args.provider.strip(),
        "hourly_rate_usd": hourly_rate,
        "created_utc": format_utc(created_dt),
        "deleted_utc": None,
        "status": "active",
        "ssh_host": args.ssh_host.strip(),
        "ssh_port": int(args.ssh_port),
        "ssh_user": args.ssh_user.strip(),
    }
    if not entry["gpu"] or not entry["provider"] or not entry["ssh_host"] or not entry["ssh_user"]:
        raise BudgetError("--gpu, --provider, --ssh-host, and --ssh-user must be non-empty")

    manifest["owned_instances"].append(entry)
    validate_manifest(manifest)
    write_json_atomic(manifest_path, manifest)
    print(
        f"Registered owned instance {sid} | {entry['gpu']}x{entry['count']} ({entry['provider']}) | "
        f"${hourly_rate:.4f}/hr (combined incl. disk) | created_utc={entry['created_utc']}"
    )
    return EXIT_OK


def cmd_mark_deleted(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)

    sid = args.sandbox_id.strip()
    if not sid:
        raise BudgetError("--sandbox-id must be non-empty")
    if sid in set(manifest["untouchable_preexisting_ids"]):
        raise BudgetError(
            f"REFUSED: sandbox_id {sid!r} is listed in untouchable_preexisting_ids"
        )

    target = None
    for inst in manifest["owned_instances"]:
        if inst["sandbox_id"] == sid:
            target = inst
            break
    if target is None:
        raise BudgetError(f"REFUSED: sandbox_id {sid!r} not found in owned_instances")

    deleted_dt = parse_utc(args.deleted_utc, "--deleted-utc") if args.deleted_utc else utc_now()
    created_dt = parse_utc(target["created_utc"], "created_utc")
    if deleted_dt < created_dt:
        raise BudgetError(
            f"REFUSED: deleted_utc ({format_utc(deleted_dt)}) < created_utc ({format_utc(created_dt)})"
        )

    target["deleted_utc"] = format_utc(deleted_dt)
    target["status"] = "deleted"
    validate_manifest(manifest)
    write_json_atomic(manifest_path, manifest)
    elapsed_h = (deleted_dt - created_dt).total_seconds() / 3600.0
    cost = elapsed_h * float(target["hourly_rate_usd"])
    print(
        f"Marked deleted {sid} | deleted_utc={target['deleted_utc']} | "
        f"elapsed={elapsed_h:.4f}h | cost=${cost:.4f}"
    )
    return EXIT_OK


def cmd_status(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    out_path = Path(args.out)
    manifest = load_manifest(manifest_path)
    now_dt = parse_utc(args.now_utc, "--now-utc") if args.now_utc else utc_now()
    telemetry = compute_telemetry(
        manifest,
        now=now_dt,
        probe_gpu=args.probe_gpu,
        ssh_identity=args.ssh_identity,
        ssh_timeout=args.ssh_timeout,
        emergency_cap_override=args.emergency_cap_usd,
    )
    write_json_atomic(out_path, telemetry)
    if not args.json_only:
        print(format_human_summary(telemetry))
        print()
    sys.stdout.write(dumps_strict_json(telemetry, indent=2))
    return EXIT_OK


def cmd_watch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    out_path = Path(args.out)
    teardown_script = Path(args.teardown_script)
    sync_script = Path(args.sync_script)
    sync_local_dir = Path(args.sync_local_dir)
    sync_identity = args.sync_identity or args.ssh_identity

    interval = require_finite_float(args.interval, "--interval", min_value=0.01)
    sync_timeout_sec = require_finite_float(args.sync_timeout_sec, "--sync-timeout-sec", strictly_positive=True)
    sync_interval_min = require_finite_float(args.sync_interval_min, "--sync-interval-min", min_value=0.0)
    stall_tracker = GpuStallTracker(
        util_pct_threshold=args.stall_util_pct,
        stall_minutes=args.stall_minutes,
    )
    max_iterations = int(args.max_iterations)
    if max_iterations < 0:
        raise BudgetError("--max-iterations must be >= 0")

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"Received signal {signum}; stopping budget watch cleanly.", flush=True)
        stop_event.set()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    iteration = 0
    last_periodic_sync_mono: Optional[float] = None
    last_periodic_sync_utc: Optional[str] = None
    last_periodic_sync_rc: Optional[int] = None
    last_periodic_sync_error: Optional[str] = None

    try:
        while not stop_event.is_set():
            iteration += 1
            now_mono = time.monotonic()
            manifest = load_manifest(manifest_path)
            now_dt = parse_utc(args.now_utc, "--now-utc") if args.now_utc else utc_now()
            telemetry = compute_telemetry(
                manifest,
                now=now_dt,
                probe_gpu=args.probe_gpu,
                ssh_identity=args.ssh_identity,
                ssh_timeout=args.ssh_timeout,
                emergency_cap_override=args.emergency_cap_usd,
            )
            stall_info = stall_tracker.update(telemetry, now_dt)
            telemetry.update(stall_info)
            telemetry["watch_iteration"] = iteration
            telemetry["auto_teardown_enabled"] = bool(args.auto_teardown)
            telemetry["auto_teardown_triggered"] = False
            telemetry["auto_teardown_on_stall_enabled"] = bool(args.auto_teardown_on_stall)
            telemetry["stall_teardown_triggered"] = False
            telemetry["sync_interval_min"] = sync_interval_min

            # Budget hard stop takes highest priority.
            if telemetry["alert_status"] == "HARD_STOP":
                print(telemetry["alert_banner"], flush=True)
                print(format_human_summary(telemetry), flush=True)
                if args.auto_teardown:
                    telemetry["auto_teardown_triggered"] = True
                    result = _invoke_teardown(
                        teardown_script=teardown_script,
                        manifest=manifest,
                        manifest_path=manifest_path,
                        total_cost_usd=telemetry["total_cost_usd"],
                        emergency_cap_usd=telemetry["budget_emergency_cap_usd"],
                        sync_script=sync_script,
                        sync_timeout_sec=sync_timeout_sec,
                        sync_remote_dir=args.sync_remote_dir,
                        sync_local_dir=sync_local_dir,
                        sync_identity=sync_identity,
                        allow_empty_artifacts=args.allow_empty_artifacts,
                    )
                    telemetry["auto_teardown_result"] = result
                    print(
                        f"[AUTO-TEARDOWN] sync_attempted={result.get('sync_attempted')} "
                        f"sync_rc={result.get('sync_rc')} teardown_rc={result.get('teardown_rc')} "
                        f"used_emergency_fallback={result.get('used_emergency_fallback')} "
                        f"targets={result.get('owned_ids_targeted')}",
                        flush=True,
                    )
                telemetry["last_periodic_sync_utc"] = last_periodic_sync_utc
                telemetry["last_periodic_sync_rc"] = last_periodic_sync_rc
                telemetry["last_periodic_sync_error"] = last_periodic_sync_error
                write_json_atomic(out_path, telemetry)
                return EXIT_HARD_STOP

            # Optional periodic results sync (non-fatal).
            if sync_interval_min > 0.0:
                if last_periodic_sync_mono is None:
                    last_periodic_sync_mono = now_mono
                elif (now_mono - last_periodic_sync_mono) >= (sync_interval_min * 60.0):
                    active_instances = [
                        inst
                        for inst in manifest["owned_instances"]
                        if inst.get("deleted_utc") is None and inst.get("status", "active") != "deleted"
                    ]
                    if active_instances:
                        psync = _run_sync_pull(
                            sync_script=sync_script,
                            active_instances=active_instances,
                            sync_remote_dir=args.sync_remote_dir,
                            sync_local_dir=sync_local_dir,
                            sync_timeout_sec=sync_timeout_sec,
                            sync_identity=sync_identity,
                        )
                        last_periodic_sync_utc = format_utc(now_dt)
                        last_periodic_sync_rc = psync["sync_rc"]
                        last_periodic_sync_error = psync["reason"]
                        print(
                            f"[PERIODIC-SYNC] attempted={psync['sync_attempted']} "
                            f"rc={psync['sync_rc']} reason={psync['reason']}",
                            flush=True,
                        )
                    last_periodic_sync_mono = now_mono

            telemetry["last_periodic_sync_utc"] = last_periodic_sync_utc
            telemetry["last_periodic_sync_rc"] = last_periodic_sync_rc
            telemetry["last_periodic_sync_error"] = last_periodic_sync_error

            if telemetry["alert_status"] == "WARNING":
                print(telemetry["alert_banner"], flush=True)
            if telemetry.get("gpu_stall_banner"):
                print(telemetry["gpu_stall_banner"], flush=True)
                if args.auto_teardown_on_stall:
                    telemetry["stall_teardown_triggered"] = True
                    result = _invoke_teardown(
                        teardown_script=teardown_script,
                        manifest=manifest,
                        manifest_path=manifest_path,
                        total_cost_usd=telemetry["total_cost_usd"],
                        emergency_cap_usd=telemetry["budget_emergency_cap_usd"],
                        sync_script=sync_script,
                        sync_timeout_sec=sync_timeout_sec,
                        sync_remote_dir=args.sync_remote_dir,
                        sync_local_dir=sync_local_dir,
                        sync_identity=sync_identity,
                        allow_empty_artifacts=args.allow_empty_artifacts,
                    )
                    telemetry["auto_teardown_result"] = result
                    print(
                        f"[STALL-TEARDOWN] sync_attempted={result.get('sync_attempted')} "
                        f"sync_rc={result.get('sync_rc')} teardown_rc={result.get('teardown_rc')} "
                        f"used_emergency_fallback={result.get('used_emergency_fallback')}",
                        flush=True,
                    )
                    write_json_atomic(out_path, telemetry)
                    return EXIT_STALL_STOP

            print(format_human_summary(telemetry), flush=True)
            write_json_atomic(out_path, telemetry)

            if max_iterations > 0 and iteration >= max_iterations:
                return EXIT_OK
            stop_event.wait(interval)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
    return EXIT_OK


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _run_cli(argv: list[str], env: Optional[dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
    script = str(Path(__file__).resolve())
    return subprocess.run(
        [sys.executable, "-B", script, *argv],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def cmd_self_test(_args: argparse.Namespace) -> int:
    tmpdir = Path(tempfile.mkdtemp(prefix="orx_budget_watch_selftest_"))
    try:
        manifest = tmpdir / "orx_active_instances.json"
        telemetry_out = tmpdir / "orx_budget_telemetry.json"
        snapshot = tmpdir / "orx_catalog_snapshot.json"
        events_log = tmpdir / "events.log"
        mock_sync_ok = tmpdir / "mock_sync_ok.sh"
        mock_sync_fail = tmpdir / "mock_sync_fail.sh"
        mock_sync_hang = tmpdir / "mock_sync_hang.sh"
        mock_teardown = tmpdir / "mock_teardown.sh"
        mock_teardown_rc3 = tmpdir / "mock_teardown_rc3.sh"
        sync_local = tmpdir / "raw"
        fake_bin = tmpdir / "fake_bin"
        fake_bin.mkdir()

        # 1. Default thresholds: $35.0 warn, $48.0 hard cap, $49.50 emergency cap
        snapshot.write_text(
            dumps_strict_json(
                {
                    "org_id": DEFAULT_ORG_ID,
                    "existing_instances": [
                        {"sandbox_id": "pre-exist-001", "status": "running"},
                        {"id": "pre-exist-002"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        r = _run_cli(
            [
                "init",
                "--manifest", str(manifest),
                "--org-id", DEFAULT_ORG_ID,
                "--untouchable", str(snapshot),
            ]
        )
        _assert(r.returncode == 0, f"init(defaults) failed: {r.stderr}")
        m_data = load_json_strict(manifest)
        _assert(m_data["budget_warn_usd"] == 35.0, f"bad default warn: {m_data['budget_warn_usd']}")
        _assert(m_data["budget_hard_cap_usd"] == 48.0, f"bad default hard cap: {m_data['budget_hard_cap_usd']}")
        _assert(
            m_data["budget_emergency_cap_usd"] == 49.5,
            f"bad default emergency cap: {m_data['budget_emergency_cap_usd']}",
        )
        _assert(
            m_data["untouchable_preexisting_ids"] == ["pre-exist-001", "pre-exist-002"],
            f"unexpected untouchable IDs: {m_data['untouchable_preexisting_ids']}",
        )

        # Comma-separated untouchable init dedupe
        manifest_csv = tmpdir / "csv_manifest.json"
        r = _run_cli(["init", "--manifest", str(manifest_csv), "--untouchable", "keep-a, keep-b, keep-a"])
        _assert(r.returncode == 0, f"init(csv) failed: {r.stderr}")
        _assert(load_json_strict(manifest_csv)["untouchable_preexisting_ids"] == ["keep-a", "keep-b"], "csv dedupe failed")

        # 2. Untouchable ID rejection on register & mark-deleted
        r = _run_cli(
            [
                "register", "--manifest", str(manifest), "--sandbox-id", "pre-exist-001",
                "--gpu", "H100_SXM", "--count", "1", "--provider", "test",
                "--hourly-rate", "2.0", "--ssh-host", "127.0.0.1",
            ]
        )
        _assert(r.returncode == EXIT_REFUSED, f"register untouchable expected rc=2, got {r.returncode}")

        r = _run_cli(["mark-deleted", "--manifest", str(manifest), "--sandbox-id", "pre-exist-002"])
        _assert(r.returncode == EXIT_REFUSED, f"mark-deleted untouchable expected rc=2, got {r.returncode}")

        # 3. Register terminated + active instances; check duplicate & negative duration
        r = _run_cli(
            [
                "register", "--manifest", str(manifest), "--sandbox-id", "owned-box-1",
                "--gpu", "H100_SXM", "--count", "1", "--provider", "vast",
                "--hourly-rate", "4.0", "--ssh-host", "10.0.0.1",
                "--created-utc", "2026-12-22T00:00:00Z",
            ]
        )
        _assert(r.returncode == 0, f"register box 1 failed: {r.stderr}")
        r = _run_cli(
            [
                "register", "--manifest", str(manifest), "--sandbox-id", "owned-box-1",
                "--gpu", "H100_SXM", "--count", "1", "--provider", "vast",
                "--hourly-rate", "4.0", "--ssh-host", "10.0.0.1",
            ]
        )
        _assert(r.returncode == EXIT_REFUSED, f"duplicate register expected rc=2, got {r.returncode}")
        r = _run_cli(
            [
                "mark-deleted", "--manifest", str(manifest), "--sandbox-id", "owned-box-1",
                "--deleted-utc", "2026-12-21T23:59:59Z",
            ]
        )
        _assert(r.returncode == EXIT_REFUSED, f"negative duration expected rc=2, got {r.returncode}")

        # Terminate box 1 after 2.5h -> $10.00
        r = _run_cli(
            [
                "mark-deleted", "--manifest", str(manifest), "--sandbox-id", "owned-box-1",
                "--deleted-utc", "2026-12-22T02:30:00Z",
            ]
        )
        _assert(r.returncode == 0, f"mark-deleted box 1 failed: {r.stderr}")

        # Register box 2 at $2.00/hr starting 03:00Z
        r = _run_cli(
            [
                "register", "--manifest", str(manifest), "--sandbox-id", "owned-box-2",
                "--gpu", "H100_SXM", "--count", "2", "--provider", "vast",
                "--hourly-rate", "2.0", "--ssh-host", "10.0.0.2",
                "--ssh-port", "22022", "--ssh-user", "root",
                "--created-utc", "2026-12-22T03:00:00Z",
            ]
        )
        _assert(r.returncode == 0, f"register box 2 failed: {r.stderr}")

        # 4. OK ($20), WARNING ($35), HARD_STOP ($48), EMERGENCY ($49.50)
        def check_status(ts: str, expected_cost: float, expected_status: str, expected_emerg: bool) -> dict[str, Any]:
            res = _run_cli(["status", "--manifest", str(manifest), "--out", str(telemetry_out), "--now-utc", ts])
            _assert(res.returncode == 0, f"status({ts}) failed: {res.stderr}")
            data = load_json_strict(telemetry_out)
            _assert(abs(data["total_cost_usd"] - expected_cost) < 1e-6, f"expected {expected_cost}, got {data['total_cost_usd']}")
            _assert(data["alert_status"] == expected_status, f"expected {expected_status}, got {data['alert_status']}")
            _assert(data["at_emergency_cap"] is expected_emerg, f"expected emerg={expected_emerg}")
            return data

        check_status("2026-12-22T08:00:00Z", 20.00, "OK", False)
        check_status("2026-12-22T15:29:42Z", 34.99, "OK", False)
        check_status("2026-12-22T15:30:00Z", 35.00, "WARNING", False)
        check_status("2026-12-22T21:59:42Z", 47.99, "WARNING", False)
        check_status("2026-12-22T22:00:00Z", 48.00, "HARD_STOP", False)
        check_status("2026-12-22T22:45:00Z", 49.50, "HARD_STOP", True)

        # Build mock sync & teardown scripts
        mock_sync_ok.write_text(
            f"#!/usr/bin/env bash\necho \"SYNC_OK $@\" >> {shlex.quote(str(events_log))}\nexit 0\n",
            encoding="utf-8",
        )
        mock_sync_ok.chmod(0o755)
        mock_sync_fail.write_text(
            f"#!/usr/bin/env bash\necho \"SYNC_FAIL $@\" >> {shlex.quote(str(events_log))}\nexit 5\n",
            encoding="utf-8",
        )
        mock_sync_fail.chmod(0o755)
        mock_sync_hang.write_text(
            f"#!/usr/bin/env bash\necho \"SYNC_HANG $@\" >> {shlex.quote(str(events_log))}\nsleep 5\nexit 0\n",
            encoding="utf-8",
        )
        mock_sync_hang.chmod(0o755)
        mock_teardown.write_text(
            f"#!/usr/bin/env bash\necho \"TEARDOWN $@\" >> {shlex.quote(str(events_log))}\nexit 0\n",
            encoding="utf-8",
        )
        mock_teardown.chmod(0o755)
        mock_teardown_rc3.write_text(
            f"#!/usr/bin/env bash\necho \"TEARDOWN_RC3 $@\" >> {shlex.quote(str(events_log))}\n"
            "for a in \"$@\"; do\n  if [ \"$a\" = \"--emergency-skip-checksum\" ]; then exit 0; fi\ndone\nexit 3\n",
            encoding="utf-8",
        )
        mock_teardown_rc3.chmod(0o755)

        # 5. Hard stop ($48.00): sync-before-teardown success path (NO emergency fallback)
        r = _run_cli(
            [
                "watch", "--manifest", str(manifest), "--out", str(telemetry_out),
                "--interval", "0.05", "--now-utc", "2026-12-22T22:00:00Z",
                "--auto-teardown",
                "--sync-script", str(mock_sync_ok),
                "--sync-local-dir", str(sync_local),
                "--teardown-script", str(mock_teardown),
            ]
        )
        _assert(r.returncode == EXIT_HARD_STOP, f"sync-ok hard-stop expected rc=3, got {r.returncode}")
        lines = events_log.read_text(encoding="utf-8").strip().splitlines()
        _assert(len(lines) == 2 and lines[0].startswith("SYNC_OK ") and lines[1].startswith("TEARDOWN "), f"bad order: {lines}")
        _assert("--remote-dir /root/frontier_exp/raw" in lines[0], f"bad sync remote dir: {lines[0]}")
        _assert("--emergency-skip-checksum" not in lines[1], "should not use emergency skip when sync succeeded")
        t_ok_td = load_json_strict(telemetry_out)["auto_teardown_result"]
        _assert(t_ok_td["sync_attempted"] is True and t_ok_td["sync_rc"] == 0, f"bad sync meta: {t_ok_td}")
        _assert(t_ok_td["teardown_rc"] == 0 and t_ok_td["used_emergency_fallback"] is False, f"bad td meta: {t_ok_td}")
        _assert(t_ok_td["owned_ids_targeted"] == ["owned-box-2"], f"bad targets: {t_ok_td}")

        # 6. Hard stop ($48.00): sync failure -> automatic emergency fallback
        events_log.unlink()
        r = _run_cli(
            [
                "watch", "--manifest", str(manifest), "--out", str(telemetry_out),
                "--interval", "0.05", "--now-utc", "2026-12-22T22:00:00Z",
                "--auto-teardown",
                "--sync-script", str(mock_sync_fail),
                "--sync-local-dir", str(sync_local),
                "--teardown-script", str(mock_teardown),
            ]
        )
        _assert(r.returncode == EXIT_HARD_STOP, f"sync-fail expected rc=3, got {r.returncode}")
        lines = events_log.read_text(encoding="utf-8").strip().splitlines()
        _assert(len(lines) == 2 and lines[0].startswith("SYNC_FAIL "), f"bad lines: {lines}")
        _assert("--allow-empty-artifacts" in lines[1] and "--emergency-skip-checksum" in lines[1], f"missing emergency flags: {lines[1]}")
        t_fail = load_json_strict(telemetry_out)["auto_teardown_result"]
        _assert(t_fail["sync_attempted"] is True and t_fail["sync_rc"] == 5, f"bad sync_rc: {t_fail}")
        _assert(t_fail["used_emergency_fallback"] is True and t_fail["teardown_rc"] == 0, f"bad fallback: {t_fail}")

        # 7. Hard stop ($48.00): sync timeout -> automatic emergency fallback
        events_log.unlink()
        r = _run_cli(
            [
                "watch", "--manifest", str(manifest), "--out", str(telemetry_out),
                "--interval", "0.05", "--now-utc", "2026-12-22T22:00:00Z",
                "--auto-teardown",
                "--sync-script", str(mock_sync_hang),
                "--sync-timeout-sec", "0.3",
                "--sync-local-dir", str(sync_local),
                "--teardown-script", str(mock_teardown),
            ]
        )
        _assert(r.returncode == EXIT_HARD_STOP, f"sync-timeout expected rc=3, got {r.returncode}")
        t_to = load_json_strict(telemetry_out)["auto_teardown_result"]
        _assert(t_to["sync_attempted"] is True and t_to["sync_timed_out"] is True and t_to["sync_rc"] == 124, f"bad timeout meta: {t_to}")
        _assert(t_to["used_emergency_fallback"] is True and t_to["teardown_rc"] == 0, f"bad timeout fallback: {t_to}")

        # 8. Hard stop ($48.00): sync OK but normal teardown exits 3 -> automatic emergency fallback
        events_log.unlink()
        r = _run_cli(
            [
                "watch", "--manifest", str(manifest), "--out", str(telemetry_out),
                "--interval", "0.05", "--now-utc", "2026-12-22T22:00:00Z",
                "--auto-teardown",
                "--sync-script", str(mock_sync_ok),
                "--sync-local-dir", str(sync_local),
                "--teardown-script", str(mock_teardown_rc3),
            ]
        )
        _assert(r.returncode == EXIT_HARD_STOP, f"teardown-rc3 expected rc=3, got {r.returncode}")
        t_rc3 = load_json_strict(telemetry_out)["auto_teardown_result"]
        _assert(t_rc3["normal_teardown_rc"] == 3 and t_rc3["teardown_rc"] == 0, f"bad rc3 fallback: {t_rc3}")
        _assert(t_rc3["used_emergency_fallback"] is True and t_rc3["emergency_fallback_reason"] == "teardown_rc_3_checksum_guard", f"bad reason: {t_rc3}")

        # 9. Emergency cap ($49.50): skips sync completely and invokes emergency teardown immediately
        events_log.unlink()
        r = _run_cli(
            [
                "watch", "--manifest", str(manifest), "--out", str(telemetry_out),
                "--interval", "0.05", "--now-utc", "2026-12-22T22:45:00Z",
                "--auto-teardown",
                "--sync-script", str(mock_sync_ok),
                "--sync-local-dir", str(sync_local),
                "--teardown-script", str(mock_teardown),
            ]
        )
        _assert(r.returncode == EXIT_HARD_STOP, f"emergency-cap expected rc=3, got {r.returncode}")
        lines = events_log.read_text(encoding="utf-8").strip().splitlines()
        _assert(len(lines) == 1 and lines[0].startswith("TEARDOWN ") and "--emergency-skip-checksum" in lines[0], f"emergency cap should skip sync: {lines}")
        t_em = load_json_strict(telemetry_out)["auto_teardown_result"]
        _assert(t_em["sync_attempted"] is False and t_em["used_emergency_fallback"] is True, f"bad emerg meta: {t_em}")
        _assert(t_em["emergency_fallback_reason"] == "at_or_above_emergency_cap", f"bad emerg reason: {t_em}")

        # 10. Tampered manifest with untouchable overlap MUST refuse (exit 2) without sync or teardown
        events_log.unlink()
        tampered = load_json_strict(manifest)
        tampered["owned_instances"].append(
            {
                "sandbox_id": "pre-exist-001", "gpu": "H100_SXM", "count": 1,
                "provider": "bad", "hourly_rate_usd": 100.0,
                "created_utc": "2026-12-22T00:00:00Z", "deleted_utc": None,
                "status": "active", "ssh_host": "10.0.0.9", "ssh_port": 22, "ssh_user": "root",
            }
        )
        tampered_path = tmpdir / "tampered.json"
        write_json_atomic(tampered_path, tampered)
        r = _run_cli(
            [
                "watch", "--manifest", str(tampered_path), "--out", str(telemetry_out),
                "--interval", "0.05", "--now-utc", "2026-12-22T22:00:00Z",
                "--auto-teardown",
                "--sync-script", str(mock_sync_ok),
                "--teardown-script", str(mock_teardown),
            ]
        )
        _assert(r.returncode == EXIT_REFUSED, f"tampered manifest expected rc=2, got {r.returncode}")
        _assert(not events_log.exists(), "sync/teardown MUST NOT run on untouchable overlap")

        # 11. GPU stall tracker: <10% for >10 min alerts, >=10% resets
        tracker = GpuStallTracker(util_pct_threshold=10.0, stall_minutes=10.0)
        def mk_tel(util_pct: float) -> dict[str, Any]:
            return {
                "instances": [
                    {
                        "sandbox_id": "owned-box-2", "status": "active",
                        "gpu_telemetry": {
                            "ssh_ok": True,
                            "gpus": [{"utilization_gpu_pct": util_pct}, {"utilization_gpu_pct": util_pct}],
                        },
                    }
                ]
            }
        s0 = tracker.update(mk_tel(4.0), parse_utc("2026-12-22T05:00:00Z"))
        _assert(s0["gpu_stall_alert"] is False, "should not alert at t=0")
        s1 = tracker.update(mk_tel(5.0), parse_utc("2026-12-22T05:09:59Z"))
        _assert(s1["gpu_stall_alert"] is False, "should not alert at 9m59s")
        s2 = tracker.update(mk_tel(5.0), parse_utc("2026-12-22T05:10:00Z"))
        _assert(s2["gpu_stall_alert"] is True and "[GPU-STALL-WARN]" in str(s2["gpu_stall_banner"]), "should alert at 10m")
        s3 = tracker.update(mk_tel(12.0), parse_utc("2026-12-22T05:11:00Z"))
        _assert(s3["gpu_stall_alert"] is False and s3["gpu_stall_max_idle_minutes"] == 0.0, "should reset at >=10%")
        s4 = tracker.update(mk_tel(2.0), parse_utc("2026-12-22T05:15:00Z"))
        _assert(s4["gpu_stall_alert"] is False, "should restart timer after recovery")

        # 12. Periodic sync hook + live CLI stall alert via mocked ssh in PATH
        fake_ssh = fake_bin / "ssh"
        fake_ssh.write_text(
            "#!/usr/bin/env bash\n"
            "echo '0, NVIDIA H100 80GB HBM3, 2, 1, 100, 81559, 32, 80.0, 700.0'\n",
            encoding="utf-8",
        )
        fake_ssh.chmod(0o755)
        mock_env = dict(os.environ)
        mock_env["PATH"] = f"{fake_bin}:{mock_env.get('PATH', '')}"
        r = _run_cli(
            [
                "watch", "--manifest", str(manifest), "--out", str(telemetry_out),
                "--interval", "0.08", "--max-iterations", "3",
                "--probe-gpu",
                "--stall-util-pct", "10.0", "--stall-minutes", "0.001",
                "--sync-interval-min", "0.0008",
                "--sync-script", str(mock_sync_ok),
                "--sync-local-dir", str(sync_local),
            ],
            env=mock_env,
        )
        _assert(r.returncode == 0, f"periodic-sync/stall watch failed: {r.stderr}")
        t_ps = load_json_strict(telemetry_out)
        _assert("[GPU-STALL-WARN]" in r.stdout and t_ps["gpu_stall_alert"] is True, f"CLI stall alert missing: {t_ps}")
        _assert(t_ps["last_periodic_sync_rc"] == 0 and t_ps["last_periodic_sync_utc"] is not None, f"periodic sync did not fire: {t_ps}")
        _assert("[PERIODIC-SYNC]" in r.stdout, "missing [PERIODIC-SYNC] log line")

        # 13. Strict allow_nan=False + nvidia-smi parser + NaN hourly-rate refusal
        for bad_val in (float("nan"), float("inf")):
            rejected = False
            try:
                dumps_strict_json({"bad": bad_val})
            except BudgetError:
                rejected = True
            _assert(rejected, f"dumps_strict_json failed to reject {bad_val}")

        gpus = parse_nvidia_smi_csv(
            "0, NVIDIA H100 80GB HBM3, 98, 72, 65000, 81559, 68, 610.50, 700.00\n"
            "1, NVIDIA H100 80GB HBM3, N/A, [Not Supported], 0, 81559, 35, nan, 700.00\n"
        )
        _assert(len(gpus) == 2 and gpus[1]["power_draw_w"] is None and gpus[1]["utilization_gpu_pct"] is None, "bad nvidia-smi parse")
        _ = dumps_strict_json({"gpus": gpus})

        r = _run_cli(
            [
                "register", "--manifest", str(manifest), "--sandbox-id", "nan-box",
                "--gpu", "H100_SXM", "--count", "1", "--provider", "x",
                "--hourly-rate", "nan", "--ssh-host", "10.0.0.3",
            ]
        )
        _assert(r.returncode == EXIT_REFUSED, f"NaN hourly-rate expected rc=2, got {r.returncode}")

        # 14. Strict JSON reload of final telemetry output
        json.loads(telemetry_out.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    _assert(not tmpdir.exists(), f"failed to clean up temp dir {tmpdir}")
    print(
        dumps_strict_json(
            {
                "self_test": "PASS",
                "checks_passed": 14,
                "temp_dir_cleaned": True,
                "allow_nan": False,
                "defaults": {
                    "warn_usd": DEFAULT_WARN_USD,
                    "hard_cap_usd": DEFAULT_HARD_CAP_USD,
                    "emergency_cap_usd": DEFAULT_EMERGENCY_CAP_USD,
                },
            },
            indent=2,
        ),
        end="",
    )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orx_budget_watch.py",
        description=(
            "ORX GPU budget monitor ($35 warn / $48 hard cap / $49.50 emergency cap) "
            "with untouchable-ID protection, stall alert, periodic sync, and sync-before-teardown."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize orx_active_instances.json manifest.")
    p_init.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest JSON path.")
    p_init.add_argument("--org-id", default=DEFAULT_ORG_ID, help="ORX organization ID.")
    p_init.add_argument(
        "--untouchable",
        default="",
        help="Comma-separated pre-existing instance IDs OR path to JSON snapshot file (e.g. orx_catalog_snapshot.json).",
    )
    p_init.add_argument("--warn-usd", type=float, default=DEFAULT_WARN_USD, help="Warning budget threshold in USD.")
    p_init.add_argument("--hard-cap-usd", type=float, default=DEFAULT_HARD_CAP_USD, help="Hard-cap budget threshold in USD (default 48.0).")
    p_init.add_argument(
        "--emergency-cap-usd",
        type=float,
        default=DEFAULT_EMERGENCY_CAP_USD,
        help="Emergency cap USD skipping sync straight to teardown (default 49.50).",
    )
    p_init.add_argument("--force", action="store_true", help="Allow overwriting a manifest with existing owned_instances.")
    p_init.set_defaults(func=cmd_init)

    p_reg = sub.add_parser("register", help="Register a newly created owned instance.")
    p_reg.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest JSON path.")
    p_reg.add_argument("--sandbox-id", required=True, help="Owned sandbox ID (refused if untouchable).")
    p_reg.add_argument("--gpu", required=True, help="GPU model label (e.g. H100_SXM).")
    p_reg.add_argument("--count", type=int, default=1, help="Number of GPUs in the sandbox.")
    p_reg.add_argument("--provider", required=True, help="Underlying compute provider.")
    p_reg.add_argument(
        "--hourly-rate",
        type=float,
        required=True,
        help=(
            "COMBINED total hourly rate in USD/hr for this sandbox INCLUDING separately billed disk "
            "(e.g. 3.2578 for 2x H100_SXM $3.2022 + 200 GB disk $0.0556 on vast)."
        ),
    )
    p_reg.add_argument("--ssh-host", required=True, help="SSH hostname or IP.")
    p_reg.add_argument("--ssh-port", type=int, default=22, help="SSH port.")
    p_reg.add_argument("--ssh-user", default="root", help="SSH username.")
    p_reg.add_argument("--created-utc", default=None, help="ISO-8601 UTC creation timestamp (defaults to now).")
    p_reg.set_defaults(func=cmd_register)

    p_del = sub.add_parser("mark-deleted", help="Mark an owned instance terminated with UTC timestamp.")
    p_del.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest JSON path.")
    p_del.add_argument("--sandbox-id", required=True, help="Owned sandbox ID (refused if untouchable).")
    p_del.add_argument("--deleted-utc", default=None, help="ISO-8601 UTC termination timestamp (defaults to now).")
    p_del.set_defaults(func=cmd_mark_deleted)

    p_status = sub.add_parser("status", help="Compute cost/alert status and write telemetry JSON.")
    p_status.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest JSON path.")
    p_status.add_argument("--out", default=str(DEFAULT_TELEMETRY_OUT), help="Output telemetry JSON path.")
    p_status.add_argument("--probe-gpu", action="store_true", help="Probe live GPU metrics via SSH nvidia-smi.")
    p_status.add_argument("--ssh-identity", default=None, help="Optional SSH private key path.")
    p_status.add_argument("--ssh-timeout", type=int, default=DEFAULT_SSH_TIMEOUT, help="SSH ConnectTimeout seconds.")
    p_status.add_argument("--emergency-cap-usd", type=float, default=None, help="Override manifest emergency cap USD.")
    p_status.add_argument("--now-utc", default=None, help="Override current UTC timestamp (ISO-8601).")
    p_status.add_argument("--json-only", action="store_true", help="Emit only JSON to stdout (omit human summary).")
    p_status.set_defaults(func=cmd_status)

    p_watch = sub.add_parser("watch", help="Continuous budget watch loop with sync-before-teardown & stall alerts.")
    p_watch.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest JSON path.")
    p_watch.add_argument("--out", default=str(DEFAULT_TELEMETRY_OUT), help="Output telemetry JSON path.")
    p_watch.add_argument("--interval", type=float, default=60.0, help="Polling interval in seconds.")
    p_watch.add_argument("--probe-gpu", action="store_true", help="Probe live GPU metrics via SSH nvidia-smi.")
    p_watch.add_argument("--ssh-identity", default=None, help="Optional SSH private key path.")
    p_watch.add_argument("--ssh-timeout", type=int, default=DEFAULT_SSH_TIMEOUT, help="SSH ConnectTimeout seconds.")
    p_watch.add_argument("--emergency-cap-usd", type=float, default=None, help="Override manifest emergency cap USD.")
    p_watch.add_argument("--now-utc", default=None, help="Override current UTC timestamp (ISO-8601).")
    p_watch.add_argument(
        "--auto-teardown",
        action="store_true",
        help="At hard cap, run bounded sync then teardown on owned manifest (with emergency fallback).",
    )
    p_watch.add_argument(
        "--teardown-script",
        default=str(DEFAULT_TEARDOWN_SCRIPT),
        help="Path to teardown script invoked when --auto-teardown triggers.",
    )
    p_watch.add_argument(
        "--sync-script",
        default=str(DEFAULT_SYNC_SCRIPT),
        help="Path to results sync script invoked before teardown (and on --sync-interval-min).",
    )
    p_watch.add_argument(
        "--sync-timeout-sec",
        type=float,
        default=DEFAULT_SYNC_TIMEOUT_SEC,
        help="Bounded timeout in seconds for sync pull before falling back to emergency teardown.",
    )
    p_watch.add_argument(
        "--sync-remote-dir",
        default=DEFAULT_SYNC_REMOTE_DIR,
        help="Remote results-only directory for sync pull (default /root/frontier_exp/raw).",
    )
    p_watch.add_argument(
        "--sync-local-dir",
        default=str(DEFAULT_SYNC_LOCAL_DIR),
        help="Local destination directory for sync pull and teardown checksum verification.",
    )
    p_watch.add_argument("--sync-identity", default=None, help="Optional SSH private key for sync pull (defaults to --ssh-identity).")
    p_watch.add_argument(
        "--sync-interval-min",
        type=float,
        default=DEFAULT_SYNC_INTERVAL_MIN,
        help="Optional periodic non-fatal sync pull interval in minutes (0 = disabled).",
    )
    p_watch.add_argument(
        "--stall-util-pct",
        type=float,
        default=DEFAULT_STALL_UTIL_PCT,
        help="GPU utilization percent threshold for sustained idle stall alert (default 10.0).",
    )
    p_watch.add_argument(
        "--stall-minutes",
        type=float,
        default=DEFAULT_STALL_MINUTES,
        help="Sustained minutes below --stall-util-pct before emitting [GPU-STALL-WARN] (default 10.0).",
    )
    p_watch.add_argument(
        "--auto-teardown-on-stall",
        action="store_true",
        help="Trigger sync-before-teardown and exit 4 when sustained GPU stall alert fires (off by default).",
    )
    p_watch.add_argument(
        "--allow-empty-artifacts",
        action="store_true",
        help="Pass --allow-empty-artifacts to normal teardown script invocation.",
    )
    p_watch.add_argument(
        "--max-iterations",
        type=int,
        default=0,
        help="Stop after N polls (0 = run continuously until hard-stop or signal).",
    )
    p_watch.set_defaults(func=cmd_watch)

    p_test = sub.add_parser("self-test", help="Run deterministic offline unit test suite (temp files only).")
    p_test.set_defaults(func=cmd_self_test)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BudgetError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
