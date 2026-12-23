#!/usr/bin/env python3
"""Round 2 Final Empirical Integrity Gate, Read-Only ORX Teardown/Spend Verifier,
and Co-Signed Audit Report Generator.

SAFETY GUARANTEE:
    This module is STRICTLY READ-ONLY with respect to ORX.
    The only live ORX subcommands it can ever execute are:
      - `orx --version`
      - `orx instance list <org_id>`
    It never invokes `create`, `delete`, `stop`, `exec`, or any mutating command.

Pure Python 3 standard library only (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

DEFAULT_ORG_ID = "01a19e77-33f5-7a11-9ae9-984cff718ca5"
DEFAULT_SPEND_CAP_USD = 50.00
DEFAULT_COST_ABS_TOL_USD = 0.05
DEFAULT_COST_REL_TOL = 0.01  # 1%
DEFAULT_RAW_DIR = Path("/Users/gavin/Desktop/deducing/experiments/raw")
ALLOWED_ORX_SUBCOMMANDS = frozenset({("--version",), ("instance", "list")})

TERMINATED_STATUSES = frozenset(
    {
        "deleted",
        "terminated",
        "destroyed",
        "removed",
        "gone",
        "archived",
        "decommissioned",
        "released",
    }
)

BLOCKING_SEVERITIES = frozenset({"CRITICAL", "HIGH", "MEDIUM"})
RESOLVED_STATUSES = frozenset(
    {
        "resolved",
        "fixed",
        "closed",
        "verified",
        "verified_fixed",
        "remediated",
        "patched",
    }
)
FAIL_STATUSES = frozenset(
    {
        "fail",
        "failed",
        "error",
        "alert",
        "blocked",
        "underperformed",
        "degraded",
        "mismatch",
        "stale",
    }
)
PASS_STATUSES = frozenset({"pass", "passed", "ok", "clean", "verified", "matched"})

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
EMPTY_ORX_RE = re.compile(
    r"^\s*(?:no\s+(?:active\s+|running\s+)?instances(?:\s+found)?(?:\s+in\s+org\s+\S+)?\.?|none\.?|0\s+instances\.?)\s*$",
    re.IGNORECASE,
)
SEPARATOR_LINE_RE = re.compile(r"^[\s|+=\-─━═┌┐└┘├┤┬┴┼:]+$")
PRICE_RE = re.compile(r"\$?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*(?:hr|h|hour))?", re.IGNORECASE)
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
SAFE_ORG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REDACT_RE = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*|bearer\s+|sk-)([A-Za-z0-9._\-/+]{6,})"
)
ID_LIKE_RE = re.compile(
    r"^(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|(?=[A-Za-z0-9._-]*[\d\-_])[A-Za-z0-9][A-Za-z0-9._-]{5,})$",
    re.IGNORECASE,
)
HEADER_STATUS_RE = re.compile(r"\b(?:status|state|phase|ssh|endpoint|price|\$/hr|rate|gpu|type|created)\b", re.I)
HEADER_ID_RE = re.compile(r"\b(?:id|instance(?:\s+id|_id)?|uuid|vm(?:\s+id|_id)?|name)\b", re.I)
FOOTER_RE = re.compile(r"^\s*(?:total|showing|count)\s*[:=]\s*\d+\b", re.IGNORECASE)
KNOWN_STATUS_WORDS = frozenset(
    {
        "running",
        "active",
        "starting",
        "pending",
        "provisioning",
        "booting",
        "creating",
        "stopping",
        "stopped",
        "restarting",
        "paused",
        "ready",
        "live",
        "online",
        "up",
        "down",
        "unknown",
        "error",
        "failed",
        "exited",
        "shutdown",
        "shut_down",
        "terminated",
        "deleted",
        "destroyed",
        "removed",
        "gone",
        "archived",
        "decommissioned",
        "released",
    }
)


@dataclass
class GateFailure:
    code: str
    severity: str
    gate: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrxInstance:
    instance_id: str
    status: str = "active"
    name: Optional[str] = None
    ssh_endpoint: Optional[str] = None
    hourly_rate_usd: Optional[float] = None
    instance_type: Optional[str] = None
    raw_line: str = ""

    @property
    def is_terminated(self) -> bool:
        return self.status.strip().lower() in TERMINATED_STATUSES


@dataclass
class OrxListParseResult:
    parsed_ok: bool
    parse_format: str
    instances: List[OrxInstance] = field(default_factory=list)
    error: Optional[str] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class OrxSessionRecord:
    instance_id: str
    start_utc: Optional[str]
    end_utc: Optional[str]
    elapsed_hours: Optional[float]
    hourly_rate_usd: Optional[float]
    recomputed_cost_usd: Optional[float]
    reported_cost_usd: Optional[float]
    source: str
    notes: List[str] = field(default_factory=list)


@dataclass
class NormalizedFinding:
    finding_id: str
    source: str
    severity: str
    category: str
    location: str
    summary: str
    raw_status: str
    resolved: bool
    resolution_evidence: str = ""
    remediation: str = ""


@dataclass
class ArtifactRecord:
    rel_path: str
    abs_path: str
    manifest_sha256: Optional[str]
    local_sha256: Optional[str]
    manifest_bytes: Optional[int]
    local_bytes: Optional[int]
    status: str  # MATCH, MISMATCH, SIZE_MISMATCH, MISSING, PATH_ESCAPE, UNLISTED_LOCAL


def _strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def _redact_secrets(text: str) -> str:
    return REDACT_RE.sub(lambda m: f"{m.group(1)}[REDACTED]", text)


def _norm_id(value: Any) -> str:
    return str(value).strip()


def _ids_match(a: str, b: str) -> bool:
    """Exact case-insensitive ID match, or safe >=8-char prefix match for short table IDs."""
    na = a.strip().lower()
    nb = b.strip().lower()
    if not na or not nb:
        return False
    if na == nb:
        return True
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    return len(shorter) >= 8 and longer.startswith(shorter)


def _match_id_in_set(candidate: str, pool: Sequence[str]) -> Optional[str]:
    for item in pool:
        if _ids_match(candidate, item):
            return item
    return None


def _parse_float_strict(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "n/a", "-", "na"}:
        return None
    match = PRICE_RE.search(text.replace(",", ""))
    if not match:
        return None
    try:
        fval = float(match.group(1))
    except ValueError:
        return None
    return fval if math.isfinite(fval) else None


def _load_json_strict(path: Path) -> Any:
    def _reject_constant(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok}")

    raw_text = path.read_text(encoding="utf-8")
    return json.loads(raw_text, parse_constant=_reject_constant)


def parse_utc_timestamp(value: Any) -> Tuple[Optional[datetime], bool, Optional[str]]:
    """Parse an ISO-8601 timestamp into UTC datetime.

    Returns (dt_utc, had_timezone, error_msg).
    """
    if value is None:
        return None, False, "missing timestamp"
    text = str(value).strip()
    if not text:
        return None, False, "empty timestamp"
    if text.endswith("Z") or text.endswith("z"):
        iso = text[:-1] + "+00:00"
    else:
        iso = text
    # Handle space separator and Python 3.9+ fractional seconds cleanly
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        # Handle >6 fractional digits by truncating to microseconds
        m = re.match(
            r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})\.(\d+)(.*)$",
            iso,
        )
        if not m:
            return None, False, f"invalid ISO-8601 timestamp: {text!r}"
        frac = (m.group(2) + "000000")[:6]
        try:
            dt = datetime.fromisoformat(f"{m.group(1)}.{frac}{m.group(3)}")
        except ValueError:
            return None, False, f"invalid ISO-8601 timestamp: {text!r}"
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc), False, None
    return dt.astimezone(timezone.utc), True, None


def _extract_instance_from_dict(obj: Mapping[str, Any]) -> Optional[OrxInstance]:
    inst_id = None
    for key in ("id", "instance_id", "uuid", "vm_id", "box_id", "machine_id", "name"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            inst_id = str(val).strip()
            break
    if not inst_id:
        return None
    status = "active"
    for key in ("status", "state", "phase", "lifecycle_state"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            status = str(val).strip().lower()
            break
    name = str(obj["name"]).strip() if obj.get("name") is not None else None
    ssh_endpoint = None
    for key in ("ssh_endpoint", "ssh", "endpoint", "host", "ip", "address", "ssh_command"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            ssh_endpoint = str(val).strip()
            break
    rate = None
    for key in ("hourly_rate_usd", "price_per_hour", "rate_usd_per_hr", "price", "rate", "hourly_price", "cost_per_hour"):
        if key in obj:
            rate = _parse_float_strict(obj[key])
            if rate is not None:
                break
    inst_type = None
    for key in ("instance_type", "gpu", "gpu_type", "machine_type", "flavor", "tier", "type"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            inst_type = str(val).strip()
            break
    return OrxInstance(
        instance_id=inst_id,
        status=status,
        name=name,
        ssh_endpoint=ssh_endpoint,
        hourly_rate_usd=rate,
        instance_type=inst_type,
        raw_line=json.dumps(obj, sort_keys=True),
    )


def _map_header_to_canonical(header: str) -> str:
    h = re.sub(r"[^a-z0-9$/_ ]+", "", header.strip().lower())
    h_compact = re.sub(r"\s+", "_", h)
    if h_compact in {"id", "instance_id", "instance", "uuid", "vm_id", "box_id"} or h.endswith(" id"):
        return "id"
    if h_compact in {"status", "state", "phase"}:
        return "status"
    if h_compact == "name":
        return "name"
    if "ssh" in h or "endpoint" in h or h_compact in {"host", "ip", "address"}:
        return "ssh_endpoint"
    if "price" in h or "rate" in h or "$/hr" in h or "cost" in h:
        return "hourly_rate_usd"
    if "gpu" in h or "type" in h or "flavor" in h:
        return "instance_type"
    return h_compact


def _parse_pipe_table(lines: Sequence[str]) -> Optional[OrxListParseResult]:
    table_lines = [ln for ln in lines if ln.count("|") >= 2 or ("│" in ln and ln.count("│") >= 2)]
    if len(table_lines) < 2:
        return None
    sep = "│" if "│" in table_lines[0] and "|" not in table_lines[0] else "|"
    data_rows: List[List[str]] = []
    for ln in table_lines:
        if SEPARATOR_LINE_RE.match(ln):
            continue
        parts = [c.strip() for c in ln.strip().strip(sep).split(sep)]
        if any(parts):
            data_rows.append(parts)
    if len(data_rows) < 2:
        return None
    header_joined = " ".join(data_rows[0])
    if not (HEADER_ID_RE.search(header_joined) and HEADER_STATUS_RE.search(header_joined)):
        return None
    headers = [_map_header_to_canonical(h) for h in data_rows[0]]
    instances: List[OrxInstance] = []
    for row in data_rows[1:]:
        if len(row) < 1:
            continue
        row_dict: Dict[str, Any] = {}
        for idx, col in enumerate(headers):
            if idx < len(row):
                row_dict[col] = row[idx]
        inst = _extract_instance_from_dict(row_dict)
        if inst is not None:
            inst.raw_line = " | ".join(row)
            instances.append(inst)
    return OrxListParseResult(parsed_ok=True, parse_format="pipe_table", instances=instances)


def _parse_aligned_table(lines: Sequence[str]) -> Optional[OrxListParseResult]:
    header_idx: Optional[int] = None
    col_spans: List[Tuple[int, int, str]] = []
    for idx, ln in enumerate(lines):
        if SEPARATOR_LINE_RE.match(ln) or FOOTER_RE.match(ln):
            continue
        if HEADER_ID_RE.search(ln) and HEADER_STATUS_RE.search(ln):
            # Split columns on 2+ spaces to preserve headers like "INSTANCE ID" or "SSH ENDPOINT"
            matches = list(re.finditer(r"\S+(?: \S+)*", ln))
            # Merge single-space tokens only if original separator is 1 space; split on >=2 spaces
            raw_cols = list(re.finditer(r"[^\s]+(?:\s(?!\s)[^\s]+)*", ln))
            if len(raw_cols) < 2:
                raw_cols = matches
            if len(raw_cols) >= 2:
                header_idx = idx
                for c_i, m in enumerate(raw_cols):
                    start = m.start()
                    end = raw_cols[c_i + 1].start() if c_i + 1 < len(raw_cols) else 10**6
                    col_spans.append((start, end, _map_header_to_canonical(m.group(0))))
                break
    if header_idx is None:
        return None
    # Check whether data rows are multi-space separated vs strictly fixed-width
    instances: List[OrxInstance] = []
    for ln in lines[header_idx + 1 :]:
        stripped = ln.strip()
        if not stripped or SEPARATOR_LINE_RE.match(ln) or FOOTER_RE.match(ln):
            continue
        if EMPTY_ORX_RE.match(ln):
            continue
        row_dict: Dict[str, Any] = {}
        # Try fixed-width slicing first
        for start, end, col_name in col_spans:
            seg = ln[start:end].strip() if start < len(ln) else ""
            if seg:
                row_dict[col_name] = seg
        # Fallback to splitting on 2+ spaces if header ID didn't align cleanly
        if "id" not in row_dict:
            parts = re.split(r"\s{2,}", stripped)
            if len(parts) < 2:
                parts = stripped.split()
            row_dict = {}
            for c_i, (_, _, col_name) in enumerate(col_spans):
                if c_i < len(parts):
                    row_dict[col_name] = parts[c_i]
        # Clean case where two adjacent columns bled into one slice without >=2 spaces
        if "id" in row_dict and "status" not in row_dict and " " in row_dict["id"]:
            toks = row_dict["id"].split()
            if len(toks) >= 2 and toks[1].lower() in KNOWN_STATUS_WORDS:
                row_dict["id"] = toks[0]
                row_dict["status"] = toks[1]
        if "id" in row_dict and row_dict["id"].lower() in {"id", "instance", "name", "uuid"}:
            continue
        inst = _extract_instance_from_dict(row_dict)
        if inst is not None:
            inst.raw_line = ln.strip()
            instances.append(inst)
    return OrxListParseResult(parsed_ok=True, parse_format="aligned_table", instances=instances)


def _parse_kv_blocks(text: str) -> Optional[OrxListParseResult]:
    blocks = re.split(r"\n\s*\n|\n\s*---+\s*\n", text.strip())
    instances: List[OrxInstance] = []
    saw_kv = False
    for block in blocks:
        kv: Dict[str, Any] = {}
        for ln in block.splitlines():
            m = re.match(r"^\s*([A-Za-z][A-Za-z0-9_ $/()-]{0,30})\s*[:=]\s*(.+?)\s*$", ln)
            if m:
                key = _map_header_to_canonical(m.group(1))
                kv[key] = m.group(2).strip()
        if "id" in kv and ("status" in kv or "ssh_endpoint" in kv or "hourly_rate_usd" in kv):
            saw_kv = True
            inst = _extract_instance_from_dict(kv)
            if inst is not None:
                inst.raw_line = "; ".join(f"{k}={v}" for k, v in kv.items())
                instances.append(inst)
    if saw_kv:
        return OrxListParseResult(parsed_ok=True, parse_format="kv_blocks", instances=instances)
    return None


def parse_orx_instance_list(raw_output: str) -> OrxListParseResult:
    """Parse stdout of `orx instance list <org_id>` across JSON, table, KV, and text formats.

    Fails closed (`parsed_ok=False`) on blank or unrecognized output so CLI errors
    never masquerade as zero active instances.
    """
    cleaned = _strip_ansi(raw_output).replace("\r\n", "\n").replace("\r", "\n")
    stripped = cleaned.strip()
    if not stripped:
        return OrxListParseResult(
            parsed_ok=False,
            parse_format="empty",
            error="empty output from `orx instance list` (cannot verify zero instances)",
        )

    if EMPTY_ORX_RE.match(stripped):
        return OrxListParseResult(parsed_ok=True, parse_format="empty_message", instances=[])

    # 1. JSON format
    if stripped[0] in "[{":
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return OrxListParseResult(
                parsed_ok=False,
                parse_format="invalid_json",
                error=f"failed to parse JSON output from `orx instance list`: {exc}",
            )
        items: Optional[List[Any]] = None
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            for key in ("instances", "data", "items", "results", "vms", "boxes"):
                if key in payload and isinstance(payload[key], list):
                    items = payload[key]
                    break
            if items is None:
                single = _extract_instance_from_dict(payload)
                if single is not None:
                    return OrxListParseResult(parsed_ok=True, parse_format="json_object", instances=[single])
                if not payload or payload.get("count") == 0 or payload.get("total") == 0:
                    return OrxListParseResult(parsed_ok=True, parse_format="json_empty", instances=[])
                return OrxListParseResult(
                    parsed_ok=False,
                    parse_format="unrecognized_json",
                    error=f"unrecognized JSON object keys in `orx instance list`: {sorted(payload.keys())}",
                )
        instances: List[OrxInstance] = []
        for entry in items:
            if isinstance(entry, str) and entry.strip():
                instances.append(OrxInstance(instance_id=entry.strip(), status="active", raw_line=entry.strip()))
            elif isinstance(entry, Mapping):
                inst = _extract_instance_from_dict(entry)
                if inst is None:
                    return OrxListParseResult(
                        parsed_ok=False,
                        parse_format="invalid_json_entry",
                        error=f"JSON instance entry missing ID field: {entry!r}",
                    )
                instances.append(inst)
            else:
                return OrxListParseResult(
                    parsed_ok=False,
                    parse_format="invalid_json_entry",
                    error=f"unexpected JSON entry type in `orx instance list`: {type(entry).__name__}",
                )
        return OrxListParseResult(parsed_ok=True, parse_format="json", instances=instances)

    lines = [ln for ln in cleaned.splitlines() if ln.strip()]

    # Handle single informational non-empty line plus decorative footer
    non_sep_lines = [ln for ln in lines if not SEPARATOR_LINE_RE.match(ln)]
    if len(non_sep_lines) == 1 and EMPTY_ORX_RE.match(non_sep_lines[0]):
        return OrxListParseResult(parsed_ok=True, parse_format="empty_message", instances=[])

    # 2. Pipe/box table
    pipe_res = _parse_pipe_table(lines)
    if pipe_res is not None:
        return pipe_res

    # 3. Header-aligned whitespace table
    table_res = _parse_aligned_table(lines)
    if table_res is not None:
        return table_res

    # 4. Key-value blocks
    kv_res = _parse_kv_blocks(cleaned)
    if kv_res is not None:
        return kv_res

    # 5. Free-form line-per-instance fallback (strictly requires ID-like token + known status or $/hr/ssh)
    fallback_instances: List[OrxInstance] = []
    unrecognized_lines: List[str] = []
    for ln in non_sep_lines:
        s = ln.strip()
        if FOOTER_RE.match(s) or EMPTY_ORX_RE.match(s):
            continue
        toks = s.split()
        if len(toks) >= 2 and ID_LIKE_RE.match(toks[0]):
            cand_status = toks[1].strip("()[],:").lower()
            rest = " ".join(toks[2:])
            has_meta = ("@" in s) or ("$" in s) or ("/hr" in s.lower()) or (cand_status in KNOWN_STATUS_WORDS)
            if has_meta:
                status = cand_status if cand_status in KNOWN_STATUS_WORDS else "active"
                rate = None
                price_match = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)(?:\s*/\s*(?:hr|h|hour))?", s, re.I)
                if price_match:
                    rate = _parse_float_strict(price_match.group(1))
                ssh_match = re.search(r"(?:ssh\s+(?:-p\s+\d+\s+)?\S+@\S+|\S+@[A-Za-z0-9.\-]+(?::\d+)?)", s)
                fallback_instances.append(
                    OrxInstance(
                        instance_id=toks[0],
                        status=status,
                        ssh_endpoint=ssh_match.group(0) if ssh_match else None,
                        hourly_rate_usd=rate,
                        raw_line=s,
                    )
                )
                continue
        unrecognized_lines.append(s)

    if fallback_instances and not unrecognized_lines:
        return OrxListParseResult(parsed_ok=True, parse_format="line_text", instances=fallback_instances)

    return OrxListParseResult(
        parsed_ok=False,
        parse_format="unrecognized_text",
        error=f"unrecognized `orx instance list` output ({len(unrecognized_lines)} unparsed lines); first={unrecognized_lines[0]!r}"
        if unrecognized_lines
        else "unrecognized `orx instance list` output",
    )


def _validate_read_only_orx_cmd(args: Sequence[str]) -> None:
    """Hard runtime safety interlock preventing any mutating ORX command."""
    if not args:
        raise RuntimeError("Empty ORX command refused")
    if tuple(args) == ("--version",):
        return
    if len(args) == 3 and args[0] == "instance" and args[1] == "list":
        if not SAFE_ORG_ID_RE.match(args[2]):
            raise ValueError(f"Unsafe ORX org_id rejected: {args[2]!r}")
        return
    raise RuntimeError(f"SAFETY INTERLOCK: non-read-only ORX command refused: {list(args)!r}")


def run_orx_instance_list(
    org_id: str,
    orx_bin: str = "orx",
    timeout_sec: int = 30,
) -> Dict[str, Any]:
    """Execute ONLY `orx --version` and `orx instance list <org_id>` (strictly read-only)."""
    cmd_args = ("instance", "list", org_id)
    _validate_read_only_orx_cmd(cmd_args)

    version_str = "unknown"
    try:
        ver_args = ("--version",)
        _validate_read_only_orx_cmd(ver_args)
        ver_proc = subprocess.run(
            [orx_bin, *ver_args],
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
            check=False,
        )
        if ver_proc.returncode == 0 and ver_proc.stdout.strip():
            version_str = ver_proc.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        version_str = "unavailable"

    cmd = [orx_bin, *cmd_args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        return {
            "mode": "live",
            "command": " ".join(cmd),
            "orx_version": version_str,
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "ok": False,
            "error": f"orx binary not found: {orx_bin}",
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "mode": "live",
            "command": " ".join(cmd),
            "orx_version": version_str,
            "returncode": None,
            "stdout": _redact_secrets((exc.stdout or "") if isinstance(exc.stdout, str) else ""),
            "stderr": _redact_secrets((exc.stderr or "") if isinstance(exc.stderr, str) else ""),
            "ok": False,
            "error": f"orx instance list timed out after {timeout_sec}s",
        }

    stdout = _redact_secrets(proc.stdout or "")
    stderr = _redact_secrets(proc.stderr or "")
    return {
        "mode": "live",
        "command": " ".join(cmd),
        "orx_version": version_str,
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "ok": proc.returncode == 0,
        "error": None if proc.returncode == 0 else f"orx instance list exited {proc.returncode}: {stderr.strip()}",
    }


def _extract_id_list(entries: Any) -> Tuple[List[str], List[Mapping[str, Any]]]:
    ids: List[str] = []
    dicts: List[Mapping[str, Any]] = []
    if not isinstance(entries, list):
        return ids, dicts
    for item in entries:
        if isinstance(item, str) and item.strip():
            ids.append(item.strip())
        elif isinstance(item, Mapping):
            dicts.append(item)
            for key in ("id", "instance_id", "uuid", "vm_id", "box_id", "machine_id", "name"):
                val = item.get(key)
                if val is not None and str(val).strip():
                    ids.append(str(val).strip())
                    break
    return ids, dicts


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _compute_session_cost(
    *,
    instance_id: str,
    start_raw: Any,
    end_raw: Any,
    rate_raw: Any,
    reported_raw: Any,
    duration_raw: Any,
    source: str,
    failures: List[GateFailure],
) -> OrxSessionRecord:
    notes: List[str] = []
    rate = _parse_float_strict(rate_raw)
    reported = _parse_float_strict(reported_raw)
    dt_start, start_tz, start_err = parse_utc_timestamp(start_raw)
    dt_end, end_tz, end_err = parse_utc_timestamp(end_raw)

    elapsed_hours: Optional[float] = None
    recomputed_cost: Optional[float] = None

    if start_err or end_err:
        if start_err and end_err and duration_raw is not None:
            dur = _parse_float_strict(duration_raw)
            if dur is not None and dur >= 0:
                elapsed_hours = dur
                notes.append("used duration_hours (no timestamps provided)")
                failures.append(
                    GateFailure(
                        code="ORX_MISSING_TIMESTAMPS",
                        severity="MEDIUM",
                        gate="ORX Spend",
                        message=f"Instance {instance_id} lacks UTC start/end timestamps (only duration_hours={dur:.4f} provided).",
                        details={"instance_id": instance_id, "source": source},
                    )
                )
            else:
                failures.append(
                    GateFailure(
                        code="ORX_INVALID_DURATION",
                        severity="CRITICAL",
                        gate="ORX Spend",
                        message=f"Instance {instance_id} has invalid duration_hours={duration_raw!r}.",
                    )
                )
        else:
            missing_parts = []
            if start_err:
                missing_parts.append(f"start_utc ({start_err})")
            if end_err:
                missing_parts.append(f"end_utc ({end_err})")
            failures.append(
                GateFailure(
                    code="ORX_MISSING_END_TIME" if end_err else "ORX_MISSING_START_TIME",
                    severity="CRITICAL",
                    gate="ORX Spend",
                    message=f"Instance {instance_id} missing/invalid timestamp(s): {', '.join(missing_parts)}.",
                    details={"instance_id": instance_id, "source": source},
                )
            )
    else:
        assert dt_start is not None and dt_end is not None
        if not start_tz or not end_tz:
            notes.append("naive timestamp assumed UTC")
            failures.append(
                GateFailure(
                    code="ORX_NAIVE_TIMESTAMP",
                    severity="MEDIUM",
                    gate="ORX Spend",
                    message=f"Instance {instance_id} timestamp omits explicit UTC timezone suffix.",
                    details={"instance_id": instance_id, "start_utc": str(start_raw), "end_utc": str(end_raw)},
                )
            )
        secs = (dt_end - dt_start).total_seconds()
        if secs < 0:
            failures.append(
                GateFailure(
                    code="ORX_NEGATIVE_DURATION",
                    severity="CRITICAL",
                    gate="ORX Spend",
                    message=f"Instance {instance_id} has end_utc before start_utc ({secs:.1f}s).",
                    details={"instance_id": instance_id, "start_utc": str(start_raw), "end_utc": str(end_raw)},
                )
            )
        else:
            elapsed_hours = secs / 3600.0

    if rate is None or rate < 0:
        failures.append(
            GateFailure(
                code="ORX_MISSING_RATE",
                severity="CRITICAL",
                gate="ORX Spend",
                message=f"Instance {instance_id} missing or invalid hourly_rate_usd={rate_raw!r}.",
                details={"instance_id": instance_id, "source": source},
            )
        )
    elif elapsed_hours is not None:
        recomputed_cost = elapsed_hours * rate

    return OrxSessionRecord(
        instance_id=instance_id,
        start_utc=dt_start.isoformat() if dt_start else (str(start_raw) if start_raw is not None else None),
        end_utc=dt_end.isoformat() if dt_end else (str(end_raw) if end_raw is not None else None),
        elapsed_hours=elapsed_hours,
        hourly_rate_usd=rate,
        recomputed_cost_usd=recomputed_cost,
        reported_cost_usd=reported,
        source=source,
        notes=notes,
    )


def evaluate_orx_teardown_and_spend(
    *,
    org_id: str,
    list_exec: Dict[str, Any],
    parse_result: OrxListParseResult,
    receipt: Optional[Mapping[str, Any]],
    receipt_path: Optional[Path],
    spend_cap_usd: float,
    cost_abs_tol_usd: float,
    cost_rel_tol: float,
    allow_no_receipt: bool,
) -> Tuple[Dict[str, Any], List[GateFailure]]:
    failures: List[GateFailure] = []

    if not list_exec.get("ok"):
        failures.append(
            GateFailure(
                code="ORX_LIST_FAILED",
                severity="CRITICAL",
                gate="ORX Teardown",
                message=f"Read-only `orx instance list` failed: {list_exec.get('error')}",
            )
        )
    if not parse_result.parsed_ok:
        failures.append(
            GateFailure(
                code="ORX_PARSE_ERROR",
                severity="CRITICAL",
                gate="ORX Teardown",
                message=f"Unable to parse `orx instance list` output: {parse_result.error}",
                details={"parse_format": parse_result.parse_format},
            )
        )

    created_ids: List[str] = []
    created_dicts: List[Mapping[str, Any]] = []
    untouchable_ids: List[str] = []
    sessions: List[OrxSessionRecord] = []
    reported_total: Optional[float] = None
    extra_charges_usd = 0.0
    effective_cap = float(spend_cap_usd)

    if receipt is None:
        if not allow_no_receipt:
            failures.append(
                GateFailure(
                    code="ORX_RECEIPT_MISSING",
                    severity="HIGH",
                    gate="ORX Spend",
                    message="orx_receipt.json was not provided; cannot verify swarm instance ownership or spend.",
                )
            )
    else:
        receipt_cap = _parse_float_strict(_first_present(receipt, ("spend_cap_usd", "budget_cap_usd", "max_spend_usd")))
        if receipt_cap is not None and receipt_cap > 0:
            effective_cap = min(effective_cap, receipt_cap)

        receipt_org = _first_present(receipt, ("org_id", "organization_id"))
        if receipt_org is not None and str(receipt_org).strip() and str(receipt_org).strip() != org_id:
            failures.append(
                GateFailure(
                    code="ORX_ORG_MISMATCH",
                    severity="CRITICAL",
                    gate="ORX Teardown",
                    message=f"Receipt org_id ({receipt_org}) does not match audited org_id ({org_id}).",
                )
            )

        for key in ("created_instances", "our_instances", "swarm_instances", "instances"):
            if key in receipt:
                ids_k, dicts_k = _extract_id_list(receipt[key])
                for cid in ids_k:
                    if not _match_id_in_set(cid, created_ids):
                        created_ids.append(cid)
                created_dicts.extend(dicts_k)
        single_id = _first_present(receipt, ("created_instance_id", "instance_id"))
        if single_id is not None and str(single_id).strip():
            sid = str(single_id).strip()
            if not _match_id_in_set(sid, created_ids):
                created_ids.append(sid)

        for key in (
            "untouchable_instances",
            "preexisting_instances",
            "pre_existing_instances",
            "protected_instances",
            "external_instances",
            "baseline_instances",
            "ignore_instances",
        ):
            if key in receipt:
                ids_u, _ = _extract_id_list(receipt[key])
                for uid in ids_u:
                    if not _match_id_in_set(uid, untouchable_ids):
                        untouchable_ids.append(uid)

        # Guard against mislabeling our own created instance as untouchable
        for cid in created_ids:
            conflict = _match_id_in_set(cid, untouchable_ids)
            if conflict is not None:
                failures.append(
                    GateFailure(
                        code="ORX_RECEIPT_CONFLICT",
                        severity="CRITICAL",
                        gate="ORX Teardown",
                        message=f"Instance {cid} is listed in both created_instances and untouchable_instances ({conflict}).",
                    )
                )

        top_start = _first_present(receipt, ("start_utc", "started_at", "created_at", "launched_at"))
        top_end = _first_present(receipt, ("end_utc", "ended_at", "deleted_at", "terminated_at", "stopped_at"))
        top_rate = _first_present(receipt, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "hourly_price", "rate"))
        top_duration = _first_present(receipt, ("duration_hours", "elapsed_hours", "hours"))
        top_reported = _first_present(
            receipt,
            ("reported_cost_usd", "total_reported_cost_usd", "total_cost_usd", "billed_cost_usd", "cost_usd"),
        )
        reported_total = _parse_float_strict(top_reported)

        for extra_key in ("extra_charges_usd", "storage_cost_usd", "egress_cost_usd", "other_cost_usd"):
            extra_val = _parse_float_strict(receipt.get(extra_key))
            if extra_val is not None:
                if extra_val < 0:
                    failures.append(
                        GateFailure(
                            code="ORX_NEGATIVE_EXTRA_COST",
                            severity="CRITICAL",
                            gate="ORX Spend",
                            message=f"Receipt field {extra_key} is negative ({extra_val}).",
                        )
                    )
                else:
                    extra_charges_usd += extra_val

        # Gather sessions without double-counting
        top_sessions = _first_present(receipt, ("sessions", "billing_sessions", "runs"))
        handled_ids: Set[str] = set()
        if isinstance(top_sessions, list) and top_sessions:
            for idx, sess in enumerate(top_sessions):
                if not isinstance(sess, Mapping):
                    continue
                sid = str(_first_present(sess, ("instance_id", "id", "uuid", "name")) or f"session-{idx + 1}").strip()
                if sid != f"session-{idx + 1}" and not _match_id_in_set(sid, created_ids):
                    created_ids.append(sid)
                handled_ids.add(sid.lower())
                sessions.append(
                    _compute_session_cost(
                        instance_id=sid,
                        start_raw=_first_present(sess, ("start_utc", "started_at", "created_at", "launched_at")) or top_start,
                        end_raw=_first_present(sess, ("end_utc", "ended_at", "deleted_at", "terminated_at", "stopped_at")) or top_end,
                        rate_raw=_first_present(sess, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate"))
                        if _first_present(sess, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate")) is not None
                        else top_rate,
                        reported_raw=_first_present(sess, ("reported_cost_usd", "cost_usd", "billed_usd")),
                        duration_raw=_first_present(sess, ("duration_hours", "elapsed_hours", "hours")),
                        source="receipt.sessions",
                        failures=failures,
                    )
                )

        for idx, cdict in enumerate(created_dicts):
            sid = str(_first_present(cdict, ("id", "instance_id", "uuid", "vm_id", "box_id", "machine_id", "name")) or f"instance-{idx + 1}").strip()
            if sid.lower() in handled_ids:
                continue
            nested = cdict.get("sessions")
            if isinstance(nested, list) and nested:
                handled_ids.add(sid.lower())
                for s_i, ns in enumerate(nested):
                    if not isinstance(ns, Mapping):
                        continue
                    sessions.append(
                        _compute_session_cost(
                            instance_id=sid,
                            start_raw=_first_present(ns, ("start_utc", "started_at", "created_at", "launched_at")) or _first_present(cdict, ("start_utc", "started_at", "created_at")) or top_start,
                            end_raw=_first_present(ns, ("end_utc", "ended_at", "deleted_at", "terminated_at", "stopped_at")) or _first_present(cdict, ("end_utc", "ended_at", "deleted_at", "terminated_at")) or top_end,
                            rate_raw=_first_present(ns, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate"))
                            if _first_present(ns, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate")) is not None
                            else (
                                _first_present(cdict, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate"))
                                if _first_present(cdict, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate")) is not None
                                else top_rate
                            ),
                            reported_raw=_first_present(ns, ("reported_cost_usd", "cost_usd", "billed_usd")),
                            duration_raw=_first_present(ns, ("duration_hours", "elapsed_hours", "hours")),
                            source=f"receipt.created_instances[{idx}].sessions[{s_i}]",
                            failures=failures,
                        )
                    )
                continue
            c_start = _first_present(cdict, ("start_utc", "started_at", "created_at", "launched_at"))
            c_end = _first_present(cdict, ("end_utc", "ended_at", "deleted_at", "terminated_at", "stopped_at"))
            c_rate = _first_present(cdict, ("hourly_rate_usd", "rate_usd_per_hr", "price_per_hour", "price", "rate"))
            c_dur = _first_present(cdict, ("duration_hours", "elapsed_hours", "hours"))
            if c_start is not None or c_end is not None or c_dur is not None or c_rate is not None:
                handled_ids.add(sid.lower())
                sessions.append(
                    _compute_session_cost(
                        instance_id=sid,
                        start_raw=c_start if c_start is not None else top_start,
                        end_raw=c_end if c_end is not None else top_end,
                        rate_raw=c_rate if c_rate is not None else top_rate,
                        reported_raw=_first_present(cdict, ("reported_cost_usd", "cost_usd", "billed_usd")),
                        duration_raw=c_dur if c_dur is not None else top_duration,
                        source=f"receipt.created_instances[{idx}]",
                        failures=failures,
                    )
                )

        # Fallback: top-level window for string-only created_instances list
        unhandled_ids = [cid for cid in created_ids if cid.lower() not in handled_ids]
        if unhandled_ids and (top_start is not None or top_end is not None or top_duration is not None):
            if len(unhandled_ids) > 1:
                failures.append(
                    GateFailure(
                        code="ORX_MISSING_PER_INSTANCE_TIMESTAMPS",
                        severity="HIGH",
                        gate="ORX Spend",
                        message=(
                            f"{len(unhandled_ids)} created instances share top-level timestamps without per-instance sessions; "
                            "conservatively billing each instance across the full window."
                        ),
                        details={"instance_ids": unhandled_ids},
                    )
                )
            for cid in unhandled_ids:
                sessions.append(
                    _compute_session_cost(
                        instance_id=cid,
                        start_raw=top_start,
                        end_raw=top_end,
                        rate_raw=top_rate,
                        reported_raw=reported_total if len(unhandled_ids) == 1 and not sessions else None,
                        duration_raw=top_duration,
                        source="receipt.top_level",
                        failures=failures,
                    )
                )
        elif unhandled_ids:
            for cid in unhandled_ids:
                failures.append(
                    GateFailure(
                        code="ORX_MISSING_BILLING_DATA",
                        severity="CRITICAL",
                        gate="ORX Spend",
                        message=f"Created instance {cid} has no session timestamps/rates in receipt.",
                    )
                )

    # Compute total recomputed spend
    recomputed_total = extra_charges_usd
    incomplete_spend = False
    for s in sessions:
        if s.recomputed_cost_usd is None:
            incomplete_spend = True
        else:
            recomputed_total += s.recomputed_cost_usd
        if s.reported_cost_usd is not None and s.recomputed_cost_usd is not None:
            s_diff = abs(s.recomputed_cost_usd - s.reported_cost_usd)
            s_tol = max(cost_abs_tol_usd, cost_rel_tol * max(abs(s.recomputed_cost_usd), abs(s.reported_cost_usd)))
            if s_diff > s_tol:
                failures.append(
                    GateFailure(
                        code="ORX_SESSION_COST_MISMATCH",
                        severity="HIGH",
                        gate="ORX Spend",
                        message=(
                            f"Session {s.instance_id} reported=${s.reported_cost_usd:.4f} vs "
                            f"recomputed=${s.recomputed_cost_usd:.4f} (diff=${s_diff:.4f} > tol=${s_tol:.4f})."
                        ),
                    )
                )

    # Compare reported_total vs recomputed_total if reported_total is provided
    cost_diff_usd: Optional[float] = None
    cost_tol_usd: Optional[float] = None
    cost_consistent: Optional[bool] = None
    if reported_total is not None and not incomplete_spend:
        cost_diff_usd = abs(recomputed_total - reported_total)
        cost_tol_usd = max(cost_abs_tol_usd, cost_rel_tol * max(abs(recomputed_total), abs(reported_total)))
        cost_consistent = cost_diff_usd <= cost_tol_usd
        if not cost_consistent:
            failures.append(
                GateFailure(
                    code="ORX_COST_MISMATCH",
                    severity="HIGH",
                    gate="ORX Spend",
                    message=(
                        f"Total reported_cost_usd (${reported_total:.4f}) disagrees with independently recomputed "
                        f"spend (${recomputed_total:.4f}); diff=${cost_diff_usd:.4f} > tol=${cost_tol_usd:.4f}."
                    ),
                    details={
                        "reported_cost_usd": reported_total,
                        "recomputed_cost_usd": recomputed_total,
                        "diff_usd": cost_diff_usd,
                        "tol_usd": cost_tol_usd,
                    },
                )
            )

    # Strict budget cap check (check both recomputed AND reported!)
    if not incomplete_spend and recomputed_total > effective_cap + 1e-9:
        failures.append(
            GateFailure(
                code="ORX_BUDGET_EXCEEDED",
                severity="CRITICAL",
                gate="ORX Spend",
                message=f"Recomputed ORX spend ${recomputed_total:.2f} exceeds hard cap ${effective_cap:.2f}.",
                details={"recomputed_cost_usd": recomputed_total, "spend_cap_usd": effective_cap},
            )
        )
    if reported_total is not None and reported_total > effective_cap + 1e-9:
        failures.append(
            GateFailure(
                code="ORX_REPORTED_BUDGET_EXCEEDED",
                severity="CRITICAL",
                gate="ORX Spend",
                message=f"Reported ORX spend ${reported_total:.2f} exceeds hard cap ${effective_cap:.2f}.",
                details={"reported_cost_usd": reported_total, "spend_cap_usd": effective_cap},
            )
        )

    # Live teardown verification against parsed instances
    leaked_created: List[Dict[str, Any]] = []
    untouchable_active: List[Dict[str, Any]] = []
    uncatalogued_active: List[Dict[str, Any]] = []
    terminated_seen: List[Dict[str, Any]] = []

    if parse_result.parsed_ok:
        for inst in parse_result.instances:
            matched_created = _match_id_in_set(inst.instance_id, created_ids)
            matched_untouch = _match_id_in_set(inst.instance_id, untouchable_ids)
            info = asdict(inst)
            if inst.is_terminated:
                terminated_seen.append(info)
                continue
            if matched_created is not None:
                info["matched_receipt_id"] = matched_created
                leaked_created.append(info)
                failures.append(
                    GateFailure(
                        code="ORX_LEAKED_INSTANCE",
                        severity="CRITICAL",
                        gate="ORX Teardown",
                        message=(
                            f"Swarm-created instance {inst.instance_id} is still present/active "
                            f"(status={inst.status!r}) in org {org_id}."
                        ),
                        details=info,
                    )
                )
            elif matched_untouch is not None:
                info["matched_receipt_id"] = matched_untouch
                untouchable_active.append(info)
            else:
                uncatalogued_active.append(info)
                failures.append(
                    GateFailure(
                        code="ORX_UNCATALOGUED_ACTIVE_INSTANCE",
                        severity="HIGH",
                        gate="ORX Teardown",
                        message=(
                            f"Uncatalogued active instance {inst.instance_id} (status={inst.status!r}) "
                            "found in org list — neither in created_instances nor untouchable_instances."
                        ),
                        details=info,
                    )
                )

    summary = {
        "org_id": org_id,
        "command": list_exec.get("command"),
        "mode": list_exec.get("mode"),
        "orx_version": list_exec.get("orx_version"),
        "read_only_enforced": True,
        "list_returncode": list_exec.get("returncode"),
        "parse_ok": parse_result.parsed_ok,
        "parse_format": parse_result.parse_format,
        "parse_error": parse_result.error,
        "receipt_path": str(receipt_path) if receipt_path else None,
        "receipt_present": receipt is not None,
        "created_instance_ids": created_ids,
        "untouchable_instance_ids": untouchable_ids,
        "live_instance_count": len(parse_result.instances) if parse_result.parsed_ok else None,
        "leaked_created_instances": leaked_created,
        "untouchable_active_instances": untouchable_active,
        "uncatalogued_active_instances": uncatalogued_active,
        "terminated_seen_instances": terminated_seen,
        "sessions": [asdict(s) for s in sessions],
        "extra_charges_usd": round(extra_charges_usd, 6),
        "recomputed_total_usd": None if incomplete_spend else round(recomputed_total, 6),
        "reported_total_usd": round(reported_total, 6) if reported_total is not None else None,
        "cost_diff_usd": round(cost_diff_usd, 6) if cost_diff_usd is not None else None,
        "cost_tol_usd": round(cost_tol_usd, 6) if cost_tol_usd is not None else None,
        "cost_consistent": cost_consistent,
        "spend_cap_usd": effective_cap,
        "raw_stdout_transcript": _redact_secrets(_strip_ansi(list_exec.get("stdout", ""))),
        "raw_stderr_transcript": _redact_secrets(_strip_ansi(list_exec.get("stderr", ""))),
        "total_elapsed_hours": round(sum(s.elapsed_hours for s in sessions if s.elapsed_hours is not None), 6),
    }
    return summary, failures


def sha256_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest().lower(), total_bytes


def _parse_sync_manifest(manifest_path: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    raw_text = manifest_path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    entries: List[Dict[str, Any]] = []
    if not stripped:
        return [], "empty manifest file"
    if stripped[0] in "[{":
        try:
            data = _load_json_strict(manifest_path)
        except (ValueError, json.JSONDecodeError) as exc:
            return [], f"invalid JSON sync manifest: {exc}"
        if isinstance(data, dict):
            container = None
            for key in ("files", "artifacts", "entries", "raw_files", "synced_files"):
                if key in data:
                    container = data[key]
                    break
            if container is None:
                # Flat mapping: path -> sha256 or path -> {sha256, bytes}
                container = data
            if isinstance(container, dict):
                for p, val in container.items():
                    if isinstance(val, str):
                        entries.append({"path": p, "sha256": val.strip().lower(), "bytes": None})
                    elif isinstance(val, Mapping):
                        sha = _first_present(val, ("sha256", "digest", "hash", "checksum"))
                        sz = _first_present(val, ("bytes", "size", "size_bytes"))
                        entries.append(
                            {
                                "path": p,
                                "sha256": str(sha).strip().lower() if sha is not None else None,
                                "bytes": int(sz) if isinstance(sz, int) and not isinstance(sz, bool) else None,
                            }
                        )
            elif isinstance(container, list):
                data = container
            else:
                return [], f"unsupported JSON sync manifest structure under container: {type(container).__name__}"
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, Mapping):
                    return [], f"invalid manifest entry type: {type(item).__name__}"
                p = _first_present(item, ("path", "file", "rel_path", "relpath", "name"))
                sha = _first_present(item, ("sha256", "digest", "hash", "checksum"))
                sz = _first_present(item, ("bytes", "size", "size_bytes"))
                if not p:
                    return [], f"manifest entry missing path: {item!r}"
                entries.append(
                    {
                        "path": str(p),
                        "sha256": str(sha).strip().lower() if sha is not None else None,
                        "bytes": int(sz) if isinstance(sz, int) and not isinstance(sz, bool) else None,
                    }
                )
        return entries, None

    # sha256sum text manifest
    for lineno, ln in enumerate(stripped.splitlines(), start=1):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = SHA256_LINE_RE.match(s)
        if not m:
            return [], f"unrecognized manifest line {lineno}: {s!r}"
        entries.append({"path": m.group(2).strip(), "sha256": m.group(1).lower(), "bytes": None})
    return entries, None


def verify_sync_manifest(
    *,
    raw_dir: Path,
    manifest_path: Optional[Path],
    strict_manifest: bool = False,
) -> Tuple[Dict[str, Any], List[GateFailure]]:
    failures: List[GateFailure] = []
    records: List[ArtifactRecord] = []
    raw_root = raw_dir.resolve()
    manifest_rel_seen: Set[str] = set()

    if manifest_path is not None:
        if not manifest_path.is_file():
            failures.append(
                GateFailure(
                    code="MANIFEST_MISSING",
                    severity="CRITICAL",
                    gate="SHA-256 Artifacts",
                    message=f"Sync manifest file not found: {manifest_path}",
                )
            )
            return {
                "raw_dir": str(raw_root),
                "manifest_path": str(manifest_path),
                "manifest_count": 0,
                "matched_count": 0,
                "mismatch_count": 0,
                "missing_count": 0,
                "unlisted_local_count": 0,
                "total_bytes": 0,
                "records": [],
            }, failures

        entries, parse_err = _parse_sync_manifest(manifest_path)
        if parse_err is not None:
            failures.append(
                GateFailure(
                    code="MANIFEST_PARSE_ERROR",
                    severity="CRITICAL",
                    gate="SHA-256 Artifacts",
                    message=f"Failed to parse sync manifest {manifest_path}: {parse_err}",
                )
            )
        for entry in entries:
            entry_path_str = entry["path"]
            exp_sha = entry["sha256"]
            exp_bytes = entry["bytes"]

            if not exp_sha or not SHA256_HEX_RE.match(exp_sha):
                failures.append(
                    GateFailure(
                        code="MANIFEST_INVALID_SHA256",
                        severity="CRITICAL",
                        gate="SHA-256 Artifacts",
                        message=f"Invalid SHA-256 digest in manifest for {entry_path_str!r}: {exp_sha!r}",
                    )
                )

            p_obj = Path(entry_path_str)
            # Strip leading "./" or "experiments/raw/" style prefixes only if path doesn't exist directly
            candidate = p_obj.resolve() if p_obj.is_absolute() else (raw_root / p_obj).resolve()
            if not p_obj.is_absolute() and not candidate.exists():
                for prefix in ("experiments/raw/", "raw/"):
                    if entry_path_str.startswith(prefix):
                        alt = (raw_root / entry_path_str[len(prefix) :]).resolve()
                        if alt.exists():
                            candidate = alt
                            break
            try:
                rel = candidate.relative_to(raw_root).as_posix()
            except ValueError:
                records.append(
                    ArtifactRecord(
                        rel_path=entry_path_str,
                        abs_path=str(candidate),
                        manifest_sha256=exp_sha,
                        local_sha256=None,
                        manifest_bytes=exp_bytes,
                        local_bytes=None,
                        status="PATH_ESCAPE",
                    )
                )
                failures.append(
                    GateFailure(
                        code="ARTIFACT_PATH_ESCAPE",
                        severity="CRITICAL",
                        gate="SHA-256 Artifacts",
                        message=f"Manifest path {entry_path_str!r} escapes raw_dir {raw_root}.",
                    )
                )
                continue

            manifest_rel_seen.add(rel)
            if not candidate.is_file():
                records.append(
                    ArtifactRecord(
                        rel_path=rel,
                        abs_path=str(candidate),
                        manifest_sha256=exp_sha,
                        local_sha256=None,
                        manifest_bytes=exp_bytes,
                        local_bytes=None,
                        status="MISSING",
                    )
                )
                failures.append(
                    GateFailure(
                        code="ARTIFACT_MISSING",
                        severity="CRITICAL",
                        gate="SHA-256 Artifacts",
                        message=f"Manifest raw artifact missing locally: {rel}",
                    )
                )
                continue

            local_sha, local_bytes = sha256_file(candidate)
            if exp_bytes is not None and local_bytes != exp_bytes:
                status = "SIZE_MISMATCH"
                failures.append(
                    GateFailure(
                        code="ARTIFACT_SIZE_MISMATCH",
                        severity="CRITICAL",
                        gate="SHA-256 Artifacts",
                        message=f"Byte size mismatch for {rel}: manifest={exp_bytes} vs local={local_bytes}.",
                    )
                )
            elif not exp_sha or local_sha != exp_sha:
                status = "MISMATCH"
                failures.append(
                    GateFailure(
                        code="ARTIFACT_SHA256_MISMATCH",
                        severity="CRITICAL",
                        gate="SHA-256 Artifacts",
                        message=f"SHA-256 mismatch for {rel}: manifest={exp_sha} vs local={local_sha}.",
                        details={"rel_path": rel, "manifest_sha256": exp_sha, "local_sha256": local_sha},
                    )
                )
            else:
                status = "MATCH"

            records.append(
                ArtifactRecord(
                    rel_path=rel,
                    abs_path=str(candidate),
                    manifest_sha256=exp_sha,
                    local_sha256=local_sha,
                    manifest_bytes=exp_bytes,
                    local_bytes=local_bytes,
                    status=status,
                )
            )

    # Inventory any local files present under raw_dir not covered by the manifest
    unlisted_count = 0
    if raw_root.is_dir():
        for file_path in sorted(p for p in raw_root.rglob("*") if p.is_file()):
            rel = file_path.resolve().relative_to(raw_root).as_posix()
            if rel in manifest_rel_seen:
                continue
            local_sha, local_bytes = sha256_file(file_path)
            records.append(
                ArtifactRecord(
                    rel_path=rel,
                    abs_path=str(file_path.resolve()),
                    manifest_sha256=None,
                    local_sha256=local_sha,
                    manifest_bytes=None,
                    local_bytes=local_bytes,
                    status="UNLISTED_LOCAL",
                )
            )
            unlisted_count += 1
            if manifest_path is not None and strict_manifest:
                failures.append(
                    GateFailure(
                        code="ARTIFACT_UNLISTED_LOCAL",
                        severity="HIGH",
                        gate="SHA-256 Artifacts",
                        message=f"Unlisted local file present in raw_dir under --strict-manifest: {rel}",
                    )
                )

    matched = sum(1 for r in records if r.status == "MATCH")
    mismatched = sum(1 for r in records if r.status in {"MISMATCH", "SIZE_MISMATCH", "PATH_ESCAPE"})
    missing = sum(1 for r in records if r.status == "MISSING")
    total_bytes = sum(r.local_bytes or 0 for r in records)

    return {
        "raw_dir": str(raw_root),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "manifest_count": len(manifest_rel_seen),
        "matched_count": matched,
        "mismatch_count": mismatched,
        "missing_count": missing,
        "unlisted_local_count": unlisted_count,
        "total_bytes": total_bytes,
        "records": [asdict(r) for r in records],
    }, failures


def _normalize_severity(raw: Any) -> str:
    s = str(raw or "INFO").strip().upper()
    if s in {"CRITICAL", "BLOCKER", "FATAL", "P0"}:
        return "CRITICAL"
    if s in {"HIGH", "ERROR", "SEVERE", "P1"}:
        return "HIGH"
    if s in {"MEDIUM", "MODERATE", "WARN", "WARNING", "P2"}:
        return "MEDIUM"
    if s in {"LOW", "MINOR", "P3"}:
        return "LOW"
    return "INFO"


def _load_ledger(ledger_path: Optional[Path]) -> Tuple[Dict[str, Dict[str, Any]], List[GateFailure]]:
    if ledger_path is None:
        return {}, []
    if not ledger_path.is_file():
        return {}, [
            GateFailure(
                code="LEDGER_MISSING",
                severity="CRITICAL",
                gate="Fix Ledger",
                message=f"Specified resolution ledger does not exist: {ledger_path}",
            )
        ]
    try:
        data = _load_json_strict(ledger_path)
    except (ValueError, json.JSONDecodeError) as exc:
        return {}, [
            GateFailure(
                code="LEDGER_PARSE_ERROR",
                severity="CRITICAL",
                gate="Fix Ledger",
                message=f"Failed to parse resolution ledger {ledger_path}: {exc}",
            )
        ]
    entries: List[Mapping[str, Any]] = []
    if isinstance(data, list):
        entries = [e for e in data if isinstance(e, Mapping)]
    elif isinstance(data, dict):
        for key in ("resolutions", "entries", "ledger", "fixes", "findings"):
            if key in data and isinstance(data[key], list):
                entries = [e for e in data[key] if isinstance(e, Mapping)]
                break
        if not entries:
            out: Dict[str, Dict[str, Any]] = {}
            for k, v in data.items():
                if isinstance(v, Mapping):
                    out[str(k).strip()] = dict(v)
            return out, []
    out = {}
    for entry in entries:
        fid = _first_present(entry, ("finding_id", "id", "issue_id"))
        if fid is not None and str(fid).strip():
            out[str(fid).strip()] = dict(entry)
    return out, []


def _extract_findings_from_report(
    report: Mapping[str, Any],
    source: str,
    ledger: Mapping[str, Mapping[str, Any]],
) -> List[NormalizedFinding]:
    raw_items: List[Mapping[str, Any]] = []
    for key in ("findings", "issues", "alerts", "violations"):
        val = report.get(key)
        if isinstance(val, list):
            raw_items.extend(x for x in val if isinstance(x, Mapping))
    results: List[NormalizedFinding] = []
    for idx, item in enumerate(raw_items):
        fid = str(_first_present(item, ("id", "finding_id", "issue_id")) or f"{source}-{idx + 1}").strip()
        sev = _normalize_severity(_first_present(item, ("severity", "level")))
        cat = str(_first_present(item, ("category", "check", "rule", "type")) or "general")
        file_loc = str(_first_present(item, ("file", "path", "artifact", "location")) or "-")
        line_no = _first_present(item, ("line", "lineno"))
        location = f"{file_loc}:{line_no}" if line_no is not None else file_loc
        summary = str(_first_present(item, ("evidence", "message", "summary", "description", "title")) or "")
        remediation = str(_first_present(item, ("remediation", "fix_suggestion", "action")) or "")
        status_raw = str(_first_present(item, ("status", "resolution", "state")) or "open").strip().lower()
        inline_resolved = item.get("resolved") is True or status_raw in RESOLVED_STATUSES
        evidence = str(_first_present(item, ("fix_commit", "commit", "fix_evidence", "resolution_evidence", "diff", "resolution_note")) or "")

        ledger_entry = ledger.get(fid)
        if ledger_entry is not None:
            l_status = str(_first_present(ledger_entry, ("status", "resolution", "state")) or "").strip().lower()
            l_ev = str(
                _first_present(
                    ledger_entry,
                    ("fix_commit", "commit", "evidence", "fix_evidence", "diff", "resolution_note", "fix_summary"),
                )
                or ""
            ).strip()
            l_resolved = ledger_entry.get("resolved") is True or l_status in RESOLVED_STATUSES
            if l_resolved and l_ev:
                inline_resolved = True
                status_raw = l_status or "resolved"
                evidence = l_ev
            elif l_status:
                status_raw = l_status
                if l_ev:
                    evidence = l_ev
                inline_resolved = False

        results.append(
            NormalizedFinding(
                finding_id=fid,
                source=source,
                severity=sev,
                category=cat,
                location=location,
                summary=summary,
                raw_status=status_raw,
                resolved=inline_resolved,
                resolution_evidence=evidence,
                remediation=remediation,
            )
        )
    return results


def _count_list_field(report: Mapping[str, Any], paths: Sequence[Tuple[str, ...]]) -> List[Any]:
    found: List[Any] = []
    for path in paths:
        cur: Any = report
        for seg in path:
            if isinstance(cur, Mapping) and seg in cur:
                cur = cur[seg]
            else:
                cur = None
                break
        if isinstance(cur, list):
            found.extend(cur)
    return found


def _extract_sota_rows(r2_report: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    failures_list: List[Dict[str, Any]] = []
    candidates: List[Any] = []
    for key in ("sota_cross_check", "sota_checks", "sota_results", "sota_comparisons"):
        val = r2_report.get(key)
        if isinstance(val, list):
            candidates.extend(val)
        elif isinstance(val, Mapping):
            for sub in ("results", "checks", "comparisons", "rows", "entries"):
                if isinstance(val.get(sub), list):
                    candidates.extend(val[sub])
    if isinstance(r2_report.get("sota"), Mapping):
        for sub in ("results", "checks", "comparisons", "rows", "entries"):
            if isinstance(r2_report["sota"].get(sub), list):
                candidates.extend(r2_report["sota"][sub])
    for item in candidates:
        if not isinstance(item, Mapping):
            continue
        passed = item.get("pass")
        if passed is None:
            passed = item.get("passed")
        status_raw = str(item.get("status") or ("PASS" if passed is True else ("FAIL" if passed is False else "UNKNOWN"))).upper()
        is_fail = (passed is False) or (status_raw.lower() in FAIL_STATUSES)
        row = {
            "baseline": str(item.get("baseline") or item.get("method") or "-"),
            "benchmark": str(item.get("benchmark") or item.get("dataset") or "-"),
            "metric": str(item.get("metric") or "-"),
            "published_value": item.get("published_value"),
            "reproduced_value": item.get("reproduced_value", item.get("measured_value")),
            "direction": str(item.get("direction") or "-"),
            "max_allowed_degradation_rel": item.get("max_allowed_degradation_rel"),
            "status": "FAIL" if is_fail else ("PASS" if (passed is True or status_raw.lower() in PASS_STATUSES) else status_raw),
            "source": str(item.get("source") or item.get("citation") or "-"),
        }
        rows.append(row)
        if is_fail:
            failures_list.append(row)
    # Explicit failure/alert arrays not already duplicated
    explicit_fails = _count_list_field(
        r2_report,
        (
            ("sota_failures",),
            ("sota_alerts",),
            ("sota", "failures"),
            ("sota", "alerts"),
            ("sota_cross_check", "failures"),
            ("sota_cross_check", "alerts"),
        ),
    )
    if explicit_fails and not failures_list:
        for ef in explicit_fails:
            if isinstance(ef, Mapping):
                failures_list.append(dict(ef))
            else:
                failures_list.append({"message": str(ef), "status": "FAIL"})
    return rows, failures_list


def evaluate_audit_reports(
    *,
    r1_code_path: Optional[Path],
    r1_stats_path: Optional[Path],
    r2_reaudit_path: Optional[Path],
    ledger_path: Optional[Path],
) -> Tuple[Dict[str, Any], List[GateFailure]]:
    failures: List[GateFailure] = []
    ledger, ledger_failures = _load_ledger(ledger_path)
    failures.extend(ledger_failures)

    loaded: Dict[str, Optional[Mapping[str, Any]]] = {}
    for label, path in (
        ("r1_code", r1_code_path),
        ("r1_stats", r1_stats_path),
        ("r2_reaudit", r2_reaudit_path),
    ):
        if path is None:
            loaded[label] = None
            failures.append(
                GateFailure(
                    code=f"MISSING_REPORT_{label.upper()}",
                    severity="CRITICAL",
                    gate="Report Ingestion",
                    message=f"Required audit report not supplied: {label}",
                )
            )
            continue
        if not path.is_file():
            loaded[label] = None
            failures.append(
                GateFailure(
                    code=f"MISSING_REPORT_{label.upper()}",
                    severity="CRITICAL",
                    gate="Report Ingestion",
                    message=f"Required audit report file not found ({label}): {path}",
                )
            )
            continue
        try:
            obj = _load_json_strict(path)
        except (ValueError, json.JSONDecodeError) as exc:
            loaded[label] = None
            failures.append(
                GateFailure(
                    code=f"INVALID_REPORT_{label.upper()}",
                    severity="CRITICAL",
                    gate="Report Ingestion",
                    message=f"Failed to parse JSON report ({label}) at {path}: {exc}",
                )
            )
            continue
        if not isinstance(obj, Mapping):
            loaded[label] = None
            failures.append(
                GateFailure(
                    code=f"INVALID_REPORT_{label.upper()}",
                    severity="CRITICAL",
                    gate="Report Ingestion",
                    message=f"Expected JSON object in report ({label}) at {path}, got {type(obj).__name__}.",
                )
            )
            continue
        loaded[label] = obj

    all_findings: List[NormalizedFinding] = []
    for label in ("r1_code", "r1_stats", "r2_reaudit"):
        rep = loaded.get(label)
        if rep is not None:
            all_findings.extend(_extract_findings_from_report(rep, label, ledger))

    unresolved_blocking = [
        f for f in all_findings if f.severity in BLOCKING_SEVERITIES and not f.resolved
    ]
    for f in unresolved_blocking:
        failures.append(
            GateFailure(
                code="UNRESOLVED_FINDING",
                severity=f.severity,
                gate="R1/R2 Findings",
                message=f"[{f.source}] Unresolved {f.severity} finding {f.finding_id} ({f.category} @ {f.location}): {f.summary}",
                details=asdict(f),
            )
        )

    # Guard against reports saying pass=false or unresolved counts > 0 without listing findings
    for label in ("r1_code", "r1_stats", "r2_reaudit"):
        rep = loaded.get(label)
        if rep is None:
            continue
        has_findings_list = any(isinstance(rep.get(k), list) for k in ("findings", "issues", "alerts", "violations"))
        if rep.get("pass") is False and not has_findings_list:
            failures.append(
                GateFailure(
                    code=f"REPORT_FAILED_{label.upper()}",
                    severity="HIGH",
                    gate="R1/R2 Findings",
                    message=f"Report {label} declares pass=false without an enumerated findings list.",
                )
            )

    # R1 <-> R2 numerical discrepancies, stale artifacts, and SOTA baseline checks
    discrepancies: List[Any] = []
    stale_artifacts: List[Any] = []
    sota_rows: List[Dict[str, Any]] = []
    sota_failures: List[Dict[str, Any]] = []

    r2_rep = loaded.get("r2_reaudit")
    if r2_rep is not None:
        discrepancies = _count_list_field(
            r2_rep,
            (
                ("r1_r2_discrepancies",),
                ("cross_round_discrepancies",),
                ("numerical_discrepancies",),
                ("discrepancies",),
                ("mismatches",),
                ("cross_check", "discrepancies"),
                ("cross_check", "mismatches"),
                ("cross_round_agreement", "discrepancies"),
                ("cross_round_agreement", "mismatches"),
            ),
        )
        cross_pass = None
        for subkey in ("cross_check", "cross_round_agreement"):
            if isinstance(r2_rep.get(subkey), Mapping) and "pass" in r2_rep[subkey]:
                cross_pass = r2_rep[subkey]["pass"]
        if discrepancies or cross_pass is False:
            failures.append(
                GateFailure(
                    code="R1_R2_NUMERICAL_DISCREPANCY",
                    severity="CRITICAL",
                    gate="R1-R2 Agreement",
                    message=f"Detected {len(discrepancies)} numerical discrepancy item(s) between R1 and R2 recomputations (cross_pass={cross_pass}).",
                    details={"discrepancies": discrepancies[:20]},
                )
            )

        stale_artifacts = _count_list_field(
            r2_rep,
            (
                ("stale_artifacts",),
                ("stale_files",),
                ("stale_raw_artifacts",),
                ("provenance", "stale_artifacts"),
                ("provenance", "stale_files"),
                ("provenance_diff", "stale_artifacts"),
                ("provenance_diff", "stale_files"),
            ),
        )
        prov_pass = None
        for subkey in ("provenance", "provenance_diff"):
            if isinstance(r2_rep.get(subkey), Mapping) and "pass" in r2_rep[subkey]:
                prov_pass = r2_rep[subkey]["pass"]
        if stale_artifacts or prov_pass is False:
            failures.append(
                GateFailure(
                    code="STALE_RAW_ARTIFACT",
                    severity="CRITICAL",
                    gate="Fix Provenance",
                    message=f"Detected {len(stale_artifacts)} stale pre-fix raw artifact(s) (provenance_pass={prov_pass}).",
                    details={"stale_artifacts": stale_artifacts[:20]},
                )
            )

        sota_rows, sota_failures = _extract_sota_rows(r2_rep)
        sota_pass_flag = None
        for subkey in ("sota_cross_check", "sota"):
            if isinstance(r2_rep.get(subkey), Mapping) and "pass" in r2_rep[subkey]:
                sota_pass_flag = r2_rep[subkey]["pass"]
        if sota_failures or sota_pass_flag is False:
            failures.append(
                GateFailure(
                    code="SOTA_BASELINE_SANITY_FAILURE",
                    severity="HIGH",
                    gate="SOTA Sanity",
                    message=f"Detected {len(sota_failures)} SOTA baseline sanity failure(s) (sota_pass={sota_pass_flag}).",
                    details={"sota_failures": sota_failures[:20]},
                )
            )

    severity_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
    unresolved_by_sev = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
    for f in all_findings:
        severity_counts[f.severity] = severity_counts.get(f.severity, 0) + 1
        if not f.resolved:
            unresolved_by_sev[f.severity] = unresolved_by_sev.get(f.severity, 0) + 1

    summary = {
        "reports_present": {k: (v is not None) for k, v in loaded.items()},
        "report_paths": {
            "r1_code": str(r1_code_path) if r1_code_path else None,
            "r1_stats": str(r1_stats_path) if r1_stats_path else None,
            "r2_reaudit": str(r2_reaudit_path) if r2_reaudit_path else None,
            "ledger": str(ledger_path) if ledger_path else None,
        },
        "total_findings": len(all_findings),
        "severity_counts": severity_counts,
        "unresolved_by_severity": unresolved_by_sev,
        "unresolved_blocking_count": len(unresolved_blocking),
        "resolved_count": sum(1 for f in all_findings if f.resolved),
        "findings": [asdict(f) for f in all_findings],
        "r1_r2_discrepancy_count": len(discrepancies),
        "r1_r2_discrepancies": discrepancies,
        "stale_artifact_count": len(stale_artifacts),
        "stale_artifacts": stale_artifacts,
        "sota_rows": sota_rows,
        "sota_failure_count": len(sota_failures),
        "sota_failures": sota_failures,
        "r2_stats_highlights": _extract_r2_highlights(r2_rep) if r2_rep else {},
    }
    return summary, failures


def _extract_r2_highlights(r2_rep: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("timestamp_utc", "algorithm", "raw_files_checked", "metrics_checked", "verified_findings"):
        if key in r2_rep:
            out[key] = r2_rep[key]
    return out


def _md_escape(val: Any) -> str:
    text = str(val if val is not None else "-")
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def render_markdown_report(result: Mapping[str, Any]) -> str:
    verdict = result["verdict"]
    timestamp = result["timestamp_utc"]
    orx = result["orx"]
    art = result["artifacts"]
    aud = result["audits"]
    gates = result["gates"]
    failures = result["failures"]

    lines: List[str] = [
        "# Round 1 & Round 2 Empirical Integrity & ORX Teardown Audit Report",
        "",
        f"- **Generated (UTC):** `{timestamp}`",
        f"- **ORX Organization:** `{orx['org_id']}` (strictly read-only probe: `orx instance list` only)",
        f"- **Hard Spend Cap:** `${orx['spend_cap_usd']:.2f}` (user budget margin enforced)",
        f"- **Executive Verdict:** **`{verdict}`**",
        "",
        "## 1. Executive Verdict & Hard-Gate Summary",
        "",
        f"**Final Gate Verdict: `{verdict}`** ({len(failures)} blocking failure(s)).",
        "",
        "| Gate | Measured | Threshold | Status |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for g in gates:
        lines.append(f"| {_md_escape(g['name'])} | {_md_escape(g['measured'])} | {_md_escape(g['threshold'])} | **{g['status']}** |")

    if failures:
        lines.extend(["", "### Blocking Failures", ""])
        for fl in failures:
            lines.append(f"- **`[{fl['severity']}]` `{fl['code']}` ({fl['gate']}):** {fl['message']}")

    lines.extend(
        [
            "",
            "## 2. Round 1 Code/Leakage/Fairness & Stats/Binary Findings + Fix Resolution Ledger",
            "",
            f"- **Reports Loaded:** R1 Code=`{aud['reports_present']['r1_code']}`, "
            f"R1 Stats=`{aud['reports_present']['r1_stats']}`, R2 Re-Audit=`{aud['reports_present']['r2_reaudit']}`",
            f"- **Total Findings:** `{aud['total_findings']}` "
            f"(CRITICAL={aud['severity_counts']['CRITICAL']}, HIGH={aud['severity_counts']['HIGH']}, "
            f"MEDIUM={aud['severity_counts']['MEDIUM']}, LOW={aud['severity_counts']['LOW']}, INFO={aud['severity_counts']['INFO']})",
            f"- **Resolved:** `{aud['resolved_count']}` | **Unresolved Blocking (CRITICAL/HIGH/MEDIUM):** `{aud['unresolved_blocking_count']}`",
            "",
        ]
    )
    if aud["findings"]:
        lines.extend(
            [
                "| ID | Source | Severity | Category | Location | Status | Summary | Fix Evidence / Remediation |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for f in aud["findings"]:
            ev = f["resolution_evidence"] or f["remediation"] or "-"
            status_lbl = f"RESOLVED ({f['raw_status']})" if f["resolved"] else f"OPEN ({f['raw_status']})"
            lines.append(
                f"| `{_md_escape(f['finding_id'])}` | `{_md_escape(f['source'])}` | **{f['severity']}** | "
                f"{_md_escape(f['category'])} | `{_md_escape(f['location'])}` | {_md_escape(status_lbl)} | "
                f"{_md_escape(f['summary'])} | {_md_escape(ev)} |"
            )
    else:
        lines.append("_No findings recorded across R1/R2 audit reports._")

    lines.extend(
        [
            "",
            "## 3. Round 2 Independent Post-Fix Re-Audit & Published-SOTA Baseline Cross-Check",
            "",
            f"- **R1 vs R2 Numerical Discrepancies:** `{aud['r1_r2_discrepancy_count']}` (threshold: `0`)",
            f"- **Stale Pre-Fix Raw Artifacts:** `{aud['stale_artifact_count']}` (threshold: `0`)",
            f"- **Published-SOTA Baseline Failures:** `{aud['sota_failure_count']}` (threshold: `0`)",
            "",
        ]
    )
    if aud["sota_rows"]:
        lines.extend(
            [
                "| Baseline | Benchmark | Metric | Published | Reproduced | Direction | Max Deg. Rel | Status | Source |",
                "| :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- | :--- |",
            ]
        )
        for row in aud["sota_rows"]:
            deg = row["max_allowed_degradation_rel"]
            deg_str = f"{deg:.4g}" if isinstance(deg, (int, float)) else "-"
            lines.append(
                f"| {_md_escape(row['baseline'])} | {_md_escape(row['benchmark'])} | {_md_escape(row['metric'])} | "
                f"{_md_escape(row['published_value'])} | {_md_escape(row['reproduced_value'])} | "
                f"{_md_escape(row['direction'])} | {deg_str} | **{row['status']}** | {_md_escape(row['source'])} |"
            )
    else:
        lines.append("_No SOTA cross-check entries present in `r2_reaudit.json`._")

    if aud["r1_r2_discrepancies"]:
        lines.extend(["", "### R1/R2 Numerical Discrepancies", ""])
        for item in aud["r1_r2_discrepancies"][:20]:
            lines.append(f"- `{_md_escape(json.dumps(item, sort_keys=True) if isinstance(item, (dict, list)) else item)}`")
    if aud["stale_artifacts"]:
        lines.extend(["", "### Stale Pre-Fix Raw Artifacts", ""])
        for item in aud["stale_artifacts"][:20]:
            lines.append(f"- `{_md_escape(json.dumps(item, sort_keys=True) if isinstance(item, (dict, list)) else item)}`")

    lines.extend(
        [
            "",
            "## 4. SHA-256 Raw Artifact Inventory",
            "",
            f"- **Raw Directory:** `{art['raw_dir']}`",
            f"- **Sync Manifest:** `{art['manifest_path'] or 'not provided'}`",
            f"- **Manifest Entries:** `{art['manifest_count']}` (Matched=`{art['matched_count']}`, Mismatch=`{art['mismatch_count']}`, Missing=`{art['missing_count']}`)",
            f"- **Unlisted Local Files:** `{art['unlisted_local_count']}` | **Total Local Bytes:** `{art['total_bytes']}`",
            "",
        ]
    )
    if art["records"]:
        lines.extend(
            [
                "| Relative Path | Local Bytes | Manifest SHA-256 | Local SHA-256 | Status |",
                "| :--- | ---: | :--- | :--- | :--- |",
            ]
        )
        for rec in art["records"]:
            m_sha = f"`{rec['manifest_sha256'][:16]}...`" if rec["manifest_sha256"] else "-"
            l_sha = f"`{rec['local_sha256'][:16]}...`" if rec["local_sha256"] else "-"
            l_bytes = f"{rec['local_bytes']:,}" if rec["local_bytes"] is not None else "-"
            lines.append(
                f"| `{_md_escape(rec['rel_path'])}` | {l_bytes} | {m_sha} | {l_sha} | **{rec['status']}** |"
            )
    else:
        lines.append("_No raw artifacts found or listed in manifest._")

    recomp_str = f"${orx['recomputed_total_usd']:.4f}" if orx["recomputed_total_usd"] is not None else "INCOMPLETE"
    rep_str = f"${orx['reported_total_usd']:.4f}" if orx["reported_total_usd"] is not None else "not reported"
    diff_str = f"${orx['cost_diff_usd']:.4f}" if orx["cost_diff_usd"] is not None else "-"
    tol_str = f"${orx['cost_tol_usd']:.4f}" if orx["cost_tol_usd"] is not None else "-"
    lines.extend(
        [
            "",
            "## 5. Live ORX Teardown & Spend Verification Transcript",
            "",
            f"- **Probe Mode:** `{orx['mode']}` | **Command:** `{orx['command']}` | **ORX Version:** `{orx['orx_version']}`",
            f"- **Parse Format:** `{orx['parse_format']}` (`parse_ok={orx['parse_ok']}`)",
            f"- **Receipt:** `{orx['receipt_path'] or 'not provided'}` (`present={orx['receipt_present']}`)",
            f"- **Swarm Created IDs:** `{len(orx['created_instance_ids'])}` | **Untouchable Pre-Existing IDs:** `{len(orx['untouchable_instance_ids'])}`",
            f"- **Leaked Swarm Instances:** `{len(orx['leaked_created_instances'])}` | **Untouchable Still Running (Allowed):** `{len(orx['untouchable_active_instances'])}` | **Uncatalogued Active:** `{len(orx['uncatalogued_active_instances'])}`",
            f"- **Elapsed Wall-Clock Hours (Sum):** `{orx['total_elapsed_hours']:.6f} h` | **Extra Charges:** `${orx['extra_charges_usd']:.4f}`",
            f"- **Recomputed Total Spend:** `{recomp_str}` | **Reported Total Spend:** `{rep_str}` | **Abs Diff / Tol:** `{diff_str}` / `{tol_str}` | **Cap:** `${orx['spend_cap_usd']:.2f}`",
            "",
        ]
    )
    if orx["sessions"]:
        lines.extend(
            [
                "| Instance ID | Start (UTC) | End (UTC) | Hours | Rate ($/hr) | Recomputed ($) | Reported ($) | Source |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for s in orx["sessions"]:
            hrs = f"{s['elapsed_hours']:.6f}" if s["elapsed_hours"] is not None else "-"
            rate = f"${s['hourly_rate_usd']:.4f}" if s["hourly_rate_usd"] is not None else "-"
            rc = f"${s['recomputed_cost_usd']:.4f}" if s["recomputed_cost_usd"] is not None else "-"
            rp = f"${s['reported_cost_usd']:.4f}" if s["reported_cost_usd"] is not None else "-"
            lines.append(
                f"| `{_md_escape(s['instance_id'])}` | `{_md_escape(s['start_utc'])}` | `{_md_escape(s['end_utc'])}` | "
                f"{hrs} | {rate} | {rc} | {rp} | `{_md_escape(s['source'])}` |"
            )
        lines.append("")

    if orx["untouchable_active_instances"]:
        lines.append("**Protected Pre-Existing Instances Verified Untouched:** " + ", ".join(f"`{i['instance_id']}` ({i['status']})" for i in orx["untouchable_active_instances"]))
        lines.append("")

    transcript = (orx["raw_stdout_transcript"] or "").strip() or "(empty stdout)"
    lines.extend(
        [
            "### Sanitized `orx instance list` Transcript",
            "",
            "```text",
            transcript,
            "```",
            "",
            "## 6. Co-Signatory Block",
            "",
            "| Signatory Role | Agent | Status | Scope |",
            "| :--- | :--- | :--- | :--- |",
            f"| Round 1 Code, Leakage & Fairness Auditor | `ae-r1-code` | {'SIGNED (PASS)' if (aud['reports_present']['r1_code'] and not any(f['source']=='r1_code' and f['severity'] in BLOCKING_SEVERITIES and not f['resolved'] for f in aud['findings'])) else 'WITHHELD / PENDING'} | Static AST, leakage, seed & baseline fairness |",
            f"| Round 1 Statistical, Raw-Artifact & Binary Auditor | `ae-r1-stats` | {'SIGNED (PASS)' if (aud['reports_present']['r1_stats'] and not any(f['source']=='r1_stats' and f['severity'] in BLOCKING_SEVERITIES and not f['resolved'] for f in aud['findings'])) else 'WITHHELD / PENDING'} | Independent stats, raw JSON/CSV/NPZ & binary size forensics |",
            f"| Round 2 Independent Post-Fix Re-Auditor | `ae-r2-rerun` | {'SIGNED (PASS)' if (aud['reports_present']['r2_reaudit'] and aud['r1_r2_discrepancy_count']==0 and aud['stale_artifact_count']==0 and aud['sota_failure_count']==0 and not any(f['source']=='r2_reaudit' and f['severity'] in BLOCKING_SEVERITIES and not f['resolved'] for f in aud['findings'])) else 'WITHHELD / PENDING'} | Independent from-scratch recomputation, fix provenance & SOTA cross-check |",
            f"| Round 2 Final Empirical Integrity & ORX Verifier | `ae-r2-signoff` | {'SIGNED (PASS)' if verdict == 'SIGN-OFF GRANTED' else 'WITHHELD (BLOCKED)'} | Live read-only ORX teardown, spend cap & final gate |",
            f"| Experimental Audit Lead | `audit-exp-lead` | {'CO-SIGNED (SIGN-OFF GRANTED)' if verdict == 'SIGN-OFF GRANTED' else 'PENDING / BLOCKED'} | Final adversarial experimental audit authority |",
            "",
        ]
    )
    return "\n".join(lines)


def run_final_signoff(
    *,
    org_id: str = DEFAULT_ORG_ID,
    orx_bin: str = "orx",
    orx_list_file: Optional[Path] = None,
    orx_receipt_path: Optional[Path] = None,
    spend_cap_usd: float = DEFAULT_SPEND_CAP_USD,
    cost_abs_tol_usd: float = DEFAULT_COST_ABS_TOL_USD,
    cost_rel_tol: float = DEFAULT_COST_REL_TOL,
    sync_manifest_path: Optional[Path] = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    r1_code_path: Optional[Path] = None,
    r1_stats_path: Optional[Path] = None,
    r2_reaudit_path: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    allow_no_receipt: bool = False,
    strict_manifest: bool = False,
) -> Dict[str, Any]:
    all_failures: List[GateFailure] = []

    if orx_list_file is not None:
        if not orx_list_file.is_file():
            list_exec = {
                "mode": "mock_file",
                "command": f"mock-read {orx_list_file}",
                "orx_version": "mock",
                "returncode": None,
                "stdout": "",
                "stderr": f"file not found: {orx_list_file}",
                "ok": False,
                "error": f"mock orx list file not found: {orx_list_file}",
            }
        else:
            list_exec = {
                "mode": "mock_file",
                "command": f"mock-read {orx_list_file}",
                "orx_version": "mock",
                "returncode": 0,
                "stdout": orx_list_file.read_text(encoding="utf-8"),
                "stderr": "",
                "ok": True,
                "error": None,
            }
    else:
        list_exec = run_orx_instance_list(org_id=org_id, orx_bin=orx_bin)

    parse_result = (
        parse_orx_instance_list(list_exec["stdout"])
        if list_exec.get("ok")
        else OrxListParseResult(parsed_ok=False, parse_format="command_failed", error=list_exec.get("error"))
    )

    receipt: Optional[Mapping[str, Any]] = None
    if orx_receipt_path is not None:
        if not orx_receipt_path.is_file():
            all_failures.append(
                GateFailure(
                    code="ORX_RECEIPT_NOT_FOUND",
                    severity="CRITICAL",
                    gate="ORX Spend",
                    message=f"orx_receipt.json not found: {orx_receipt_path}",
                )
            )
        else:
            try:
                loaded_r = _load_json_strict(orx_receipt_path)
                if not isinstance(loaded_r, Mapping):
                    all_failures.append(
                        GateFailure(
                            code="ORX_RECEIPT_INVALID",
                            severity="CRITICAL",
                            gate="ORX Spend",
                            message=f"orx_receipt.json must be a JSON object, got {type(loaded_r).__name__}.",
                        )
                    )
                else:
                    receipt = loaded_r
            except (ValueError, json.JSONDecodeError) as exc:
                all_failures.append(
                    GateFailure(
                        code="ORX_RECEIPT_INVALID",
                        severity="CRITICAL",
                        gate="ORX Spend",
                        message=f"Failed to parse orx_receipt.json: {exc}",
                    )
                )

    orx_summary, orx_failures = evaluate_orx_teardown_and_spend(
        org_id=org_id,
        list_exec=list_exec,
        parse_result=parse_result,
        receipt=receipt,
        receipt_path=orx_receipt_path,
        spend_cap_usd=spend_cap_usd,
        cost_abs_tol_usd=cost_abs_tol_usd,
        cost_rel_tol=cost_rel_tol,
        allow_no_receipt=allow_no_receipt,
    )
    all_failures.extend(orx_failures)

    art_summary, art_failures = verify_sync_manifest(
        raw_dir=raw_dir,
        manifest_path=sync_manifest_path,
        strict_manifest=strict_manifest,
    )
    all_failures.extend(art_failures)

    aud_summary, aud_failures = evaluate_audit_reports(
        r1_code_path=r1_code_path,
        r1_stats_path=r1_stats_path,
        r2_reaudit_path=r2_reaudit_path,
        ledger_path=ledger_path,
    )
    all_failures.extend(aud_failures)

    def _gate_ok(codes: Set[str]) -> bool:
        return not any(f.code in codes for f in all_failures)

    recomp_label = f"${orx_summary['recomputed_total_usd']:.2f}" if orx_summary["recomputed_total_usd"] is not None else "INCOMPLETE"
    gates = [
        {
            "name": "R1/R2 Required Audit Reports Loaded",
            "measured": f"{sum(1 for v in aud_summary['reports_present'].values() if v)}/3",
            "threshold": "3/3",
            "status": "PASS" if _gate_ok({"MISSING_REPORT_R1_CODE", "MISSING_REPORT_R1_STATS", "MISSING_REPORT_R2_REAUDIT", "INVALID_REPORT_R1_CODE", "INVALID_REPORT_R1_STATS", "INVALID_REPORT_R2_REAUDIT", "LEDGER_MISSING", "LEDGER_PARSE_ERROR"}) else "FAIL",
        },
        {
            "name": "Unresolved CRITICAL/HIGH/MEDIUM Findings",
            "measured": str(aud_summary["unresolved_blocking_count"]),
            "threshold": "0",
            "status": "PASS" if _gate_ok({"UNRESOLVED_FINDING", "REPORT_FAILED_R1_CODE", "REPORT_FAILED_R1_STATS", "REPORT_FAILED_R2_REAUDIT"}) else "FAIL",
        },
        {
            "name": "R1 vs R2 Numerical Discrepancies",
            "measured": str(aud_summary["r1_r2_discrepancy_count"]),
            "threshold": "0",
            "status": "PASS" if _gate_ok({"R1_R2_NUMERICAL_DISCREPANCY"}) else "FAIL",
        },
        {
            "name": "Stale Pre-Fix Raw Artifacts",
            "measured": str(aud_summary["stale_artifact_count"]),
            "threshold": "0",
            "status": "PASS" if _gate_ok({"STALE_RAW_ARTIFACT"}) else "FAIL",
        },
        {
            "name": "SOTA Baseline Sanity Failures",
            "measured": str(aud_summary["sota_failure_count"]),
            "threshold": "0",
            "status": "PASS" if _gate_ok({"SOTA_BASELINE_SANITY_FAILURE"}) else "FAIL",
        },
        {
            "name": "SHA-256 Raw Artifact Verification",
            "measured": f"{art_summary['matched_count']}/{art_summary['manifest_count']} matched, {art_summary['mismatch_count']} mismatch, {art_summary['missing_count']} missing",
            "threshold": "0 mismatch, 0 missing",
            "status": "PASS" if _gate_ok({"MANIFEST_MISSING", "MANIFEST_PARSE_ERROR", "MANIFEST_INVALID_SHA256", "ARTIFACT_PATH_ESCAPE", "ARTIFACT_MISSING", "ARTIFACT_SIZE_MISMATCH", "ARTIFACT_SHA256_MISMATCH", "ARTIFACT_UNLISTED_LOCAL"}) else "FAIL",
        },
        {
            "name": "Active Swarm ORX Instances",
            "measured": f"{len(orx_summary['leaked_created_instances'])} leaked, {len(orx_summary['uncatalogued_active_instances'])} uncatalogued",
            "threshold": "0 leaked, 0 uncatalogued",
            "status": "PASS" if _gate_ok({"ORX_LIST_FAILED", "ORX_PARSE_ERROR", "ORX_ORG_MISMATCH", "ORX_RECEIPT_CONFLICT", "ORX_LEAKED_INSTANCE", "ORX_UNCATALOGUED_ACTIVE_INSTANCE"}) else "FAIL",
        },
        {
            "name": "ORX Spend Cap & Receipt Consistency",
            "measured": f"{recomp_label} (reported={orx_summary['reported_total_usd']})",
            "threshold": f"<= ${orx_summary['spend_cap_usd']:.2f} & tol <= max(${cost_abs_tol_usd:.2f}, {cost_rel_tol*100:.0f}%)",
            "status": "PASS" if _gate_ok({"ORX_RECEIPT_MISSING", "ORX_RECEIPT_NOT_FOUND", "ORX_RECEIPT_INVALID", "ORX_MISSING_TIMESTAMPS", "ORX_MISSING_START_TIME", "ORX_MISSING_END_TIME", "ORX_NAIVE_TIMESTAMP", "ORX_INVALID_DURATION", "ORX_NEGATIVE_DURATION", "ORX_MISSING_RATE", "ORX_NEGATIVE_EXTRA_COST", "ORX_MISSING_PER_INSTANCE_TIMESTAMPS", "ORX_MISSING_BILLING_DATA", "ORX_SESSION_COST_MISMATCH", "ORX_COST_MISMATCH", "ORX_BUDGET_EXCEEDED", "ORX_REPORTED_BUDGET_EXCEEDED"}) else "FAIL",
        },
    ]

    verdict = "SIGN-OFF GRANTED" if not all_failures else "BLOCKED"
    return {
        "schema_version": "r2_signoff_orx_audit/v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "pass": verdict == "SIGN-OFF GRANTED",
        "gates": gates,
        "failure_count": len(all_failures),
        "failures": [asdict(f) for f in all_failures],
        "orx": orx_summary,
        "artifacts": art_summary,
        "audits": aud_summary,
    }


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _build_fixture_tree(root: Path) -> Dict[str, Path]:
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    f1 = raw_dir / "main_results.json"
    f1.write_text(json.dumps({"seed": 0, "score": 0.991}, indent=2) + "\n", encoding="utf-8")
    f2 = raw_dir / "ablation.csv"
    f2.write_text("seed,val\n0,1.25\n1,1.24\n", encoding="utf-8")

    sha1, b1 = sha256_file(f1)
    sha2, b2 = sha256_file(f2)
    manifest = root / "sync_manifest.json"
    _write_json(
        manifest,
        {
            "files": [
                {"path": "main_results.json", "sha256": sha1, "bytes": b1},
                {"path": "ablation.csv", "sha256": sha2, "bytes": b2},
            ]
        },
    )

    r1_code = root / "r1_code_audit.json"
    _write_json(
        r1_code,
        {
            "pass": True,
            "findings": [
                {
                    "id": "R1-CODE-001",
                    "severity": "MEDIUM",
                    "category": "seeding",
                    "file": "src/train.py",
                    "line": 42,
                    "evidence": "Missing explicit torch.cuda.manual_seed_all",
                    "status": "resolved",
                    "fix_commit": "abc1234",
                },
                {
                    "id": "R1-CODE-002",
                    "severity": "INFO",
                    "category": "style",
                    "file": "src/model.py",
                    "line": 10,
                    "evidence": "Informational docstring note",
                    "status": "open",
                },
            ],
        },
    )

    r1_stats = root / "r1_stats_audit.json"
    _write_json(r1_stats, {"pass": True, "findings": []})

    r2_reaudit = root / "r2_reaudit.json"
    _write_json(
        r2_reaudit,
        {
            "pass": True,
            "findings": [],
            "r1_r2_discrepancies": [],
            "stale_artifacts": [],
            "sota_cross_check": [
                {
                    "baseline": "Published-SOTA-Alpha",
                    "benchmark": "Bench-X",
                    "metric": "error_rate",
                    "published_value": 0.012,
                    "reproduced_value": 0.0118,
                    "direction": "lower_is_better",
                    "max_allowed_degradation_rel": 0.05,
                    "pass": True,
                    "source": "Doe et al. 2025",
                }
            ],
        },
    )

    orx_list = root / "orx_list.txt"
    orx_list.write_text(f"No instances in org {DEFAULT_ORG_ID}.\n", encoding="utf-8")

    receipt = root / "orx_receipt.json"
    _write_json(
        receipt,
        {
            "org_id": DEFAULT_ORG_ID,
            "created_instances": [
                {
                    "id": "inst-swarm-001",
                    "start_utc": "2026-12-22T01:00:00Z",
                    "end_utc": "2026-12-22T05:00:00Z",
                    "hourly_rate_usd": 3.50,
                }
            ],
            "untouchable_instances": ["inst-user-keep-999"],
            "reported_cost_usd": 14.00,
        },
    )

    return {
        "raw_dir": raw_dir,
        "manifest": manifest,
        "r1_code": r1_code,
        "r1_stats": r1_stats,
        "r2_reaudit": r2_reaudit,
        "orx_list": orx_list,
        "receipt": receipt,
    }


def _assert_check(cond: bool, msg: str, passed_list: List[str]) -> None:
    if not cond:
        raise AssertionError(f"SELF-TEST FAILED: {msg}")
    passed_list.append(msg)


def run_self_test() -> int:
    passed: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r2_signoff_selftest_") as tmp:
        root = Path(tmp)

        # Parser unit checks (real orx 0.2.32 format + JSON + pipe table + aligned table + line text + garbage)
        p_empty = parse_orx_instance_list(f"No instances in org {DEFAULT_ORG_ID}.\n")
        _assert_check(p_empty.parsed_ok and len(p_empty.instances) == 0, "parser: real orx 0.2.32 empty output", passed)

        p_json = parse_orx_instance_list(json.dumps({"instances": [{"id": "inst-j1", "status": "running", "price": "$2.50/hr"}]}))
        _assert_check(
            p_json.parsed_ok and len(p_json.instances) == 1 and p_json.instances[0].instance_id == "inst-j1" and p_json.instances[0].hourly_rate_usd == 2.50,
            "parser: JSON list with price/hr",
            passed,
        )

        p_pipe = parse_orx_instance_list(
            "| ID | STATUS | SSH | PRICE |\n"
            "| --- | --- | --- | --- |\n"
            "| inst-p1 | running | ssh root@1.2.3.4 | $3.20/hr |\n"
        )
        _assert_check(
            p_pipe.parsed_ok and len(p_pipe.instances) == 1 and p_pipe.instances[0].instance_id == "inst-p1" and p_pipe.instances[0].status == "running",
            "parser: pipe table",
            passed,
        )

        p_aligned = parse_orx_instance_list(
            "ID              STATUS    SSH ENDPOINT            PRICE\n"
            "inst-a1-998877  running   ssh -p 22 root@10.0.0.1 $3.50/hr\n"
            "inst-a2-112233  stopped   -                       $0.00/hr\n"
        )
        _assert_check(
            p_aligned.parsed_ok and len(p_aligned.instances) == 2 and p_aligned.instances[1].status == "stopped" and not p_aligned.instances[1].is_terminated,
            "parser: space-aligned table with ssh spaces & stopped non-terminated status",
            passed,
        )

        p_line = parse_orx_instance_list("019ab123-4567-7890-abcd-ef0123456789 running root@1.2.3.4:22 $2.99/hr\n")
        _assert_check(
            p_line.parsed_ok and len(p_line.instances) == 1 and p_line.instances[0].hourly_rate_usd == 2.99,
            "parser: line-per-instance UUID text",
            passed,
        )

        p_bad = parse_orx_instance_list("Error: unexpected authentication banner from server")
        _assert_check(not p_bad.parsed_ok, "parser: unrecognized text fails closed", passed)

        p_blank = parse_orx_instance_list("   \n\t  ")
        _assert_check(not p_blank.parsed_ok, "parser: blank stdout fails closed", passed)

        # Read-only interlock check
        blocked_mut = False
        try:
            _validate_read_only_orx_cmd(("instance", "delete", "inst-123"))
        except RuntimeError:
            blocked_mut = True
        _assert_check(blocked_mut, "safety: read-only interlock blocks `instance delete`", passed)

        # Scenario (a): Clean PASS generating full JSON + Markdown report
        dir_a = root / "case_a"
        fx_a = _build_fixture_tree(dir_a)
        res_a = run_final_signoff(
            orx_list_file=fx_a["orx_list"],
            orx_receipt_path=fx_a["receipt"],
            sync_manifest_path=fx_a["manifest"],
            raw_dir=fx_a["raw_dir"],
            r1_code_path=fx_a["r1_code"],
            r1_stats_path=fx_a["r1_stats"],
            r2_reaudit_path=fx_a["r2_reaudit"],
        )
        out_json_a = dir_a / "signoff.json"
        out_md_a = dir_a / "EXPERIMENT_AUDIT_R1_R2.md"
        _write_json(out_json_a, res_a)
        md_a = render_markdown_report(res_a)
        out_md_a.write_text(md_a, encoding="utf-8")
        _assert_check(res_a["verdict"] == "SIGN-OFF GRANTED" and res_a["failure_count"] == 0, "case (a): clean PASS verdict", passed)
        _assert_check(abs(res_a["orx"]["recomputed_total_usd"] - 14.00) < 1e-9, "case (a): exact spend $14.00", passed)
        _assert_check(
            all(tok in md_a for tok in ("SIGN-OFF GRANTED", "Published-SOTA-Alpha", "SHA-256 Raw Artifact Inventory", "ae-r1-code", "ae-r1-stats", "ae-r2-rerun", "ae-r2-signoff", "audit-exp-lead"))
            and out_json_a.is_file()
            and out_md_a.is_file(),
            "case (a): JSON + Markdown report generated with all required sections & co-signatories",
            passed,
        )

        # Scenario (b): Leaked active swarm instance -> BLOCKED
        dir_b = root / "case_b"
        fx_b = _build_fixture_tree(dir_b)
        fx_b["orx_list"].write_text(
            "ID              STATUS    SSH               PRICE\n"
            "inst-swarm-001  running   root@203.0.113.5  $3.50/hr\n",
            encoding="utf-8",
        )
        res_b = run_final_signoff(
            orx_list_file=fx_b["orx_list"],
            orx_receipt_path=fx_b["receipt"],
            sync_manifest_path=fx_b["manifest"],
            raw_dir=fx_b["raw_dir"],
            r1_code_path=fx_b["r1_code"],
            r1_stats_path=fx_b["r1_stats"],
            r2_reaudit_path=fx_b["r2_reaudit"],
        )
        _assert_check(
            res_b["verdict"] == "BLOCKED" and any(f["code"] == "ORX_LEAKED_INSTANCE" for f in res_b["failures"]),
            "case (b): leaked active swarm instance -> BLOCKED",
            passed,
        )

        # Scenario (c): Pre-existing untouchable instance still running while ours are deleted -> PASS
        dir_c = root / "case_c"
        fx_c = _build_fixture_tree(dir_c)
        fx_c["orx_list"].write_text(
            json.dumps({"instances": [{"id": "inst-user-keep-999", "status": "running", "price": "$4.00/hr"}]}),
            encoding="utf-8",
        )
        res_c = run_final_signoff(
            orx_list_file=fx_c["orx_list"],
            orx_receipt_path=fx_c["receipt"],
            sync_manifest_path=fx_c["manifest"],
            raw_dir=fx_c["raw_dir"],
            r1_code_path=fx_c["r1_code"],
            r1_stats_path=fx_c["r1_stats"],
            r2_reaudit_path=fx_c["r2_reaudit"],
        )
        _assert_check(
            res_c["verdict"] == "SIGN-OFF GRANTED" and len(res_c["orx"]["untouchable_active_instances"]) == 1 and len(res_c["orx"]["leaked_created_instances"]) == 0,
            "case (c): untouchable pre-existing instance still running -> PASS",
            passed,
        )

        # Scenario (d): Spend $51.20 > $50.00 -> BLOCKED
        dir_d = root / "case_d"
        fx_d = _build_fixture_tree(dir_d)
        _write_json(
            fx_d["receipt"],
            {
                "org_id": DEFAULT_ORG_ID,
                "created_instances": [
                    {
                        "id": "inst-swarm-001",
                        "start_utc": "2026-12-21T00:00:00Z",
                        "end_utc": "2026-12-21T16:00:00Z",
                        "hourly_rate_usd": 3.20,
                    }
                ],
                "reported_cost_usd": 51.20,
            },
        )
        res_d = run_final_signoff(
            orx_list_file=fx_d["orx_list"],
            orx_receipt_path=fx_d["receipt"],
            sync_manifest_path=fx_d["manifest"],
            raw_dir=fx_d["raw_dir"],
            r1_code_path=fx_d["r1_code"],
            r1_stats_path=fx_d["r1_stats"],
            r2_reaudit_path=fx_d["r2_reaudit"],
        )
        _assert_check(
            res_d["verdict"] == "BLOCKED"
            and abs(res_d["orx"]["recomputed_total_usd"] - 51.20) < 1e-9
            and any(f["code"] == "ORX_BUDGET_EXCEEDED" for f in res_d["failures"]),
            "case (d): spend $51.20 > $50.00 -> BLOCKED",
            passed,
        )

        # Scenario (e): Unresolved R1 HIGH finding -> BLOCKED (and ledger resolution -> PASS)
        dir_e = root / "case_e"
        fx_e = _build_fixture_tree(dir_e)
        _write_json(
            fx_e["r1_code"],
            {
                "findings": [
                    {
                        "id": "R1-LEAK-007",
                        "severity": "HIGH",
                        "category": "leakage",
                        "file": "src/data/split.py",
                        "line": 88,
                        "evidence": "Scaler fit called before train/test split",
                        "status": "open",
                    }
                ]
            },
        )
        res_e = run_final_signoff(
            orx_list_file=fx_e["orx_list"],
            orx_receipt_path=fx_e["receipt"],
            sync_manifest_path=fx_e["manifest"],
            raw_dir=fx_e["raw_dir"],
            r1_code_path=fx_e["r1_code"],
            r1_stats_path=fx_e["r1_stats"],
            r2_reaudit_path=fx_e["r2_reaudit"],
        )
        _assert_check(
            res_e["verdict"] == "BLOCKED" and any(f["code"] == "UNRESOLVED_FINDING" for f in res_e["failures"]),
            "case (e): unresolved R1 HIGH finding -> BLOCKED",
            passed,
        )
        ledger_e = dir_e / "ledger.json"
        _write_json(
            ledger_e,
            {"resolutions": [{"finding_id": "R1-LEAK-007", "status": "fixed", "fix_commit": "def5678"}]},
        )
        res_e2 = run_final_signoff(
            orx_list_file=fx_e["orx_list"],
            orx_receipt_path=fx_e["receipt"],
            sync_manifest_path=fx_e["manifest"],
            raw_dir=fx_e["raw_dir"],
            r1_code_path=fx_e["r1_code"],
            r1_stats_path=fx_e["r1_stats"],
            r2_reaudit_path=fx_e["r2_reaudit"],
            ledger_path=ledger_e,
        )
        _assert_check(res_e2["verdict"] == "SIGN-OFF GRANTED", "case (e2): ledger-resolved R1 HIGH finding -> PASS", passed)

        # Scenario (f): SHA-256 mismatch -> BLOCKED
        dir_f = root / "case_f"
        fx_f = _build_fixture_tree(dir_f)
        (fx_f["raw_dir"] / "main_results.json").write_text('{"seed": 0, "score": 0.999}\n', encoding="utf-8")
        res_f = run_final_signoff(
            orx_list_file=fx_f["orx_list"],
            orx_receipt_path=fx_f["receipt"],
            sync_manifest_path=fx_f["manifest"],
            raw_dir=fx_f["raw_dir"],
            r1_code_path=fx_f["r1_code"],
            r1_stats_path=fx_f["r1_stats"],
            r2_reaudit_path=fx_f["r2_reaudit"],
        )
        _assert_check(
            res_f["verdict"] == "BLOCKED" and any(f["code"] in {"ARTIFACT_SHA256_MISMATCH", "ARTIFACT_SIZE_MISMATCH"} for f in res_f["failures"]),
            "case (f): SHA-256 mismatch -> BLOCKED",
            passed,
        )

        # Extra gate tests: R1/R2 discrepancy, stale artifact, SOTA failure, cost mismatch, receipt overlap conflict
        dir_g = root / "case_g"
        fx_g = _build_fixture_tree(dir_g)
        _write_json(
            fx_g["r2_reaudit"],
            {
                "r1_r2_discrepancies": [{"metric": "mean", "r1": 0.1, "r2": 0.2}],
                "stale_artifacts": ["main_results.json"],
                "sota_cross_check": [
                    {
                        "baseline": "SOTA-Beta",
                        "benchmark": "Bench-Y",
                        "metric": "acc",
                        "published_value": 0.90,
                        "reproduced_value": 0.72,
                        "direction": "higher_is_better",
                        "max_allowed_degradation_rel": 0.05,
                        "pass": False,
                    }
                ],
            },
        )
        _write_json(
            fx_g["receipt"],
            {
                "org_id": DEFAULT_ORG_ID,
                "created_instances": [
                    {
                        "id": "inst-swarm-001",
                        "start_utc": "2026-12-22T01:00:00Z",
                        "end_utc": "2026-12-22T05:00:00Z",
                        "hourly_rate_usd": 3.50,
                    }
                ],
                "untouchable_instances": ["inst-swarm-001"],
                "reported_cost_usd": 10.00,
            },
        )
        res_g = run_final_signoff(
            orx_list_file=fx_g["orx_list"],
            orx_receipt_path=fx_g["receipt"],
            sync_manifest_path=fx_g["manifest"],
            raw_dir=fx_g["raw_dir"],
            r1_code_path=fx_g["r1_code"],
            r1_stats_path=fx_g["r1_stats"],
            r2_reaudit_path=fx_g["r2_reaudit"],
        )
        codes_g = {f["code"] for f in res_g["failures"]}
        _assert_check(
            {"R1_R2_NUMERICAL_DISCREPANCY", "STALE_RAW_ARTIFACT", "SOTA_BASELINE_SANITY_FAILURE", "ORX_COST_MISMATCH", "ORX_RECEIPT_CONFLICT"}.issubset(codes_g),
            "case (g): discrepancy + stale + SOTA + cost mismatch + receipt conflict all caught",
            passed,
        )

        # Extra gate test: unresolved MEDIUM blocks sign-off
        dir_h = root / "case_h"
        fx_h = _build_fixture_tree(dir_h)
        _write_json(
            fx_h["r1_stats"],
            {"findings": [{"id": "R1-MED-1", "severity": "MEDIUM", "category": "stats", "status": "open", "evidence": "ddof=0 used"}]},
        )
        res_h = run_final_signoff(
            orx_list_file=fx_h["orx_list"],
            orx_receipt_path=fx_h["receipt"],
            sync_manifest_path=fx_h["manifest"],
            raw_dir=fx_h["raw_dir"],
            r1_code_path=fx_h["r1_code"],
            r1_stats_path=fx_h["r1_stats"],
            r2_reaudit_path=fx_h["r2_reaudit"],
        )
        _assert_check(res_h["verdict"] == "BLOCKED", "case (h): unresolved MEDIUM finding -> BLOCKED", passed)

        # Extra gate test: sha256sum text manifest
        dir_i = root / "case_i"
        fx_i = _build_fixture_tree(dir_i)
        s1, _ = sha256_file(fx_i["raw_dir"] / "main_results.json")
        s2, _ = sha256_file(fx_i["raw_dir"] / "ablation.csv")
        txt_manifest = dir_i / "MANIFEST.sha256"
        txt_manifest.write_text(f"{s1}  main_results.json\n{s2} *ablation.csv\n", encoding="utf-8")
        res_i = run_final_signoff(
            orx_list_file=fx_i["orx_list"],
            orx_receipt_path=fx_i["receipt"],
            sync_manifest_path=txt_manifest,
            raw_dir=fx_i["raw_dir"],
            r1_code_path=fx_i["r1_code"],
            r1_stats_path=fx_i["r1_stats"],
            r2_reaudit_path=fx_i["r2_reaudit"],
        )
        _assert_check(
            res_i["verdict"] == "SIGN-OFF GRANTED" and res_i["artifacts"]["matched_count"] == 2,
            "case (i): sha256sum text manifest verified",
            passed,
        )

    print(f"SELF-TEST PASSED: {len(passed)}/{len(passed)} checks")
    for item in passed:
        print(f"  [PASS] {item}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Round 2 Final Empirical Integrity Gate, Read-Only ORX Teardown/Spend Verifier & Audit Report Generator"
    )
    p.add_argument("--org-id", default=DEFAULT_ORG_ID, help=f"ORX organization ID (default: {DEFAULT_ORG_ID})")
    p.add_argument("--orx-bin", default="orx", help="Path to orx CLI binary (default: orx)")
    p.add_argument("--orx-list-file", type=Path, default=None, help="Offline mock file containing `orx instance list` output")
    p.add_argument("--orx-receipt", type=Path, default=None, help="Path to orx_receipt.json")
    p.add_argument("--spend-cap", type=float, default=DEFAULT_SPEND_CAP_USD, help=f"Hard spend cap in USD (default: {DEFAULT_SPEND_CAP_USD:.2f})")
    p.add_argument("--cost-abs-tol", type=float, default=DEFAULT_COST_ABS_TOL_USD, help=f"Absolute spend reconciliation tolerance USD (default: {DEFAULT_COST_ABS_TOL_USD:.2f})")
    p.add_argument("--cost-rel-tol", type=float, default=DEFAULT_COST_REL_TOL, help=f"Relative spend reconciliation tolerance (default: {DEFAULT_COST_REL_TOL:.4f})")
    p.add_argument("--sync-manifest", type=Path, default=None, help="Path to JSON or sha256sum sync manifest")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help=f"Local raw artifacts directory (default: {DEFAULT_RAW_DIR})")
    p.add_argument("--r1-code", type=Path, default=None, help="Path to r1_code_audit.json")
    p.add_argument("--r1-stats", type=Path, default=None, help="Path to r1_stats_audit.json")
    p.add_argument("--r2-reaudit", type=Path, default=None, help="Path to r2_reaudit.json")
    p.add_argument("--ledger", type=Path, default=None, help="Optional issue-resolution ledger JSON")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output path for structured JSON signoff verdict")
    p.add_argument("--out-md", type=Path, default=None, help="Optional output path for co-signed Markdown report")
    p.add_argument("--allow-no-receipt", action="store_true", help="Allow missing orx_receipt.json (for offline dry runs only)")
    p.add_argument("--strict-manifest", action="store_true", help="Fail if unlisted local files exist in raw-dir when a manifest is supplied")
    p.add_argument("--no-fail", action="store_true", help="Exit 0 even when verdict is BLOCKED")
    p.add_argument("--self-test", action="store_true", help="Run isolated temporary-directory self-test suite")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    result = run_final_signoff(
        org_id=args.org_id,
        orx_bin=args.orx_bin,
        orx_list_file=args.orx_list_file,
        orx_receipt_path=args.orx_receipt,
        spend_cap_usd=args.spend_cap,
        cost_abs_tol_usd=args.cost_abs_tol,
        cost_rel_tol=args.cost_rel_tol,
        sync_manifest_path=args.sync_manifest,
        raw_dir=args.raw_dir,
        r1_code_path=args.r1_code,
        r1_stats_path=args.r1_stats,
        r2_reaudit_path=args.r2_reaudit,
        ledger_path=args.ledger,
        allow_no_receipt=args.allow_no_receipt,
        strict_manifest=args.strict_manifest,
    )

    if args.out_json is not None:
        _write_json(args.out_json, result)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_report(result), encoding="utf-8")

    print(
        f"VERDICT: {result['verdict']} | failures={result['failure_count']} | "
        f"unresolved_blocking={result['audits']['unresolved_blocking_count']} | "
        f"leaked_orx={len(result['orx']['leaked_created_instances'])} | "
        f"recomputed_spend={result['orx']['recomputed_total_usd']}"
    )
    for fl in result["failures"]:
        print(f"  [{fl['severity']}] {fl['code']} ({fl['gate']}): {fl['message']}")

    if not result["pass"] and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
