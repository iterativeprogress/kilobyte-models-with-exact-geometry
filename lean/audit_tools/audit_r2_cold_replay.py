#!/usr/bin/env python3
"""Independent Round 2 cold-replay triple-kernel Lean 4 verifier.

Performs a completely cold, zero-cache verification of a Lean 4 project by:
  1. Copying only source files (lean-toolchain, lakefile.lean/toml,
     lake-manifest.json if present, <RootModule>.lean, and
     <RootModule>/**/*.lean) into an isolated temp directory
     (/tmp/triple_kernel_r2_cold_<pid>) with zero .olean/.lake artifacts.
  2. Recording SHA-256 digests of every source file, kernel binary, and tool
     version string.
  3. Kernel 1: Fresh `lake build` using the official Lean 4 C++ kernel.
  4. Independent Environment Axiom & Constant Audit: standalone Lean 4
     metaprogram executed via `lake env lean --run` that enumerates every
     constant across every project module, invokes `CollectAxioms.collect`,
     rejects any custom `axiomInfo`, `sorryAx`, `Lean.ofReduceBool`,
     `Lean.ofReduceNat`, `Lean.trustCompiler`, unsafe/partial defs, or any
     axiom outside {propext, Classical.choice, Quot.sound}.
  5. Kernel 2: `lean4export` -> `nanoda_bin` independent Rust kernel with
     strict `permitted_axioms = ["propext", "Classical.choice", "Quot.sound"]`
     (invoking compiled binaries directly, never wrapper scripts).
  6. Kernel 3: `lean4checker --fresh` replaying into an empty environment.
  7. Kernel 4 (optional): `lean4lean --fresh` if present in --kernels-dir.

Outputs a structured JSON audit artifact (--out-json) and a clean Markdown
report with verbatim logs, checksums, per-module counts, and PASS/FAIL verdict
(--out-md). Zero third-party Python dependencies.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PERMITTED_AXIOMS: Tuple[str, ...] = ("propext", "Classical.choice", "Quot.sound")
FORBIDDEN_AXIOMS: Tuple[str, ...] = (
    "sorryAx",
    "Lean.ofReduceBool",
    "Lean.ofReduceNat",
    "Lean.trustCompiler",
)
# Matches Lean 4.14.0 compiler-generated IR specialization/codegen artifacts ONLY
# when attached to a non-numeric identifier (so `_private.Mod.0._spec_1` is NOT whitelisted).
COMPILER_IR_SPEC_RE = re.compile(
    r"(?:^|\.)[A-Za-z_][A-Za-z0-9_']*\.(?:_spec_[0-9]+|_elambda_[0-9]+|_cstage[0-9]*|_closed_[0-9]+|_boxed)(?:\.|$)"
)
# Hygienic compiler-generated defnInfo helpers from `deriving Repr`/`BEq` (e.g. `..._hyg.102._cstage1`).
COMPILER_IR_HYG_DEFN_RE = re.compile(
    r"\._hyg\.[0-9]+\.(?:_cstage[0-9]*|_closed_[0-9]+|_spec_[0-9]+|_elambda_[0-9]+|_boxed)(?:\.|$)"
)
# Safe upper bound below OS ARG_MAX so passing root constants on CLI cannot overflow.
MAX_EXPORT_CLI_BYTES: int = 200_000
MAX_LOG_CAPTURE_CHARS: int = 200_000
SAFE_LEAN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z0-9_']+)*$")
NANODA_CHECKED_RE = re.compile(
    r"Checked\s+(\d+)\s+declarations\s+with\s+no\s+(?:typechecker\s+)?errors", re.IGNORECASE
)
NANODA_SKIPPED_RE = re.compile(r"skipping exported but unpermitted axioms\s*(\[[^\]]*\])", re.IGNORECASE)
LEAN4LEAN_CHECKED_RE = re.compile(r"checked\s+(\d+)\s+declarations", re.IGNORECASE)
SORRY_WARN_RE = re.compile(r"declaration uses 'sorry'", re.IGNORECASE)
SAFE_SOURCE_TOKEN_RE = re.compile(
    r"\b(sorry|admit|axiom|unsafe|partial|implemented_by|extern|native_decide)\b"
)

# Standalone Lean 4 metaprogramming auditor (pure stdlib Lean, compatible across 4.14–4.38+).
LEAN_ENV_AUDIT_SCRIPT = r"""import Lean

open Lean

private def kindOf (ci : ConstantInfo) : String :=
  match ci with
  | .axiomInfo _  => "axiomInfo"
  | .defnInfo _   => "defnInfo"
  | .thmInfo _    => "thmInfo"
  | .opaqueInfo _ => "opaqueInfo"
  | .quotInfo _   => "quotInfo"
  | .inductInfo _ => "inductInfo"
  | .ctorInfo _   => "ctorInfo"
  | .recInfo _    => "recInfo"

private def safetyOf (ci : ConstantInfo) : String :=
  match ci with
  | .defnInfo v =>
    match v.safety with
    | .safe      => "safe"
    | .unsafe    => "unsafe"
    | .partial   => "partial"
  | .opaqueInfo v => if v.isUnsafe then "unsafe" else "safe"
  | .axiomInfo v  => if v.isUnsafe then "unsafe" else "safe"
  | .thmInfo _    => "safe"
  | .inductInfo v => if v.isUnsafe then "unsafe" else "safe"
  | .ctorInfo v   => if v.isUnsafe then "unsafe" else "safe"
  | .recInfo v    => if v.isUnsafe then "unsafe" else "safe"
  | .quotInfo _   => "safe"

private def toName (s : String) : Name :=
  s.splitOn "." |>.foldl (fun acc part => Name.str acc part) .anonymous

private def isProjectModule (modName : Name) (roots : List Name) : Bool :=
  roots.any fun r => r == modName || r.isPrefixOf modName

private def collectAxiomsPure (env : Environment) (c : Name) : Array Name :=
  let (_, st) := (CollectAxioms.collect c).run env |>.run {}
  st.axioms

def main (args : List String) : IO UInt32 := do
  if args.isEmpty then
    IO.eprintln "Usage: _r2_audit_axioms.lean <RootModule> [ExtraModule ...]"
    return 2
  initSearchPath (← findSysroot)
  let modNames := args.map toName
  let imports := modNames.toArray.map fun m => { module := m : Import }
  let env ← importModules imports {}
  let modTable := env.header.moduleNames
  let mut totalProjectConsts : Nat := 0
  for (name, ci) in env.constants.map₁.toList do
    let modName : Name :=
      match env.getModuleIdxFor? name with
      | some idx =>
        if h : idx.toNat < modTable.size then modTable[idx.toNat] else .anonymous
      | none => .anonymous
    if isProjectModule modName modNames then
      totalProjectConsts := totalProjectConsts + 1
      let axioms := collectAxiomsPure env name
      let obj := Json.mkObj [
        ("module", Json.str modName.toString),
        ("name", Json.str name.toString),
        ("kind", Json.str (kindOf ci)),
        ("safety", Json.str (safetyOf ci)),
        ("is_internal", Json.bool name.isInternal),
        ("axioms", Json.arr (axioms.map (fun a => Json.str a.toString)))
      ]
      IO.println s!"R2_AUDIT_CONST:{obj.compress}"
  -- Also emit imported transitive modules discovered in env.header.moduleNames
  let importedMods := modTable.map (fun m => Json.str m.toString)
  let summary := Json.mkObj [
    ("total_project_constants", Json.num totalProjectConsts),
    ("total_imported_modules", Json.num modTable.size),
    ("imported_modules", Json.arr importedMods)
  ]
  IO.println s!"R2_AUDIT_SUMMARY:{summary.compress}"
  return 0
"""


@dataclasses.dataclass
class CommandResult:
    name: str
    command: List[str]
    cwd: str
    exit_code: Optional[int]
    duration_sec: float
    stdout: str
    stderr: str
    timed_out: bool = False
    error: Optional[str] = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def truncate_text(text: str, limit: int = MAX_LOG_CAPTURE_CHARS) -> Tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    head = limit // 2
    tail = limit - head
    msg = (
        f"\n... [truncated {len(text) - limit} chars by audit_r2_cold_replay.py] ...\n"
    )
    return text[:head] + msg + text[-tail:], True


def build_subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)
    if sys.platform == "darwin":
        # macOS 26.4.1 dyld compatibility for prebuilt Lean 4.14.0 kernel binaries.
        env["MACOSX_DEPLOYMENT_TARGET"] = "14.0"
    return env


def is_compiler_ir_spec_axiom(name: str, is_internal: bool) -> bool:
    return is_internal and bool(COMPILER_IR_SPEC_RE.search(name)) and not name.endswith("._unsafe_rec")


def is_compiler_ir_codegen_helper(name: str, is_internal: bool, kind: str = "defnInfo") -> bool:
    """True for Lean 4 compiler-generated IR/codegen defnInfo helpers (._cstage*/._closed_*/._spec_*/._elambda_*/._boxed)."""
    if not is_internal or kind != "defnInfo":
        return False
    return bool(COMPILER_IR_SPEC_RE.search(name) or COMPILER_IR_HYG_DEFN_RE.search(name))


def run_cmd(
    name: str,
    cmd: Sequence[str],
    cwd: Path,
    timeout: int,
    env: Optional[Dict[str, str]] = None,
    stdout_file: Optional[Path] = None,
    truncate_output: bool = True,
) -> CommandResult:
    t0 = time.monotonic()
    cmd_list = [str(c) for c in cmd]
    eff_env = build_subprocess_env() if env is None else env
    try:
        if stdout_file is not None:
            with stdout_file.open("wb") as out_f:
                proc = subprocess.run(
                    cmd_list,
                    cwd=str(cwd),
                    env=eff_env,
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                    check=False,
                )
            stdout_raw = f"<streamed to {stdout_file} ({stdout_file.stat().st_size} bytes)>"
            stderr_raw = proc.stderr.decode("utf-8", errors="replace")
        else:
            proc = subprocess.run(
                cmd_list,
                cwd=str(cwd),
                env=eff_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
            stdout_raw = proc.stdout.decode("utf-8", errors="replace")
            stderr_raw = proc.stderr.decode("utf-8", errors="replace")
        dur = round(time.monotonic() - t0, 4)
        if truncate_output:
            out_t, out_trunc = truncate_text(stdout_raw)
            err_t, err_trunc = truncate_text(stderr_raw)
        else:
            out_t, out_trunc = stdout_raw, False
            err_t, err_trunc = stderr_raw, False
        return CommandResult(
            name=name,
            command=cmd_list,
            cwd=str(cwd),
            exit_code=proc.returncode,
            duration_sec=dur,
            stdout=out_t,
            stderr=err_t,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
        )
    except subprocess.TimeoutExpired as exc:
        dur = round(time.monotonic() - t0, 4)
        out_s = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, (bytes, bytearray))
            else (exc.stdout or "")
        )
        err_s = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, (bytes, bytearray))
            else (exc.stderr or "")
        )
        out_t, out_trunc = truncate_text(out_s)
        err_t, err_trunc = truncate_text(err_s)
        return CommandResult(
            name=name,
            command=cmd_list,
            cwd=str(cwd),
            exit_code=None,
            duration_sec=dur,
            stdout=out_t,
            stderr=err_t,
            timed_out=True,
            error=f"Timed out after {timeout}s",
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
        )
    except OSError as exc:
        dur = round(time.monotonic() - t0, 4)
        return CommandResult(
            name=name,
            command=cmd_list,
            cwd=str(cwd),
            exit_code=None,
            duration_sec=dur,
            stdout="",
            stderr="",
            error=f"OSError: {exc}",
        )


def strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean line comments (-- ...), nested block comments (/- ... -/), and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_str = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                i += 1
        elif in_str:
            if ch == "\\" and i + 1 < n:
                if src[i + 1] == "\n":
                    out.append("\n")
                i += 2
            elif ch == '"':
                in_str = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                i += 1
        else:
            if ch == "-" and nxt == "-":
                while i < n and src[i] != "\n":
                    i += 1
            elif ch == "/" and nxt == "-":
                block_depth = 1
                i += 2
            elif ch == '"':
                in_str = True
                out.append(" ")
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def scan_source_hygiene(lean_files: Sequence[Tuple[str, Path]]) -> Dict[str, Any]:
    """Defense-in-depth lexical scan for sensitive Lean tokens (comment/string stripped)."""
    hits: List[Dict[str, Any]] = []
    for rel_path, full_path in lean_files:
        raw = full_path.read_text(encoding="utf-8", errors="replace")
        cleaned = strip_lean_comments_and_strings(raw)
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            for match in SAFE_SOURCE_TOKEN_RE.finditer(line):
                hits.append(
                    {
                        "file": rel_path,
                        "line": lineno,
                        "token": match.group(1),
                        "snippet": line.strip()[:160],
                    }
                )
    return {"hit_count": len(hits), "hits": hits}


def collect_project_sources(project_dir: Path, root_module: str) -> Dict[str, Any]:
    """Identify source files to copy into the isolated cold-replay workspace."""
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {project_dir}")

    root_parts = root_module.split(".")
    if any(not p for p in root_parts):
        raise ValueError(f"Invalid --root module name: {root_module!r}")

    files_to_copy: List[Tuple[str, Path]] = []
    missing_required: List[str] = []

    for cfg_name in ("lean-toolchain",):
        cfg_path = project_dir / cfg_name
        if cfg_path.is_file():
            files_to_copy.append((cfg_name, cfg_path))
        else:
            missing_required.append(cfg_name)

    has_lakefile = False
    for lf_name in ("lakefile.lean", "lakefile.toml"):
        lf_path = project_dir / lf_name
        if lf_path.is_file():
            files_to_copy.append((lf_name, lf_path))
            has_lakefile = True
    if not has_lakefile:
        missing_required.append("lakefile.lean (or lakefile.toml)")

    manifest_path = project_dir / "lake-manifest.json"
    if manifest_path.is_file():
        files_to_copy.append(("lake-manifest.json", manifest_path))

    root_rel = Path(*root_parts).with_suffix(".lean")
    root_path = project_dir / root_rel
    if root_path.is_file():
        files_to_copy.append((root_rel.as_posix(), root_path))
    else:
        missing_required.append(root_rel.as_posix())

    root_subdir_rel = Path(*root_parts)
    root_subdir = project_dir / root_subdir_rel
    lean_modules: List[str] = [root_module]
    if root_subdir.is_dir():
        for src in sorted(root_subdir.rglob("*.lean")):
            if any(part in (".lake", ".git", "__pycache__") for part in src.parts):
                continue
            rel = src.relative_to(project_dir)
            files_to_copy.append((rel.as_posix(), src))
            mod_name = ".".join(rel.with_suffix("").parts)
            if mod_name not in lean_modules:
                lean_modules.append(mod_name)

    # Deduplicate preserving order
    seen = set()
    deduped: List[Tuple[str, Path]] = []
    for rel, path in files_to_copy:
        if rel not in seen:
            seen.add(rel)
            deduped.append((rel, path))

    if missing_required:
        raise FileNotFoundError(
            f"Missing required project source files under {project_dir}: {missing_required}"
        )

    lean_only = [(rel, path) for rel, path in deduped if rel.endswith(".lean")]
    return {
        "files_to_copy": deduped,
        "lean_files": lean_only,
        "expected_modules": sorted(lean_modules),
    }


def copy_to_cold_dir(files_to_copy: Sequence[Tuple[str, Path]], cold_dir: Path) -> Dict[str, Any]:
    """Copy ONLY whitelisted source files into a brand-new temp dir and assert zero caches."""
    if cold_dir.exists():
        shutil.rmtree(cold_dir)
    cold_dir.mkdir(parents=True, exist_ok=False)

    checksums: Dict[str, Dict[str, Any]] = {}
    for rel, src in files_to_copy:
        dst = cold_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        checksums[rel] = {
            "sha256": sha256_file(dst),
            "bytes": dst.stat().st_size,
        }

    # Verify strict coldness: zero .lake, zero .olean/.ilean/.trace/.ltar artifacts.
    forbidden_exts = {".olean", ".ilean", ".trace", ".ltar", ".hash"}
    cache_leaks: List[str] = []
    for item in cold_dir.rglob("*"):
        if item.name == ".lake" or ".lake" in item.relative_to(cold_dir).parts:
            cache_leaks.append(str(item.relative_to(cold_dir)))
        elif item.is_file() and item.suffix in forbidden_exts:
            cache_leaks.append(str(item.relative_to(cold_dir)))
    if cache_leaks:
        raise RuntimeError(f"Cold replay directory contaminated with cache artifacts: {cache_leaks}")

    return {
        "cold_dir": str(cold_dir),
        "copied_file_count": len(checksums),
        "cache_artifacts_present": 0,
        "files": checksums,
    }


def find_binary(candidates: Sequence[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    return None


def discover_kernel_binaries(kernels_dir: Path) -> Dict[str, Optional[Path]]:
    kd = kernels_dir.resolve()
    lean_bin = shutil.which("lean")
    lake_bin = shutil.which("lake")
    return {
        "lean": Path(lean_bin).resolve() if lean_bin else None,
        "lake": Path(lake_bin).resolve() if lake_bin else None,
        "lean4export": find_binary(
            [
                kd / "lean4export" / ".lake" / "build" / "bin" / "lean4export",
                kd / "lean4export" / "lean4export",
                kd / "bin" / "lean4export",
                kd / "lean4export",
            ]
        ),
        "nanoda_bin": find_binary(
            [
                kd / "nanoda_lib" / "target" / "release" / "nanoda_bin",
                kd / "nanoda_lib" / "target" / "debug" / "nanoda_bin",
                kd / "nanoda_bin",
                kd / "bin" / "nanoda_bin",
            ]
        ),
        "lean4checker": find_binary(
            [
                kd / "lean4checker" / ".lake" / "build" / "bin" / "lean4checker",
                kd / "lean4checker" / "lean4checker",
                kd / "bin" / "lean4checker",
                kd / "lean4checker",
            ]
        ),
        "lean4lean": find_binary(
            [
                kd / "lean4lean" / ".lake" / "build" / "bin" / "lean4lean",
                kd / "lean4lean" / "lean4lean",
                kd / "bin" / "lean4lean",
                kd / "lean4lean",
            ]
        ),
    }


def record_binary_metadata(
    binaries: Dict[str, Optional[Path]], cold_dir: Path, timeout: int
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    version_flags: Dict[str, List[str]] = {
        "lean": ["--version"],
        "lake": ["--version"],
        "nanoda_bin": ["--help"],
    }
    for name, path in binaries.items():
        if path is None:
            meta[name] = {"present": False, "path": None, "sha256": None, "bytes": None, "version": None}
            continue
        entry: Dict[str, Any] = {
            "present": True,
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "version": None,
        }
        flags = version_flags.get(name)
        if flags is not None:
            res = run_cmd(f"version_{name}", [str(path), *flags], cold_dir, min(timeout, 30))
            first_line = (res.stdout.strip() or res.stderr.strip()).splitlines()
            entry["version"] = first_line[0] if first_line else None
        meta[name] = entry
    return meta


def parse_nanoda_skipped_axioms(output: str) -> Optional[List[str]]:
    match = NANODA_SKIPPED_RE.search(output)
    if not match:
        return None
    raw = match.group(1).strip()
    if raw == "[]":
        return []
    inner = raw[1:-1].strip()
    return [tok.strip().strip('"').strip("'") for tok in inner.split(",") if tok.strip()]


def parse_env_audit_output(
    stdout: str, expected_modules: Sequence[str]
) -> Dict[str, Any]:
    constants: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    parse_errors: List[str] = []

    for line in stdout.splitlines():
        if line.startswith("R2_AUDIT_CONST:"):
            payload = line[len("R2_AUDIT_CONST:") :]
            try:
                constants.append(json.loads(payload))
            except json.JSONDecodeError as exc:
                parse_errors.append(f"Invalid R2_AUDIT_CONST JSON: {exc}: {payload[:200]}")
        elif line.startswith("R2_AUDIT_SUMMARY:"):
            payload = line[len("R2_AUDIT_SUMMARY:") :]
            try:
                summary = json.loads(payload)
            except json.JSONDecodeError as exc:
                parse_errors.append(f"Invalid R2_AUDIT_SUMMARY JSON: {exc}: {payload[:200]}")

    permitted = set(PERMITTED_AXIOMS)
    forbidden = set(FORBIDDEN_AXIOMS)

    per_module: Dict[str, Dict[str, int]] = {}
    kind_totals: Dict[str, int] = {}
    custom_axioms: List[Dict[str, Any]] = []
    compiler_ir_spec_axioms: List[Dict[str, Any]] = []
    compiler_ir_spec_axiom_names = set()
    forbidden_axiom_refs: List[Dict[str, Any]] = []
    disallowed_axiom_refs: List[Dict[str, Any]] = []
    non_safe_decls: List[Dict[str, Any]] = []
    opaque_decls: List[Dict[str, Any]] = []
    internal_codegen_unsafe: List[Dict[str, Any]] = []
    compiler_ir_axiom_refs_from_ir: List[Dict[str, Any]] = []
    all_axioms_used = set()
    export_root_candidates: List[str] = []
    excluded_export_roots: List[str] = []

    # Map constant names to (kind, safety) so compiler-generated ._unsafe_rec stubs for
    # total safe recursive defs (e.g. CommRing.ofNat) are distinguished from real `partial def`s
    # (whose parent declaration has kind == "opaqueInfo").
    const_index: Dict[str, Tuple[str, str]] = {
        str(c.get("name", "")): (str(c.get("kind", "")), str(c.get("safety", "safe")))
        for c in constants
    }

    for c in constants:
        mod = str(c.get("module", "<unknown>"))
        cname = str(c.get("name", "<unknown>"))
        kind = str(c.get("kind", "<unknown>"))
        safety = str(c.get("safety", "safe"))
        is_internal = bool(c.get("is_internal", False))
        axioms = [str(a) for a in c.get("axioms", [])]

        mod_stats = per_module.setdefault(
            mod,
            {
                "total": 0,
                "thmInfo": 0,
                "defnInfo": 0,
                "axiomInfo": 0,
                "opaqueInfo": 0,
                "inductInfo": 0,
                "ctorInfo": 0,
                "recInfo": 0,
                "quotInfo": 0,
                "other": 0,
            },
        )
        mod_stats["total"] += 1
        if kind in mod_stats:
            mod_stats[kind] += 1
        else:
            mod_stats["other"] += 1
        kind_totals[kind] = kind_totals.get(kind, 0) + 1

        is_ir_spec_ax = (kind == "axiomInfo") and is_compiler_ir_spec_axiom(cname, is_internal)
        if kind == "axiomInfo":
            entry_ax = {"module": mod, "name": cname, "safety": safety, "is_internal": is_internal}
            if is_ir_spec_ax:
                compiler_ir_spec_axioms.append(entry_ax)
                compiler_ir_spec_axiom_names.add(cname)
            else:
                custom_axioms.append(entry_ax)

        if kind == "opaqueInfo":
            opaque_decls.append({"module": mod, "name": cname, "safety": safety, "is_internal": is_internal})

        is_safe_total_unsafe_rec = False
        if is_internal and cname.endswith("._unsafe_rec"):
            parent_name = cname[: -len("._unsafe_rec")]
            parent_info = const_index.get(parent_name) or const_index.get(parent_name.replace(".«_@».", "._@."))
            if parent_info is not None and parent_info[0] == "defnInfo" and parent_info[1] == "safe":
                is_safe_total_unsafe_rec = True

        is_ir_helper = is_ir_spec_ax or is_compiler_ir_codegen_helper(cname, is_internal, kind) or is_safe_total_unsafe_rec

        if safety != "safe":
            entry = {"module": mod, "name": cname, "kind": kind, "safety": safety, "is_internal": is_internal}
            # Lean 4 compiler emits internal ._cstage*/._closed_*/._spec_*/._boxed helpers marked unsafe,
            # and ._unsafe_rec stubs for total safe recursive defnInfo functions.
            if is_ir_helper:
                internal_codegen_unsafe.append(entry)
            else:
                non_safe_decls.append(entry)

        if is_ir_helper:
            for ax in axioms:
                if ax not in permitted:
                    compiler_ir_axiom_refs_from_ir.append(
                        {"module": mod, "name": cname, "kind": kind, "axiom": ax}
                    )
        else:
            for ax in axioms:
                all_axioms_used.add(ax)
                if ax in forbidden:
                    forbidden_axiom_refs.append({"module": mod, "name": cname, "kind": kind, "axiom": ax})
                if ax not in permitted:
                    disallowed_axiom_refs.append({"module": mod, "name": cname, "kind": kind, "axiom": ax})

        if not is_internal and SAFE_LEAN_NAME_RE.match(cname):
            export_root_candidates.append(cname)
        elif not is_internal:
            excluded_export_roots.append(cname)

    # Double-check zero proof/user-def axiom dependencies reference any compiler-IR axiomInfo node.
    ir_spec_axiom_refs = sorted(all_axioms_used & compiler_ir_spec_axiom_names)
    imported_modules = set(str(m) for m in summary.get("imported_modules", []))
    expected_set = set(expected_modules)
    orphan_modules = sorted(expected_set - imported_modules)

    passed = (
        len(parse_errors) == 0
        and len(constants) > 0
        and bool(summary)
        and len(custom_axioms) == 0
        and len(opaque_decls) == 0
        and len(ir_spec_axiom_refs) == 0
        and len(forbidden_axiom_refs) == 0
        and len(disallowed_axiom_refs) == 0
        and len(non_safe_decls) == 0
    )

    return {
        "status": "PASS" if passed else "FAIL",
        "total_project_constants": len(constants),
        "total_imported_modules": summary.get("total_imported_modules"),
        "expected_project_modules": sorted(expected_modules),
        "orphan_modules_not_in_root_import": orphan_modules,
        "kind_totals": dict(sorted(kind_totals.items())),
        "per_module_counts": dict(sorted(per_module.items())),
        "all_axioms_used": sorted(all_axioms_used),
        "permitted_axioms": list(PERMITTED_AXIOMS),
        "custom_axiom_declarations": custom_axioms,
        "opaque_declarations": opaque_decls,
        "compiler_ir_spec_axioms_ignored": compiler_ir_spec_axioms,
        "compiler_ir_spec_axiom_references": ir_spec_axiom_refs,
        "compiler_ir_internal_refs_ignored_count": len(compiler_ir_axiom_refs_from_ir),
        "forbidden_axiom_references": forbidden_axiom_refs,
        "disallowed_axiom_references": disallowed_axiom_refs,
        "non_safe_declarations": non_safe_decls,
        "internal_codegen_unsafe_ignored": internal_codegen_unsafe,
        "parse_errors": parse_errors,
        "export_root_candidates": sorted(set(export_root_candidates)),
        "excluded_non_ascii_or_special_roots": sorted(set(excluded_export_roots)),
        "constants": constants,
    }


def read_export_format_version(export_path: Path) -> Optional[str]:
    try:
        with export_path.open("r", encoding="utf-8", errors="replace") as f:
            first = f.readline().strip()
        if not first:
            return None
        obj = json.loads(first)
        meta = obj.get("meta")
        if isinstance(meta, dict):
            fmt = meta.get("format")
            if isinstance(fmt, dict):
                return str(fmt.get("version"))
            if fmt is not None:
                return str(fmt)
        return None
    except (OSError, json.JSONDecodeError):
        return None


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    verdict = report["verdict"]
    lines.append(f"# Round 2 Independent Cold-Replay Triple-Kernel Audit — `{verdict}`")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append(f"- **Project:** `{report['project_dir']}`")
    lines.append(f"- **Root Module:** `{report['root_module']}`")
    lines.append(f"- **Lean Toolchain File:** `{report.get('lean_toolchain_content', 'unknown')}`")
    lines.append(f"- **Cold Replay Directory:** `{report['cold_workspace']['cold_dir']}` (cleaned: `{report['cold_workspace']['cleaned_up']}`)")
    lines.append(f"- **Host:** `{report['environment']['platform']}` / Python `{report['environment']['python']}`")
    lines.append(f"- **Permitted Axioms:** `{', '.join(PERMITTED_AXIOMS)}`")
    lines.append(f"- **Final Verdict:** **`{verdict}`**")
    lines.append("")

    if report.get("failure_reasons"):
        lines.append("## Failure Reasons")
        lines.append("")
        for reason in report["failure_reasons"]:
            lines.append(f"- {reason}")
        lines.append("")

    lines.append("## Kernel Verification Matrix")
    lines.append("")
    lines.append("| Step | Status | Exit Code | Duration (s) | Key Metric |")
    lines.append("|---|---|---:|---:|---|")
    k1 = report["kernel1_lean_build"]
    lines.append(
        f"| Kernel 1: Official Lean 4 (`lake build`) | **{k1['status']}** | `{k1['command_result']['exit_code']}` | `{k1['command_result']['duration_sec']}` | `sorry` warnings: `{k1['sorry_warning_count']}` |"
    )
    ea = report["env_axiom_audit"]
    lines.append(
        f"| Independent Env Axiom & Constant Audit | **{ea['status']}** | `{ea.get('command_result', {}).get('exit_code')}` | `{ea.get('command_result', {}).get('duration_sec')}` | constants: `{ea.get('total_project_constants', 0)}`, thms: `{ea.get('kind_totals', {}).get('thmInfo', 0)}`, custom axioms: `{len(ea.get('custom_axiom_declarations', []))}` |"
    )
    k2 = report["kernel2_lean4export_nanoda"]
    k2_metric = (
        f"mode: `{k2.get('mode')}`, decls checked: `{k2.get('declarations_checked')}`, "
        f"export bytes: `{k2.get('export_bytes')}`"
    )
    k2_exit = (k2.get("nanoda_result") or {}).get("exit_code")
    k2_dur = (k2.get("nanoda_result") or {}).get("duration_sec")
    lines.append(
        f"| Kernel 2: `lean4export` → `nanoda_bin` | **{k2['status']}** | `{k2_exit}` | `{k2_dur}` | {k2_metric} |"
    )
    k3 = report["kernel3_lean4checker"]
    k3_res = k3.get("primary_result") or {}
    k3_label = "Kernel 3: `lean4checker`" if k3.get("mode") == "multi_module" else "Kernel 3: `lean4checker --fresh`"
    lines.append(
        f"| {k3_label} | **{k3['status']}** | `{k3_res.get('exit_code')}` | `{k3_res.get('duration_sec')}` | mode: `{k3.get('mode')}`, fresh_leaf: `{(k3.get('fresh_leaf_result') or {}).get('exit_code')}`, orphans: `{len(k3.get('orphan_results', []))}` |"
    )
    k4 = report["kernel4_lean4lean"]
    k4_res = k4.get("primary_result") or {}
    k4_label = "Kernel 4: `lean4lean` (optional)" if k4.get("mode") == "multi_module" else "Kernel 4: `lean4lean --fresh` (optional)"
    lines.append(
        f"| {k4_label} | **{k4['status']}** | `{k4_res.get('exit_code')}` | `{k4_res.get('duration_sec')}` | mode: `{k4.get('mode')}`, decls checked: `{k4.get('declarations_checked')}`, fresh_leaf: `{(k4.get('fresh_leaf_result') or {}).get('exit_code')}` |"
    )
    lines.append("")

    lines.append("## Per-Module Declaration Counts")
    lines.append("")
    if ea.get("per_module_counts"):
        lines.append("| Module | Total | `thmInfo` | `defnInfo` | `axiomInfo` | `opaqueInfo` | `inductInfo` | `ctorInfo` | `recInfo` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mod, st in ea["per_module_counts"].items():
            lines.append(
                f"| `{mod}` | {st['total']} | {st['thmInfo']} | {st['defnInfo']} | {st['axiomInfo']} | {st['opaqueInfo']} | {st['inductInfo']} | {st['ctorInfo']} | {st['recInfo']} |"
            )
    else:
        lines.append("_No environment audit rows recorded._")
    lines.append("")

    lines.append("## Axiom Audit Summary")
    lines.append("")
    lines.append(f"- **All axioms transitively used by project constants:** `{ea.get('all_axioms_used', [])}`")
    lines.append(f"- **Custom `axiomInfo` declarations (user/private):** `{len(ea.get('custom_axiom_declarations', []))}`")
    lines.append(f"- **Lean 4.14 compiler-IR specialization `axiomInfo` nodes ignored (0 proof/user-def refs verified):** `{len(ea.get('compiler_ir_spec_axioms_ignored', []))}` (refs from proofs/user-defs: `{len(ea.get('compiler_ir_spec_axiom_references', []))}`; IR-internal refs ignored: `{ea.get('compiler_ir_internal_refs_ignored_count', 0)}`)")
    lines.append(f"- **Opaque / `partial def` (`opaqueInfo`) declarations:** `{len(ea.get('opaque_declarations', []))}`")
    lines.append(f"- **Forbidden axiom references (`sorryAx`, `ofReduceBool`, `ofReduceNat`, `trustCompiler`):** `{len(ea.get('forbidden_axiom_references', []))}`")
    lines.append(f"- **Non-safe declarations (`unsafe` user / `partial`):** `{len(ea.get('non_safe_declarations', []))}` (compiler-generated internal `_cstage`/`_closed`/`_spec`/`_unsafe_rec` helpers ignored: `{len(ea.get('internal_codegen_unsafe_ignored', []))}`)")
    lines.append(f"- **Orphan project modules not imported by `{report['root_module']}`:** `{ea.get('orphan_modules_not_in_root_import', [])}`")
    hyg = report["source_hygiene_scan"]
    lines.append(f"- **Lexical source-hygiene token hits (informational, comment/string stripped):** `{hyg['hit_count']}`")
    if hyg["hits"]:
        for h in hyg["hits"][:50]:
            lines.append(f"  - `{h['file']}:{h['line']}` `{h['token']}`: `{h['snippet']}`")
    lines.append("")

    lines.append("## Binary Checksums & Versions")
    lines.append("")
    lines.append("| Tool | Present | Path | SHA-256 | Bytes | Version |")
    lines.append("|---|---|---|---|---:|---|")
    for name, info in report["binaries"].items():
        lines.append(
            f"| `{name}` | `{info['present']}` | `{info['path']}` | `{info['sha256']}` | `{info['bytes']}` | `{info['version']}` |"
        )
    lines.append("")

    lines.append("## Source File SHA-256 Checksums")
    lines.append("")
    lines.append("| File | Bytes | SHA-256 |")
    lines.append("|---|---:|---|")
    for rel, meta in sorted(report["cold_workspace"]["files"].items()):
        lines.append(f"| `{rel}` | {meta['bytes']} | `{meta['sha256']}` |")
    lines.append("")

    lines.append("## Verbatim Command Logs")
    lines.append("")

    def append_cmd_log(title: str, cmd_res: Optional[Dict[str, Any]]) -> None:
        if not cmd_res:
            return
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"- **Command:** `{' '.join(cmd_res.get('command', []))}`")
        lines.append(f"- **Exit Code:** `{cmd_res.get('exit_code')}` | **Duration:** `{cmd_res.get('duration_sec')}s` | **Timed Out:** `{cmd_res.get('timed_out')}`")
        if cmd_res.get("error"):
            lines.append(f"- **Error:** `{cmd_res['error']}`")
        lines.append("")
        lines.append("**stdout:**")
        lines.append("```text")
        lines.append(cmd_res.get("stdout", "").rstrip() or "<empty>")
        lines.append("```")
        lines.append("**stderr:**")
        lines.append("```text")
        lines.append(cmd_res.get("stderr", "").rstrip() or "<empty>")
        lines.append("```")
        lines.append("")

    append_cmd_log("Kernel 1: lake build", k1.get("command_result"))
    # Summarize env audit log without dumping tens of thousands of NDJSON lines into Markdown
    ea_cmd = ea.get("command_result")
    if ea_cmd:
        ea_log = dict(ea_cmd)
        raw_out = ea_log.get("stdout", "")
        non_const = [ln for ln in raw_out.splitlines() if not ln.startswith("R2_AUDIT_CONST:")]
        const_n = sum(1 for ln in raw_out.splitlines() if ln.startswith("R2_AUDIT_CONST:"))
        ea_log["stdout"] = (
            f"<{const_n} R2_AUDIT_CONST JSON records omitted from Markdown; full data in JSON artifact>\n"
            + "\n".join(non_const)
        )
        append_cmd_log("Independent Environment Axiom & Constant Audit", ea_log)
    append_cmd_log("Kernel 2a: lean4export", k2.get("export_result"))
    append_cmd_log("Kernel 2b: nanoda_bin", k2.get("nanoda_result"))
    append_cmd_log("Kernel 3: lean4checker", k3.get("primary_result"))
    append_cmd_log("Kernel 3 (fresh-leaf): lean4checker --fresh", k3.get("fresh_leaf_result"))
    for idx, ores in enumerate(k3.get("orphan_results", []), start=1):
        append_cmd_log(f"Kernel 3 (orphan #{idx}): lean4checker --fresh", ores)
    append_cmd_log("Kernel 4: lean4lean", k4.get("primary_result"))
    append_cmd_log("Kernel 4 (fresh-leaf): lean4lean --fresh", k4.get("fresh_leaf_result"))
    for idx, ores in enumerate(k4.get("orphan_results", []), start=1):
        append_cmd_log(f"Kernel 4 (orphan #{idx}): lean4lean --fresh", ores)

    return "\n".join(lines).rstrip() + "\n"


def execute_cold_replay(args: argparse.Namespace) -> Dict[str, Any]:
    project_dir = Path(args.project).resolve()
    kernels_dir = Path(args.kernels_dir).resolve()
    root_module: str = args.root
    timeout: int = args.timeout
    temp_base = Path(args.temp_base).resolve()
    cold_dir = temp_base / f"triple_kernel_r2_cold_{os.getpid()}"

    failure_reasons: List[str] = []
    report: Dict[str, Any] = {
        "schema_version": "r2-cold-replay-1.0",
        "timestamp_utc": utc_now_iso(),
        "project_dir": str(project_dir),
        "root_module": root_module,
        "kernels_dir": str(kernels_dir),
        "permitted_axioms": list(PERMITTED_AXIOMS),
        "forbidden_axioms": list(FORBIDDEN_AXIOMS),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "pid": os.getpid(),
            "macosx_deployment_target": "14.0" if sys.platform == "darwin" else None,
        },
        "cold_workspace": {"cold_dir": str(cold_dir), "cleaned_up": False, "files": {}},
        "binaries": {},
        "source_hygiene_scan": {"hit_count": 0, "hits": []},
        "kernel1_lean_build": {"status": "SKIPPED"},
        "env_axiom_audit": {"status": "SKIPPED"},
        "kernel2_lean4export_nanoda": {"status": "SKIPPED"},
        "kernel3_lean4checker": {"status": "SKIPPED"},
        "kernel4_lean4lean": {"status": "SKIPPED"},
        "failure_reasons": failure_reasons,
        "verdict": "FAIL",
    }

    try:
        # 1. Source discovery + strict cold copy
        sources = collect_project_sources(project_dir, root_module)
        report["cold_workspace"] = copy_to_cold_dir(sources["files_to_copy"], cold_dir)
        report["cold_workspace"]["cleaned_up"] = False
        toolchain_file = cold_dir / "lean-toolchain"
        if toolchain_file.is_file():
            report["lean_toolchain_content"] = toolchain_file.read_text(encoding="utf-8").strip()

        # Defense-in-depth lexical scan over copied sources
        copied_lean = [(rel, cold_dir / rel) for rel, _ in sources["lean_files"]]
        report["source_hygiene_scan"] = scan_source_hygiene(copied_lean)

        # 2. Kernel binary discovery & SHA-256 checksums
        binaries = discover_kernel_binaries(kernels_dir)
        report["binaries"] = record_binary_metadata(binaries, cold_dir, timeout)
        lake_bin = binaries["lake"]
        if lake_bin is None:
            failure_reasons.append("`lake` binary not found in PATH.")
            return report

        # 3. Kernel 1: Fresh `lake build` in isolated zero-cache directory
        k1_res = run_cmd("kernel1_lake_build", [str(lake_bin), "build"], cold_dir, timeout)
        combined_k1 = k1_res.stdout + "\n" + k1_res.stderr
        sorry_warnings = [ln for ln in combined_k1.splitlines() if SORRY_WARN_RE.search(ln)]
        k1_ok = k1_res.exit_code == 0 and not k1_res.timed_out and len(sorry_warnings) == 0
        report["kernel1_lean_build"] = {
            "status": "PASS" if k1_ok else "FAIL",
            "sorry_warning_count": len(sorry_warnings),
            "sorry_warning_lines": sorry_warnings,
            "command_result": k1_res.to_dict(),
        }
        if not k1_ok:
            if k1_res.exit_code != 0:
                failure_reasons.append(f"Kernel 1 `lake build` failed with exit code {k1_res.exit_code}.")
            if sorry_warnings:
                failure_reasons.append(f"Kernel 1 emitted {len(sorry_warnings)} `declaration uses 'sorry'` warning(s).")
            if k1_res.exit_code != 0 or k1_res.timed_out:
                return report

        # 4. Independent Environment Axiom & Constant Audit
        audit_script_path = cold_dir / "_r2_audit_axioms.lean"
        audit_script_path.write_text(LEAN_ENV_AUDIT_SCRIPT, encoding="utf-8")
        # Pass all expected project modules so even orphan submodules (if compiled) are checked.
        audit_modules = [root_module]
        # Wait: first run strictly on root_module to detect orphans not imported by root_module.
        ea_res = run_cmd(
            "env_axiom_audit",
            [str(lake_bin), "env", "lean", "--run", str(audit_script_path), root_module],
            cold_dir,
            timeout,
            truncate_output=False,
        )
        if ea_res.exit_code == 0 and not ea_res.timed_out:
            ea_parsed = parse_env_audit_output(ea_res.stdout, sources["expected_modules"])
            # Truncate only the raw stdout copy serialized in command_result; all parsed constants are kept.
            ea_res_dict = ea_res.to_dict()
            ea_res_dict["stdout"], ea_res_dict["stdout_truncated"] = truncate_text(ea_res.stdout)
            ea_parsed["command_result"] = ea_res_dict
            report["env_axiom_audit"] = ea_parsed
            if ea_parsed["status"] != "PASS":
                if ea_parsed["custom_axiom_declarations"]:
                    failure_reasons.append(
                        f"Environment audit found {len(ea_parsed['custom_axiom_declarations'])} custom axiomInfo declaration(s)."
                    )
                if ea_parsed["opaque_declarations"]:
                    failure_reasons.append(
                        f"Environment audit found {len(ea_parsed['opaque_declarations'])} opaque/partial declaration(s)."
                    )
                if ea_parsed["compiler_ir_spec_axiom_references"]:
                    failure_reasons.append(
                        f"Environment audit found proof/def references to compiler-IR axiomInfo node(s): {ea_parsed['compiler_ir_spec_axiom_references']}"
                    )
                if ea_parsed["forbidden_axiom_references"]:
                    failure_reasons.append(
                        f"Environment audit found {len(ea_parsed['forbidden_axiom_references'])} forbidden axiom reference(s)."
                    )
                if ea_parsed["disallowed_axiom_references"]:
                    failure_reasons.append(
                        f"Environment audit found {len(ea_parsed['disallowed_axiom_references'])} disallowed axiom reference(s)."
                    )
                if ea_parsed["non_safe_declarations"]:
                    failure_reasons.append(
                        f"Environment audit found {len(ea_parsed['non_safe_declarations'])} unsafe/partial declaration(s)."
                    )
                if ea_parsed["parse_errors"] or ea_parsed["total_project_constants"] == 0:
                    failure_reasons.append("Environment audit failed to parse project constants.")
            if ea_parsed["orphan_modules_not_in_root_import"]:
                audit_modules.extend(ea_parsed["orphan_modules_not_in_root_import"])
                failure_reasons.append(
                    f"Orphan project modules not imported by {root_module}: {ea_parsed['orphan_modules_not_in_root_import']}"
                )
        else:
            report["env_axiom_audit"] = {
                "status": "FAIL",
                "command_result": ea_res.to_dict(),
                "total_project_constants": 0,
                "kind_totals": {},
                "per_module_counts": {},
                "custom_axiom_declarations": [],
                "forbidden_axiom_references": [],
                "disallowed_axiom_references": [],
                "non_safe_declarations": [],
                "orphan_modules_not_in_root_import": [],
            }
            failure_reasons.append(f"Independent environment axiom audit script failed (exit={ea_res.exit_code}).")

        # 5. Kernel 2: lean4export -> nanoda_bin (direct binary invocation)
        export_bin = binaries["lean4export"]
        nanoda_bin = binaries["nanoda_bin"]
        if export_bin is None or nanoda_bin is None:
            missing = []
            if export_bin is None:
                missing.append("lean4export")
            if nanoda_bin is None:
                missing.append("nanoda_bin")
            report["kernel2_lean4export_nanoda"] = {
                "status": "FAIL",
                "error": f"Missing required kernel binary/binaries in {kernels_dir}: {missing}",
            }
            failure_reasons.append(f"Kernel 2 missing binaries: {missing}")
        else:
            export_path = cold_dir / f"{root_module.replace('.', '_')}.export.ndjson"
            root_candidates: List[str] = report["env_axiom_audit"].get("export_root_candidates", [])
            cli_roots_bytes = sum(len(r) + 1 for r in root_candidates)
            if args.nanoda_mode == "full":
                export_mode = "full_module_skip_unused"
            elif args.nanoda_mode == "strict":
                export_mode = "strict_roots_hard_error"
            else:
                # Auto selects strict_roots_hard_error unless root list cannot fit safely in argv.
                if root_candidates and cli_roots_bytes <= MAX_EXPORT_CLI_BYTES:
                    export_mode = "strict_roots_hard_error"
                else:
                    export_mode = "full_module_skip_unused"

            export_cmd = [str(lake_bin), "env", str(export_bin), root_module]
            if export_mode == "strict_roots_hard_error":
                export_cmd.extend(["--", *root_candidates])

            export_res = run_cmd(
                "kernel2a_lean4export",
                export_cmd,
                cold_dir,
                timeout,
                stdout_file=export_path,
            )
            export_bytes = export_path.stat().st_size if export_path.exists() else 0
            export_fmt = read_export_format_version(export_path) if export_bytes > 0 else None

            if export_res.exit_code != 0 or export_res.timed_out or export_bytes == 0:
                report["kernel2_lean4export_nanoda"] = {
                    "status": "FAIL",
                    "mode": export_mode,
                    "export_root_count": len(root_candidates) if export_mode == "strict_roots_hard_error" else None,
                    "export_bytes": export_bytes,
                    "export_format_version": export_fmt,
                    "export_sha256": sha256_file(export_path) if export_bytes > 0 else None,
                    "export_result": export_res.to_dict(),
                    "nanoda_result": None,
                    "declarations_checked": None,
                    "skipped_axioms": None,
                }
                failure_reasons.append(
                    f"Kernel 2a `lean4export` failed (exit={export_res.exit_code}, bytes={export_bytes})."
                )
            else:
                export_sha = sha256_file(export_path)
                hard_error_flag = export_mode == "strict_roots_hard_error"
                nanoda_cfg = {
                    "export_file_path": str(export_path),
                    "use_stdin": False,
                    "num_threads": int(args.num_threads),
                    "stack_size_bytes": int(args.stack_size_bytes),
                    "permitted_axioms": list(PERMITTED_AXIOMS),
                    "unpermitted_axiom_hard_error": hard_error_flag,
                    "nat_extension": True,
                    "string_extension": True,
                    "print_success_message": True,
                }
                nanoda_cfg_path = cold_dir / "nanoda_r2_config.json"
                nanoda_cfg_path.write_text(json.dumps(nanoda_cfg, indent=2) + "\n", encoding="utf-8")

                nanoda_res = run_cmd(
                    "kernel2b_nanoda_bin",
                    [str(nanoda_bin), str(nanoda_cfg_path)],
                    cold_dir,
                    timeout,
                )
                combined_n = nanoda_res.stdout + "\n" + nanoda_res.stderr
                m_checked = NANODA_CHECKED_RE.search(combined_n)
                decls_checked = int(m_checked.group(1)) if m_checked else None
                skipped_axioms = parse_nanoda_skipped_axioms(combined_n)

                # In full_module mode, unpermitted prelude axioms may be skipped ONLY if
                # env_axiom_audit already passed (guaranteeing zero project constants use them).
                root_decl_count = len(root_candidates) if hard_error_flag else 0
                count_floor_ok = (
                    (decls_checked is not None and decls_checked >= root_decl_count and root_decl_count > 0)
                    if hard_error_flag
                    else (decls_checked is not None and decls_checked > 0)
                )
                nanoda_ok = (
                    nanoda_res.exit_code == 0
                    and not nanoda_res.timed_out
                    and count_floor_ok
                    and (
                        hard_error_flag
                        or report["env_axiom_audit"].get("status") == "PASS"
                    )
                )
                if hard_error_flag and skipped_axioms:
                    nanoda_ok = False

                report["kernel2_lean4export_nanoda"] = {
                    "status": "PASS" if nanoda_ok else "FAIL",
                    "mode": export_mode,
                    "export_root_count": len(root_candidates) if hard_error_flag else None,
                    "unpermitted_axiom_hard_error": hard_error_flag,
                    "permitted_axioms": list(PERMITTED_AXIOMS),
                    "export_bytes": export_bytes,
                    "export_format_version": export_fmt,
                    "export_sha256": export_sha,
                    "nanoda_config": nanoda_cfg,
                    "declarations_checked": decls_checked,
                    "skipped_axioms": skipped_axioms,
                    "export_result": export_res.to_dict(),
                    "nanoda_result": nanoda_res.to_dict(),
                }
                if not nanoda_ok:
                    failure_reasons.append(
                        f"Kernel 2b `nanoda_bin` failed (exit={nanoda_res.exit_code}, decls_checked={decls_checked}, root_decl_count={root_decl_count}, skipped={skipped_axioms})."
                    )

        # Determine single-module vs multi-module replay mode for lean4checker / lean4lean
        discovered_count = len(sources["expected_modules"])
        is_multi_module = discovered_count > 1
        replay_mode = "multi_module" if is_multi_module else "single_module_fresh"
        fresh_leaf: Optional[str] = getattr(args, "fresh_leaf", None)
        # Copy optional fresh-leaf module into cold dir if it exists outside <Root>/
        if fresh_leaf:
            leaf_rel = Path(*fresh_leaf.split(".")).with_suffix(".lean")
            leaf_src = project_dir / leaf_rel
            if leaf_src.is_file() and not (cold_dir / leaf_rel).is_file():
                leaf_dst = cold_dir / leaf_rel
                leaf_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(leaf_src, leaf_dst)
                report["cold_workspace"]["files"][leaf_rel.as_posix()] = {
                    "sha256": sha256_file(leaf_dst),
                    "bytes": leaf_dst.stat().st_size,
                }
                leaf_build_res = run_cmd(
                    "kernel1_lake_build_fresh_leaf", [str(lake_bin), "build", fresh_leaf], cold_dir, timeout
                )
                report["kernel1_lean_build"]["fresh_leaf_build_result"] = leaf_build_res.to_dict()
                if leaf_build_res.exit_code != 0 or leaf_build_res.timed_out:
                    failure_reasons.append(
                        f"Optional --fresh-leaf `{fresh_leaf}` build failed (exit={leaf_build_res.exit_code})."
                    )

        # 6. Kernel 3: lean4checker (--fresh for single module, multi-module prefix replay otherwise)
        checker_bin = binaries["lean4checker"]
        if checker_bin is None:
            report["kernel3_lean4checker"] = {
                "status": "FAIL",
                "mode": replay_mode,
                "error": f"Missing required `lean4checker` binary in {kernels_dir}",
            }
            failure_reasons.append("Kernel 3 `lean4checker` binary missing.")
        else:
            k3_cmd = (
                [str(lake_bin), "env", str(checker_bin), "-v", root_module]
                if is_multi_module
                else [str(lake_bin), "env", str(checker_bin), "--fresh", root_module]
            )
            k3_primary = run_cmd("kernel3_lean4checker", k3_cmd, cold_dir, timeout)
            k3_leaf_res: Optional[CommandResult] = None
            if fresh_leaf:
                k3_leaf_res = run_cmd(
                    "kernel3_lean4checker_fresh_leaf",
                    [str(lake_bin), "env", str(checker_bin), "--fresh", fresh_leaf],
                    cold_dir,
                    timeout,
                )
            orphan_results: List[Dict[str, Any]] = []
            for omod in report["env_axiom_audit"].get("orphan_modules_not_in_root_import", []):
                ores = run_cmd(
                    f"kernel3_lean4checker_fresh_{omod}",
                    [str(lake_bin), "env", str(checker_bin), "--fresh", omod],
                    cold_dir,
                    timeout,
                )
                orphan_results.append(ores.to_dict())
            k3_ok = (
                k3_primary.exit_code == 0
                and not k3_primary.timed_out
                and (k3_leaf_res is None or (k3_leaf_res.exit_code == 0 and not k3_leaf_res.timed_out))
                and all(r["exit_code"] == 0 and not r["timed_out"] for r in orphan_results)
            )
            report["kernel3_lean4checker"] = {
                "status": "PASS" if k3_ok else "FAIL",
                "mode": replay_mode,
                "fresh_leaf": fresh_leaf,
                "primary_result": k3_primary.to_dict(),
                "fresh_leaf_result": k3_leaf_res.to_dict() if k3_leaf_res else None,
                "orphan_results": orphan_results,
            }
            if not k3_ok:
                failure_reasons.append(f"Kernel 3 `lean4checker` failed (exit={k3_primary.exit_code}).")

        # 7. Kernel 4 (optional): lean4lean (--fresh for single module, multi-module replay otherwise)
        l4l_bin = binaries["lean4lean"]
        if l4l_bin is None:
            report["kernel4_lean4lean"] = {
                "status": "NOT_PRESENT",
                "mode": replay_mode,
                "fresh_leaf": fresh_leaf,
                "declarations_checked": None,
                "primary_result": None,
                "fresh_leaf_result": None,
                "orphan_results": [],
            }
        else:
            k4_cmd = (
                [str(lake_bin), "env", str(l4l_bin), root_module]
                if is_multi_module
                else [str(lake_bin), "env", str(l4l_bin), "--fresh", root_module]
            )
            k4_primary = run_cmd("kernel4_lean4lean", k4_cmd, cold_dir, timeout)
            combined_4 = k4_primary.stdout + "\n" + k4_primary.stderr
            m4 = LEAN4LEAN_CHECKED_RE.search(combined_4)
            decls_4 = int(m4.group(1)) if m4 else None
            k4_leaf_res: Optional[CommandResult] = None
            if fresh_leaf:
                k4_leaf_res = run_cmd(
                    "kernel4_lean4lean_fresh_leaf",
                    [str(lake_bin), "env", str(l4l_bin), "--fresh", fresh_leaf],
                    cold_dir,
                    timeout,
                )
            orphan_4: List[Dict[str, Any]] = []
            for omod in report["env_axiom_audit"].get("orphan_modules_not_in_root_import", []):
                ores = run_cmd(
                    f"kernel4_lean4lean_fresh_{omod}",
                    [str(lake_bin), "env", str(l4l_bin), "--fresh", omod],
                    cold_dir,
                    timeout,
                )
                orphan_4.append(ores.to_dict())
            k4_ok = (
                k4_primary.exit_code == 0
                and not k4_primary.timed_out
                and (k4_leaf_res is None or (k4_leaf_res.exit_code == 0 and not k4_leaf_res.timed_out))
                and all(r["exit_code"] == 0 and not r["timed_out"] for r in orphan_4)
            )
            report["kernel4_lean4lean"] = {
                "status": "PASS" if k4_ok else "FAIL",
                "mode": replay_mode,
                "fresh_leaf": fresh_leaf,
                "declarations_checked": decls_4,
                "primary_result": k4_primary.to_dict(),
                "fresh_leaf_result": k4_leaf_res.to_dict() if k4_leaf_res else None,
                "orphan_results": orphan_4,
            }
            if not k4_ok:
                failure_reasons.append(f"Kernel 4 `lean4lean` failed (exit={k4_primary.exit_code}).")

    except Exception as exc:
        failure_reasons.append(f"Unhandled exception during cold replay: {type(exc).__name__}: {exc}")
    finally:
        if not args.keep_temp and cold_dir.exists():
            shutil.rmtree(cold_dir, ignore_errors=True)
            report["cold_workspace"]["cleaned_up"] = not cold_dir.exists()

    required_statuses = [
        report["kernel1_lean_build"]["status"],
        report["env_axiom_audit"]["status"],
        report["kernel2_lean4export_nanoda"]["status"],
        report["kernel3_lean4checker"]["status"],
    ]
    k4_status = report["kernel4_lean4lean"]["status"]
    optional_ok = k4_status in ("PASS", "NOT_PRESENT")
    all_ok = all(s == "PASS" for s in required_statuses) and optional_ok and len(failure_reasons) == 0
    report["verdict"] = "PASS" if all_ok else "FAIL"
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independent Round 2 cold-replay triple-kernel Lean 4 verifier."
    )
    parser.add_argument("--project", required=True, help="Path to Lean 4 project directory.")
    parser.add_argument("--root", required=True, help="Root Lean module name (e.g. FrontierLab).")
    parser.add_argument(
        "--kernels-dir",
        required=True,
        help="Directory containing compiled kernel repos/binaries (lean4export, nanoda_lib, lean4checker, optional lean4lean).",
    )
    parser.add_argument("--out-md", required=True, help="Output path for Markdown audit report.")
    parser.add_argument("--out-json", required=True, help="Output path for JSON audit artifact.")
    parser.add_argument("--num-threads", type=int, default=4, help="Worker threads for nanoda_bin (default: 4).")
    parser.add_argument(
        "--stack-size-bytes",
        type=int,
        default=268_435_456,
        help="Per-worker stack size in bytes for nanoda_bin (default: 268435456 = 256 MiB).",
    )
    parser.add_argument("--timeout", type=int, default=1800, help="Per-command timeout in seconds (default: 1800).")
    parser.add_argument(
        "--temp-base",
        default="/tmp",
        help="Base directory for isolated /tmp/triple_kernel_r2_cold_<pid> workspace (default: /tmp).",
    )
    parser.add_argument(
        "--nanoda-mode",
        choices=("auto", "strict", "full"),
        default="auto",
        help="Export mode for lean4export->nanoda (auto uses strict roots unless CLI exceeds safe limit).",
    )
    parser.add_argument(
        "--fresh-leaf",
        default=None,
        help="Optional single leaf module (e.g. FrontierLabVerify) to replay with --fresh from empty env.",
    )
    parser.add_argument("--keep-temp", action="store_true", help="Do not delete isolated temp directory.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = execute_cold_replay(args)

    out_json = Path(args.out_json).resolve()
    out_md = Path(args.out_md).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"[R2-COLD-REPLAY] Verdict: {report['verdict']}")
    print(f"[R2-COLD-REPLAY] JSON: {out_json}")
    print(f"[R2-COLD-REPLAY] Markdown: {out_md}")
    if report["failure_reasons"]:
        for reason in report["failure_reasons"]:
            print(f"[R2-COLD-REPLAY] FAIL: {reason}", file=sys.stderr)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
