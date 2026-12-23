#!/usr/bin/env python3
"""Round 1 Static Hygiene, Lean 4 Environment Axiom, Non-Vacuity & Triple-Kernel Scanner.

Zero external dependencies (Python 3 stdlib only).
Works alongside AuditR1Env.lean in the same directory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_AXIOMS = {"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}

STATIC_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("sorry", re.compile(r"\bsorry\b"), "critical"),
    ("sorryAx", re.compile(r"\bsorryAx\b"), "critical"),
    ("admit", re.compile(r"\badmit\b"), "critical"),
    ("axiom", re.compile(r"\baxiom\s+"), "critical"),
    ("unsafe", re.compile(r"\bunsafe\b"), "critical"),
    ("implemented_by", re.compile(r"\bimplemented_by\b"), "critical"),
    ("extern", re.compile(r"\bextern\b"), "critical"),
    ("native_decide", re.compile(r"\bnative_decide\b"), "critical"),
    ("partial", re.compile(r"\bpartial\s+"), "critical"),
    ("debug.skipKernelTC", re.compile(r"debug\.skipKernelTC"), "critical"),
    ("trustCompiler", re.compile(r"\btrustCompiler\b"), "critical"),
    ("ofReduceBool", re.compile(r"\bofReduceBool\b"), "critical"),
    ("set_option_linter", re.compile(r"\bset_option\s+linter\b"), "critical"),
    ("import_Lean", re.compile(r"^[ \t]*import\s+Lean\b", re.MULTILINE), "critical"),
    ("opaque", re.compile(r"\bopaque\s+"), "opaque"),
]

# Rules permitted strictly inside elaboration-only tactic files (e.g. PolyRingTactic.lean).
# Note: `partial` is NO LONGER permitted anywhere, including PolyRingTactic.lean.
DEFAULT_ELAB_ONLY_FILES = {"PolyRingTactic.lean"}
ELAB_ONLY_PERMITTED_RULES = {"import_Lean"}

# Non-critical informational flags in code
INFO_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("set_option_maxHeartbeats", re.compile(r"\bset_option\s+maxHeartbeats\b")),
    ("set_option_autoImplicit", re.compile(r"\bset_option\s+autoImplicit\b")),
    ("set_option_pp", re.compile(r"\bset_option\s+pp\.")),
    ("import_PolyRingTactic_elab_only", re.compile(r"^[ \t]*import\s+(?:[A-Za-z0-9_]+\.)*PolyRingTactic\b", re.MULTILINE)),
]

HARD_VACUITY_FLAGS = {
    "conclusion_is_True",
    "false_hypothesis",
    "contradictory_hypothesis",
    "trivial_implication_P_to_P",
    "trivial_iff_P_iff_P",
    "trivial_or_True",
}
WARN_VACUITY_FLAGS = {
    "reflexive_eq_x_eq_x",
    "excluded_middle_tautology",
}

CONCRETE_TYPE_RE = re.compile(
    r"\b(?:Nat|Int|Bool|RatQ|Rat|Float|Float32|Unit|PUnit|String|Char|BitVec|Fin|"
    r"UInt8|UInt16|UInt32|UInt64|USize|Int8|Int16|Int32|Int64|ISize|Empty)\b|"
    r"(?<![A-Za-z0-9_'])-?\d+(?![A-Za-z0-9_'])"
)

JUSTIFY_COMMENT_RE = re.compile(r"(?:vacuity-ok|non-vacuity\s*:|justified\s*:)", re.IGNORECASE)

SPEC_NOISE_WORDS = {
    "propext", "Quot.sound", "Classical.choice", "sorry", "sorryAx", "admit",
    "axiom", "unsafe", "implemented_by", "extern", "native_decide", "partial",
    "opaque", "trustCompiler", "ofReduceBool", "True", "False", "Nat", "Int",
    "Bool", "Rat", "Float", "Type", "Prop", "Sort", "Unit", "List", "Array",
    "Option", "Prod", "Sum", "BitVec", "Fin", "String", "Char", "PASS", "FAIL",
    "WARN", "TODO", "TBD", "OK", "NONE", "NULL", "N", "A", "lake", "lean",
    "build", "env", "main", "rfl", "simp", "decide", "omega", "norm_num",
    "ring", "linarith", "aesop", "exact", "apply", "intro", "have", "let",
    "where", "extends", "deriving", "import", "namespace", "section", "open",
    "theorem", "lemma", "def", "abbrev", "structure", "class", "instance",
    "example", "inductive", "end", "private", "protected", "noncomputable",
    "nanoda", "lean4checker", "lean4lean", "lean4export", "Generic", "GENERIC",
}

SPEC_DECL_RE = re.compile(
    r"\b(?:theorem|lemma|def|abbrev|structure|class|inductive)\s+"
    r"([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)"
)
SPEC_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
SPEC_ID_RE = re.compile(r"\b((?:THM|LEM|DEF|STRUCT|CLS|SPEC|V2|T)[-_]?\d+[A-Za-z0-9_-]*)\b")
LEAN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$")

WITNESS_DECL_RE = re.compile(
    r"^[ \t]*(?:(?:private|protected|noncomputable|scoped|local)\s+)*"
    r"(example|instance|def|abbrev|theorem)\b([^\n]*?)(?::=|\bwhere\b|\bby\b|$)",
    re.MULTILINE,
)


def lex_lean_segments(text: str) -> list[tuple[str, str, int]]:
    """Split Lean 4 source into (kind, text, start_line) segments.

    Handles line comments (--), nested block comments (/- ... -/, /-- ... -/, /-! ... -/),
    string literals ("..." with escapes), and char literals ('...').
    kind is one of: 'code', 'comment', 'string'.
    """
    segments: list[tuple[str, str, int]] = []
    n = len(text)
    i = 0
    line = 1
    buf: list[str] = []
    buf_kind = "code"
    buf_line = 1

    def flush() -> None:
        if buf:
            segments.append((buf_kind, "".join(buf), buf_line))
            buf.clear()

    def start(kind: str) -> None:
        nonlocal buf_kind, buf_line
        if buf_kind != kind:
            flush()
            buf_kind = kind
            buf_line = line
        elif not buf:
            buf_line = line

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "-" and nxt == "-":
            start("comment")
            while i < n and text[i] != "\n":
                buf.append(text[i])
                i += 1
            flush()
            buf_kind = "code"
            buf_line = line
            continue

        # Nested block comment (covers /- ... -/, /-- ... -/, /-! ... -/)
        if ch == "/" and nxt == "-":
            start("comment")
            depth = 1
            buf.append(ch)
            buf.append(nxt)
            i += 2
            while i < n and depth > 0:
                c = text[i]
                c2 = text[i + 1] if i + 1 < n else ""
                if c == "/" and c2 == "-":
                    depth += 1
                    buf.append(c)
                    buf.append(c2)
                    i += 2
                elif c == "-" and c2 == "/":
                    depth -= 1
                    buf.append(c)
                    buf.append(c2)
                    i += 2
                else:
                    buf.append(c)
                    if c == "\n":
                        line += 1
                    i += 1
            flush()
            buf_kind = "code"
            buf_line = line
            continue

        # String literal
        if ch == '"':
            start("string")
            buf.append(ch)
            i += 1
            while i < n:
                c = text[i]
                buf.append(c)
                if c == "\n":
                    line += 1
                if c == "\\" and i + 1 < n:
                    i += 1
                    buf.append(text[i])
                    if text[i] == "\n":
                        line += 1
                elif c == '"':
                    i += 1
                    break
                i += 1
            flush()
            buf_kind = "code"
            buf_line = line
            continue

        # Char literal (avoid breaking on identifier prime like foo')
        if ch == "'" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_'")):
            if i + 2 < n and text[i + 1] == "\\":
                end_pos = text.find("'", i + 3)
                if end_pos != -1 and end_pos - i <= 8 and "\n" not in text[i:end_pos]:
                    start("string")
                    buf.append(text[i : end_pos + 1])
                    i = end_pos + 1
                    flush()
                    buf_kind = "code"
                    buf_line = line
                    continue
            elif i + 2 < n and text[i + 2] == "'" and text[i + 1] != "\n":
                start("string")
                buf.append(text[i : i + 3])
                i += 3
                flush()
                buf_kind = "code"
                buf_line = line
                continue

        # Regular code
        start("code")
        buf.append(ch)
        if ch == "\n":
            line += 1
        i += 1

    flush()
    return segments


def discover_lean_files(project_dir: Path, root_module: str) -> tuple[list[Path], list[str]]:
    """Discover all .lean files inside the project (excluding .lake, build, hidden dirs)."""
    files: list[Path] = []
    for path in sorted(project_dir.rglob("*.lean")):
        rel = path.relative_to(project_dir)
        parts = rel.parts
        if any(p.startswith(".") or p in {"build", "lake-packages"} for p in parts):
            continue
        files.append(path)

    # Identify modules under <RootModule>.lean and <RootModule>/**/*.lean
    root_parts = root_module.split(".")
    disk_modules: list[str] = []
    root_file = project_dir.joinpath(*root_parts).with_suffix(".lean")
    root_subdir = project_dir.joinpath(*root_parts)
    if root_file.is_file():
        disk_modules.append(root_module)
    if root_subdir.is_dir():
        for p in sorted(root_subdir.rglob("*.lean")):
            rel = p.relative_to(project_dir)
            if any(part.startswith(".") or part in {"build", "lake-packages"} for part in rel.parts):
                continue
            mod = ".".join(rel.with_suffix("").parts)
            if mod not in disk_modules:
                disk_modules.append(mod)
    return files, disk_modules


def run_static_scan(
    project_dir: Path,
    lean_files: list[Path],
    allow_opaque: set[str],
    elab_only_files: set[str],
) -> dict[str, Any]:
    code_hits: list[dict[str, Any]] = []
    opaque_hits: list[dict[str, Any]] = []
    elab_only_allowed_hits: list[dict[str, Any]] = []
    string_hits: list[dict[str, Any]] = []
    comment_hits: list[dict[str, Any]] = []
    info_hits: list[dict[str, Any]] = []
    file_texts: dict[Path, str] = {}
    file_code_only: dict[Path, str] = {}
    justification_map: list[dict[str, Any]] = []

    for fpath in lean_files:
        rel = str(fpath.relative_to(project_dir))
        is_elab_only = fpath.name in elab_only_files or rel in elab_only_files
        text = fpath.read_text(encoding="utf-8", errors="replace")
        file_texts[fpath] = text
        segments = lex_lean_segments(text)
        lines = text.splitlines()

        code_chunks: list[str] = []
        for kind, seg_text, start_line in segments:
            if kind == "code":
                code_chunks.append(seg_text)
                for rule_name, pat, severity in STATIC_RULES:
                    for m in pat.finditer(seg_text):
                        ln = start_line + seg_text[: m.start()].count("\n")
                        snippet = lines[ln - 1].strip() if 1 <= ln <= len(lines) else m.group(0)
                        hit = {
                            "file": rel,
                            "line": ln,
                            "rule": rule_name,
                            "severity": severity,
                            "match": m.group(0).strip(),
                            "snippet": snippet[:200],
                        }
                        if is_elab_only and rule_name in ELAB_ONLY_PERMITTED_RULES:
                            hit["elab_only_permitted"] = True
                            elab_only_allowed_hits.append(hit)
                            info_hits.append(hit)
                        elif rule_name == "opaque":
                            # Check if declaration name after opaque is allowlisted
                            after = seg_text[m.end() :].lstrip()
                            name_m = re.match(r"([A-Za-z_][A-Za-z0-9_'.]*)", after)
                            decl_tok = name_m.group(1) if name_m else ""
                            if decl_tok in allow_opaque:
                                hit["allowlisted"] = True
                                info_hits.append(hit)
                            else:
                                opaque_hits.append(hit)
                                code_hits.append(hit)
                        else:
                            code_hits.append(hit)
                for rule_name, pat in INFO_RULES:
                    for m in pat.finditer(seg_text):
                        ln = start_line + seg_text[: m.start()].count("\n")
                        snippet = lines[ln - 1].strip() if 1 <= ln <= len(lines) else m.group(0)
                        info_hits.append({
                            "file": rel,
                            "line": ln,
                            "rule": rule_name,
                            "snippet": snippet[:200],
                        })
            elif kind == "string":
                for rule_name, pat, _ in STATIC_RULES:
                    for m in pat.finditer(seg_text):
                        ln = start_line + seg_text[: m.start()].count("\n")
                        snippet = lines[ln - 1].strip() if 1 <= ln <= len(lines) else m.group(0)
                        string_hits.append({
                            "file": rel,
                            "line": ln,
                            "rule": rule_name,
                            "snippet": snippet[:200],
                        })
            elif kind == "comment":
                for rule_name, pat, _ in STATIC_RULES:
                    for m in pat.finditer(seg_text):
                        ln = start_line + seg_text[: m.start()].count("\n")
                        snippet = lines[ln - 1].strip() if 1 <= ln <= len(lines) else m.group(0)
                        comment_hits.append({
                            "file": rel,
                            "line": ln,
                            "rule": rule_name,
                            "snippet": snippet[:200],
                        })
                for m in JUSTIFY_COMMENT_RE.finditer(seg_text):
                    ln = start_line + seg_text[: m.start()].count("\n")
                    snippet = lines[ln - 1].strip() if 1 <= ln <= len(lines) else m.group(0)
                    justification_map.append({
                        "file": rel,
                        "line": ln,
                        "note": snippet[:240],
                    })

        # Keep line structure intact for witness scanning by replacing comments/strings with spaces
        code_rebuilt: list[str] = []
        for kind, seg_text, _ in segments:
            if kind == "code":
                code_rebuilt.append(seg_text)
            else:
                code_rebuilt.append("".join("\n" if c == "\n" else " " for c in seg_text))
        file_code_only[fpath] = "".join(code_rebuilt)

    return {
        "files_scanned": len(lean_files),
        "code_hits": code_hits,
        "opaque_hits": opaque_hits,
        "elab_only_allowed_hits": elab_only_allowed_hits,
        "string_hits": string_hits,
        "comment_hits": comment_hits,
        "info_hits": info_hits,
        "justifications": justification_map,
        "status": "FAIL" if code_hits else "PASS",
        "_file_texts": file_texts,
        "_file_code_only": file_code_only,
    }


def run_env_dump(
    project_dir: Path,
    root_module: str,
    disk_modules: list[str],
    env_script: Path,
    timeout: int,
) -> dict[str, Any]:
    if not env_script.is_file():
        return {
            "status": "FAIL",
            "error": f"AuditR1Env.lean not found at {env_script}",
        }

    with tempfile.TemporaryDirectory(prefix="audit_r1_env_") as tmpdir:
        out_json = Path(tmpdir) / "env_dump.json"
        explicit_csv = ",".join(disk_modules)
        cmd = [
            "lake", "env", "lean", "--run",
            str(env_script),
            root_module,
            str(out_json),
            explicit_csv,
        ]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(project_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = round(time.monotonic() - t0, 3)
        except subprocess.TimeoutExpired:
            return {
                "status": "FAIL",
                "cmd": cmd,
                "duration_sec": round(time.monotonic() - t0, 3),
                "error": f"Timed out after {timeout}s",
            }
        except OSError as exc:
            return {
                "status": "FAIL",
                "cmd": cmd,
                "error": f"Failed to execute lake env lean: {exc}",
            }

        if proc.returncode != 0 or not out_json.is_file():
            return {
                "status": "FAIL",
                "cmd": cmd,
                "exit_code": proc.returncode,
                "duration_sec": elapsed,
                "stdout": proc.stdout[-8000:],
                "stderr": proc.stderr[-8000:],
                "error": "Environment dumper failed or produced no JSON output",
            }

        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {
                "status": "FAIL",
                "cmd": cmd,
                "exit_code": proc.returncode,
                "duration_sec": elapsed,
                "error": f"Invalid JSON from AuditR1Env.lean: {exc}",
            }

        data["cmd"] = cmd
        data["exit_code"] = proc.returncode
        data["duration_sec"] = elapsed
        data["stderr"] = proc.stderr[-4000:]
        return data


def check_source_witnesses(
    project_dir: Path,
    file_code_only: dict[Path, str],
    struct_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Scan code-only Lean sources for example/instance/def/abbrev witnesses for each struct/class."""
    # Pre-extract declarations from each file
    decl_snippets: list[tuple[str, int, str, str]] = []  # (rel, line, kind, header)
    for fpath, code in file_code_only.items():
        rel = str(fpath.relative_to(project_dir))
        for m in WITNESS_DECL_RE.finditer(code):
            ln = code[: m.start()].count("\n") + 1
            dkind = m.group(1)
            header = " ".join(m.group(2).split())
            # Also capture up to 240 chars after match end for body inspection
            body_tail = " ".join(code[m.end() : m.end() + 240].split())
            decl_snippets.append((rel, ln, dkind, f"{header} :: {body_tail}"))

    results: list[dict[str, Any]] = []
    for entry in struct_entries:
        full_name = entry["name"]
        short_name = full_name.rsplit(".", 1)[-1]
        name_pat = re.compile(rf"(?<![A-Za-z0-9_'])(?:{re.escape(full_name)}|{re.escape(short_name)})(?![A-Za-z0-9_'])")
        src_witnesses: list[dict[str, Any]] = []
        concrete_src_witnesses: list[dict[str, Any]] = []

        for rel, ln, dkind, combined in decl_snippets:
            header, _, body_tail = combined.partition(" :: ")
            # Look specifically for ': ... StructName' in header (exclude definitions whose own name is StructName)
            if ":" not in header:
                continue
            lhs_name, _, rhs_type = header.partition(":")
            if not name_pat.search(rhs_type):
                continue
            # Exclude theorems whose conclusion merely mentions StructName inside an implication unless Nonempty/Inhabited
            if dkind == "theorem":
                if not re.search(rf"\b(?:Nonempty|Inhabited)\b[^,\n]*{name_pat.pattern}", rhs_type):
                    continue
            # Avoid matching `def foo (x : S) : Nat` — check return type segment after last top-level ':'
            ret_part = rhs_type
            depth = 0
            last_colon = -1
            for idx, ch in enumerate(rhs_type):
                if ch in "([{":
                    depth += 1
                elif ch in ")]}" and depth > 0:
                    depth -= 1
                elif ch == ":" and depth == 0:
                    last_colon = idx
            if last_colon != -1:
                ret_part = rhs_type[last_colon + 1 :]
            if not name_pat.search(ret_part) and not name_pat.search(rhs_type.split("→")[-1]):
                continue

            is_concrete = bool(CONCRETE_TYPE_RE.search(rhs_type) or CONCRETE_TYPE_RE.search(body_tail))
            # Check no bare polymorphic `Type` parameter in witness header
            if re.search(r"\(\s*[A-Za-z_][A-Za-z0-9_']*\s*:\s*(?:Type|Sort)\b", lhs_name):
                is_concrete = False
            w_info = {
                "file": rel,
                "line": ln,
                "kind": dkind,
                "header": header[:160],
                "is_concrete_heuristic": is_concrete,
            }
            src_witnesses.append(w_info)
            if is_concrete:
                concrete_src_witnesses.append(w_info)

        has_concrete = bool(
            entry.get("concrete_env_witnesses")
            or concrete_src_witnesses
            or entry.get("has_inhabited_instance")
        )
        has_any = bool(
            entry.get("env_witnesses")
            or src_witnesses
            or entry.get("has_inhabited_instance")
            or entry.get("has_nonempty_instance")
        )
        enriched = dict(entry)
        enriched["source_witnesses"] = src_witnesses
        enriched["concrete_source_witnesses"] = concrete_src_witnesses
        enriched["has_any_witness"] = has_any
        enriched["has_concrete_witness"] = has_concrete
        results.append(enriched)
    return results


def parse_spec_items(spec_path: Path) -> list[dict[str, str]]:
    """Extract required theorem/definition/structure spec items from a Markdown spec."""
    text = spec_path.read_text(encoding="utf-8", errors="replace")
    items: list[dict[str, str]] = []
    seen: set[str] = set()

    def add_item(name: str, kind: str, line_no: int, context: str, spec_id: str = "") -> None:
        clean = name.strip().rstrip(":;,()")
        if not clean or clean in seen:
            return
        if clean in SPEC_NOISE_WORDS:
            return
        if "/" in clean or clean.endswith((".lean", ".md", ".py", ".sh", ".json", ".txt")):
            return
        if not LEAN_IDENT_RE.match(clean):
            return
        # Skip single-letter names or all-uppercase acronyms without dots/underscores
        if len(clean) <= 2:
            return
        if clean.isupper() and "_" not in clean and "." not in clean:
            return
        seen.add(clean)
        items.append({
            "name": clean,
            "kind": kind,
            "line": str(line_no),
            "spec_id": spec_id,
            "context": context[:180],
        })

    in_lean_block = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            if not in_lean_block and lang in {"lean", "lean4"}:
                in_lean_block = True
            else:
                in_lean_block = False
            continue

        id_m = SPEC_ID_RE.search(stripped)
        spec_id = id_m.group(1) if id_m else ""

        if in_lean_block:
            for m in SPEC_DECL_RE.finditer(stripped):
                kind = m.group(0).split()[0]
                add_item(m.group(1), kind, line_no, stripped, spec_id)
            continue

        # Explicit Lean declarations in prose/tables/bullets
        for m in SPEC_DECL_RE.finditer(stripped):
            kind = m.group(0).split()[0]
            add_item(m.group(1), kind, line_no, stripped, spec_id)

        # Backticked identifiers inside table rows, bullet lists, or headings
        if stripped.startswith(("|", "-", "*", "#")) or re.match(r"^\d+\.", stripped):
            for m in SPEC_BACKTICK_RE.finditer(stripped):
                tok = m.group(1).strip()
                # Handle e.g. `theorem foo`
                decl_m = SPEC_DECL_RE.match(tok)
                if decl_m:
                    add_item(decl_m.group(1), decl_m.group(0).split()[0], line_no, stripped, spec_id)
                elif LEAN_IDENT_RE.match(tok) and ("_" in tok or "." in tok or any(c.islower() for c in tok)):
                    # Skip likely CLI commands or single plain English words unless snake_case / qualified / camelCase
                    if "_" in tok or "." in tok or re.search(r"[a-z][A-Z]", tok):
                        add_item(tok, "backtick", line_no, stripped, spec_id)

    return items


def check_spec_coverage(
    spec_path: Path,
    env_data: dict[str, Any],
) -> dict[str, Any]:
    items = parse_spec_items(spec_path)
    by_full: dict[str, dict[str, Any]] = {}
    by_display: dict[str, list[dict[str, Any]]] = {}
    by_suffix: dict[str, list[dict[str, Any]]] = {}

    for decl in env_data.get("declarations", []):
        if decl.get("is_aux"):
            continue
        name = decl["name"]
        dname = decl.get("display_name", name)
        by_full[name] = decl
        by_display.setdefault(dname, []).append(decl)
        by_suffix.setdefault(dname.rsplit(".", 1)[-1], []).append(decl)

    for s in env_data.get("structures_and_classes", []):
        name = s["name"]
        stub = {
            "name": name,
            "display_name": name,
            "module": s["module"],
            "kind": "class" if s.get("is_class") else "structure",
            "axioms": [],
        }
        by_full[name] = stub
        by_display.setdefault(name, []).append(stub)
        by_suffix.setdefault(name.rsplit(".", 1)[-1], []).append(stub)

    covered: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for item in items:
        target = item["name"]
        match = None
        if target in by_full:
            match = by_full[target]
        elif target in by_display:
            match = by_display[target][0]
        elif target in by_suffix:
            match = by_suffix[target][0]
        else:
            # Suffix match on dotted segments
            for full_name, decl in by_full.items():
                if full_name.endswith("." + target):
                    match = decl
                    break
        if match is not None:
            covered.append({
                "spec": item,
                "matched_decl": match["name"],
                "module": match.get("module", ""),
                "kind": match.get("kind", ""),
                "axioms": match.get("axioms", []),
            })
        else:
            missing.append(item)

    return {
        "spec_path": str(spec_path),
        "total_items": len(items),
        "covered_count": len(covered),
        "missing_count": len(missing),
        "covered": covered,
        "missing": missing,
        "status": "FAIL" if missing else "PASS",
    }


def parse_runner_kernels(stdout: str, stderr: str) -> dict[str, Any]:
    combined = f"{stdout}\n{stderr}"
    kernels: dict[str, Any] = {}
    for kname in ["nanoda", "lean4checker", "lean4lean", "lean4export", "lake build"]:
        matched_lines: list[str] = []
        decl_counts: list[int] = []
        for line in combined.splitlines():
            if kname.lower() in line.lower():
                matched_lines.append(line.strip()[:240])
                for cm in re.finditer(
                    r"(\d[\d,]*)\s+(?:declarations?|decls?|constants?|items?)\b|"
                    r"(?:declarations?|decls?|constants?|checked)\s*[:=]\s*(\d[\d,]*)",
                    line,
                    re.IGNORECASE,
                ):
                    num_s = (cm.group(1) or cm.group(2) or "").replace(",", "")
                    if num_s.isdigit():
                        decl_counts.append(int(num_s))
        if matched_lines:
            kernels[kname] = {
                "lines": matched_lines[:20],
                "decl_counts_detected": decl_counts,
            }
    return kernels


def run_triple_kernel_hook(
    runner_path: Path,
    project_dir: Path,
    root_module: str,
    extra_args: list[str],
    timeout: int,
) -> dict[str, Any]:
    if not runner_path.is_file():
        return {
            "status": "FAIL",
            "runner": str(runner_path),
            "error": f"Runner script not found: {runner_path}",
        }
    if os.access(runner_path, os.X_OK):
        cmd = [str(runner_path)] + (extra_args if extra_args else [str(project_dir), root_module])
    else:
        cmd = ["bash", str(runner_path)] + (extra_args if extra_args else [str(project_dir), root_module])

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = round(time.monotonic() - t0, 3)
    except subprocess.TimeoutExpired:
        return {
            "status": "FAIL",
            "runner": str(runner_path),
            "cmd": cmd,
            "duration_sec": round(time.monotonic() - t0, 3),
            "error": f"Runner timed out after {timeout}s",
        }
    except OSError as exc:
        return {
            "status": "FAIL",
            "runner": str(runner_path),
            "cmd": cmd,
            "error": f"Failed to run {runner_path}: {exc}",
        }

    # Keep full output up to 200 KB each for verbatim audit records
    cap = 200_000
    stdout = proc.stdout if len(proc.stdout) <= cap else proc.stdout[:cap] + "\n...[TRUNCATED]..."
    stderr = proc.stderr if len(proc.stderr) <= cap else proc.stderr[:cap] + "\n...[TRUNCATED]..."
    return {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "runner": str(runner_path),
        "cmd": cmd,
        "exit_code": proc.returncode,
        "duration_sec": elapsed,
        "kernels_parsed": parse_runner_kernels(proc.stdout, proc.stderr),
        "stdout": stdout,
        "stderr": stderr,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Round 1 Triple-Kernel, Axiom & Non-Vacuity Audit Report")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append(f"- **Project:** `{report['project']}`")
    lines.append(f"- **Root Module:** `{report['root_module']}`")
    lines.append(f"- **Overall Verdict:** **{report['overall_verdict']}**")
    lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| Check | Status | Details |")
    lines.append("| :--- | :--- | :--- |")
    st = report["static_scan"]
    lines.append(
        f"| Static Hygiene Scan | **{st['status']}** | "
        f"{st['files_scanned']} `.lean` files, {len(st['code_hits'])} code hits, "
        f"{len(st['opaque_hits'])} opaque hits, {len(st['string_hits'])} string hits, "
        f"{len(st['comment_hits'])} comment mentions |"
    )
    ev = report["env_audit"]
    if ev.get("skipped"):
        lines.append("| Lean 4 Environment Axiom Audit | SKIPPED | `--skip-env` passed |")
    elif ev.get("status") == "FAIL" and "counts" not in ev:
        lines.append(f"| Lean 4 Environment Axiom Audit | **FAIL** | {ev.get('error', 'error')} |")
    else:
        c = ev["counts"]
        lines.append(
            f"| Lean 4 Environment Axiom Audit | **{ev['status']}** | "
            f"{c['user_theorems']} user thms (+{c['aux_theorems']} aux), "
            f"{c['user_defs']} user defs (+{c['aux_defs']} aux), "
            f"{c['structures']} structs, {c['classes']} classes, "
            f"{c['axioms_introduced']} custom axioms, "
            f"{len(ev['forbidden_axioms_found'])} non-standard axiom hits, "
            f"{c['unsafe_constants']} unsafe, {c['partial_defs']} partial, "
            f"{c['opaques']} opaque |"
        )
    mc = report.get("module_coverage")
    if mc:
        lines.append(
            f"| Module Coverage | **{mc['status']}** | "
            f"{len(mc['disk_modules'])} disk modules, {len(mc['loaded_modules'])} loaded, "
            f"{len(mc['unimported_modules'])} unimported |"
        )
    nv = report.get("non_vacuity")
    if nv:
        lines.append(
            f"| Non-Vacuity & Witness Check | **{nv['status']}** | "
            f"{len(nv['hard_vacuity_findings'])} hard vacuity flags, "
            f"{len(nv['warn_vacuity_findings'])} warn vacuity flags, "
            f"{len(nv['structs_missing_concrete_witness'])}/{nv['total_structs_and_classes']} structs/classes missing concrete witness |"
        )
    sp = report.get("spec_coverage")
    if sp:
        lines.append(
            f"| Spec Coverage | **{sp['status']}** | "
            f"{sp['covered_count']}/{sp['total_items']} covered, {sp['missing_count']} missing |"
        )
    rk = report.get("triple_kernel_runner")
    if rk:
        lines.append(
            f"| Triple-Kernel Runner | **{rk['status']}** | "
            f"exit={rk.get('exit_code', 'N/A')}, duration={rk.get('duration_sec', 'N/A')}s |"
        )
    lines.append("")

    # Static hits
    lines.append("## 1. Static Hygiene Scan")
    lines.append("")
    if st["code_hits"]:
        lines.append("### Code Hits (HARD FAIL)")
        lines.append("")
        lines.append("| File | Line | Rule | Match | Snippet |")
        lines.append("| :--- | ---: | :--- | :--- | :--- |")
        for h in st["code_hits"]:
            snip = h["snippet"].replace("|", "\\|")
            lines.append(f"| `{h['file']}` | {h['line']} | `{h['rule']}` | `{h['match']}` | `{snip}` |")
        lines.append("")
    else:
        lines.append("Zero forbidden tokens found in Lean source code outside comments/strings.")
        lines.append("")

    if st["string_hits"]:
        lines.append(f"### String Literal Mentions ({len(st['string_hits'])}, informational)")
        lines.append("")
        for h in st["string_hits"][:50]:
            lines.append(f"- `{h['file']}:{h['line']}` (`{h['rule']}`): `{h['snippet']}`")
        lines.append("")

    if st["comment_hits"]:
        lines.append(f"### Comment / Docstring Mentions ({len(st['comment_hits'])}, reported separately)")
        lines.append("")
        for h in st["comment_hits"][:50]:
            lines.append(f"- `{h['file']}:{h['line']}` (`{h['rule']}`): `{h['snippet']}`")
        if len(st["comment_hits"]) > 50:
            lines.append(f"- ... ({len(st['comment_hits']) - 50} more omitted; see JSON)")
        lines.append("")

    if st["info_hits"]:
        lines.append(f"### Informational Options / Allowlisted ({len(st['info_hits'])})")
        lines.append("")
        for h in st["info_hits"][:50]:
            lines.append(f"- `{h['file']}:{h['line']}` (`{h['rule']}`): `{h['snippet']}`")
        lines.append("")

    # Environment audit
    lines.append("## 2. Lean 4 Full-Environment Axiom & Declaration Audit")
    lines.append("")
    if ev.get("skipped"):
        lines.append("Skipped (`--skip-env`).")
        lines.append("")
    elif "counts" not in ev:
        lines.append(f"**FAILED:** `{ev.get('error', 'unknown error')}`")
        if ev.get("stderr"):
            lines.append("")
            lines.append("```text")
            lines.append(ev["stderr"])
            lines.append("```")
        lines.append("")
    else:
        c = ev["counts"]
        lines.append(f"- **Duration:** `{ev.get('duration_sec')}s`")
        lines.append(f"- **Project modules loaded ({len(ev.get('project_modules_loaded', []))}):** "
                     + ", ".join(f"`{m}`" for m in ev.get("project_modules_loaded", [])))
        lines.append(f"- **Total project constants (incl. aux):** `{c['total_project_constants']}`")
        lines.append(f"- **User theorems / aux theorems:** `{c['user_theorems']}` / `{c['aux_theorems']}`")
        lines.append(f"- **User definitions / aux definitions:** `{c['user_defs']}` / `{c['aux_defs']}`")
        lines.append(f"- **Structures / Classes / Other Inductives:** `{c['structures']}` / `{c['classes']}` / `{c['inductives']}`")
        lines.append(f"- **Constructors / Recursors:** `{c['ctors']}` / `{c['recursors']}`")
        lines.append(f"- **Custom `axiomInfo`:** `{c['axioms_introduced']}` (must be 0)")
        lines.append(f"- **Compiler-IR `axiomInfo` (`._spec_*`/`._elambda_*`/`._cstage*`/`._closed_*`/`._boxed`, unreferenced):** `{c.get('ir_spec_axioms', 0)}` (info; `refs_from_proofs={len(ev.get('ir_axiom_refs_from_proofs', []))}`, must be 0)")
        lines.append(f"- **Purity checks:** `bad_lean_meta_refs={len(ev.get('bad_lean_meta_refs', []))}` (must be 0), `bad_tactic_refs={len(ev.get('bad_tactic_refs', []))}` (must be 0), `elab_modules_loaded={ev.get('elab_modules_loaded', [])}` (info; syntax-only import allowed in Lean 4.14.0 if zero proof refs)")
        lines.append(f"- **Custom `quotInfo`:** `{c['quots_introduced']}` (must be 0)")
        lines.append(f"- **Unsafe / Compiler-IR unsafe / Partial / Opaque:** `{c['unsafe_constants']}` / `{c.get('unsafe_compiler_ir', 0)}` / `{c['partial_defs']}` / `{c['opaques']}`")
        lines.append("")

        if mc and mc["unimported_modules"]:
            lines.append("### Unimported `.lean` Modules on Disk (FAIL)")
            lines.append("")
            for m in mc["unimported_modules"]:
                lines.append(f"- `{m}`")
            lines.append("")

        if ev.get("forbidden_axioms_found"):
            lines.append("### Non-Standard / Forbidden Transitive Axioms (HARD FAIL)")
            lines.append("")
            lines.append("| Declaration | Module | Kind | Aux | Axioms | Non-Standard |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
            for f in ev["forbidden_axioms_found"]:
                lines.append(
                    f"| `{f['decl']}` | `{f['module']}` | `{f['kind']}` | {f['is_aux']} | "
                    f"`{', '.join(f['axioms'])}` | `{', '.join(f['non_standard_axioms'])}` |"
                )
            lines.append("")

        if ev.get("custom_axioms"):
            lines.append("### Custom Axioms Introduced (HARD FAIL)")
            lines.append("")
            for ax in ev["custom_axioms"]:
                lines.append(f"- `{ax['decl']}` (`{ax['module']}`): `{ax['type_pp']}`")
            lines.append("")

        if ev.get("ir_axiom_refs_from_proofs"):
            lines.append("### Compiler-IR Axiom References from Proofs/User Defs (HARD FAIL)")
            lines.append("")
            for r in ev["ir_axiom_refs_from_proofs"]:
                lines.append(f"- `{r['decl']}` (`{r['module']}`): refs=`{', '.join(r['refs'])}`")
            lines.append("")

        if ev.get("bad_lean_meta_refs") or ev.get("bad_tactic_refs"):
            lines.append("### Proof-Module Purity Violations (HARD FAIL)")
            lines.append("")
            for r in ev.get("bad_lean_meta_refs", [])[:50]:
                lines.append(f"- **Non-`Lean.Omega` `Lean.*` ref:** `{r['decl']}` (`{r['module']}`): `{', '.join(r['refs'][:8])}`")
            for r in ev.get("bad_tactic_refs", [])[:50]:
                lines.append(f"- **`PolyRingTactic` ref:** `{r['decl']}` (`{r['module']}`): `{', '.join(r['refs'][:8])}`")
            lines.append("")

        if ev.get("opaque_decls"):
            lines.append("### Opaque Declarations Found")
            lines.append("")
            for op in ev["opaque_decls"]:
                lines.append(
                    f"- `{op['decl']}` (`{op['module']}`, unsafe={op['is_unsafe']}, "
                    f"axioms=`{', '.join(op['axioms'])}`): `{op['type_pp']}`"
                )
            lines.append("")

        lines.append("### Axiom Histogram (User Declarations)")
        lines.append("")
        lines.append("| Transitive Axiom Set | Count |")
        lines.append("| :--- | ---: |")
        for k, v in sorted(ev.get("axiom_histogram_user", {}).items(), key=lambda kv: (-kv[1], kv[0])):
            label = k if k else "(none / constructive)"
            lines.append(f"| `{label}` | {v} |")
        lines.append("")

        user_decls = [d for d in ev.get("declarations", []) if not d.get("is_aux") and d.get("kind") in {"thm", "def", "opaque", "axiom"}]
        if user_decls:
            lines.append(f"### Per-Declaration Axiom Breakdown ({len(user_decls)} user declarations)")
            lines.append("")
            lines.append("| Declaration | Module | Kind | Axioms |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for d in user_decls[:500]:
                ax_lbl = ", ".join(d["axioms"]) if d["axioms"] else "(none)"
                lines.append(f"| `{d['display_name']}` | `{d['module']}` | `{d['kind']}` | `{ax_lbl}` |")
            if len(user_decls) > 500:
                lines.append(f"| ... | ... | ... | ({len(user_decls) - 500} more in JSON) |")
            lines.append("")

        if ev.get("env_errors"):
            lines.append("### Environment Dumper Errors")
            lines.append("")
            for err in ev["env_errors"]:
                lines.append(f"- `{err}`")
            lines.append("")

    # Non-vacuity
    if nv:
        lines.append("## 3. Non-Vacuity & Structure Witness Check")
        lines.append("")
        if nv["hard_vacuity_findings"]:
            lines.append("### Hard Vacuity Findings")
            lines.append("")
            for f in nv["hard_vacuity_findings"]:
                lines.append(
                    f"- **`{f['display_name']}`** (`{f['module']}`): flags=`{', '.join(f['vacuity_flags'])}` "
                    f"type=`{f['type_pp']}`"
                )
            lines.append("")
        else:
            lines.append("Zero hard vacuity findings (`True`, `False → ...`, `P → P`, `P ↔ P`, contradictory hyps).")
            lines.append("")

        if nv["warn_vacuity_findings"]:
            lines.append("### Vacuity Warnings (Review)")
            lines.append("")
            for f in nv["warn_vacuity_findings"]:
                lines.append(
                    f"- `{f['display_name']}` (`{f['module']}`): flags=`{', '.join(f['vacuity_flags'])}` "
                    f"type=`{f['type_pp']}`"
                )
            lines.append("")

        if nv["justified_vacuity_notes"]:
            lines.append("### Justified Vacuity Notes")
            lines.append("")
            for j in nv["justified_vacuity_notes"]:
                lines.append(f"- `{j['file']}:{j['line']}`: `{j['note']}`")
            lines.append("")

        lines.append(f"### Structures & Classes Concrete Witness Coverage ({nv['total_structs_and_classes']})")
        lines.append("")
        if nv["structs_and_classes"]:
            lines.append("| Name | Module | Kind | Env Concrete | Src Concrete | Inhabited | Nonempty | Status |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
            for s in nv["structs_and_classes"]:
                kind = "class" if s["is_class"] else "structure"
                ec = len(s.get("concrete_env_witnesses", []))
                sc = len(s.get("concrete_source_witnesses", []))
                st_lbl = "PASS" if s["has_concrete_witness"] else "MISSING"
                lines.append(
                    f"| `{s['name']}` | `{s['module']}` | `{kind}` | {ec} | {sc} | "
                    f"{s['has_inhabited_instance']} | {s['has_nonempty_instance']} | **{st_lbl}** |"
                )
            lines.append("")
        else:
            lines.append("No custom `structure` or `class` declarations found.")
            lines.append("")

    # Spec coverage
    if sp:
        lines.append("## 4. Spec Coverage Check")
        lines.append("")
        lines.append(f"- **Spec file:** `{sp['spec_path']}`")
        lines.append(f"- **Coverage:** `{sp['covered_count']}/{sp['total_items']}`")
        lines.append("")
        if sp["missing"]:
            lines.append("### Missing Spec Items")
            lines.append("")
            for m in sp["missing"]:
                lines.append(f"- `{m['name']}` (spec line {m['line']}, kind=`{m['kind']}`): `{m['context']}`")
            lines.append("")
        if sp["covered"]:
            lines.append("### Covered Spec Items")
            lines.append("")
            lines.append("| Spec Item | Matched Lean Decl | Module | Kind | Axioms |")
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
            for c in sp["covered"]:
                ax = ", ".join(c["axioms"]) if c["axioms"] else "(none)"
                lines.append(
                    f"| `{c['spec']['name']}` | `{c['matched_decl']}` | `{c['module']}` | `{c['kind']}` | `{ax}` |"
                )
            lines.append("")

    # Triple-kernel runner
    if rk:
        lines.append("## 5. Triple-Kernel Execution Hook")
        lines.append("")
        lines.append(f"- **Runner:** `{rk['runner']}`")
        lines.append(f"- **Command:** `{' '.join(rk.get('cmd', []))}`")
        lines.append(f"- **Exit Code:** `{rk.get('exit_code', 'N/A')}`")
        lines.append(f"- **Duration:** `{rk.get('duration_sec', 'N/A')}s`")
        lines.append(f"- **Status:** **{rk['status']}**")
        lines.append("")
        if rk.get("kernels_parsed"):
            lines.append("### Kernel Output Summary (Parsed)")
            lines.append("")
            for kname, kinfo in rk["kernels_parsed"].items():
                counts_str = ", ".join(str(x) for x in kinfo["decl_counts_detected"]) or "n/a"
                lines.append(f"- **`{kname}`** (decl counts detected: `{counts_str}`):")
                for ln in kinfo["lines"][:8]:
                    lines.append(f"  - `{ln}`")
            lines.append("")
        if rk.get("error"):
            lines.append(f"**Error:** `{rk['error']}`")
            lines.append("")
        lines.append("### Verbatim Runner Stdout")
        lines.append("")
        lines.append("```text")
        lines.append(rk.get("stdout", "").rstrip() or "(empty)")
        lines.append("```")
        lines.append("")
        if rk.get("stderr", "").strip():
            lines.append("### Verbatim Runner Stderr")
            lines.append("")
            lines.append("```text")
            lines.append(rk["stderr"].rstrip())
            lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Round 1 static hygiene, Lean 4 axiom dump, non-vacuity & triple-kernel audit scanner."
    )
    p.add_argument("--project", required=True, help="Path to Lean 4 Lake project directory")
    p.add_argument("--root", required=True, help="Root Lean module name (e.g. FrontierLab)")
    p.add_argument("--spec", help="Optional path to lean_theorem_spec.md for coverage checking")
    p.add_argument("--runner", help="Optional path to run_triple_kernel.sh")
    p.add_argument(
        "--runner-args",
        default="",
        help="Optional extra/override args string for --runner (default passes '<project> <root>')",
    )
    p.add_argument("--out-md", help="Optional output path for Markdown report")
    p.add_argument("--out-json", help="Optional output path for JSON report")
    p.add_argument(
        "--env-script",
        default=str(Path(__file__).resolve().parent / "AuditR1Env.lean"),
        help="Path to AuditR1Env.lean (defaults to sibling file)",
    )
    p.add_argument(
        "--allow-opaque",
        default="",
        help="Comma-separated list of explicitly allowlisted opaque declaration names",
    )
    p.add_argument(
        "--elab-only",
        default=",".join(sorted(DEFAULT_ELAB_ONLY_FILES)),
        help="Comma-separated elaboration-only tactic filenames allowed to use import Lean (default: PolyRingTactic.lean; partial/opaque remain forbidden everywhere)",
    )
    p.add_argument("--timeout", type=int, default=600, help="Timeout in seconds for env dump and runner")
    p.add_argument("--skip-env", action="store_true", help="Skip Lean 4 environment axiom dumper")
    p.add_argument("--strict-warnings", action="store_true", help="Fail overall verdict on vacuity/witness warnings")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_dir = Path(args.project).resolve()
    if not project_dir.is_dir():
        print(f"ERROR: Project directory does not exist: {project_dir}", file=sys.stderr)
        return 2

    allow_opaque = {x.strip() for x in args.allow_opaque.split(",") if x.strip()}
    elab_only_files = {x.strip() for x in args.elab_only.split(",") if x.strip()}
    elab_only_mod_suffixes = {Path(x).stem for x in elab_only_files}
    lean_files, disk_modules = discover_lean_files(project_dir, args.root)
    if not lean_files:
        print(f"ERROR: No .lean files found under {project_dir}", file=sys.stderr)
        return 2

    # 1. Static Hygiene Scan
    static_raw = run_static_scan(project_dir, lean_files, allow_opaque, elab_only_files)
    file_code_only = static_raw.pop("_file_code_only")
    static_raw.pop("_file_texts")

    # 2. Full-Environment Lean 4 Metaprogramming Axiom & Declaration Dumper
    module_coverage: dict[str, Any] | None = None
    non_vacuity: dict[str, Any] | None = None
    if args.skip_env:
        env_audit: dict[str, Any] = {"status": "SKIPPED", "skipped": True}
    else:
        env_audit = run_env_dump(
            project_dir=project_dir,
            root_module=args.root,
            disk_modules=disk_modules,
            env_script=Path(args.env_script).resolve(),
            timeout=args.timeout,
        )
        if "counts" in env_audit:
            c = env_audit["counts"]
            loaded = set(env_audit.get("project_modules_loaded", []))
            proof_disk_modules = [
                m for m in disk_modules if m.rsplit(".", 1)[-1] not in elab_only_mod_suffixes
            ]
            unimported = [m for m in proof_disk_modules if m not in loaded]
            module_coverage = {
                "disk_modules": disk_modules,
                "proof_disk_modules": proof_disk_modules,
                "elab_only_excluded": [m for m in disk_modules if m not in proof_disk_modules],
                "loaded_modules": sorted(loaded),
                "unimported_modules": unimported,
                "status": "FAIL" if unimported else "PASS",
            }
            non_allowlisted_opaques = [
                op for op in env_audit.get("opaque_decls", [])
                if op["decl"] not in allow_opaque and op["decl"].rsplit(".", 1)[-1] not in allow_opaque
            ]
            env_fail = (
                c["axioms_introduced"] > 0
                or c["quots_introduced"] > 0
                or c["unsafe_constants"] > 0
                or c["partial_defs"] > 0
                or len(env_audit.get("forbidden_axioms_found", [])) > 0
                or len(env_audit.get("ir_axiom_refs_from_proofs", [])) > 0
                or len(env_audit.get("bad_lean_meta_refs", [])) > 0
                or len(env_audit.get("bad_tactic_refs", [])) > 0
                or len(non_allowlisted_opaques) > 0
                or len(env_audit.get("env_errors", [])) > 0
                or c["user_theorems"] == 0
            )
            env_audit["non_allowlisted_opaques"] = non_allowlisted_opaques
            env_audit["status"] = "FAIL" if env_fail else "PASS"

            # 3. Non-Vacuity & Structure Witness Check
            hard_vac: list[dict[str, Any]] = []
            warn_vac: list[dict[str, Any]] = []
            for d in env_audit.get("declarations", []):
                flags = d.get("vacuity_flags", [])
                if not flags:
                    continue
                if any(fl in HARD_VACUITY_FLAGS for fl in flags):
                    hard_vac.append(d)
                elif any(fl in WARN_VACUITY_FLAGS for fl in flags):
                    warn_vac.append(d)

            structs_enriched = check_source_witnesses(
                project_dir=project_dir,
                file_code_only=file_code_only,
                struct_entries=env_audit.get("structures_and_classes", []),
            )
            missing_concrete = [s for s in structs_enriched if not s["has_concrete_witness"]]
            vac_status = "PASS"
            if hard_vac:
                vac_status = "FAIL"
            elif warn_vac or missing_concrete:
                vac_status = "FAIL" if args.strict_warnings else "WARN"
            non_vacuity = {
                "status": vac_status,
                "hard_vacuity_findings": hard_vac,
                "warn_vacuity_findings": warn_vac,
                "justified_vacuity_notes": static_raw["justifications"],
                "total_structs_and_classes": len(structs_enriched),
                "structs_and_classes": structs_enriched,
                "structs_missing_concrete_witness": [s["name"] for s in missing_concrete],
            }

    # 4. Spec Coverage Check
    spec_coverage: dict[str, Any] | None = None
    if args.spec:
        spec_path = Path(args.spec).resolve()
        if not spec_path.is_file():
            spec_coverage = {
                "spec_path": str(spec_path),
                "total_items": 0,
                "covered_count": 0,
                "missing_count": 0,
                "covered": [],
                "missing": [],
                "error": f"Spec file not found: {spec_path}",
                "status": "FAIL",
            }
        elif "counts" in env_audit:
            spec_coverage = check_spec_coverage(spec_path, env_audit)
        else:
            spec_coverage = {
                "spec_path": str(spec_path),
                "total_items": len(parse_spec_items(spec_path)),
                "covered_count": 0,
                "missing_count": 0,
                "covered": [],
                "missing": [],
                "error": "Cannot evaluate spec coverage without environment audit",
                "status": "FAIL",
            }

    # 5. Triple-Kernel Execution Hook
    triple_kernel_runner: dict[str, Any] | None = None
    if args.runner:
        import shlex

        extra = shlex.split(args.runner_args) if args.runner_args else []
        triple_kernel_runner = run_triple_kernel_hook(
            runner_path=Path(args.runner).resolve(),
            project_dir=project_dir,
            root_module=args.root,
            extra_args=extra,
            timeout=args.timeout,
        )

    # Overall verdict
    checks = [static_raw["status"]]
    if not env_audit.get("skipped"):
        checks.append(env_audit["status"])
    if module_coverage is not None:
        checks.append(module_coverage["status"])
    if non_vacuity is not None and (non_vacuity["status"] == "FAIL" or args.strict_warnings):
        checks.append(non_vacuity["status"])
    if spec_coverage is not None:
        checks.append(spec_coverage["status"])
    if triple_kernel_runner is not None:
        checks.append(triple_kernel_runner["status"])
    overall = "FAIL" if any(s == "FAIL" for s in checks) else "PASS"

    report: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project": str(project_dir),
        "root_module": args.root,
        "overall_verdict": overall,
        "static_scan": static_raw,
        "env_audit": env_audit,
        "module_coverage": module_coverage,
        "non_vacuity": non_vacuity,
        "spec_coverage": spec_coverage,
        "triple_kernel_runner": triple_kernel_runner,
    }

    if args.out_json:
        out_json_path = Path(args.out_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(report)
    if args.out_md:
        out_md_path = Path(args.out_md)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(md, encoding="utf-8")
    else:
        print(md)

    print(
        f"[audit_r1_scanner] verdict={overall} static={static_raw['status']} "
        f"env={env_audit['status']} vacuity={non_vacuity['status'] if non_vacuity else 'N/A'} "
        f"spec={spec_coverage['status'] if spec_coverage else 'N/A'} "
        f"runner={triple_kernel_runner['status'] if triple_kernel_runner else 'N/A'}",
        file=sys.stderr,
    )
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
