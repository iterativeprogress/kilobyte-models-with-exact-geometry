#!/usr/bin/env python3
"""Automated repository hygiene, static code quality, Lean anti-cheat,
README link integrity, raw JSON validation, and read-only ORX verification.

Usage:
    python3 -B check_repo_hygiene.py --root /Users/gavin/Desktop/deducing \
        [--check-orx] [--orx-project 01a19e77-33f5-7a11-9ae9-984cff718ca5] \
        [--budget-cap 50.0] [--out-json <path>] [--strict]
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

# Required top-level layout (strings kept free of trailing slashes to avoid
# self-triggering path-literal checks inside this script).
REQUIRED_TOP_LEVEL_DIRS = (
    "src",
    "lean",
    "experiments",
    "figures",
    "paper",
    "audits",
    "scripts",
    "archive_phase1",
)
REQUIRED_TOP_LEVEL_FILES = (
    "README.md",
    ".gitignore",
)
ALLOWED_OPTIONAL_TOP_LEVEL = (
    ".git",
    "LICENSE",
    "LICENSE.md",
    "CITATION.cff",
    "pyproject.toml",
    "requirements.txt",
    "Makefile",
    "environment.yml",
)

ARCHIVE_DIR_NAME = "archive_phase1"
GIT_DIR_NAME = ".git"
LAKE_DIR_NAME = ".lake"
KERNELS_SUBDIR_NAME = "kernels"

# Directories treated as stray build/temp/cache junk outside archive/git/.lake.
JUNK_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".ipynb_checkpoints",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".Trashes",
        ".Spotlight-V100",
        "tmp",
        "scratch",
    }
)

# LaTeX intermediate build artifacts (NOT .bbl, which is harmless for arXiv).
LATEX_JUNK_PATTERNS = (
    "*.aux",
    "*.log",
    "*.out",
    "*.toc",
    "*.lof",
    "*.lot",
    "*.fls",
    "*.fdb_latexmk",
    "*.synctex.gz",
    "*.synctex",
    "*.blg",
    "*.bcf",
    "*.run.xml",
    "*.nav",
    "*.snm",
    "*.vrb",
    "*.xdv",
    "*.dvi",
    "*.idx",
    "*.ind",
    "*.ilg",
)

TEMP_JUNK_PATTERNS = (
    ".DS_Store",
    "._*",
    "Thumbs.db",
    "*.pyc",
    "*.pyo",
    "*$py.class",
    "*.tmp",
    "*.bak",
    "*~",
    "*.swp",
    "*.swo",
    "*.orig",
    "*.rej",
)

EXEMPT_EMPTY_FILENAMES = frozenset({".gitkeep", "__init__.py"})

# Python scan targets (relative to repo root).
PYTHON_SCAN_DIRS = (
    Path("src"),
    Path("scripts"),
    Path("audits") / "paper_audit_tools",
)

# Lean forbidden bypass tokens (checked after stripping comments & string text).
LEAN_FORBIDDEN_PATTERNS = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\s+")),
    ("unsafe", re.compile(r"\bunsafe\s+")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("extern", re.compile(r"\bextern\b")),
)
LEAN_EXTRA_ADVISORY_PATTERNS = (
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("Lean.ofReduceBool", re.compile(r"\bLean\.ofReduceBool\b")),
    ("Lean.trustCompiler", re.compile(r"\bLean\.trustCompiler\b")),
    ("partial_def", re.compile(r"\bpartial\s+def\b")),
)

# Secret-key signature patterns (crafted without matching fake tokens literally).
SECRET_PATTERNS = (
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b")),
    ("github_fine_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "hardcoded_secret_assignment",
        re.compile(
            r"""(?i)\b(?:api_key|apikey|secret_key|access_token|auth_token|password)\s*=\s*['"](?!<|\$\{|YOUR_|PLACEHOLDER|REPLACE|DUMMY|EXAMPLE|TEST|REDACTED|NONE|NULL)([A-Za-z0-9_/\-+=]{20,})['"]"""
        ),
    ),
)

# Match "/tmp/" or "/private/tmp/" without writing those literal tokens bare
# inside constant tuples checked as stale paths.
TMP_PATH_RE = re.compile(r"^/(?:private/)?" + "tmp(?:/|$)")
ARCHIVE_PATH_REF_RE = re.compile(r"(?:^|[\\/])" + ARCHIVE_DIR_NAME + r"[\\/]")

DEFAULT_ORX_ORG = "01a19e77-33f5-7a11-9ae9-984cff718ca5"
DEFAULT_BUDGET_CAP_USD = 50.0
USER_CEILING_USD = 150.0

KNOWN_FILE_EXTENSIONS = (
    ".md",
    ".py",
    ".lean",
    ".tex",
    ".bib",
    ".pdf",
    ".eps",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".txt",
    ".sh",
    ".toml",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".lock",
    ".gitignore",
)
KNOWN_ROOT_FILENAMES = frozenset(
    {
        "README.md",
        ".gitignore",
        "Makefile",
        "pyproject.toml",
        "requirements.txt",
        "lakefile.lean",
        "lakefile.toml",
        "lean-toolchain",
        "lake-manifest.json",
    }
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def matches_any_pattern(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def is_ignored_env_file(name: str) -> bool:
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


# ---------------------------------------------------------------------------
# Check 1: Top-level structure and root-level clutter
# ---------------------------------------------------------------------------


def check_top_level(root: Path) -> dict[str, Any]:
    missing_dirs: list[str] = []
    wrong_type_dirs: list[str] = []
    for dname in REQUIRED_TOP_LEVEL_DIRS:
        p = root / dname
        if not p.exists():
            missing_dirs.append(dname)
        elif not p.is_dir():
            wrong_type_dirs.append(dname)

    missing_files: list[str] = []
    wrong_type_files: list[str] = []
    for fname in REQUIRED_TOP_LEVEL_FILES:
        p = root / fname
        if not p.exists():
            missing_files.append(fname)
        elif not p.is_file():
            wrong_type_files.append(fname)

    expected = (
        set(REQUIRED_TOP_LEVEL_DIRS)
        | set(REQUIRED_TOP_LEVEL_FILES)
        | set(ALLOWED_OPTIONAL_TOP_LEVEL)
    )
    unexpected_root_entries: list[dict[str, str]] = []
    present_entries: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        present_entries.append(entry.name)
        if entry.name not in expected:
            kind = "dir" if entry.is_dir() else "symlink" if entry.is_symlink() else "file"
            unexpected_root_entries.append({"name": entry.name, "kind": kind})

    passed = (
        not missing_dirs
        and not wrong_type_dirs
        and not missing_files
        and not wrong_type_files
        and not unexpected_root_entries
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "present_entries": present_entries,
        "missing_required_dirs": missing_dirs,
        "wrong_type_dirs": wrong_type_dirs,
        "missing_required_files": missing_files,
        "wrong_type_files": wrong_type_files,
        "unexpected_root_entries": unexpected_root_entries,
    }


# ---------------------------------------------------------------------------
# Check 2: Recursive stray temp / junk file scan
# ---------------------------------------------------------------------------


def check_junk_files(root: Path, exclude_out_json: Path | None = None) -> dict[str, Any]:
    junk_dirs: list[str] = []
    latex_junk: list[str] = []
    temp_junk: list[str] = []
    empty_files: list[str] = []
    env_files: list[str] = []
    harmless_bbl: list[str] = []
    exempt_empty_count = 0
    skipped_archive_or_git = 0
    skipped_lake = 0
    skipped_virtualenvs: list[str] = []
    kernel_toolchain_caches: list[str] = []

    resolved_out = exclude_out_json.resolve() if exclude_out_json else None

    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        cur = Path(dirpath)
        rel_cur_parts = cur.relative_to(root).parts

        # Prune special trees safely.
        pruned: list[str] = []
        for d in sorted(dirnames):
            child = cur / d
            if d == GIT_DIR_NAME:
                skipped_archive_or_git += 1
                continue
            if rel_cur_parts == () and d == ARCHIVE_DIR_NAME:
                skipped_archive_or_git += 1
                continue
            if d == LAKE_DIR_NAME and len(rel_cur_parts) >= 1 and rel_cur_parts[0] == "lean":
                skipped_lake += 1
                continue
            if (
                d in {".venv", "venv", "env", "node_modules"}
                or d.startswith(".venv_")
            ) and (child / "pyvenv.cfg").exists() or d == "node_modules":
                skipped_virtualenvs.append(rel_posix(child, root) + "/")
                continue
            # Rust target/ build dirs inside lean/kernels/<repo>/ are toolchain caches,
            # not repo clutter; record them transparently as info.
            if (
                d == "target"
                and len(rel_cur_parts) >= 3
                and rel_cur_parts[0] == "lean"
                and rel_cur_parts[1] == KERNELS_SUBDIR_NAME
            ):
                kernel_toolchain_caches.append(rel_posix(child, root) + "/")
                continue
            if d in JUNK_DIR_NAMES:
                junk_dirs.append(rel_posix(child, root) + "/")
                continue
            pruned.append(d)
        dirnames[:] = pruned

        for fname in sorted(filenames):
            fpath = cur / fname
            if resolved_out is not None and fpath.resolve() == resolved_out:
                continue
            rel = rel_posix(fpath, root)

            if is_ignored_env_file(fname):
                env_files.append(rel)

            if fname.endswith(".bbl"):
                harmless_bbl.append(rel)
            elif matches_any_pattern(fname, LATEX_JUNK_PATTERNS):
                latex_junk.append(rel)
            elif matches_any_pattern(fname, TEMP_JUNK_PATTERNS):
                temp_junk.append(rel)

            # Check 0-byte regular files (skip symlinks).
            if not fpath.is_symlink():
                try:
                    size = fpath.stat().st_size
                except OSError:
                    continue
                if size == 0:
                    if fname in EXEMPT_EMPTY_FILENAMES:
                        exempt_empty_count += 1
                    else:
                        empty_files.append(rel)

    total_issues = len(junk_dirs) + len(latex_junk) + len(temp_junk) + len(empty_files) + len(env_files)
    return {
        "status": "PASS" if total_issues == 0 else "FAIL",
        "junk_dirs": junk_dirs,
        "latex_build_junk": latex_junk,
        "temp_and_os_junk": temp_junk,
        "empty_files": empty_files,
        "env_secret_files": env_files,
        "harmless_arxiv_bbl": harmless_bbl,
        "exempt_empty_files_count": exempt_empty_count,
        "skipped_archive_or_git_dirs": skipped_archive_or_git,
        "skipped_lake_dirs": skipped_lake,
        "skipped_virtualenvs": skipped_virtualenvs,
        "kernel_toolchain_caches_info": kernel_toolchain_caches,
    }


# ---------------------------------------------------------------------------
# Check 3: Python AST syntax & static hygiene scan (NO py_compile / __pycache__)
# ---------------------------------------------------------------------------


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                doc_ids.add(id(body[0].value))
    return doc_ids


def _is_argparse_default_value(parent_map: dict[int, ast.AST], node: ast.AST) -> bool:
    cur = node
    for _ in range(4):
        parent = parent_map.get(id(cur))
        if parent is None:
            return False
        if isinstance(parent, ast.keyword) and parent.arg == "default":
            call = parent_map.get(id(parent))
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                if call.func.attr == "add_argument":
                    return True
        cur = parent
    return False


def _scan_python_file(path: Path, root: Path) -> dict[str, Any]:
    rel = rel_posix(path, root)
    is_audit_tool = rel.startswith("audits/paper_audit_tools/")
    result: dict[str, Any] = {
        "file": rel,
        "syntax_ok": True,
        "syntax_error": None,
        "syntax_warnings": [],
        "stale_tmp_paths": [],
        "archive_imports": [],
        "archive_path_refs": [],
        "secret_findings": [],
    }
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        result["syntax_ok"] = False
        result["syntax_error"] = f"UnicodeDecodeError: {exc}"
        return result
    except OSError as exc:
        result["syntax_ok"] = False
        result["syntax_error"] = f"OSError: {exc}"
        return result

    # Secret signature scan (includes comments — leaked secrets in comments still count!).
    for lineno, line in enumerate(source.splitlines(), start=1):
        for label, pat in SECRET_PATTERNS:
            if pat.search(line):
                result["secret_findings"].append(
                    {"line": lineno, "rule": label, "excerpt": "[REDACTED]"}
                )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            result["syntax_ok"] = False
            result["syntax_error"] = f"SyntaxError line {exc.lineno}: {exc.msg}"
            return result
        for w in caught:
            if issubclass(w.category, SyntaxWarning):
                result["syntax_warnings"].append(f"line {w.lineno}: {w.message}")

    doc_ids = _collect_docstring_node_ids(tree)
    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    for node in ast.walk(tree):
        # Flag imports referencing archive_phase1.
        if isinstance(node, ast.Import):
            for alias in node.names:
                if ARCHIVE_DIR_NAME in alias.name.split("."):
                    result["archive_imports"].append(
                        {"line": node.lineno, "module": alias.name}
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [alias.name for alias in node.names]
            if ARCHIVE_DIR_NAME in mod.split(".") or ARCHIVE_DIR_NAME in names:
                result["archive_imports"].append(
                    {"line": node.lineno, "module": mod, "names": names}
                )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                continue
            val = node.value
            if TMP_PATH_RE.match(val.strip()):
                severity = (
                    "INFO"
                    if is_audit_tool and _is_argparse_default_value(parent_map, node)
                    else ("WARN" if is_audit_tool else "FAIL")
                )
                result["stale_tmp_paths"].append(
                    {
                        "line": getattr(node, "lineno", 0),
                        "severity": severity,
                        "value": val[:120],
                    }
                )
            if ARCHIVE_PATH_REF_RE.search(val):
                severity = "WARN" if is_audit_tool else "FAIL"
                result["archive_path_refs"].append(
                    {
                        "line": getattr(node, "lineno", 0),
                        "severity": severity,
                        "value": val[:120],
                    }
                )

    return result


def check_python_files(root: Path, strict: bool = False) -> dict[str, Any]:
    files: list[Path] = []
    for sub in PYTHON_SCAN_DIRS:
        base = root / sub
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base, topdown=True):
            dirnames[:] = [
                d for d in sorted(dirnames) if d not in {"__pycache__", ".git", ".venv"}
            ]
            for fname in sorted(filenames):
                if fname.endswith(".py"):
                    files.append(Path(dirpath) / fname)

    # Advisory list of any .py files living under experiments/ or figures/.
    extra_py: list[str] = []
    for extra_dir in ("experiments", "figures"):
        base = root / extra_dir
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base, topdown=True):
            dirnames[:] = [d for d in sorted(dirnames) if d not in {"__pycache__", ".git"}]
            for fname in sorted(filenames):
                if fname.endswith(".py"):
                    extra_py.append(rel_posix(Path(dirpath) / fname, root))

    file_reports = [_scan_python_file(f, root) for f in files]
    syntax_failures = [r for r in file_reports if not r["syntax_ok"]]
    secret_hits = [r for r in file_reports if r["secret_findings"]]
    archive_import_hits = [r for r in file_reports if r["archive_imports"]]
    fail_tmp_hits = [
        {"file": r["file"], **hit}
        for r in file_reports
        for hit in r["stale_tmp_paths"]
        if hit["severity"] == "FAIL"
    ]
    warn_tmp_hits = [
        {"file": r["file"], **hit}
        for r in file_reports
        for hit in r["stale_tmp_paths"]
        if hit["severity"] in {"WARN", "INFO"}
    ]
    fail_archive_refs = [
        {"file": r["file"], **hit}
        for r in file_reports
        for hit in r["archive_path_refs"]
        if hit["severity"] == "FAIL"
    ]
    syntax_warnings = [
        {"file": r["file"], "warnings": r["syntax_warnings"]}
        for r in file_reports
        if r["syntax_warnings"]
    ]

    hard_fails = (
        len(syntax_failures)
        + len(secret_hits)
        + len(archive_import_hits)
        + len(fail_tmp_hits)
        + len(fail_archive_refs)
    )
    if strict and syntax_warnings:
        hard_fails += len(syntax_warnings)

    if hard_fails > 0:
        status = "FAIL"
    elif not files:
        status = "INFO" if not strict else "WARN"
    elif syntax_warnings or any(h["severity"] == "WARN" for h in warn_tmp_hits):
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "files_scanned": len(files),
        "scanned_files": [rel_posix(f, root) for f in files],
        "other_py_files_advisory": extra_py,
        "syntax_failures": syntax_failures,
        "syntax_warnings": syntax_warnings,
        "secret_findings": secret_hits,
        "archive_imports": archive_import_hits,
        "archive_path_refs_fail": fail_archive_refs,
        "stale_tmp_paths_fail": fail_tmp_hits,
        "stale_tmp_paths_warn_or_info": warn_tmp_hits,
    }


# ---------------------------------------------------------------------------
# Check 4: Lean 4 anti-cheat scan (excluding .lake/)
# ---------------------------------------------------------------------------


def strip_lean_comments_and_strings(text: str) -> str:
    """Replace Lean line comments, nested block comments, and string literals
    with spaces (preserving newlines) so line numbers remain exact."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append("\n" if nxt == "\n" else "  ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        # Normal code state
        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
        elif ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == '"':
            in_string = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def _scan_lean_file(path: Path, root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_lean_comments_and_strings(text)
    orig_lines = text.splitlines()
    hits: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    rel = rel_posix(path, root)

    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        excerpt = orig_lines[lineno - 1].strip()[:140] if lineno - 1 < len(orig_lines) else ""
        for token, pat in LEAN_FORBIDDEN_PATTERNS:
            if pat.search(line):
                hits.append(
                    {"file": rel, "line": lineno, "token": token, "excerpt": excerpt}
                )
        for token, pat in LEAN_EXTRA_ADVISORY_PATTERNS:
            if pat.search(line):
                advisories.append(
                    {"file": rel, "line": lineno, "token": token, "excerpt": excerpt}
                )
    return hits, advisories


def check_lean_files(
    root: Path, include_kernel_dir: bool = False, strict: bool = False
) -> dict[str, Any]:
    lean_root = root / "lean"
    if not lean_root.exists():
        return {
            "status": "FAIL" if strict else "INFO",
            "project_lean_files_scanned": 0,
            "kernel_dir_lean_files_scanned": 0,
            "project_forbidden_hits": [],
            "project_advisory_hits": [],
            "kernel_dir_hits_informational": [],
            "kernel_dir_advisories_informational": [],
        }

    project_files: list[Path] = []
    kernel_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(lean_root, topdown=True):
        cur = Path(dirpath)
        dirnames[:] = [
            d for d in sorted(dirnames) if d not in {LAKE_DIR_NAME, GIT_DIR_NAME}
        ]
        rel_parts = cur.relative_to(lean_root).parts
        in_kernels = len(rel_parts) >= 1 and rel_parts[0] == KERNELS_SUBDIR_NAME
        for fname in sorted(filenames):
            if fname.endswith(".lean"):
                p = cur / fname
                if in_kernels and not include_kernel_dir:
                    kernel_files.append(p)
                else:
                    project_files.append(p)

    proj_hits: list[dict[str, Any]] = []
    proj_adv: list[dict[str, Any]] = []
    for p in project_files:
        h, a = _scan_lean_file(p, root)
        proj_hits.extend(h)
        proj_adv.extend(a)

    kern_hits: list[dict[str, Any]] = []
    kern_adv: list[dict[str, Any]] = []
    for p in kernel_files:
        h, a = _scan_lean_file(p, root)
        kern_hits.extend(h)
        kern_adv.extend(a)

    if proj_hits:
        status = "FAIL"
    elif not project_files:
        status = "FAIL" if strict else "INFO"
    elif proj_adv:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "project_lean_files_scanned": len(project_files),
        "project_lean_files": [rel_posix(p, root) for p in project_files],
        "kernel_dir_lean_files_scanned": len(kernel_files),
        "project_forbidden_hits": proj_hits,
        "project_advisory_hits": proj_adv,
        "kernel_dir_hits_informational": kern_hits,
        "kernel_dir_advisories_informational": kern_adv,
        "note": (
            "Files under lean/kernels/ (third-party kernel repos & adversarial selftests) "
            "are scanned and reported separately unless --include-kernel-dir is set."
        ),
    }


# ---------------------------------------------------------------------------
# Check 5: README.md local links & backticked repo paths
# ---------------------------------------------------------------------------

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
BACKTICK_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def _looks_like_repo_path(token: str) -> bool:
    t = token.strip()
    if not t or any(ch.isspace() for ch in t):
        return False
    if t.startswith(("http://", "https://", "mailto:", "file://", "#", "-", "$", "~", "\\")):
        return False
    if any(ch in t for ch in ("*", "?", "<", ">", "{", "}", "|", ";", "=")):
        return False
    if "..." in t:
        return False
    if t in KNOWN_ROOT_FILENAMES:
        return True
    if "/" in t:
        # Ignore bare absolute system paths like /Users/... unless referencing repo root?
        # Keep relative repo paths and validate them strictly.
        if t.startswith("/"):
            return False
        # Avoid MIME types or ratios like "text/plain" or "O(n/k)" or "pass/fail".
        if "(" in t or ")" in t:
            return False
        if t.endswith("/"):
            return True
        if any(t.endswith(ext) for ext in KNOWN_FILE_EXTENSIONS):
            return True
        # Two+ segments starting with a known top-level dir.
        first = t.split("/", 1)[0]
        if first in set(REQUIRED_TOP_LEVEL_DIRS):
            return True
        return False
    return any(t.endswith(ext) for ext in KNOWN_FILE_EXTENSIONS)


def check_readme_links(root: Path) -> dict[str, Any]:
    readme = root / "README.md"
    if not readme.exists():
        return {
            "status": "FAIL",
            "error": "README.md missing",
            "checked_links": [],
            "broken_links": [],
            "checked_backtick_paths": [],
            "broken_backtick_paths": [],
        }

    text = readme.read_text(encoding="utf-8", errors="replace")
    # Remove fenced code blocks before scanning inline backtick paths & markdown links.
    non_fenced_lines: list[tuple[int, str]] = []
    in_fence = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            non_fenced_lines.append((lineno, line))

    checked_links: list[dict[str, Any]] = []
    broken_links: list[dict[str, Any]] = []
    checked_backticks: list[dict[str, Any]] = []
    broken_backticks: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set()

    for lineno, line in non_fenced_lines:
        for match in MD_LINK_RE.finditer(line):
            raw_target = match.group(1).strip().strip("<>")
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            clean = raw_target.split("#", 1)[0].split("?", 1)[0]
            if not clean:
                continue
            key = ("link", clean)
            if key in seen_targets:
                continue
            seen_targets.add(key)
            if clean.startswith("file://"):
                target_path = Path(clean[len("file://") :])
            else:
                target_path = (root / clean).resolve()
            exists = target_path.exists()
            entry = {"line": lineno, "target": raw_target, "exists": exists}
            checked_links.append(entry)
            if not exists:
                broken_links.append(entry)

        for match in BACKTICK_RE.finditer(line):
            token = match.group(1).strip()
            if not _looks_like_repo_path(token):
                continue
            clean = token.rstrip("/")
            key = ("backtick", token)
            if key in seen_targets:
                continue
            seen_targets.add(key)
            target_path = (root / clean).resolve()
            exists = target_path.exists()
            if exists and token.endswith("/") and not target_path.is_dir():
                exists = False
            entry = {"line": lineno, "target": token, "exists": exists}
            checked_backticks.append(entry)
            if not exists:
                broken_backticks.append(entry)

    ok = not broken_links and not broken_backticks
    return {
        "status": "PASS" if ok else "FAIL",
        "checked_links_count": len(checked_links),
        "checked_links": checked_links,
        "broken_links": broken_links,
        "checked_backtick_paths_count": len(checked_backticks),
        "checked_backtick_paths": checked_backticks,
        "broken_backtick_paths": broken_backticks,
    }


# ---------------------------------------------------------------------------
# Check 6: experiments/raw/ JSON validity & non-emptiness
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token}")


def check_raw_jsons(root: Path, strict: bool = False) -> dict[str, Any]:
    raw_dir = root / "experiments" / "raw"
    if not raw_dir.exists():
        return {
            "status": "FAIL" if strict else "INFO",
            "raw_dir_exists": False,
            "json_files_checked": 0,
            "valid_files": [],
            "invalid_files": [],
        }

    json_files = sorted(raw_dir.rglob("*.json"))
    if not json_files:
        return {
            "status": "FAIL" if strict else "INFO",
            "raw_dir_exists": True,
            "json_files_checked": 0,
            "valid_files": [],
            "invalid_files": [],
        }

    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for jf in json_files:
        rel = rel_posix(jf, root)
        try:
            size = jf.stat().st_size
            raw_text = jf.read_text(encoding="utf-8")
            if size == 0 or not raw_text.strip():
                invalid.append({"file": rel, "error": "Empty JSON file (0 bytes or whitespace)"})
                continue
            data = json.loads(raw_text, parse_constant=_reject_json_constant)
            if isinstance(data, dict):
                summary = {"top_type": "object", "length": len(data)}
            elif isinstance(data, list):
                summary = {"top_type": "array", "length": len(data)}
            else:
                summary = {"top_type": type(data).__name__, "length": 1}
            valid.append(
                {
                    "file": rel,
                    "bytes": size,
                    "sha256": sha256_file(jf),
                    **summary,
                }
            )
        except Exception as exc:
            invalid.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})

    return {
        "status": "PASS" if not invalid else "FAIL",
        "raw_dir_exists": True,
        "json_files_checked": len(json_files),
        "valid_files": valid,
        "invalid_files": invalid,
    }


# ---------------------------------------------------------------------------
# Check 7: Optional read-only ORX live instance & budget verification
# ---------------------------------------------------------------------------

UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
PRICE_RE = re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)")
ACTIVE_STATUS_RE = re.compile(
    r"\b(running|provisioning|starting|pending|active|ready|creating|stopping|up|online)\b",
    re.IGNORECASE,
)


def _parse_iso_utc(value: str) -> dt.datetime:
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def parse_orx_instance_list_output(stdout: str) -> list[dict[str, Any]]:
    text = stdout.strip()
    if not text:
        return []
    if re.search(r"No instances in org\b", text, re.IGNORECASE):
        return []

    # Future-proof: handle JSON output if a newer orx emits it.
    if text[0] in "[{":
        try:
            payload = json.loads(text)
            rows = payload if isinstance(payload, list) else payload.get("instances", [])
            if isinstance(rows, list):
                parsed_json: list[dict[str, Any]] = []
                for item in rows:
                    if isinstance(item, dict):
                        inst_id = str(
                            item.get("id")
                            or item.get("instance_id")
                            or item.get("instanceId")
                            or "unknown"
                        )
                        status = str(item.get("status") or item.get("state") or "unknown")
                        parsed_json.append(
                            {"id": inst_id, "status": status, "raw": json.dumps(item)}
                        )
                return parsed_json
        except json.JSONDecodeError:
            pass

    # Text/table output from `orx instance list <ORG_ID>`.
    instances: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip horizontal rules and column header lines.
        if set(line) <= {"─", "-", "=", " ", "│", "|", "+"}:
            continue
        if re.match(r"^(ID|INSTANCE)\b", line, re.IGNORECASE) and (
            "STATUS" in line.upper() or "PRICE" in line.upper() or "SSH" in line.upper()
        ):
            continue
        uuid_match = UUID_RE.search(line)
        status_match = ACTIVE_STATUS_RE.search(line)
        price_match = PRICE_RE.search(line)
        if uuid_match or status_match:
            first_token = line.split()[0]
            inst_id = uuid_match.group(0) if uuid_match else first_token
            status = status_match.group(1).lower() if status_match else "present"
            price_val = float(price_match.group(1)) if price_match else None
            instances.append(
                {
                    "id": inst_id,
                    "status": status,
                    "price_usd": price_val,
                    "raw": line,
                }
            )
    return instances


def _discover_billing_subcommand(orx_bin: str) -> str | None:
    try:
        proc = subprocess.run(
            [orx_bin, "--no-telemetry", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in combined.splitlines():
        m = re.match(r"^\s{2}(billing|spend|cost|usage|balance|invoices?)\s+", line, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return None


def _load_orx_receipt(
    root: Path, explicit_receipt: Path | None
) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    candidates: list[Path] = []
    if explicit_receipt is not None:
        candidates.append(explicit_receipt)
    else:
        candidates.extend(
            [
                root / "audits" / "orx_receipt.json",
                root / "experiments" / "orx_receipt.json",
                root / "experiments" / "raw" / "orx_receipt.json",
            ]
        )
    for cand in candidates:
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
                if not isinstance(data, dict):
                    return cand, None, "Receipt JSON must be an object"
                return cand, data, None
            except Exception as exc:
                return cand, None, f"{type(exc).__name__}: {exc}"
        elif explicit_receipt is not None:
            return cand, None, f"Explicit --orx-receipt not found: {cand}"
    return None, None, None


def _extract_receipt_spend_and_untouchable(
    receipt: dict[str, Any]
) -> dict[str, Any]:
    untouchable: set[str] = set()
    for key in ("untouchable_instances", "preexisting_instances", "pre_existing_instances"):
        vals = receipt.get(key, [])
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, str):
                    untouchable.add(v)
                elif isinstance(v, dict) and v.get("id"):
                    untouchable.add(str(v["id"]))

    reported_total: float | None = None
    for key in ("total_spend_usd", "reported_cost_usd", "total_cost_usd", "spend_usd"):
        if receipt.get(key) is not None:
            reported_total = float(receipt[key])
            break

    recomputed_total: float | None = None
    sessions = None
    for key in ("instances", "created_instances", "our_instances", "sessions"):
        val = receipt.get(key)
        if isinstance(val, list) and val:
            sessions = val
            break

    session_details: list[dict[str, Any]] = []
    if sessions is not None:
        running_sum = 0.0
        any_recomputed = False
        for s in sessions:
            if not isinstance(s, dict):
                continue
            sid = str(s.get("id") or s.get("instance_id") or "unknown")
            rate = s.get("hourly_rate_usd") or s.get("rate_usd_per_hr") or s.get("price_per_hour")
            start_s = s.get("start_utc") or s.get("created_at")
            end_s = s.get("end_utc") or s.get("deleted_at") or s.get("terminated_at")
            entry: dict[str, Any] = {"id": sid}
            if rate is not None and start_s and end_s:
                hours = (_parse_iso_utc(str(end_s)) - _parse_iso_utc(str(start_s))).total_seconds() / 3600.0
                if hours < 0:
                    raise ValueError(f"Negative session duration for instance {sid}")
                cost = hours * float(rate)
                running_sum += cost
                any_recomputed = True
                entry.update({"hours": round(hours, 6), "hourly_rate_usd": float(rate), "recomputed_cost_usd": round(cost, 6)})
            elif s.get("cost_usd") is not None:
                cost = float(s["cost_usd"])
                running_sum += cost
                any_recomputed = True
                entry.update({"recomputed_cost_usd": round(cost, 6)})
            session_details.append(entry)
        if any_recomputed:
            recomputed_total = round(running_sum, 6)
    elif (
        receipt.get("start_utc")
        and receipt.get("end_utc")
        and receipt.get("hourly_rate_usd") is not None
    ):
        hours = (_parse_iso_utc(str(receipt["end_utc"])) - _parse_iso_utc(str(receipt["start_utc"]))).total_seconds() / 3600.0
        if hours < 0:
            raise ValueError("Negative top-level session duration in receipt")
        recomputed_total = round(hours * float(receipt["hourly_rate_usd"]), 6)

    effective_total: float | None = None
    if reported_total is not None and recomputed_total is not None:
        effective_total = max(reported_total, recomputed_total)
    elif recomputed_total is not None:
        effective_total = recomputed_total
    elif reported_total is not None:
        effective_total = reported_total

    if effective_total is not None and (not math.isfinite(effective_total) or effective_total < 0):
        raise ValueError(f"Invalid spend value: {effective_total}")

    discrepancy_usd = (
        round(abs(reported_total - recomputed_total), 6)
        if reported_total is not None and recomputed_total is not None
        else None
    )
    return {
        "untouchable_instances": sorted(untouchable),
        "reported_total_usd": reported_total,
        "recomputed_total_usd": recomputed_total,
        "effective_total_usd": effective_total,
        "discrepancy_usd": discrepancy_usd,
        "sessions": session_details,
    }


def check_orx(
    root: Path,
    org_id: str,
    budget_cap_usd: float,
    orx_receipt_path: Path | None = None,
    orx_list_file: Path | None = None,
    extra_untouchable: set[str] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    checked_at = utc_now_iso()
    receipt_file, receipt_data, receipt_err = _load_orx_receipt(root, orx_receipt_path)
    untouchable = set(extra_untouchable or ())
    spend_info: dict[str, Any] = {
        "status": "UNVERIFIED",
        "budget_cap_usd": budget_cap_usd,
        "user_ceiling_usd": USER_CEILING_USD,
        "receipt_file": rel_posix(receipt_file, root) if receipt_file else None,
        "receipt_error": receipt_err,
        "reported_total_usd": None,
        "recomputed_total_usd": None,
        "effective_total_usd": None,
        "discrepancy_usd": None,
        "sessions": [],
        "orx_billing_subcommand": None,
    }
    if receipt_err:
        spend_info["status"] = "FAIL"
    elif receipt_data is not None:
        try:
            extracted = _extract_receipt_spend_and_untouchable(receipt_data)
            untouchable.update(extracted["untouchable_instances"])
            spend_info.update(
                {k: v for k, v in extracted.items() if k != "untouchable_instances"}
            )
            eff = extracted["effective_total_usd"]
            if eff is None:
                spend_info["status"] = "UNVERIFIED"
            elif eff > budget_cap_usd:
                spend_info["status"] = "FAIL"
                spend_info["error"] = (
                    f"Total spend ${eff:.2f} exceeds budget cap ${budget_cap_usd:.2f}"
                )
            else:
                disc = extracted["discrepancy_usd"]
                if disc is not None and disc > max(0.05, 0.01 * max(eff, 1e-9)):
                    spend_info["status"] = "FAIL"
                    spend_info["error"] = (
                        f"Receipt reported vs recomputed mismatch: ${disc:.4f}"
                    )
                else:
                    spend_info["status"] = "PASS"
        except Exception as exc:
            spend_info["status"] = "FAIL"
            spend_info["error"] = f"Receipt parse error: {type(exc).__name__}: {exc}"

    # Inspect live instance list (or offline mock file for self-testing).
    orx_version: str | None = None
    command_str: str
    exit_code: int
    stdout: str
    stderr: str

    if orx_list_file is not None:
        command_str = f"[mock-file] {orx_list_file}"
        try:
            stdout = orx_list_file.read_text(encoding="utf-8")
            stderr = ""
            exit_code = 0
        except OSError as exc:
            return {
                "status": "FAIL",
                "checked_at_utc": checked_at,
                "org_id": org_id,
                "command": command_str,
                "error": f"Failed to read --orx-list-file: {exc}",
                "spend": spend_info,
            }
    else:
        orx_bin = shutil.which("orx")
        if not orx_bin:
            return {
                "status": "FAIL",
                "checked_at_utc": checked_at,
                "org_id": org_id,
                "command": f"orx --no-telemetry instance list {org_id}",
                "error": "orx binary not found on PATH",
                "spend": spend_info,
            }
        try:
            ver_proc = subprocess.run(
                [orx_bin, "version"], capture_output=True, text=True, timeout=10, check=False
            )
            orx_version = (ver_proc.stdout or ver_proc.stderr).strip() or None
        except (OSError, subprocess.SubprocessError):
            orx_version = None

        billing_sub = _discover_billing_subcommand(orx_bin)
        spend_info["orx_billing_subcommand"] = billing_sub
        if billing_sub is None and spend_info["status"] == "UNVERIFIED":
            spend_info["note"] = (
                "No read-only billing/spend subcommand exposed by `orx --help`; "
                "provide --orx-receipt <orx_receipt.json> to verify spend <= budget cap."
            )

        cmd = [orx_bin, "--no-telemetry", "instance", "list", org_id]
        command_str = " ".join(cmd)
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30, check=False
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "status": "FAIL",
                "checked_at_utc": checked_at,
                "org_id": org_id,
                "orx_version": orx_version,
                "command": command_str,
                "error": f"ORX invocation failed: {exc}",
                "spend": spend_info,
            }

    if exit_code != 0:
        return {
            "status": "FAIL",
            "checked_at_utc": checked_at,
            "org_id": org_id,
            "orx_version": orx_version,
            "command": command_str,
            "exit_code": exit_code,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "error": f"orx instance list exited with code {exit_code}",
            "spend": spend_info,
        }

    all_listed = parse_orx_instance_list_output(stdout)
    untouchable_present = [inst for inst in all_listed if inst["id"] in untouchable]
    swarm_active = [inst for inst in all_listed if inst["id"] not in untouchable]

    instance_ok = len(swarm_active) == 0
    if not instance_ok or spend_info["status"] == "FAIL":
        overall = "FAIL"
    elif spend_info["status"] == "UNVERIFIED":
        overall = "FAIL" if strict else "WARN"
    else:
        overall = "PASS"

    return {
        "status": overall,
        "checked_at_utc": checked_at,
        "org_id": org_id,
        "orx_version": orx_version,
        "command": command_str,
        "exit_code": exit_code,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
        "active_swarm_instances": swarm_active,
        "untouchable_instances_present": untouchable_present,
        "untouchable_ids_configured": sorted(untouchable),
        "instances_status": "PASS" if instance_ok else "FAIL",
        "spend": spend_info,
    }


# ---------------------------------------------------------------------------
# Key Artifact SHA-256 Inventory (supports FINAL_AUDIT_CERTIFICATE.md)
# ---------------------------------------------------------------------------


def collect_artifact_sha256(root: Path) -> list[dict[str, Any]]:
    targets: list[Path] = []
    for rel_str in (
        "paper/main.pdf",
        "paper/main.tex",
        "paper/references.bib",
        "README.md",
        ".gitignore",
    ):
        p = root / rel_str
        if p.is_file():
            targets.append(p)

    fig_dir = root / "figures"
    if fig_dir.exists():
        for p in sorted(fig_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pdf", ".eps", ".svg", ".png"}:
                targets.append(p)

    lean_dir = root / "lean"
    if lean_dir.exists():
        for dirpath, dirnames, filenames in os.walk(lean_dir, topdown=True):
            cur = Path(dirpath)
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d not in {LAKE_DIR_NAME, GIT_DIR_NAME, KERNELS_SUBDIR_NAME}
            ]
            for fname in sorted(filenames):
                if fname.endswith(".lean"):
                    targets.append(cur / fname)

    raw_dir = root / "experiments" / "raw"
    if raw_dir.exists():
        for p in sorted(raw_dir.rglob("*.json")):
            if p.is_file():
                targets.append(p)

    # Deduplicate preserving order.
    seen: set[Path] = set()
    inventory: list[dict[str, Any]] = []
    for p in targets:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        inventory.append(
            {
                "path": rel_posix(p, root),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )
    return inventory


# ---------------------------------------------------------------------------
# Strict paper-artifact completeness hint & report assembly
# ---------------------------------------------------------------------------


def run_audit(
    root: Path,
    check_orx_flag: bool = False,
    orx_project: str = DEFAULT_ORX_ORG,
    budget_cap: float = DEFAULT_BUDGET_CAP_USD,
    orx_receipt: Path | None = None,
    orx_list_file: Path | None = None,
    extra_untouchable: set[str] | None = None,
    include_kernel_dir: bool = False,
    strict: bool = False,
    out_json: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    checks: dict[str, Any] = {
        "top_level_structure": check_top_level(root),
        "junk_and_temp_files": check_junk_files(root, exclude_out_json=out_json),
        "python_ast_and_hygiene": check_python_files(root, strict=strict),
        "lean_anticheat_scan": check_lean_files(
            root, include_kernel_dir=include_kernel_dir, strict=strict
        ),
        "readme_links": check_readme_links(root),
        "experiments_raw_json": check_raw_jsons(root, strict=strict),
    }
    if check_orx_flag:
        checks["orx_live_and_budget"] = check_orx(
            root=root,
            org_id=orx_project,
            budget_cap_usd=budget_cap,
            orx_receipt_path=orx_receipt,
            orx_list_file=orx_list_file,
            extra_untouchable=extra_untouchable,
            strict=strict,
        )

    statuses = [c["status"] for c in checks.values()]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    return {
        "schema_version": "1.0",
        "generated_at_utc": utc_now_iso(),
        "root": str(root),
        "strict_mode": strict,
        "overall_status": overall,
        "checks": checks,
        "artifact_sha256_manifest": collect_artifact_sha256(root),
    }


def format_terminal_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        f"=== Repository Hygiene & Reproducibility Audit ===",
        f"Root:    {report['root']}",
        f"Time:    {report['generated_at_utc']}",
        f"Strict:  {report['strict_mode']}",
        f"Overall: {report['overall_status']}",
        "",
    ]
    checks = report["checks"]
    for name, data in checks.items():
        lines.append(f"[{data['status']:4s}] {name}")
        if name == "top_level_structure":
            for k in (
                "missing_required_dirs",
                "wrong_type_dirs",
                "missing_required_files",
                "wrong_type_files",
                "unexpected_root_entries",
            ):
                if data[k]:
                    lines.append(f"       {k}: {data[k]}")
        elif name == "junk_and_temp_files":
            for k in (
                "junk_dirs",
                "latex_build_junk",
                "temp_and_os_junk",
                "empty_files",
                "env_secret_files",
            ):
                if data[k]:
                    lines.append(f"       {k} ({len(data[k])}): {data[k][:10]}")
            if data["harmless_arxiv_bbl"]:
                lines.append(
                    f"       harmless_arxiv_bbl (INFO, {len(data['harmless_arxiv_bbl'])}): "
                    f"{data['harmless_arxiv_bbl'][:5]}"
                )
            if data["skipped_virtualenvs"]:
                lines.append(
                    f"       skipped_virtualenvs (INFO): {data['skipped_virtualenvs']}"
                )
            lines.append(
                f"       exempt empty (.gitkeep/__init__.py): {data['exempt_empty_files_count']}; "
                f"skipped archive/.git: {data['skipped_archive_or_git_dirs']}; "
                f"skipped .lake: {data['skipped_lake_dirs']}"
            )
        elif name == "python_ast_and_hygiene":
            lines.append(f"       files_scanned: {data['files_scanned']}")
            for k in (
                "syntax_failures",
                "secret_findings",
                "archive_imports",
                "archive_path_refs_fail",
                "stale_tmp_paths_fail",
                "syntax_warnings",
            ):
                if data[k]:
                    lines.append(f"       {k} ({len(data[k])}): {data[k][:5]}")
            if data["stale_tmp_paths_warn_or_info"]:
                lines.append(
                    f"       stale_tmp_paths_warn_or_info ({len(data['stale_tmp_paths_warn_or_info'])})"
                )
        elif name == "lean_anticheat_scan":
            lines.append(
                f"       project_lean_files: {data['project_lean_files_scanned']}; "
                f"lean/kernels_files: {data['kernel_dir_lean_files_scanned']}"
            )
            if data["project_forbidden_hits"]:
                lines.append(
                    f"       project_forbidden_hits ({len(data['project_forbidden_hits'])}): "
                    f"{data['project_forbidden_hits'][:8]}"
                )
            if data["project_advisory_hits"]:
                lines.append(
                    f"       project_advisory_hits ({len(data['project_advisory_hits'])})"
                )
            if data["kernel_dir_hits_informational"]:
                lines.append(
                    f"       kernel_dir_hits_informational ({len(data['kernel_dir_hits_informational'])}) [separate]"
                )
        elif name == "readme_links":
            lines.append(
                f"       links: {data.get('checked_links_count', 0)}, "
                f"backtick_paths: {data.get('checked_backtick_paths_count', 0)}"
            )
            if data.get("broken_links"):
                lines.append(f"       broken_links: {data['broken_links']}")
            if data.get("broken_backtick_paths"):
                lines.append(f"       broken_backtick_paths: {data['broken_backtick_paths']}")
        elif name == "experiments_raw_json":
            lines.append(
                f"       json_files_checked: {data['json_files_checked']}, "
                f"invalid: {len(data['invalid_files'])}"
            )
            if data["invalid_files"]:
                lines.append(f"       invalid_files: {data['invalid_files'][:5]}")
        elif name == "orx_live_and_budget":
            lines.append(f"       command: {data.get('command')}")
            lines.append(
                f"       instances_status: {data.get('instances_status', 'FAIL')}, "
                f"active_swarm: {len(data.get('active_swarm_instances', []))}, "
                f"untouchable_present: {len(data.get('untouchable_instances_present', []))}"
            )
            sp = data.get("spend", {})
            lines.append(
                f"       spend_status: {sp.get('status')}, "
                f"effective_usd: {sp.get('effective_total_usd')}, "
                f"cap_usd: {sp.get('budget_cap_usd')}, "
                f"orx_billing_cmd: {sp.get('orx_billing_subcommand')}"
            )
            if data.get("error"):
                lines.append(f"       error: {data['error']}")
            if sp.get("error"):
                lines.append(f"       spend_error: {sp['error']}")
            if sp.get("note"):
                lines.append(f"       note: {sp['note']}")
    lines.append(f"\nSHA-256 manifest entries: {len(report['artifact_sha256_manifest'])}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated repository hygiene, AST, Lean anti-cheat, README, JSON & ORX auditor."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Repository root directory (e.g., /Users/gavin/Desktop/deducing)",
    )
    parser.add_argument(
        "--check-orx",
        action="store_true",
        help="Run strictly read-only ORX live instance list & spend verification.",
    )
    parser.add_argument(
        "--orx-project",
        "--orx-org",
        dest="orx_project",
        default=DEFAULT_ORX_ORG,
        help="ORX organization ID for `orx instance list <ORG_ID>` (default: %(default)s).",
    )
    parser.add_argument(
        "--budget-cap",
        type=float,
        default=DEFAULT_BUDGET_CAP_USD,
        help="Hard spend cap in USD (default: %(default)s; user ceiling $150).",
    )
    parser.add_argument(
        "--orx-receipt",
        type=Path,
        default=None,
        help="Optional path to orx_receipt.json for wall-clock spend reconciliation.",
    )
    parser.add_argument(
        "--orx-list-file",
        type=Path,
        default=None,
        help="Offline mock output file for `orx instance list` (testing only).",
    )
    parser.add_argument(
        "--orx-untouchable-ids",
        default="",
        help="Comma-separated pre-existing instance IDs not created by this swarm.",
    )
    parser.add_argument(
        "--include-kernel-dir",
        action="store_true",
        help="Treat lean/kernels/ files as project proof files during anti-cheat scan.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Round 2 sign-off mode: fail on empty draft artifacts, SyntaxWarnings, or unverified ORX spend.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for structured JSON audit report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"ERROR: --root directory does not exist: {args.root}", file=sys.stderr)
        return 2

    extra_untouchable = {
        tok.strip() for tok in args.orx_untouchable_ids.split(",") if tok.strip()
    }
    report = run_audit(
        root=args.root,
        check_orx_flag=args.check_orx,
        orx_project=args.orx_project,
        budget_cap=args.budget_cap,
        orx_receipt=args.orx_receipt,
        orx_list_file=args.orx_list_file,
        extra_untouchable=extra_untouchable,
        include_kernel_dir=args.include_kernel_dir,
        strict=args.strict,
        out_json=args.out_json,
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_terminal_report(report))
    return 0 if report["overall_status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
