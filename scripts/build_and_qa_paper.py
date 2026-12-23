#!/usr/bin/env python3
"""Automated LaTeX compilation, strict log linting, PDF forensics, and page rendering.

Pure Python 3 standard library implementation (zero external pip dependencies).
Uses system tools:
  - Compiler: tectonic (preferred) or pdflatex + bibtex fallback
  - Poppler: pdfinfo, pdffonts, pdftotext, pdftoppm
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


HOMEBREW_BIN_CANDIDATES = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/Library/TeX/texbin",
)

OVERFULL_HBOX_RE = re.compile(
    r"Overfull \\hbox \(([0-9]+(?:\.[0-9]+)?)pt too wide\)\s*(.*)"
)
OVERFULL_VBOX_RE = re.compile(
    r"Overfull \\vbox \(([0-9]+(?:\.[0-9]+)?)pt too high\)\s*(.*)"
)
UNDERFULL_HBOX_RE = re.compile(
    r"Underfull \\hbox \(badness (\d+)\)\s*(.*)"
)
UNDERFULL_VBOX_RE = re.compile(
    r"Underfull \\vbox \(badness (\d+)\)\s*(.*)"
)
LINE_RANGE_RE = re.compile(r"at lines?\s+(\d+)(?:--(\d+))?")

UNDEF_REF_RE = re.compile(
    r"LaTeX Warning:\s+Reference\s+[`']([^'`]+)[`']\s+on page\s+(\S+)\s+undefined"
    r"(?:\s+on input line\s+(\d+))?",
    re.IGNORECASE,
)
UNDEF_REF_SUMMARY_RE = re.compile(
    r"LaTeX Warning:\s+There were undefined references\.",
    re.IGNORECASE,
)
UNDEF_CITE_RE = re.compile(
    r"(?:LaTeX|Package\s+(?:natbib|biblatex|cite))\s+Warning:\s+"
    r"Citation\s+[`']([^'`]+)[`']\s+on page\s+(\S+)\s+undefined"
    r"(?:\s+on input line\s+(\d+))?",
    re.IGNORECASE,
)
UNDEF_CITE_SUMMARY_RE = re.compile(
    r"(?:LaTeX|Package\s+(?:natbib|biblatex))\s+Warning:\s+"
    r"There were undefined citations\.",
    re.IGNORECASE,
)
BIBTEX_MISSING_RE = re.compile(
    r'Warning--I didn\'t find a database entry for "([^"]+)"'
)
MULT_LABEL_RE = re.compile(
    r"LaTeX Warning:\s+Label\s+[`']([^'`]+)[`']\s+multiply defined\.",
    re.IGNORECASE,
)
RERUN_RE = re.compile(
    r"(?:LaTeX|Package\s+\S+)\s+Warning:\s+.*\bRerun\b.*",
    re.IGNORECASE,
)
MISSING_CHAR_RE = re.compile(r"Missing character:\s+There is no .*")

MISSING_GRAPHICS_PATTERNS = (
    re.compile(r"! LaTeX Error:\s+File\s+[`']([^'`]+)[`']\s+not found\.", re.IGNORECASE),
    re.compile(
        r"LaTeX Warning:\s+File\s+[`']([^'`]+)[`']\s+not found"
        r"(?:\s+on input line\s+(\d+))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"Package\s+\S+\s+Warning:\s+File\s+[`']([^'`]+)[`']\s+not found",
        re.IGNORECASE,
    ),
    re.compile(
        r"Unable to load picture or PDF file\s+[`']([^'`]+)[`']",
        re.IGNORECASE,
    ),
    re.compile(
        r"Cannot determine size of graphic in\s+(\S+)",
        re.IGNORECASE,
    ),
)

FILE_LINE_ERROR_RE = re.compile(
    r"^([^\s:]+\.(?:tex|sty|cls|bib|bbl|aux|def)):(\d+):\s+(.+)$"
)
TECTONIC_ERROR_RE = re.compile(r"^error:\s+(.+)$", re.IGNORECASE)
TECTONIC_WARNING_RE = re.compile(r"^warning:\s+(.+)$", re.IGNORECASE)
LATEX_WARNING_RE = re.compile(r"^(?:LaTeX|Package\s+\S+|Class\s+\S+)\s+Warning:\s+.*")

TEX_INPUT_FILE_RE = re.compile(
    r"\(((?:\./|/|[A-Za-z0-9_.-]+/)[A-Za-z0-9_./-]+\.(?:tex|sty|cls|bbl))"
)

# Stray unresolved reference / citation markers in extracted PDF text
STRAY_MARKER_PATTERNS = (
    ("missing_cite", re.compile(r"\[\s*\?\s*\]")),
    ("missing_cite_list", re.compile(r"\[[^\]]*(?:,\s*\?|\?\s*,)[^\]]*\]")),
    ("missing_ref", re.compile(r"\?\?")),
)


def find_tool(name: str) -> str | None:
    """Locate a binary preferring /opt/homebrew/bin for Poppler tools, then PATH."""
    for directory in HOMEBREW_BIN_CANDIDATES:
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def get_tool_version(path: str | None, args: tuple[str, ...] = ("-v",)) -> str | None:
    if not path:
        return None
    try:
        proc = subprocess.run(
            [path, *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            check=False,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if not combined:
            return None
        return combined.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        return None


def inspect_local_tools() -> dict[str, dict[str, str | None]]:
    specs = {
        "tectonic": ("--version",),
        "pdflatex": ("--version",),
        "bibtex": ("--version",),
        "pdftoppm": ("-v",),
        "pdfinfo": ("-v",),
        "pdffonts": ("-v",),
        "pdftotext": ("-v",),
        "gs": ("--version",),
    }
    info: dict[str, dict[str, str | None]] = {}
    for name, flag in specs.items():
        path = find_tool(name)
        info[name] = {
            "path": path,
            "version": get_tool_version(path, flag),
        }
    return info


def unwrap_tex_log_lines(text: str) -> list[str]:
    """Rejoin TeX 79-column hard-wrapped lines for reliable multi-line matching.

    Conservative heuristic: only join when a line is 78-79 chars, does not look
    like a fresh diagnostic header, and the continuation line is not blank and
    does not start a fresh error/warning/box record.
    """
    raw_lines = text.splitlines()
    out: list[str] = []
    fresh_start = (
        "! ",
        "Overfull ",
        "Underfull ",
        "LaTeX Warning:",
        "Package ",
        "Class ",
        "Warning--",
        "Missing character:",
        "error:",
        "warning:",
        "note:",
    )
    i = 0
    while i < len(raw_lines):
        buf = raw_lines[i]
        while (
            len(buf) in (78, 79)
            and i + 1 < len(raw_lines)
            and raw_lines[i + 1].strip() != ""
            and not raw_lines[i + 1].startswith(fresh_start)
            and not FILE_LINE_ERROR_RE.match(raw_lines[i + 1])
            and (
                buf.startswith(("LaTeX Warning:", "Package ", "Class ", "! LaTeX Error:"))
                or (buf.count("`") > buf.count("'") and "'" in raw_lines[i + 1])
                or (buf.count("'") % 2 == 1 and "'" in raw_lines[i + 1])
            )
        ):
            # Only unwrap continuation chunk of moderate length
            next_line = raw_lines[i + 1]
            buf = buf + next_line
            i += 1
            if next_line.endswith(".") or len(next_line) < 78:
                break
        out.append(buf)
        i += 1
    return out


def _extract_line_numbers(context: str) -> tuple[int | None, int | None]:
    m = LINE_RANGE_RE.search(context)
    if not m:
        return None, None
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else start
    return start, end


def _update_tex_file_stack(line: str, stack: list[str]) -> None:
    """Best-effort tracking of active .tex/.sty/.cls file from TeX log parens."""
    idx = 0
    n = len(line)
    while idx < n:
        ch = line[idx]
        if ch == "(":
            m = TEX_INPUT_FILE_RE.match(line, idx)
            if m:
                stack.append(m.group(1))
                idx = m.end()
                continue
            stack.append("")
        elif ch == ")" and stack:
            stack.pop()
        idx += 1


def _current_file(stack: list[str]) -> str | None:
    for item in reversed(stack):
        if item:
            return item
    return None


def _dedupe_strs(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def parse_latex_log(
    log_text: str,
    console_text: str = "",
    max_overfull_pt: float = 2.0,
) -> dict[str, Any]:
    """Parse TeX .log output plus compiler console output for strict QA checks."""
    log_lines = unwrap_tex_log_lines(log_text)
    console_lines = unwrap_tex_log_lines(console_text) if console_text else []

    errors: list[str] = []
    undefined_refs: list[dict[str, Any]] = []
    undefined_cites: list[dict[str, Any]] = []
    missing_graphics: list[dict[str, Any]] = []
    multiply_defined_labels: list[str] = []
    missing_characters: list[str] = []
    overfull_hboxes: list[dict[str, Any]] = []
    overfull_vboxes: list[dict[str, Any]] = []
    underfull_hboxes: list[dict[str, Any]] = []
    underfull_vboxes: list[dict[str, Any]] = []
    rerun_warnings: list[str] = []
    warnings: list[str] = []

    seen_ref_keys: set[tuple[str | None, str | None, int | None]] = set()
    seen_cite_keys: set[tuple[str | None, str | None, int | None]] = set()
    seen_gfx_keys: set[tuple[str, int | None]] = set()
    seen_box_keys: set[tuple[str, str]] = set()

    def scan_lines(lines: list[str], source: str, final_log_present: bool = False) -> None:
        file_stack: list[str] = []
        # When the final-pass .log file exists, compiler console output from
        # `tectonic --print` / multi-pass `pdflatex` includes intermediate Pass 1
        # warnings (undefined refs/cites, boxes, rerun notices) that are resolved
        # by later passes. Only extract compiler/BibTeX-level diagnostics from
        # console output in that case.
        console_only_meta = source == "console" and final_log_present
        for idx, line in enumerate(lines):
            stripped = line.strip()
            active_file = _current_file(file_stack) if source == "log" else None

            if not stripped:
                continue

            # Fatal TeX errors
            if not console_only_meta and line.startswith("! "):
                detail = stripped
                # Attach immediate l.<num> context if present
                for look_ahead in lines[idx + 1 : idx + 4]:
                    ls = look_ahead.strip()
                    if ls.startswith("l."):
                        detail = f"{detail} [{ls}]"
                        break
                    if ls.startswith("! "):
                        break
                if active_file:
                    errors.append(f"{active_file}: {detail}")
                else:
                    errors.append(detail)
            else:
                if not console_only_meta:
                    m_fl = FILE_LINE_ERROR_RE.match(stripped)
                    if m_fl:
                        # Exclude plain warning lines that might resemble file:line
                        if "Warning:" not in m_fl.group(3):
                            errors.append(stripped)
                m_tec_err = TECTONIC_ERROR_RE.match(stripped)
                if m_tec_err:
                    errors.append(stripped)

            if console_only_meta:
                m_bib = BIBTEX_MISSING_RE.search(line)
                if m_bib:
                    cite_key = m_bib.group(1)
                    key = (cite_key, "bibtex", None)
                    if key not in seen_cite_keys:
                        seen_cite_keys.add(key)
                        undefined_cites.append(
                            {
                                "cite_key": cite_key,
                                "page": "bibtex",
                                "line": None,
                                "file": None,
                                "raw": stripped,
                            }
                        )
                if TECTONIC_WARNING_RE.match(stripped):
                    warnings.append(stripped)
                continue

            # Missing / unresolved graphics
            for gfx_re in MISSING_GRAPHICS_PATTERNS:
                mg = gfx_re.search(line)
                if mg:
                    gfx_name = mg.group(1)
                    gfx_line = (
                        int(mg.group(2))
                        if mg.lastindex and mg.lastindex >= 2 and mg.group(2)
                        else None
                    )
                    key = (gfx_name, gfx_line)
                    if key not in seen_gfx_keys:
                        seen_gfx_keys.add(key)
                        missing_graphics.append(
                            {
                                "graphic": gfx_name,
                                "line": gfx_line,
                                "file": active_file,
                                "raw": stripped,
                            }
                        )
                    break

            # Undefined references
            m_ref = UNDEF_REF_RE.search(line)
            if m_ref:
                ref_name = m_ref.group(1)
                page = m_ref.group(2)
                ln = int(m_ref.group(3)) if m_ref.group(3) else None
                key = (ref_name, page, ln)
                if key not in seen_ref_keys:
                    seen_ref_keys.add(key)
                    undefined_refs.append(
                        {
                            "label": ref_name,
                            "page": page,
                            "line": ln,
                            "file": active_file,
                            "raw": stripped,
                        }
                    )
            elif UNDEF_REF_SUMMARY_RE.search(line):
                key = ("<summary>", None, None)
                if key not in seen_ref_keys:
                    seen_ref_keys.add(key)
                    undefined_refs.append(
                        {
                            "label": None,
                            "page": None,
                            "line": None,
                            "file": active_file,
                            "raw": stripped,
                        }
                    )

            # Undefined citations
            m_cite = UNDEF_CITE_RE.search(line)
            if m_cite:
                cite_key = m_cite.group(1)
                page = m_cite.group(2)
                ln = int(m_cite.group(3)) if m_cite.group(3) else None
                key = (cite_key, page, ln)
                if key not in seen_cite_keys:
                    seen_cite_keys.add(key)
                    undefined_cites.append(
                        {
                            "cite_key": cite_key,
                            "page": page,
                            "line": ln,
                            "file": active_file,
                            "raw": stripped,
                        }
                    )
            elif UNDEF_CITE_SUMMARY_RE.search(line):
                key = ("<summary>", None, None)
                if key not in seen_cite_keys:
                    seen_cite_keys.add(key)
                    undefined_cites.append(
                        {
                            "cite_key": None,
                            "page": None,
                            "line": None,
                            "file": active_file,
                            "raw": stripped,
                        }
                    )
            else:
                m_bib = BIBTEX_MISSING_RE.search(line)
                if m_bib:
                    cite_key = m_bib.group(1)
                    key = (cite_key, "bibtex", None)
                    if key not in seen_cite_keys:
                        seen_cite_keys.add(key)
                        undefined_cites.append(
                            {
                                "cite_key": cite_key,
                                "page": "bibtex",
                                "line": None,
                                "file": active_file,
                                "raw": stripped,
                            }
                        )

            # Multiply-defined labels & reruns & missing chars
            m_mult = MULT_LABEL_RE.search(line)
            if m_mult:
                multiply_defined_labels.append(m_mult.group(1))
            if RERUN_RE.search(line):
                rerun_warnings.append(stripped)
            if MISSING_CHAR_RE.search(line):
                missing_characters.append(stripped)

            # Overfull / Underfull boxes
            m_oh = OVERFULL_HBOX_RE.search(line)
            if m_oh:
                bkey = ("oh", stripped)
                if bkey not in seen_box_keys:
                    seen_box_keys.add(bkey)
                    pts = float(m_oh.group(1))
                    ctx = m_oh.group(2).strip()
                    l_start, l_end = _extract_line_numbers(ctx)
                    overfull_hboxes.append(
                        {
                            "pt": pts,
                            "line_start": l_start,
                            "line_end": l_end,
                            "file": active_file,
                            "context": ctx,
                            "exceeds_limit": pts > max_overfull_pt,
                            "raw": stripped,
                        }
                    )
            m_ov = OVERFULL_VBOX_RE.search(line)
            if m_ov:
                bkey = ("ov", stripped)
                if bkey not in seen_box_keys:
                    seen_box_keys.add(bkey)
                    pts = float(m_ov.group(1))
                    ctx = m_ov.group(2).strip()
                    l_start, l_end = _extract_line_numbers(ctx)
                    overfull_vboxes.append(
                        {
                            "pt": pts,
                            "line_start": l_start,
                            "line_end": l_end,
                            "file": active_file,
                            "context": ctx,
                            "raw": stripped,
                        }
                    )
            m_uh = UNDERFULL_HBOX_RE.search(line)
            if m_uh:
                bkey = ("uh", stripped)
                if bkey not in seen_box_keys:
                    seen_box_keys.add(bkey)
                    badness = int(m_uh.group(1))
                    ctx = m_uh.group(2).strip()
                    l_start, l_end = _extract_line_numbers(ctx)
                    underfull_hboxes.append(
                        {
                            "badness": badness,
                            "line_start": l_start,
                            "line_end": l_end,
                            "file": active_file,
                            "context": ctx,
                            "raw": stripped,
                        }
                    )
            m_uv = UNDERFULL_VBOX_RE.search(line)
            if m_uv:
                bkey = ("uv", stripped)
                if bkey not in seen_box_keys:
                    seen_box_keys.add(bkey)
                    badness = int(m_uv.group(1))
                    ctx = m_uv.group(2).strip()
                    l_start, l_end = _extract_line_numbers(ctx)
                    underfull_vboxes.append(
                        {
                            "badness": badness,
                            "line_start": l_start,
                            "line_end": l_end,
                            "file": active_file,
                            "context": ctx,
                            "raw": stripped,
                        }
                    )

            # General warnings
            if LATEX_WARNING_RE.match(stripped) or TECTONIC_WARNING_RE.match(stripped):
                warnings.append(stripped)

            if source == "log":
                _update_tex_file_stack(line, file_stack)

    has_final_log = bool(log_text.strip())
    scan_lines(log_lines, "log", final_log_present=False)
    if console_lines:
        scan_lines(console_lines, "console", final_log_present=has_final_log)

    # Deduplicate errors where active_file prefix differs vs console line
    deduped_errors: list[str] = []
    seen_err_norm: set[str] = set()
    for err in errors:
        norm = err
        if ": ! " in err:
            norm = err.split(": ! ", 1)[1]
            norm = "! " + norm
        norm = norm.strip()
        if norm not in seen_err_norm:
            seen_err_norm.add(norm)
            deduped_errors.append(err.strip())

    # If specific undefined refs/cites exist, keep both specific and summary cleanly
    return {
        "errors": deduped_errors,
        "undefined_refs": undefined_refs,
        "undefined_cites": undefined_cites,
        "missing_graphics": missing_graphics,
        "multiply_defined_labels": _dedupe_strs(multiply_defined_labels),
        "missing_characters": _dedupe_strs(missing_characters),
        "overfull_hboxes": overfull_hboxes,
        "overfull_hboxes_exceeding": [b for b in overfull_hboxes if b["exceeds_limit"]],
        "overfull_vboxes": overfull_vboxes,
        "underfull_hboxes": underfull_hboxes,
        "underfull_vboxes": underfull_vboxes,
        "rerun_warnings": _dedupe_strs(rerun_warnings),
        "warnings": _dedupe_strs(warnings),
    }


def parse_pdfinfo(output: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()

    page_count = 0
    if "Pages" in meta:
        try:
            page_count = int(meta["Pages"])
        except ValueError:
            page_count = 0

    return {
        "page_count": page_count,
        "page_size": meta.get("Page size"),
        "pdf_version": meta.get("PDF version"),
        "title": meta.get("Title"),
        "author": meta.get("Author"),
        "creator": meta.get("Creator"),
        "producer": meta.get("Producer"),
        "encrypted": meta.get("Encrypted"),
        "raw_fields": meta,
    }


def parse_pdffonts(output: str) -> dict[str, Any]:
    """Parse `pdffonts` tabular output robustly even when font names overflow columns.

    Poppler prints a single space (rather than truncating) when a font name is
    wider than the dashed header span, shifting subsequent columns right on that
    row. Anchoring the trailing fields from the right handles every row cleanly.
    """
    lines = [ln for ln in output.splitlines() if ln.strip()]
    if len(lines) < 2:
        return {
            "fonts": [],
            "unembedded_fonts": [],
            "type3_fonts": [],
            "unembedded_type3_fonts": [],
        }

    sep_idx: int | None = None
    for idx, ln in enumerate(lines):
        if re.fullmatch(r"[- ]+", ln.strip()) and "---" in ln:
            sep_idx = idx
            break

    data_lines = lines[sep_idx + 1 :] if sep_idx is not None else lines
    row_re = re.compile(
        r"^(.*?)\s+"
        r"(Type 1C?|Type 3|CID Type 0C?|CID TrueType|TrueType|MMType1|Unknown)\s+"
        r"(\S+)\s+"
        r"(yes|no)\s+(yes|no)\s+(yes|no|\[none\])\s+"
        r"(\d+\s+\d+)\s*$"
    )
    fonts: list[dict[str, Any]] = []
    for raw in data_lines:
        m = row_re.match(raw)
        if m:
            ftype = m.group(2).strip()
            fonts.append(
                {
                    "name": m.group(1).strip(),
                    "type": ftype,
                    "encoding": m.group(3).strip(),
                    "embedded": m.group(4) == "yes",
                    "subset": m.group(5) == "yes",
                    "unicode": m.group(6),
                    "object_id": " ".join(m.group(7).split()),
                    "is_type3": "type 3" in ftype.lower(),
                }
            )

    unembedded = [f for f in fonts if not f["embedded"]]
    type3 = [f for f in fonts if f["is_type3"]]
    unembedded_type3 = [f for f in type3 if not f["embedded"]]
    return {
        "fonts": fonts,
        "unembedded_fonts": unembedded,
        "type3_fonts": type3,
        "unembedded_type3_fonts": unembedded_type3,
    }


def scan_pdf_text_for_stray_markers(text: str) -> list[dict[str, Any]]:
    """Scan `pdftotext` output (pages delimited by \\f) for [?] or ?? markers."""
    findings: list[dict[str, Any]] = []
    pages = text.split("\x0c")
    for page_idx, page_text in enumerate(pages, start=1):
        if not page_text:
            continue
        for kind, pattern in STRAY_MARKER_PATTERNS:
            for m in pattern.finditer(page_text):
                start = max(0, m.start() - 35)
                end = min(len(page_text), m.end() + 35)
                snippet = " ".join(page_text[start:end].split())
                findings.append(
                    {
                        "page": page_idx,
                        "kind": kind,
                        "marker": m.group(0),
                        "context": snippet,
                    }
                )
    return findings


def _natural_page_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)(?=\.png$)", path.name)
    return (int(m.group(1)) if m else 0, path.name)


def render_pdf_pages(
    pdf_path: Path,
    qa_dir: Path,
    dpi: int,
    pdftoppm_path: str,
) -> list[str]:
    qa_dir.mkdir(parents=True, exist_ok=True)
    # Remove previous page PNG renders
    for old_png in qa_dir.glob("page*.png"):
        old_png.unlink()

    prefix = qa_dir / "page"
    proc = subprocess.run(
        [pdftoppm_path, "-png", "-r", str(dpi), str(pdf_path), str(prefix)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pdftoppm failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    pngs = sorted(qa_dir.glob("page*.png"), key=_natural_page_key)
    return [str(p.resolve()) for p in pngs]


def select_compiler(
    requested: str, tools: dict[str, dict[str, str | None]]
) -> tuple[str | None, str | None]:
    tec = tools["tectonic"]["path"]
    pdf = tools["pdflatex"]["path"]
    if requested == "tectonic":
        return ("tectonic", tec) if tec else (None, None)
    if requested == "pdflatex":
        return ("pdflatex", pdf) if pdf else (None, None)
    # auto
    if tec:
        return "tectonic", tec
    if pdf:
        return "pdflatex", pdf
    return None, None


def compile_paper(
    tex_path: Path,
    compiler: str,
    compiler_path: str,
    bibtex_path: str | None,
) -> dict[str, Any]:
    """Compile tex_path in its parent directory and return logs/returncode."""
    work_dir = tex_path.parent
    tex_name = tex_path.name
    stem = tex_path.stem
    log_path = work_dir / f"{stem}.log"
    aux_path = work_dir / f"{stem}.aux"
    pdf_path = work_dir / f"{stem}.pdf"

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    used_compiler = compiler
    rc = 0
    start_ns = time.time_ns()

    if compiler == "tectonic":
        cmd = [compiler_path, "--keep-logs", "--print", tex_name]
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        rc = proc.returncode
        stdout_parts.append(proc.stdout)
        stderr_parts.append(proc.stderr)
    elif compiler == "pdflatex":
        base_cmd = [
            compiler_path,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            tex_name,
        ]
        # Pass 1
        p1 = subprocess.run(
            base_cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        rc = p1.returncode
        stdout_parts.append(p1.stdout)
        stderr_parts.append(p1.stderr)

        # BibTeX pass if bibliography is used and bibtex is present
        needs_bibtex = False
        if aux_path.is_file():
            aux_text = aux_path.read_text(encoding="utf-8", errors="replace")
            if "\\bibdata" in aux_text or "\\citation" in aux_text:
                needs_bibtex = True
        if rc == 0 and needs_bibtex and bibtex_path:
            used_compiler = "pdflatex+bibtex"
            pb = subprocess.run(
                [bibtex_path, stem],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            stdout_parts.append(pb.stdout)
            stderr_parts.append(pb.stderr)
            if pb.returncode != 0:
                rc = pb.returncode

        # Passes 2 and 3 to converge refs/cites/ToC
        if rc == 0:
            p2 = subprocess.run(
                base_cmd,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            rc = p2.returncode
            stdout_parts.append(p2.stdout)
            stderr_parts.append(p2.stderr)
        if rc == 0:
            p3 = subprocess.run(
                base_cmd,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            rc = p3.returncode
            stdout_parts.append(p3.stdout)
            stderr_parts.append(p3.stderr)
    else:
        raise ValueError(f"Unsupported compiler: {compiler}")

    log_text = ""
    if log_path.is_file():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")

    pdf_exists = pdf_path.is_file()
    pdf_fresh = (
        pdf_exists and pdf_path.stat().st_mtime_ns >= start_ns - 2_000_000_000
    )

    return {
        "compiler": used_compiler,
        "returncode": rc,
        "stdout": "\n".join(stdout_parts),
        "stderr": "\n".join(stderr_parts),
        "log_path": str(log_path.resolve()) if log_path.is_file() else None,
        "log_text": log_text,
        "pdf_path": str(pdf_path.resolve()),
        "pdf_exists": pdf_exists,
        "pdf_fresh": pdf_fresh,
    }


def write_report(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def print_summary(report: dict[str, Any]) -> None:
    status = "PASS" if report["pass"] else "FAIL"
    print(f"=== Paper Build & QA: {status} ===")
    print(f"  tex:       {report['tex_path']}")
    print(f"  pdf:       {report['pdf_path']}")
    print(f"  compiler:  {report['compiler']} (rc={report['compile_returncode']})")
    print(
        f"  pages:     {report['page_count']} | size: {report['page_size']} "
        f"| PDF {report['pdf_version']} | {report['pdf_bytes']} bytes"
    )
    print(
        f"  log QA:    errors={len(report['errors'])}, "
        f"undef_refs={len(report['undefined_refs'])}, "
        f"undef_cites={len(report['undefined_cites'])}, "
        f"missing_gfx={len(report['missing_graphics'])}, "
        f"mult_labels={len(report['multiply_defined_labels'])}, "
        f"missing_chars={len(report['missing_characters'])}"
    )
    print(
        f"  boxes:     overfull_hbox={len(report['overfull_hboxes'])} "
        f"(>{report['max_overfull_pt']}pt: {len(report['overfull_hboxes_exceeding'])}), "
        f"overfull_vbox={len(report['overfull_vboxes'])}, "
        f"underfull_hbox={len(report['underfull_hboxes'])}, "
        f"underfull_vbox={len(report['underfull_vboxes'])}"
    )
    print(
        f"  fonts/txt: total={len(report['fonts'])}, "
        f"unembedded={len(report['unembedded_fonts'])}, "
        f"type3={len(report['type3_fonts'])}, "
        f"stray_qmarks={len(report['stray_qmarks'])}"
    )
    print(f"  rendered:  {len(report['page_pngs'])} PNGs @ {report['dpi']} DPI -> {report['qa_dir']}")

    if report["overfull_hboxes"]:
        print("  -- Overfull \\hbox details --")
        for b in report["overfull_hboxes"]:
            flag = " [EXCEEDS]" if b["exceeds_limit"] else ""
            loc = f"L{b['line_start']}" if b["line_start"] is not None else "L?"
            if b["line_end"] is not None and b["line_end"] != b["line_start"]:
                loc = f"L{b['line_start']}-{b['line_end']}"
            fprefix = f"{b['file']}:" if b["file"] else ""
            print(f"     {fprefix}{loc}: +{b['pt']:.2f}pt{flag} ({b['context']})")

    if report["underfull_hboxes"]:
        print(f"  -- Underfull \\hbox ({len(report['underfull_hboxes'])}) --")
        for b in report["underfull_hboxes"][:10]:
            loc = f"L{b['line_start']}" if b["line_start"] is not None else "L?"
            if b["line_end"] is not None and b["line_end"] != b["line_start"]:
                loc = f"L{b['line_start']}-{b['line_end']}"
            fprefix = f"{b['file']}:" if b["file"] else ""
            print(f"     {fprefix}{loc}: badness={b['badness']} ({b['context']})")
        if len(report["underfull_hboxes"]) > 10:
            print(f"     ... and {len(report['underfull_hboxes']) - 10} more in JSON report")

    if report["overfull_vboxes"]:
        print(f"  -- Overfull \\vbox ({len(report['overfull_vboxes'])}) --")
        for b in report["overfull_vboxes"][:10]:
            loc = f"L{b['line_start']}" if b["line_start"] is not None else "L?"
            print(f"     {loc}: +{b['pt']:.2f}pt ({b['context']})")

    if report["underfull_vboxes"]:
        print(f"  -- Underfull \\vbox ({len(report['underfull_vboxes'])}) --")
        for b in report["underfull_vboxes"][:10]:
            loc = f"L{b['line_start']}" if b["line_start"] is not None else "L?"
            print(f"     {loc}: badness={b['badness']} ({b['context']})")
        if len(report["underfull_vboxes"]) > 10:
            print(f"     ... and {len(report['underfull_vboxes']) - 10} more in JSON report")

    if report["missing_characters"]:
        print(f"  -- Missing characters ({len(report['missing_characters'])}) --")
        for mc in report["missing_characters"][:10]:
            print(f"     {mc}")

    if report["stray_qmarks"]:
        print("  -- Stray [?] / ?? markers --")
        for s in report["stray_qmarks"]:
            print(f"     p.{s['page']} {s['marker']}: ...{s['context']}...")

    if report["failure_reasons"]:
        print("  -- Failure reasons --")
        for reason in report["failure_reasons"]:
            print(f"     - {reason}")


def run_self_test() -> int:
    """Self-test parsers, detectors, and natural sorting with zero LaTeX dependency."""
    sample_log = r"""
(./main.tex
(./sections/method.tex
! Undefined control sequence.
l.42 \badmacro
              {x}
LaTeX Warning: Reference `fig:missing' on page 2 undefined on input line 55.
LaTeX Warning: Citation `doe2099' on page 3 undefined on input line 67.
LaTeX Warning: There were undefined references.
LaTeX Warning: There were undefined citations.
! LaTeX Error: File `figures/ghost.pdf' not found.
LaTeX Warning: Label `eq:dup' multiply defined.
Missing character: There is no ⊗ in font [lmroman10-regular]!
Overfull \hbox (1.5pt too wide) in paragraph at lines 10--14
Overfull \hbox (4.25pt too wide) in paragraph at lines 88--92
Overfull \vbox (3.1pt too high) has occurred while \output is active
Underfull \hbox (badness 10000) in paragraph at lines 100--105
Underfull \vbox (badness 4321) has occurred while \output is active
LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.
)
)
"""
    sample_console = (
        "error: halted on potentially-recoverable error as specified\n"
        "warning: accessing absolute path `/tmp/foo.png`\n"
        "Warning--I didn't find a database entry for \"ghost_bib\"\n"
    )
    parsed = parse_latex_log(sample_log, sample_console, max_overfull_pt=2.0)
    assert len(parsed["errors"]) == 3, f"expected 3 errors, got {parsed['errors']}"
    assert len(parsed["undefined_refs"]) == 2, f"got {parsed['undefined_refs']}"
    assert parsed["undefined_refs"][0]["label"] == "fig:missing"
    assert parsed["undefined_refs"][0]["line"] == 55
    assert parsed["undefined_refs"][0]["file"] == "./sections/method.tex"
    assert len(parsed["undefined_cites"]) == 3, f"got {parsed['undefined_cites']}"
    assert parsed["missing_graphics"][0]["graphic"] == "figures/ghost.pdf"
    assert parsed["multiply_defined_labels"] == ["eq:dup"]
    assert len(parsed["missing_characters"]) == 1
    assert len(parsed["overfull_hboxes"]) == 2
    assert len(parsed["overfull_hboxes_exceeding"]) == 1
    assert parsed["overfull_hboxes_exceeding"][0]["pt"] == 4.25
    assert parsed["overfull_hboxes_exceeding"][0]["line_start"] == 88
    assert parsed["overfull_hboxes_exceeding"][0]["line_end"] == 92
    assert len(parsed["overfull_vboxes"]) == 1
    assert len(parsed["underfull_hboxes"]) == 1
    assert parsed["underfull_hboxes"][0]["badness"] == 10000
    assert len(parsed["underfull_vboxes"]) == 1
    assert len(parsed["rerun_warnings"]) == 1

    # Wrapped 79-char warning line test
    wrapped = (
        "LaTeX Warning: Reference `sec:very_long_section_label_name_for_wrap_testing_123"
        "\n' on page 4 undefined on input line 123.\n"
    )
    wp = parse_latex_log(wrapped)
    assert len(wp["undefined_refs"]) == 1, f"wrap test failed: {wp['undefined_refs']}"
    assert wp["undefined_refs"][0]["line"] == 123

    # Multi-pass regression test: Pass-1 warnings in console_text must NOT cause
    # false positives when final-pass log_text is clean, while compiler errors
    # and BibTeX missing entries in console_text MUST still be caught.
    multipass_console = (
        "LaTeX Warning: Reference `sec:intro' on page 1 undefined on input line 10.\n"
        "Package natbib Warning: Citation `doe2025' on page 1 undefined on input line 12.\n"
        "Overfull \\hbox (9.5pt too wide) in paragraph at lines 1--4\n"
        "error: synthetic compiler failure\n"
        "Warning--I didn't find a database entry for \"missing_bib\"\n"
    )
    mp = parse_latex_log("Output written on main.pdf (1 page).\n", multipass_console)
    assert len(mp["undefined_refs"]) == 0, f"pass-1 ref leaked: {mp['undefined_refs']}"
    assert len(mp["overfull_hboxes"]) == 0, f"pass-1 hbox leaked: {mp['overfull_hboxes']}"
    assert len(mp["errors"]) == 1 and "synthetic compiler failure" in mp["errors"][0]
    assert len(mp["undefined_cites"]) == 1 and mp["undefined_cites"][0]["cite_key"] == "missing_bib"

    # Clean log test
    clean = parse_latex_log(
        "Overfull \\hbox (1.8pt too wide) in paragraph at lines 5--8\n",
        max_overfull_pt=2.0,
    )
    assert len(clean["errors"]) == 0
    assert len(clean["overfull_hboxes"]) == 1
    assert len(clean["overfull_hboxes_exceeding"]) == 0

    # pdfinfo parser test
    sample_info = (
        "Title:          Test Paper\n"
        "Pages:          12\n"
        "Page size:      612 x 792 pts (letter)\n"
        "PDF version:    1.7\n"
    )
    info = parse_pdfinfo(sample_info)
    assert info["page_count"] == 12
    assert info["pdf_version"] == "1.7"
    assert info["page_size"] == "612 x 792 pts (letter)"

    # pdffonts parser test
    sample_fonts = (
        "name                                 type              encoding         emb sub uni object ID\n"
        "------------------------------------ ----------------- ---------------- --- --- --- ---------\n"
        "ABCDEF+CMR10                         Type 1            Builtin          yes yes yes      5  0\n"
        "Helvetica                            Type 1            Standard         no  no  no       9  0\n"
        "BitmappedFont                        Type 3            Custom           no  no  yes     12  0\n"
        "EmbeddedT3                           Type 3            Custom           yes no  yes     14  0\n"
        "UTACNV+LMRomanCaps10-Regular-Identity-H CID Type 0C       Identity-H       yes yes yes    142  0\n"
    )
    fp = parse_pdffonts(sample_fonts)
    assert len(fp["fonts"]) == 5, f"got {fp['fonts']}"
    assert len(fp["unembedded_fonts"]) == 2
    assert len(fp["type3_fonts"]) == 2
    assert len(fp["unembedded_type3_fonts"]) == 1
    assert fp["fonts"][4]["embedded"] is True and fp["fonts"][4]["type"] == "CID Type 0C"

    # stray markers parser test
    sample_txt = "Page one clean [1, 2].\x0cSee Fig. ?? and cite [?] or [3, ?].\x0cAll clear."
    markers = scan_pdf_text_for_stray_markers(sample_txt)
    assert len(markers) == 3, f"got {markers}"
    assert all(m["page"] == 2 for m in markers)

    # natural page sort test
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        names = ["page-10.png", "page-2.png", "page-1.png"]
        for nm in names:
            (p / nm).touch()
        ordered = [x.name for x in sorted(p.glob("page*.png"), key=_natural_page_key)]
        assert ordered == ["page-1.png", "page-2.png", "page-10.png"]

    print("SELF-TEST PASSED: all log, wrap, pdfinfo, pdffonts, stray-marker, and sort assertions passed.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile LaTeX paper, run strict log/PDF/font/text QA checks, "
            "and render every page to PNG for visual inspection."
        )
    )
    parser.add_argument(
        "--tex",
        default="/Users/gavin/Desktop/deducing/paper/main.tex",
        help="Path to the root LaTeX source file (default: %(default)s)",
    )
    parser.add_argument(
        "--qa-dir",
        default="/Users/gavin/Desktop/deducing/paper/qa_pages",
        help="Directory for rendered per-page QA PNGs (default: %(default)s)",
    )
    parser.add_argument(
        "--report",
        default="/Users/gavin/Desktop/deducing/paper/qa_report.json",
        help="Output path for the structured JSON QA report (default: %(default)s)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI for pdftoppm PNG page rendering (default: %(default)s)",
    )
    parser.add_argument(
        "--max-overfull-pt",
        type=float,
        default=2.0,
        help="Maximum tolerated Overfull \\hbox width in pt (default: %(default)s)",
    )
    parser.add_argument(
        "--compiler",
        choices=("auto", "tectonic", "pdflatex"),
        default="auto",
        help="LaTeX compiler selection (default: %(default)s)",
    )
    parser.add_argument(
        "--allow-embedded-type3",
        action="store_true",
        help="Allow Type 3 fonts only if embedded (unembedded Type 3 always fails)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests for parsers/detectors and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    tex_path = Path(args.tex).resolve()
    qa_dir = Path(args.qa_dir).resolve()
    report_path = Path(args.report).resolve()
    pdf_path = tex_path.parent / f"{tex_path.stem}.pdf"

    tools = inspect_local_tools()
    compiler_name, compiler_path = select_compiler(args.compiler, tools)

    report: dict[str, Any] = {
        "pass": False,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tex_path": str(tex_path),
        "pdf_path": str(pdf_path),
        "log_path": None,
        "compiler": compiler_name or "none",
        "compiler_version": (
            tools[compiler_name]["version"] if compiler_name else None
        ),
        "compile_returncode": None,
        "page_count": 0,
        "page_size": None,
        "pdf_version": None,
        "pdf_bytes": 0,
        "errors": [],
        "undefined_refs": [],
        "undefined_cites": [],
        "missing_graphics": [],
        "multiply_defined_labels": [],
        "missing_characters": [],
        "overfull_hboxes": [],
        "overfull_hboxes_exceeding": [],
        "overfull_vboxes": [],
        "underfull_hboxes": [],
        "underfull_vboxes": [],
        "rerun_warnings": [],
        "warnings": [],
        "max_overfull_pt": args.max_overfull_pt,
        "fonts": [],
        "unembedded_fonts": [],
        "type3_fonts": [],
        "unembedded_type3_fonts": [],
        "stray_qmarks": [],
        "dpi": args.dpi,
        "qa_dir": str(qa_dir),
        "page_pngs": [],
        "failure_reasons": [],
        "tools": tools,
        "allow_embedded_type3": args.allow_embedded_type3,
    }

    failure_reasons: list[str] = report["failure_reasons"]

    if not tex_path.is_file():
        report["errors"].append(f"TeX source file not found: {tex_path}")
        failure_reasons.append("missing_tex_source")
        write_report(report_path, report)
        print_summary(report)
        return 1

    if not compiler_name or not compiler_path:
        report["errors"].append(
            f"Requested compiler '{args.compiler}' not found (neither tectonic nor pdflatex available)."
        )
        failure_reasons.append("missing_compiler")
        write_report(report_path, report)
        print_summary(report)
        return 1

    # Step A: Compile
    comp = compile_paper(
        tex_path=tex_path,
        compiler=compiler_name,
        compiler_path=compiler_path,
        bibtex_path=tools["bibtex"]["path"],
    )
    report["compiler"] = comp["compiler"]
    report["compile_returncode"] = comp["returncode"]
    report["log_path"] = comp["log_path"]

    # Step B: Strict log parsing
    log_text = comp["log_text"]
    console_text = comp["stdout"] + "\n" + comp["stderr"]
    parsed_log = parse_latex_log(
        log_text=log_text if log_text else console_text,
        console_text=console_text if log_text else "",
        max_overfull_pt=args.max_overfull_pt,
    )
    for k in (
        "errors",
        "undefined_refs",
        "undefined_cites",
        "missing_graphics",
        "multiply_defined_labels",
        "missing_characters",
        "overfull_hboxes",
        "overfull_hboxes_exceeding",
        "overfull_vboxes",
        "underfull_hboxes",
        "underfull_vboxes",
        "rerun_warnings",
        "warnings",
    ):
        report[k] = parsed_log[k]

    if comp["returncode"] != 0:
        failure_reasons.append(f"compile_failed_rc_{comp['returncode']}")
        if not report["errors"]:
            tail = (comp["stderr"] or comp["stdout"]).strip().splitlines()[-5:]
            report["errors"].append(
                "Compiler exited non-zero without explicit '!' line: "
                + " | ".join(tail)
            )
    if report["errors"]:
        failure_reasons.append(f"latex_errors:{len(report['errors'])}")
    if report["undefined_refs"]:
        failure_reasons.append(f"undefined_refs:{len(report['undefined_refs'])}")
    if report["undefined_cites"]:
        failure_reasons.append(f"undefined_cites:{len(report['undefined_cites'])}")
    if report["missing_graphics"]:
        failure_reasons.append(f"missing_graphics:{len(report['missing_graphics'])}")
    if report["multiply_defined_labels"]:
        failure_reasons.append(
            f"multiply_defined_labels:{len(report['multiply_defined_labels'])}"
        )
    if report["overfull_hboxes_exceeding"]:
        failure_reasons.append(
            f"overfull_hboxes_gt_{args.max_overfull_pt}pt:{len(report['overfull_hboxes_exceeding'])}"
        )

    if not comp["pdf_exists"] or comp["returncode"] != 0:
        if not comp["pdf_exists"]:
            failure_reasons.append("missing_pdf_output")
        write_report(report_path, report)
        print_summary(report)
        return 1

    if not comp["pdf_fresh"]:
        report["warnings"].append(
            f"PDF mtime predates compilation start: {pdf_path}"
        )

    report["pdf_bytes"] = pdf_path.stat().st_size

    # Step B (cont.): Stray [?] / ?? marker check in raw PDF text
    pdftotext_path = tools["pdftotext"]["path"]
    if pdftotext_path:
        pt_proc = subprocess.run(
            [pdftotext_path, str(pdf_path), "-"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if pt_proc.returncode == 0:
            report["stray_qmarks"] = scan_pdf_text_for_stray_markers(pt_proc.stdout)
            if report["stray_qmarks"]:
                failure_reasons.append(f"stray_qmarks:{len(report['stray_qmarks'])}")
        else:
            report["warnings"].append(
                f"pdftotext failed (rc={pt_proc.returncode}): {pt_proc.stderr.strip()}"
            )
    else:
        report["warnings"].append("pdftotext unavailable; stray [?]/?? check skipped")

    # Step C: pdfinfo & pdffonts
    pdfinfo_path = tools["pdfinfo"]["path"]
    if pdfinfo_path:
        pi_proc = subprocess.run(
            [pdfinfo_path, str(pdf_path)],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if pi_proc.returncode == 0:
            info = parse_pdfinfo(pi_proc.stdout)
            report["page_count"] = info["page_count"]
            report["page_size"] = info["page_size"]
            report["pdf_version"] = info["pdf_version"]
            if info["page_count"] <= 0:
                failure_reasons.append("invalid_page_count")
        else:
            failure_reasons.append(f"pdfinfo_failed_rc_{pi_proc.returncode}")
            report["warnings"].append(pi_proc.stderr.strip())
    else:
        failure_reasons.append("missing_pdfinfo")

    pdffonts_path = tools["pdffonts"]["path"]
    if pdffonts_path:
        pf_proc = subprocess.run(
            [pdffonts_path, str(pdf_path)],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if pf_proc.returncode == 0:
            font_info = parse_pdffonts(pf_proc.stdout)
            report["fonts"] = font_info["fonts"]
            report["unembedded_fonts"] = font_info["unembedded_fonts"]
            report["type3_fonts"] = font_info["type3_fonts"]
            report["unembedded_type3_fonts"] = font_info["unembedded_type3_fonts"]
            if report["unembedded_fonts"]:
                failure_reasons.append(
                    f"unembedded_fonts:{len(report['unembedded_fonts'])}"
                )
            if report["unembedded_type3_fonts"]:
                failure_reasons.append(
                    f"unembedded_type3_fonts:{len(report['unembedded_type3_fonts'])}"
                )
            elif report["type3_fonts"] and not args.allow_embedded_type3:
                failure_reasons.append(
                    f"type3_fonts:{len(report['type3_fonts'])}"
                )
        else:
            failure_reasons.append(f"pdffonts_failed_rc_{pf_proc.returncode}")
            report["warnings"].append(pf_proc.stderr.strip())
    else:
        failure_reasons.append("missing_pdffonts")

    # Step D: Render every single page via pdftoppm
    pdftoppm_path = tools["pdftoppm"]["path"]
    if pdftoppm_path:
        try:
            page_pngs = render_pdf_pages(
                pdf_path=pdf_path,
                qa_dir=qa_dir,
                dpi=args.dpi,
                pdftoppm_path=pdftoppm_path,
            )
            report["page_pngs"] = page_pngs
            if report["page_count"] and len(page_pngs) != report["page_count"]:
                failure_reasons.append(
                    f"rendered_page_mismatch:{len(page_pngs)}_vs_{report['page_count']}"
                )
        except RuntimeError as exc:
            report["errors"].append(str(exc))
            failure_reasons.append("pdftoppm_failed")
    else:
        failure_reasons.append("missing_pdftoppm")

    # Step E: Final pass/fail & report write
    report["pass"] = len(failure_reasons) == 0
    write_report(report_path, report)
    print_summary(report)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
