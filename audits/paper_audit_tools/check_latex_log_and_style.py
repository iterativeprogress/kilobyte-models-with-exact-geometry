#!/usr/bin/env python3
"""Automated LaTeX compiler log, structural completeness, clarity, and honesty analyzer.

Pure Python 3 standard library. Run with ``python3 -B`` to avoid writing ``__pycache__``.

CLI:
    python3 -B check_latex_log_and_style.py \\
        --paper-dir /Users/gavin/Desktop/deducing/paper \\
        [--log <path>] \\
        [--out-json <path>] \\
        [--overfull-threshold 2.0] \\
        [--max-sentence-words 50]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceLine:
    """Single line with origin file and 1-based line number."""

    file: str
    line_no: int
    raw: str
    clean: str  # comment stripped (unescaped % removed)


# ---------------------------------------------------------------------------
# LaTeX comment & inclusion helpers
# ---------------------------------------------------------------------------

_ENV_BEGIN_RE = re.compile(r"\\begin\{([A-Za-z*]+)\}")
_ENV_END_RE = re.compile(r"\\end\{([A-Za-z*]+)\}")
_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
_GRAPHICS_PATH_RE = re.compile(r"\\graphicspath\{((?:\{[^{}]*\}\s*)+)\}")
_GRAPHICS_PATH_ITEM_RE = re.compile(r"\{([^{}]+)\}")
_VERBATIM_ENVS = {"verbatim", "verbatim*", "lstlisting", "minted", "comment", "filecontents", "filecontents*"}


def strip_latex_comment(line: str) -> str:
    """Strip an unescaped LaTeX comment starting at ``%`` while preserving ``\\%``."""
    out: List[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\":
            out.append(ch)
            if i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
        if ch == "%":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _resolve_tex_include(target: str, current_file: Path, paper_dir: Path) -> Optional[Path]:
    target = target.strip()
    if not target:
        return None
    candidates: List[Path] = []
    rel = Path(target)
    if rel.is_absolute():
        candidates.append(rel)
        if not rel.suffix:
            candidates.append(rel.with_suffix(".tex"))
    else:
        for base in (paper_dir, current_file.parent):
            cand = base / rel
            candidates.append(cand)
            if not cand.suffix:
                candidates.append(cand.with_suffix(".tex"))
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _rel_display(path: Path, paper_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(paper_dir.resolve()))
    except ValueError:
        return str(path)


def expand_tex_sources(
    entry_tex: Path,
    paper_dir: Path,
    missing_includes: List[Dict[str, Any]],
    visited_stack: Optional[Set[Path]] = None,
) -> Tuple[List[SourceLine], List[str]]:
    """Expand ``\\input`` and ``\\include`` recursively while tracking file:line origin."""
    entry_resolved = entry_tex.resolve()
    if visited_stack is None:
        visited_stack = set()
    if entry_resolved in visited_stack:
        return [], []
    visited_stack.add(entry_resolved)

    lines: List[SourceLine] = []
    files_seen: List[str] = [_rel_display(entry_resolved, paper_dir)]
    try:
        content = entry_resolved.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        missing_includes.append(
            {"file": _rel_display(entry_resolved, paper_dir), "line": 0, "target": str(entry_tex), "error": str(exc)}
        )
        visited_stack.remove(entry_resolved)
        return [], files_seen

    in_verbatim: Optional[str] = None
    disp_name = _rel_display(entry_resolved, paper_dir)
    for idx, raw_line in enumerate(content.splitlines(), start=1):
        if in_verbatim is not None:
            lines.append(SourceLine(disp_name, idx, raw_line, ""))
            if f"\\end{{{in_verbatim}}}" in raw_line:
                in_verbatim = None
            continue

        clean_line = strip_latex_comment(raw_line)
        m_verb = _ENV_BEGIN_RE.search(clean_line)
        if m_verb and m_verb.group(1) in _VERBATIM_ENVS:
            env = m_verb.group(1)
            lines.append(SourceLine(disp_name, idx, raw_line, ""))
            if f"\\end{{{env}}}" not in clean_line[m_verb.end() :]:
                in_verbatim = env
            continue

        # Process \input / \include directives in-line while keeping surrounding text.
        pos = 0
        matched_any = False
        for m in _INPUT_RE.finditer(clean_line):
            matched_any = True
            before = clean_line[pos : m.start()]
            if before.strip():
                lines.append(SourceLine(disp_name, idx, raw_line, before))
            inc_target = m.group(1).strip()
            inc_path = _resolve_tex_include(inc_target, entry_resolved, paper_dir)
            if inc_path is None:
                missing_includes.append(
                    {"file": disp_name, "line": idx, "target": inc_target, "error": "include file not found"}
                )
            else:
                sub_lines, sub_files = expand_tex_sources(inc_path, paper_dir, missing_includes, visited_stack)
                lines.extend(sub_lines)
                for sf in sub_files:
                    if sf not in files_seen:
                        files_seen.append(sf)
            pos = m.end()

        if matched_any:
            after = clean_line[pos:]
            if after.strip():
                lines.append(SourceLine(disp_name, idx, raw_line, after))
        else:
            lines.append(SourceLine(disp_name, idx, raw_line, clean_line))

    visited_stack.remove(entry_resolved)
    return lines, files_seen


# ---------------------------------------------------------------------------
# Brace-balanced LaTeX helper
# ---------------------------------------------------------------------------

def extract_brace_arg(text: str, open_brace_idx: int) -> Tuple[Optional[str], int]:
    """Return (content, index_after_closing_brace) given index of ``{``."""
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None, open_brace_idx
    depth = 0
    i = open_brace_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i + 1
        i += 1
    return None, n


def extract_optional_bracket_arg(text: str, start_idx: int) -> Tuple[Optional[str], int]:
    """Skip whitespace and extract ``[...]`` if present."""
    i = start_idx
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] != "[":
        return None, start_idx
    depth = 0
    open_idx = i
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    return None, n


def strip_macro_definitions(lines: Sequence[SourceLine]) -> List[SourceLine]:
    """Blank out ``\\newcommand``/``\\renewcommand``/``\\def`` macro definition lines from body checks."""
    def_re = re.compile(r"\\(?:re)?newcommand\*?|\\providecommand\*?|\\DeclareMathOperator\*?|\\def\\")
    out: List[SourceLine] = []
    for sl in lines:
        if def_re.search(sl.clean) and ("#" in sl.clean or "\\newcommand" in sl.clean or "\\renewcommand" in sl.clean):
            out.append(SourceLine(sl.file, sl.line_no, sl.raw, ""))
        else:
            out.append(sl)
    return out


# ---------------------------------------------------------------------------
# LaTeX Log Parser
# ---------------------------------------------------------------------------

_OVERFULL_HBOX_RE = re.compile(r"Overfull \\hbox \(([0-9]+(?:\.[0-9]+)?)pt too wide\)(.*)")
_OVERFULL_VBOX_RE = re.compile(r"Overfull \\vbox \(([0-9]+(?:\.[0-9]+)?)pt too high\)(.*)")
_UNDERFULL_HBOX_RE = re.compile(r"Underfull \\hbox \(badness (\d+)\)(.*)")
_UNDERFULL_VBOX_RE = re.compile(r"Underfull \\vbox \(badness (\d+)\)(.*)")
_FLOAT_TOO_LARGE_RE = re.compile(
    r"LaTeX Warning:\s*Float too large for page by ([0-9]+(?:\.[0-9]+)?)pt(?:\s+on input line (\d+))?",
    re.IGNORECASE,
)
_REF_UNDEF_RE = re.compile(
    r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*Reference\s+[`'\"]([^'\"`]+)[`'\"]\s+"
    r"(?:on page\s+[^\s]+\s+)?undefined(?:\s+on input line\s+(\d+))?",
    re.IGNORECASE,
)
_CITE_UNDEF_RE = re.compile(
    r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*Citation\s+[`'\"]([^'\"`]+)[`'\"]\s+"
    r"(?:on page\s+[^\s]+\s+)?undefined(?:\s+on input line\s+(\d+))?",
    re.IGNORECASE,
)
_LABEL_MULT_RE = re.compile(
    r"LaTeX Warning:\s*Label\s+[`'\"]([^'\"`]+)[`'\"]\s+multiply defined",
    re.IGNORECASE,
)
_UNDEF_REF_SUMMARY_RE = re.compile(r"LaTeX Warning:\s*There were undefined references\.", re.IGNORECASE)
_UNDEF_CITE_SUMMARY_RE = re.compile(r"LaTeX Warning:\s*There were undefined citations\.", re.IGNORECASE)
_MULT_LABEL_SUMMARY_RE = re.compile(r"LaTeX Warning:\s*There were multiply-defined labels\.", re.IGNORECASE)
_MISSING_CHAR_RE = re.compile(r"Missing character:\s*(.+)")
_PKG_CLASS_WARN_RE = re.compile(r"^(Package|Class)\s+([A-Za-z0-9_.\-]+)\s+Warning:\s*(.*)$")
_FONT_WARN_RE = re.compile(r"^(LaTeX Font Warning):\s*(.*)$")
_GENERAL_LATEX_WARN_RE = re.compile(r"^(LaTeX Warning):\s*(.*)$")
_LINE_LOC_RE = re.compile(r"(?:at lines?\s+([0-9]+(?:--[0-9]+)?)|on input line\s+([0-9]+))")


def _join_wrapped_lines(raw_lines: Sequence[str], start_idx: int, max_cont: int = 4) -> Tuple[str, int]:
    """Join TeX warning continuation lines (79-col wraps or ``(pkg)`` prefixes)."""
    combined = raw_lines[start_idx].rstrip("\n")
    idx = start_idx + 1
    steps = 0
    while idx < len(raw_lines) and steps < max_cont:
        nxt = raw_lines[idx].rstrip("\n")
        if not nxt.strip():
            break
        if re.match(r"^\([A-Za-z0-9_.\-]+\)\s+", nxt):
            combined += " " + re.sub(r"^\([A-Za-z0-9_.\-]+\)\s+", "", nxt)
            idx += 1
            steps += 1
            continue
        if len(raw_lines[idx - 1].rstrip("\n")) >= 77 and not nxt.startswith(("!", "LaTeX ", "Package ", "Class ", "Overfull ", "Underfull ", "Missing character:")):
            combined += nxt
            idx += 1
            steps += 1
            continue
        break
    return combined, idx


def parse_latex_log(log_path: Path, overfull_threshold: float = 2.0) -> Dict[str, Any]:
    """Parse a TeX/LaTeX compiler ``.log`` file for errors, warnings, and layout issues."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    raw_lines = text.splitlines()

    latex_errors: List[Dict[str, Any]] = []
    undefined_control_sequences: List[Dict[str, Any]] = []
    undefined_references: List[Dict[str, Any]] = []
    undefined_citations: List[Dict[str, Any]] = []
    summary_flags: List[str] = []
    multiply_defined_labels: List[Dict[str, Any]] = []
    missing_characters: List[Dict[str, Any]] = []
    package_font_warnings: List[Dict[str, Any]] = []
    other_latex_warnings: List[Dict[str, Any]] = []
    float_too_large: List[Dict[str, Any]] = []
    overfull_hbox_all: List[Dict[str, Any]] = []
    overfull_vbox_all: List[Dict[str, Any]] = []
    underfull_hbox_count = 0
    underfull_vbox_count = 0

    i = 0
    n = len(raw_lines)
    while i < n:
        line = raw_lines[i]
        log_line_no = i + 1

        # Fatal / TeX errors starting with '!'
        if line.startswith("!"):
            msg = line[1:].strip()
            context_lines: List[str] = []
            j = i + 1
            while j < n and j <= i + 4:
                nxt = raw_lines[j]
                if not nxt.strip():
                    break
                context_lines.append(nxt)
                if re.match(r"^l\.\d+\s", nxt):
                    # include optional next line showing pointer alignment
                    if j + 1 < n and raw_lines[j + 1].strip():
                        context_lines.append(raw_lines[j + 1])
                        j += 1
                    break
                j += 1
            entry = {
                "log_line": log_line_no,
                "message": msg,
                "context": " | ".join(c.strip() for c in context_lines if c.strip()),
            }
            latex_errors.append(entry)
            if "Undefined control sequence" in msg:
                # Extract trailing offending macro if visible on l.XX line.
                macro = None
                for cl in context_lines:
                    if cl.lstrip().startswith("l."):
                        m_mac = re.search(r"(\\[A-Za-z@]+|\\.)\s*$", cl)
                        if m_mac:
                            macro = m_mac.group(1)
                            break
                undefined_control_sequences.append(
                    {**entry, "control_sequence": macro}
                )
            i = max(i + 1, j)
            continue

        # Missing character / glyph
        m_mc = _MISSING_CHAR_RE.search(line)
        if m_mc:
            missing_characters.append({"log_line": log_line_no, "detail": m_mc.group(1).strip()})
            i += 1
            continue

        # Overfull \hbox
        m_oh = _OVERFULL_HBOX_RE.search(line)
        if m_oh:
            pts = float(m_oh.group(1))
            rest = m_oh.group(2).strip()
            m_loc = _LINE_LOC_RE.search(rest)
            src_lines = m_loc.group(1) or m_loc.group(2) if m_loc else None
            entry = {
                "log_line": log_line_no,
                "overflow_pt": pts,
                "exceeds_threshold": pts > overfull_threshold,
                "location": rest,
                "tex_lines": src_lines,
            }
            overfull_hbox_all.append(entry)
            i += 1
            continue

        # Overfull \vbox
        m_ov = _OVERFULL_VBOX_RE.search(line)
        if m_ov:
            overfull_vbox_all.append(
                {
                    "log_line": log_line_no,
                    "overflow_pt": float(m_ov.group(1)),
                    "location": m_ov.group(2).strip(),
                }
            )
            i += 1
            continue

        if _UNDERFULL_HBOX_RE.search(line):
            underfull_hbox_count += 1
            i += 1
            continue
        if _UNDERFULL_VBOX_RE.search(line):
            underfull_vbox_count += 1
            i += 1
            continue

        # Warnings (join wrapped lines for reliable parsing)
        if (
            line.startswith("LaTeX Warning:")
            or line.startswith("LaTeX Font Warning:")
            or line.startswith("Package ")
            or line.startswith("Class ")
        ):
            combined, next_i = _join_wrapped_lines(raw_lines, i)

            if _UNDEF_REF_SUMMARY_RE.search(combined):
                summary_flags.append("There were undefined references.")
                i = next_i
                continue
            if _UNDEF_CITE_SUMMARY_RE.search(combined):
                summary_flags.append("There were undefined citations.")
                i = next_i
                continue
            if _MULT_LABEL_SUMMARY_RE.search(combined):
                summary_flags.append("There were multiply-defined labels.")
                i = next_i
                continue

            m_ref = _REF_UNDEF_RE.search(combined)
            if m_ref:
                undefined_references.append(
                    {
                        "log_line": log_line_no,
                        "key": m_ref.group(1),
                        "tex_line": int(m_ref.group(2)) if m_ref.group(2) else None,
                        "message": combined.strip(),
                    }
                )
                i = next_i
                continue

            m_cite = _CITE_UNDEF_RE.search(combined)
            if m_cite:
                undefined_citations.append(
                    {
                        "log_line": log_line_no,
                        "key": m_cite.group(1),
                        "tex_line": int(m_cite.group(2)) if m_cite.group(2) else None,
                        "message": combined.strip(),
                    }
                )
                i = next_i
                continue

            m_mult = _LABEL_MULT_RE.search(combined)
            if m_mult:
                multiply_defined_labels.append(
                    {"log_line": log_line_no, "label": m_mult.group(1), "message": combined.strip()}
                )
                i = next_i
                continue

            m_flt = _FLOAT_TOO_LARGE_RE.search(combined)
            if m_flt:
                float_too_large.append(
                    {
                        "log_line": log_line_no,
                        "overflow_pt": float(m_flt.group(1)),
                        "tex_line": int(m_flt.group(2)) if m_flt.group(2) else None,
                        "message": combined.strip(),
                    }
                )
                i = next_i
                continue

            m_pkg = _PKG_CLASS_WARN_RE.match(combined)
            if m_pkg:
                package_font_warnings.append(
                    {
                        "log_line": log_line_no,
                        "kind": f"{m_pkg.group(1)}:{m_pkg.group(2)}",
                        "message": m_pkg.group(3).strip(),
                    }
                )
                i = next_i
                continue

            m_font = _FONT_WARN_RE.match(combined)
            if m_font:
                package_font_warnings.append(
                    {
                        "log_line": log_line_no,
                        "kind": "Font",
                        "message": m_font.group(2).strip(),
                    }
                )
                i = next_i
                continue

            m_gen = _GENERAL_LATEX_WARN_RE.match(combined)
            if m_gen:
                other_latex_warnings.append({"log_line": log_line_no, "message": m_gen.group(2).strip()})
                i = next_i
                continue

        # Also catch "Fatal error occurred" lines even without leading '!'
        if "Fatal error occurred" in line:
            latex_errors.append({"log_line": log_line_no, "message": line.strip(), "context": ""})

        i += 1

    overfull_flagged = [e for e in overfull_hbox_all if e["overflow_pt"] > overfull_threshold]

    hard_error_reasons: List[str] = []
    if latex_errors:
        hard_error_reasons.append(f"{len(latex_errors)} LaTeX error(s)")
    if undefined_references or "There were undefined references." in summary_flags:
        hard_error_reasons.append(f"{len(undefined_references)} undefined reference(s)")
    if undefined_citations or "There were undefined citations." in summary_flags:
        hard_error_reasons.append(f"{len(undefined_citations)} undefined citation(s)")
    if multiply_defined_labels or "There were multiply-defined labels." in summary_flags:
        hard_error_reasons.append(f"{len(multiply_defined_labels)} multiply-defined label(s)")
    if overfull_flagged:
        hard_error_reasons.append(
            f"{len(overfull_flagged)} overfull \\hbox > {overfull_threshold:.1f}pt"
        )

    return {
        "log_path": str(log_path),
        "present": True,
        "overfull_threshold_pt": overfull_threshold,
        "latex_errors": latex_errors,
        "undefined_control_sequences": undefined_control_sequences,
        "undefined_references": undefined_references,
        "undefined_citations": undefined_citations,
        "multiply_defined_labels": multiply_defined_labels,
        "summary_flags": summary_flags,
        "missing_characters": missing_characters,
        "package_font_warnings": package_font_warnings,
        "other_latex_warnings": other_latex_warnings,
        "float_too_large": float_too_large,
        "overfull_hbox_all": overfull_hbox_all,
        "overfull_hbox_flagged": overfull_flagged,
        "overfull_vbox_all": overfull_vbox_all,
        "underfull_hbox_count": underfull_hbox_count,
        "underfull_vbox_count": underfull_vbox_count,
        "has_hard_errors": bool(hard_error_reasons),
        "hard_error_reasons": hard_error_reasons,
    }


# ---------------------------------------------------------------------------
# TeX Structural, Float, Clarity & Honesty Analyzers
# ---------------------------------------------------------------------------

_SECTION_CMD_RE = re.compile(r"\\(section|subsection|subsubsection|chapter|paragraph)\*?\{")
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_REF_CMD_RE = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref|pageref|namecref|vref|Ref|Subref)\*?\{([^}]+)\}")
_HYPERREF_OPT_RE = re.compile(r"\\hyperref\[([^\]]+)\]")
_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}")
_FLOAT_ENVS = {"figure", "figure*", "table", "table*", "wrapfigure", "sidewaysfigure", "sidewaystable"}
_FIGURE_ENVS = {"figure", "figure*", "wrapfigure", "sidewaysfigure"}
_TABLE_ENVS = {"table", "table*", "sidewaystable"}
_RASTER_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif"}
_VECTOR_EXTS = {".pdf", ".eps", ".svg"}
_GRAPHICS_EXTS = (".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg")


def _extract_sections(lines: Sequence[SourceLine]) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    for sl in lines:
        for m in _SECTION_CMD_RE.finditer(sl.clean):
            level = m.group(1)
            brace_idx = m.end() - 1
            title, _ = extract_brace_arg(sl.clean, brace_idx)
            if title is not None:
                sections.append(
                    {
                        "file": sl.file,
                        "line": sl.line_no,
                        "level": level,
                        "title": re.sub(r"\s+", " ", title).strip(),
                    }
                )
    return sections


def _extract_graphics_paths(lines: Sequence[SourceLine], paper_dir: Path) -> List[Path]:
    paths: List[Path] = []
    joined = "\n".join(sl.clean for sl in lines)
    for m in _GRAPHICS_PATH_RE.finditer(joined):
        for item in _GRAPHICS_PATH_ITEM_RE.finditer(m.group(1)):
            p = item.group(1).strip()
            if p:
                cand = Path(p) if Path(p).is_absolute() else (paper_dir / p)
                paths.append(cand)
    return paths


def _resolve_graphic(target: str, current_file_rel: str, paper_dir: Path, graphics_paths: Sequence[Path]) -> Optional[Path]:
    target = target.strip()
    if not target:
        return None
    cur_dir = (paper_dir / current_file_rel).parent
    search_bases = [paper_dir, cur_dir, *graphics_paths]
    rel = Path(target)
    candidates: List[Path] = []
    if rel.is_absolute():
        candidates.append(rel)
        if not rel.suffix:
            candidates.extend(rel.with_suffix(ext) for ext in _GRAPHICS_EXTS)
    else:
        for base in search_bases:
            cand = base / rel
            candidates.append(cand)
            if not cand.suffix:
                candidates.extend(Path(str(cand) + ext) for ext in _GRAPHICS_EXTS)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def analyze_floats_and_refs(lines: Sequence[SourceLine], paper_dir: Path) -> Dict[str, Any]:
    """Audit figure/table environments, labels, references, captions, and included images."""
    active_lines = strip_macro_definitions(lines)
    graphics_paths = _extract_graphics_paths(active_lines, paper_dir)

    all_labels: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_refs: Set[str] = set()
    ref_sites: List[Dict[str, Any]] = []
    floats: List[Dict[str, Any]] = []
    includegraphics: List[Dict[str, Any]] = []

    stack: List[Dict[str, Any]] = []
    for sl in active_lines:
        txt = sl.clean
        if not txt:
            continue

        # Collect labels & refs everywhere (outside macro defs)
        for m_lbl in _LABEL_RE.finditer(txt):
            lbl = m_lbl.group(1).strip()
            if lbl and "#" not in lbl:
                all_labels[lbl].append({"file": sl.file, "line": sl.line_no})
                if stack:
                    stack[-1]["labels"].append(lbl)

        for m_ref in _REF_CMD_RE.finditer(txt):
            raw_keys = m_ref.group(1)
            for key in raw_keys.split(","):
                key = key.strip()
                if key and "#" not in key:
                    all_refs.add(key)
                    ref_sites.append({"key": key, "file": sl.file, "line": sl.line_no})

        for m_href in _HYPERREF_OPT_RE.finditer(txt):
            key = m_href.group(1).strip()
            if key and "#" not in key:
                all_refs.add(key)
                ref_sites.append({"key": key, "file": sl.file, "line": sl.line_no})

        # Track \includegraphics
        for m_ig in _INCLUDEGRAPHICS_RE.finditer(txt):
            target = m_ig.group(1).strip()
            resolved = _resolve_graphic(target, sl.file, paper_dir, graphics_paths)
            ext = resolved.suffix.lower() if resolved else Path(target).suffix.lower()
            entry = {
                "file": sl.file,
                "line": sl.line_no,
                "target": target,
                "exists": resolved is not None,
                "resolved_path": str(resolved) if resolved else None,
                "format": ext.lstrip(".") if ext else "unknown",
                "is_raster": ext in _RASTER_EXTS,
                "is_vector": ext in _VECTOR_EXTS,
            }
            includegraphics.append(entry)
            if stack:
                stack[-1]["graphics"].append(entry)

        # Track float begin/end events in column order
        events: List[Tuple[int, str, str]] = []
        for m_b in _ENV_BEGIN_RE.finditer(txt):
            if m_b.group(1) in _FLOAT_ENVS:
                events.append((m_b.start(), "begin", m_b.group(1)))
        for m_e in _ENV_END_RE.finditer(txt):
            if m_e.group(1) in _FLOAT_ENVS:
                events.append((m_e.start(), "end", m_e.group(1)))
        events.sort(key=lambda t: t[0])

        if stack:
            stack[-1]["buffer"].append(txt)

        for _, kind, env in events:
            if kind == "begin":
                stack.append(
                    {
                        "env": env,
                        "kind": "figure" if env in _FIGURE_ENVS else "table",
                        "file": sl.file,
                        "line": sl.line_no,
                        "labels": [],
                        "graphics": [],
                        "buffer": [txt],
                    }
                )
            else:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx]["env"] == env:
                        flt = stack.pop(idx)
                        body = "\n".join(flt["buffer"])
                        caption_text = _extract_caption_text(body)
                        flt["has_caption"] = caption_text is not None and bool(caption_text.strip())
                        flt["caption_text"] = caption_text or ""
                        del flt["buffer"]
                        floats.append(flt)
                        break

    duplicate_labels = {
        lbl: locs for lbl, locs in all_labels.items() if len(locs) > 1
    }
    missing_caption = [
        {"kind": f["kind"], "env": f["env"], "file": f["file"], "line": f["line"], "labels": f["labels"]}
        for f in floats
        if not f["has_caption"]
    ]
    missing_label = [
        {"kind": f["kind"], "env": f["env"], "file": f["file"], "line": f["line"], "caption_preview": f["caption_text"][:80]}
        for f in floats
        if not f["labels"]
    ]
    unreferenced_floats = [
        {"kind": f["kind"], "env": f["env"], "file": f["file"], "line": f["line"], "labels": f["labels"]}
        for f in floats
        if f["labels"] and not any(lbl in all_refs for lbl in f["labels"])
    ]
    undefined_refs = [
        rs for rs in ref_sites if rs["key"] not in all_labels
    ]
    broken_graphics = [g for g in includegraphics if not g["exists"]]
    raster_graphics = [g for g in includegraphics if g["exists"] and g["is_raster"]]

    return {
        "total_floats": len(floats),
        "figure_count": sum(1 for f in floats if f["kind"] == "figure"),
        "table_count": sum(1 for f in floats if f["kind"] == "table"),
        "floats": [
            {
                "kind": f["kind"],
                "env": f["env"],
                "file": f["file"],
                "line": f["line"],
                "labels": f["labels"],
                "has_caption": f["has_caption"],
                "caption_text": f["caption_text"],
                "graphics_count": len(f["graphics"]),
            }
            for f in floats
        ],
        "duplicate_labels": duplicate_labels,
        "missing_caption": missing_caption,
        "missing_label": missing_label,
        "unreferenced_floats": unreferenced_floats,
        "undefined_refs": undefined_refs,
        "includegraphics_count": len(includegraphics),
        "broken_graphics": broken_graphics,
        "raster_graphics_notes": raster_graphics,
    }


def _extract_caption_text(block: str) -> Optional[str]:
    m = re.search(r"\\caption\*?", block)
    if not m:
        return None
    idx = m.end()
    _, idx = extract_optional_bracket_arg(block, idx)
    while idx < len(block) and block[idx].isspace():
        idx += 1
    cap, _ = extract_brace_arg(block, idx)
    if cap is None:
        return ""
    return re.sub(r"\s+", " ", cap).strip()


# ---------------------------------------------------------------------------
# Structural completeness matching the user's exact mandate
# ---------------------------------------------------------------------------

def check_structural_completeness(
    lines: Sequence[SourceLine],
    floats_report: Dict[str, Any],
) -> Dict[str, Any]:
    sections = _extract_sections(lines)
    full_text = "\n".join(sl.clean for sl in lines)
    full_text_low = full_text.lower()

    has_abstract_env = bool(re.search(r"\\begin\{abstract\}", full_text))
    has_appendix_cmd = bool(re.search(r"\\appendix\b", full_text))

    def match_sections(pattern: str) -> List[Dict[str, Any]]:
        rx = re.compile(pattern, re.IGNORECASE)
        return [s for s in sections if rx.search(s["title"])]

    checks: Dict[str, Dict[str, Any]] = {}

    # 1. Abstract
    abs_secs = match_sections(r"\babstract\b")
    checks["abstract"] = {
        "status": "present" if (has_abstract_env or abs_secs) else "missing",
        "evidence": ["\\begin{abstract}"] if has_abstract_env else [f"{s['title']} ({s['file']}:{s['line']})" for s in abs_secs],
    }

    # 2. Clear step-by-step motivation & methodology
    intro_secs = match_sections(r"\b(introductions?|motivations?|backgrounds?|problems?|overviews?)\b")
    method_secs = match_sections(r"\b(methods?|methodolog(?:y|ies)|approach(?:es)?|workflows?|pipelines?|step-by-step|procedures?|algorithms?)\b")
    if intro_secs and method_secs:
        m_status = "present"
    elif intro_secs or method_secs:
        m_status = "weak"
    else:
        m_status = "missing"
    checks["step_by_step_motivation_and_methodology"] = {
        "status": m_status,
        "evidence": [f"{s['title']} ({s['file']}:{s['line']})" for s in (intro_secs + method_secs)],
    }

    # 3. Breakthrough clearly explained
    bt_secs = match_sections(r"\b(breakthroughs?|core\s+insights?|key\s+insights?|key\s+ideas?|discover(?:y|ies)|main\s+contributions?|central\s+ideas?)\b")
    bt_prose = bool(
        re.search(
            r"\b(breakthroughs?|core\s+insights?|key\s+insights?|central\s+contributions?|why\s+(?:it|this)\s+works)\b",
            full_text_low,
        )
    )
    checks["breakthrough_explained"] = {
        "status": "present" if bt_secs else ("weak" if bt_prose else "missing"),
        "evidence": [f"{s['title']} ({s['file']}:{s['line']})" for s in bt_secs]
        or (["keyword mention in prose"] if bt_prose else []),
    }

    # 4. Dialed-in model architecture with visual schematic references
    arch_secs = match_sections(r"\b(architectures?|model\s+designs?|system\s+designs?|system\s+overviews?|frameworks?|models?)\b")
    arch_figs = [
        f
        for f in floats_report["floats"]
        if f["kind"] == "figure"
        and re.search(
            r"\b(architectures?|schematics?|diagrams?|overviews?|pipelines?|flow|block\s+diagrams?|systems?|models?)\b",
            (f["caption_text"] + " " + " ".join(f["labels"])).lower(),
        )
    ]
    if arch_secs and arch_figs:
        a_status = "present"
    elif arch_secs or arch_figs:
        a_status = "weak"
    else:
        a_status = "missing"
    checks["model_architecture_and_schematic"] = {
        "status": a_status,
        "evidence": (
            [f"sec: {s['title']} ({s['file']}:{s['line']})" for s in arch_secs]
            + [f"fig: {','.join(f['labels']) or 'unlabeled'} ({f['file']}:{f['line']})" for f in arch_figs]
        ),
    }

    # 5. Mathematical foundations & triple-kernel Lean verification
    math_secs = match_sections(r"\b(math|mathematical|theory|theoretical|formal|proofs?|foundations?|verifications?|lean|kernels?|theorems?)\b")
    has_lean_mention = bool(re.search(r"\blean\s*4?\b|\btriple[- ]kernel\b|\bformal\s+verif", full_text_low))
    if math_secs and has_lean_mention:
        mf_status = "present"
    elif math_secs or has_lean_mention:
        mf_status = "weak"
    else:
        mf_status = "missing"
    checks["math_foundations_and_lean_verification"] = {
        "status": mf_status,
        "evidence": (
            [f"sec: {s['title']} ({s['file']}:{s['line']})" for s in math_secs]
            + (["Lean/formal-verification mention found"] if has_lean_mention else [])
        ),
    }

    # 6. Real SOTA baselines & ablations
    exp_secs = match_sections(r"\b(experiments?|evaluations?|results?|benchmarks?|empirical|baselines?|ablations?|comparisons?)\b")
    has_baseline = bool(re.search(r"\bbaselines?\b", full_text_low))
    has_ablation = bool(re.search(r"\bablations?\b", full_text_low))
    if exp_secs and has_baseline and has_ablation:
        e_status = "present"
    elif exp_secs or (has_baseline or has_ablation):
        e_status = "weak"
    else:
        e_status = "missing"
    checks["sota_baselines_and_ablations"] = {
        "status": e_status,
        "evidence": (
            [f"sec: {s['title']} ({s['file']}:{s['line']})" for s in exp_secs]
            + (["baselines mentioned"] if has_baseline else [])
            + (["ablations mentioned"] if has_ablation else [])
        ),
    }

    # 7. Honest limitations / scope boundaries
    lim_secs = match_sections(r"\b(limitations?|scope|boundar(?:y|ies)|failure\s+modes?|caveats?|threats?\s+to\s+validity|discussions?)\b")
    lim_prose = bool(re.search(r"\b(limitations?|scope\s+boundar(?:y|ies)|failure\s+modes?|out\s+of\s+scope)\b", full_text_low))
    checks["limitations_and_scope"] = {
        "status": "present" if lim_secs else ("weak" if lim_prose else "missing"),
        "evidence": [f"{s['title']} ({s['file']}:{s['line']})" for s in lim_secs]
        or (["keyword mention in prose"] if lim_prose else []),
    }

    # 8. Impact / conclusion
    conc_secs = match_sections(r"\b(conclusions?|impacts?|implications?|broader\s+impacts?|significance|summar(?:y|ies)|future\s+work)\b")
    has_impact_word = bool(re.search(r"\b(impacts?|significance|implications?)\b", full_text_low))
    checks["impact_and_conclusion"] = {
        "status": "present" if (conc_secs and has_impact_word) else ("weak" if conc_secs else "missing"),
        "evidence": [f"{s['title']} ({s['file']}:{s['line']})" for s in conc_secs]
        + (["impact/significance mentioned"] if has_impact_word else []),
    }

    # 9. Reproducibility appendix
    app_secs = match_sections(r"\b(appendix|appendices|reproducib\w*|hyperparameters?|artifacts?|supplements?|supplementary|implementation\s+details?|code\s+availab\w*)\b")
    if has_appendix_cmd or app_secs:
        r_status = "present"
    elif re.search(r"\breproducib|\bartifact\s+availab|\bcode\s+availab", full_text_low):
        r_status = "weak"
    else:
        r_status = "missing"
    checks["reproducibility_appendix"] = {
        "status": r_status,
        "evidence": (["\\appendix"] if has_appendix_cmd else [])
        + [f"{s['title']} ({s['file']}:{s['line']})" for s in app_secs],
    }

    missing = [k for k, v in checks.items() if v["status"] == "missing"]
    weak = [k for k, v in checks.items() if v["status"] == "weak"]

    return {
        "sections_found": sections,
        "checks": checks,
        "missing_elements": missing,
        "weak_elements": weak,
    }


# ---------------------------------------------------------------------------
# Prose extraction (shared by acronym, sentence-length, and overclaim checks)
# ---------------------------------------------------------------------------

_SKIP_PROSE_ENVS = {
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "split", "cases",
    "tabular", "tabular*", "tabularx", "longtable", "array", "matrix",
    "pmatrix", "bmatrix", "tikzpicture", "thebibliography", "algorithm",
    "algorithmic", "algorithm2e", "verbatim", "verbatim*", "lstlisting",
    "minted", "comment",
}

_FORMAT_MACRO_UNWRAP_RE = re.compile(
    r"\\(?:textbf|textit|emph|textrm|textsf|texttt|textsc|textnormal|textup|textsl|underline|mbox|hbox)\{([^{}]*)\}"
)
_DROP_ARG_CMDS_RE = re.compile(
    r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|autocite|textcite|parencite|"
    r"label|ref|eqref|autoref|cref|Cref|pageref|hyperref|includegraphics|bibliography|bibliographystyle|"
    r"usepackage|documentclass|geometry|hypersetup|setlength|addbibresource|input|include|"
    r"newcommand|renewcommand|providecommand|def|url|path|graphicspath|caption|vspace|hspace|"
    r"centering|raggedright|raggedleft|noindent|footnote)"
    r"(?:\s*\[[^\]]*\])?(?:\s*\{[^{}]*\})?"
)
_INLINE_MATH_DOLLAR_RE = re.compile(r"\$\$.*?\$\$|\$(?:\\.|[^$\\])+\$")
_INLINE_MATH_PAREN_RE = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]")
_CITE_TOKEN_RE = re.compile(
    r"\\(?:cite|citep|citet|citealp|citealt|autocite|textcite|parencite)\*?(?:\[[^\]]*\])?\{([^}]+)\}"
)
_REF_TOKEN_RE = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref)\*?\{([^}]+)\}")


def _extract_body_lines(lines: Sequence[SourceLine], skip_envs: Set[str] = _SKIP_PROSE_ENVS) -> List[SourceLine]:
    """Return prose lines inside ``document`` (if present), skipping math/table/bib/tikz environments."""
    has_begin_doc = any("\\begin{document}" in sl.clean for sl in lines)
    started = not has_begin_doc
    env_stack: List[str] = []
    out: List[SourceLine] = []

    for sl in lines:
        txt = sl.clean
        if not started:
            if "\\begin{document}" in txt:
                started = True
                after = txt.split("\\begin{document}", 1)[1]
                if after.strip():
                    out.append(SourceLine(sl.file, sl.line_no, sl.raw, after))
            continue

        if "\\end{document}" in txt:
            before = txt.split("\\end{document}", 1)[0]
            if not any(e in skip_envs for e in env_stack) and before.strip():
                out.append(SourceLine(sl.file, sl.line_no, sl.raw, before))
            break

        # Walk begin/end tags on this line cleanly.
        events = []
        for m in _ENV_BEGIN_RE.finditer(txt):
            events.append((m.start(), m.end(), "begin", m.group(1)))
        for m in _ENV_END_RE.finditer(txt):
            events.append((m.start(), m.end(), "end", m.group(1)))
        events.sort(key=lambda e: e[0])

        if not events:
            if not any(e in skip_envs for e in env_stack):
                out.append(sl)
            continue

        keep_chunks: List[str] = []
        pos = 0
        for start, end, kind, env in events:
            if not any(e in skip_envs for e in env_stack):
                keep_chunks.append(txt[pos:start])
            if kind == "begin":
                env_stack.append(env)
            else:
                for idx in range(len(env_stack) - 1, -1, -1):
                    if env_stack[idx] == env:
                        env_stack.pop(idx)
                        break
            pos = end
        if not any(e in skip_envs for e in env_stack):
            keep_chunks.append(txt[pos:])
        joined = " ".join(c for c in keep_chunks if c.strip())
        if joined.strip():
            out.append(SourceLine(sl.file, sl.line_no, sl.raw, joined))
        else:
            out.append(SourceLine(sl.file, sl.line_no, sl.raw, ""))
    return out


def _clean_latex_to_prose(text: str, keep_citations_marker: bool = False) -> str:
    """Convert LaTeX prose fragment to plain text suitable for sentence & acronym checks."""
    s = _INLINE_MATH_DOLLAR_RE.sub(" MATH ", text)
    s = _INLINE_MATH_PAREN_RE.sub(" MATH ", s)
    if keep_citations_marker:
        s = _CITE_TOKEN_RE.sub(lambda m: f" CITE[{m.group(1)}] ", s)
        s = _REF_TOKEN_RE.sub(lambda m: f" REF[{m.group(1)}] ", s)
    else:
        s = _CITE_TOKEN_RE.sub("", s)
        s = _REF_TOKEN_RE.sub(" REF ", s)

    # Unwrap formatting macros repeatedly (for nested \textbf{\emph{...}}).
    for _ in range(4):
        new_s = _FORMAT_MACRO_UNWRAP_RE.sub(r"\1", s)
        if new_s == s:
            break
        s = new_s

    # Preserve caption body (dropping optional short title) and unwrap section headings.
    s = re.sub(r"\\caption\*?\s*\[[^\]]*\]", r"\\caption", s)
    s = re.sub(r"\\(?:section|subsection|subsubsection|paragraph|chapter)\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\n\1.\n", s)
    s = re.sub(r"\\(?:label|usepackage|documentclass|geometry|hypersetup|setlength|includegraphics|bibliography|bibliographystyle|addbibresource|graphicspath|url|path)(?:\s*\[[^\]]*\])?(?:\s*\{[^{}]*\})?", " ", s)
    s = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\s*\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\(?:item|centering|noindent|raggedright|raggedleft|clearpage|newpage|maketitle|tableofcontents|appendix|medskip|bigskip|smallskip|hfill|vfill|hline|toprule|midrule|bottomrule)\b(?:\s*\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\(?:vspace|hspace)\*?\{[^{}]*\}", " ", s)
    s = re.sub(r"\\(?:footnotesize|scriptsize|small|normalsize|large|Large|LARGE|huge|Huge|bfseries|itshape|ttfamily)\b", " ", s)
    s = s.replace("~", " ").replace("\\&", "&").replace("\\%", "%").replace("\\_", "_").replace("``", '"').replace("''", '"')
    s = re.sub(r"\\\\(?:\[[^\]]*\])?", " ", s)
    # Remove remaining simple commands without discarding braced text
    s = re.sub(r"\\[A-Za-z@]+\*?", " ", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


# ---------------------------------------------------------------------------
# Undefined acronym detector
# ---------------------------------------------------------------------------

_ACRONYM_ALLOWLIST = {
    # Roman numerals & common short words/markers
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "XIII", "XIV", "XV",
    "NO", "OK", "OR", "AND", "NOT", "IF", "IN", "ON", "AT", "TO", "BY", "OF", "VS",
    "ID", "AM", "PM",
    # Placeholders (not missing acronym expansions)
    "TODO", "TBD", "FIXME", "XXX",
    # Universal formats / identifiers / placeholders injected by our sanitizer
    "PDF", "URL", "DOI", "CSV", "JSON", "PNG", "SVG", "EPS", "HTML", "XML",
    "US", "USA", "UK", "EU", "ASCII", "UTF", "ANSI",
    "MATH", "REF", "CITE",
}
_ACRONYM_TOKEN_RE = re.compile(r"\b([A-Z]{2,}(?:-[A-Z0-9]{2,})?)s?\b")
_NEWACRONYM_RE = re.compile(r"\\(?:newacronym|acro)\s*(?:\[[^\]]*\])?\s*\{[^}]*\}\s*\{([A-Z0-9\-]{2,})\}")


def _is_expanded_at_or_before(acronym: str, text_before_and_after: str, window_after: str) -> bool:
    acr_esc = re.escape(acronym)
    # Pattern 1: "long form text (ACR)" or "long form (ACR, ...)"
    p1 = re.compile(rf"[A-Za-z][A-Za-z\-']+(?:\s+[A-Za-z][A-Za-z\-']+)*\s+\([^)]*\b{acr_esc}s?\b[^)]*\)")
    if p1.search(text_before_and_after):
        return True
    # Pattern 2: "ACR (long form text)"
    p2 = re.compile(rf"\b{acr_esc}s?\s*\(\s*[A-Za-z][A-Za-z\-']+\s+[A-Za-z][A-Za-z\-']+")
    if p2.search(window_after):
        return True
    return False


def detect_undefined_acronyms(lines: Sequence[SourceLine]) -> Dict[str, Any]:
    """Flag ALL-CAPS acronyms used without a first-use expansion."""
    # Collect explicit \newacronym / \acro definitions anywhere.
    defined: Set[str] = set()
    for sl in lines:
        for m in _NEWACRONYM_RE.finditer(sl.clean):
            defined.add(m.group(1))

    body_lines = _extract_body_lines(lines)
    # Keep track of first appearance and accumulated prose for expansion checking.
    occurrences: Dict[str, Dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    history_chunks: List[str] = []

    for sl in body_lines:
        if not sl.clean.strip():
            continue
        # Strip inline citations/refs and math, but retain acronym words in headings/body.
        # Keep \caption{...} content as visible prose.
        plain = _clean_latex_to_prose(sl.clean, keep_citations_marker=False)
        if not plain:
            continue
        # Ignore lines that look like bibliography labels or pure headers with section refs? Keep normal prose.
        for m in _ACRONYM_TOKEN_RE.finditer(plain):
            acr = m.group(1)
            if acr in _ACRONYM_ALLOWLIST or acr in defined:
                continue
            # Ignore pure hyphenated numeric/ref tags or single-letter repeated like AAA
            if len(set(acr.replace("-", ""))) == 1 and len(acr) <= 2:
                continue
            # Ignore table/code-like all-caps keywords like TRUE/FALSE/NULL/NAN/INF
            if acr in {"TRUE", "FALSE", "NULL", "NONE", "NAN", "INF"}:
                continue
            counts[acr] += 1
            if acr not in occurrences:
                before_local = " ".join(history_chunks[-3:]) + " " + plain[: m.end() + 40]
                after_local = plain[max(0, m.start() - 2) : m.end() + 120]
                expanded = _is_expanded_at_or_before(acr, before_local, after_local)
                if expanded:
                    defined.add(acr)
                occurrences[acr] = {
                    "acronym": acr,
                    "file": sl.file,
                    "line": sl.line_no,
                    "expanded_at_first_use": expanded,
                    "context": plain[max(0, m.start() - 40) : m.end() + 50].strip(),
                }
        history_chunks.append(plain)

    undefined: List[Dict[str, Any]] = []
    for acr, info in occurrences.items():
        if acr not in defined:
            undefined.append({**info, "total_uses": counts[acr]})
    undefined.sort(key=lambda d: (d["file"], d["line"], d["acronym"]))

    return {
        "total_acronyms_checked": len(occurrences),
        "defined_count": len(occurrences) - len(undefined),
        "undefined_acronyms": undefined,
    }


# ---------------------------------------------------------------------------
# Long-sentence / jargon-wall diagnostics
# ---------------------------------------------------------------------------

_ABBREV_PATTERNS = [
    (re.compile(r"\be\.g\.", re.IGNORECASE), "eg"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "ie"),
    (re.compile(r"\bet al\.", re.IGNORECASE), "et_al"),
    (re.compile(r"\b(Fig|Figs|Eq|Eqs|Tab|Tabs|Sec|Secs|Ref|Refs|Alg|Algs|Thm|Lem|Prop|Cor|Def|App|vs|cf|resp|approx|ca|No|Dr|Prof|St|Mr|Mrs|Ms)\.", re.IGNORECASE), r"\1"),
]
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")


def _split_paragraphs_with_origin(lines: Sequence[SourceLine]) -> List[Tuple[str, int, str]]:
    """Group consecutive non-blank body lines into paragraphs preserving first (file, line)."""
    body_lines = _extract_body_lines(lines)
    paragraphs: List[Tuple[str, int, str]] = []
    buf: List[str] = []
    p_file = ""
    p_line = 0

    def flush() -> None:
        nonlocal buf
        if buf:
            text = _clean_latex_to_prose(" ".join(buf), keep_citations_marker=False)
            if text:
                paragraphs.append((p_file, p_line, text))
            buf = []

    for sl in body_lines:
        raw_clean = sl.clean.strip()
        if not raw_clean:
            flush()
            continue
        # Start new paragraph on sectioning or \item boundaries
        if re.match(r"\\(?:section|subsection|subsubsection|paragraph|chapter|item)\b", raw_clean):
            flush()
            # Keep \item body, skip pure section header line
            if re.match(r"\\item\b", raw_clean):
                p_file, p_line = sl.file, sl.line_no
                buf.append(raw_clean)
            continue
        if not buf:
            p_file, p_line = sl.file, sl.line_no
        buf.append(raw_clean)
    flush()
    return paragraphs


def _split_sentences(paragraph: str) -> List[str]:
    s = paragraph
    for rx, repl in _ABBREV_PATTERNS:
        s = rx.sub(repl, s)
    # Protect decimal numbers like 3.14 and ellipses
    s = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", s)
    s = s.replace("...", "<ELLIP>")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", s)
    out = []
    for p in parts:
        restored = p.replace("<DOT>", ".").replace("<ELLIP>", "...").strip()
        if restored:
            out.append(restored)
    return out


def analyze_sentences_and_jargon(lines: Sequence[SourceLine], max_sentence_words: int = 50) -> Dict[str, Any]:
    paragraphs = _split_paragraphs_with_origin(lines)
    sentence_lengths: List[int] = []
    long_sentences: List[Dict[str, Any]] = []
    jargon_walls: List[Dict[str, Any]] = []

    for p_file, p_line, para in paragraphs:
        for sent in _split_sentences(para):
            words = _WORD_RE.findall(sent)
            # Exclude our injected placeholders MATH/REF from inflating word count? Keep MATH as 1 word so formulas count naturally.
            wc = len(words)
            if wc < 3:
                continue
            sentence_lengths.append(wc)
            acrs = [
                m.group(1)
                for m in _ACRONYM_TOKEN_RE.finditer(sent)
                if m.group(1) not in _ACRONYM_ALLOWLIST
            ]
            unique_acrs = sorted(set(acrs))
            if wc > max_sentence_words:
                long_sentences.append(
                    {
                        "file": p_file,
                        "line": p_line,
                        "word_count": wc,
                        "snippet": sent[:220] + ("..." if len(sent) > 220 else ""),
                    }
                )
            if len(unique_acrs) >= 4:
                jargon_walls.append(
                    {
                        "file": p_file,
                        "line": p_line,
                        "word_count": wc,
                        "acronym_count": len(unique_acrs),
                        "acronyms": unique_acrs,
                        "snippet": sent[:220] + ("..." if len(sent) > 220 else ""),
                    }
                )

    avg_len = round(sum(sentence_lengths) / len(sentence_lengths), 2) if sentence_lengths else 0.0
    max_len = max(sentence_lengths) if sentence_lengths else 0
    return {
        "max_sentence_words_threshold": max_sentence_words,
        "total_sentences": len(sentence_lengths),
        "average_sentence_words": avg_len,
        "max_sentence_words": max_len,
        "long_sentences": long_sentences,
        "jargon_wall_sentences": jargon_walls,
    }


# ---------------------------------------------------------------------------
# Scientific honesty & overclaim detector
# ---------------------------------------------------------------------------

_UNCONDITIONAL_HYPE_PATTERNS: List[Tuple[str, str]] = [
    ("revolutionary", r"\brevolutionar(?:y|ily)\b"),
    ("groundbreaking", r"\bground[- ]?breaking\b"),
    ("paradigm shift", r"\bparadigm[- ]shift(?:s|ing)?\b"),
    ("completely solves", r"\bcompletely\s+solv(?:e|es|ed|ing)\b"),
    ("fully solves", r"\bfully\s+solv(?:e|es|ed|ing)\b"),
    ("proves beyond doubt", r"\bproves?\s+beyond\s+(?:a\s+shadow\s+of\s+)?(?:a\s+)?doubt\b"),
    ("beyond doubt", r"\bbeyond\s+(?:a\s+shadow\s+of\s+)?(?:a\s+)?doubt\b"),
    ("undeniably", r"\bundeniabl[ye]\b"),
    ("unprecedented", r"\bunprecedented\b"),
    ("game-changing", r"\bgame[- ]chang(?:er|ing)\b"),
    ("unbeatable", r"\bunbeatable\b"),
    ("flawless", r"\bflawless(?:ly)?\b"),
    ("always outperforms", r"\balways\s+outperforms?\b"),
    ("universally superior", r"\buniversally\s+superior\b"),
    ("perfect accuracy", r"\bperfect\s+accuracy\b"),
    ("100% accurate", r"\b100\s*\\?%\s+accurate\b"),
    ("eliminates all error", r"\beliminates?\s+all\s+errors?\b"),
    ("dramatically outperforms", r"\bdramatically\s+outperforms?\b"),
    ("massively outperforms", r"\bmassively\s+outperforms?\b"),
    ("vastly superior", r"\bvastly\s+superior\b"),
    ("first-ever", r"\bfirst[- ]ever\b"),
    ("best-in-class", r"\bbest[- ]in[- ]class\b"),
    ("miraculous", r"\bmiraculous(?:ly)?\b"),
    ("trivially", r"\btrivially\b"),
]

_CONDITIONAL_HYPE_SPECS: List[Dict[str, str]] = [
    {
        "label": "orders of magnitude",
        "pattern": r"\borders?\s+of\s+magnitude\b",
        "rule": "requires_number_or_citation",
    },
    {
        "label": "zero error",
        "pattern": r"\b(?:zero[- ]errors?|error[- ]free|no\s+errors?)\b",
        "rule": "requires_formal_justification",
    },
    {
        "label": "SOTA",
        "pattern": r"\b(?:SOTA|state[- ]of[- ]the[- ]art)\b",
        "rule": "requires_named_baseline_or_cite",
    },
]

_HAS_NUMBER_RE = re.compile(r"(?:\d+(?:\.\d+)?\s*(?:\\times|x|×|%|fold)|10\^\{?\d+|\b\d+(?:\.\d+)?\b)")
_HAS_FORMAL_JUST_RE = re.compile(
    r"\b(?:lean\s*4?|formal(?:ly)?|proof|proven|theorem|lemma|kernel|exact(?:ly)?|algebraic|symbolic|synthetic|bit[- ]exact|verified)\b",
    re.IGNORECASE,
)
_HAS_BASELINE_OR_CITE_RE = re.compile(
    r"(?:CITE\[|REF\[|\b(?:baseline|compared\s+to|versus|vs\.?|outperforms?|prior\s+work|table|tab\.)\b)",
    re.IGNORECASE,
)


def detect_overclaims(lines: Sequence[SourceLine]) -> Dict[str, Any]:
    body_lines = _extract_body_lines(lines)
    flags: List[Dict[str, Any]] = []

    for sl in body_lines:
        if not sl.clean.strip():
            continue
        prose = _clean_latex_to_prose(sl.clean, keep_citations_marker=True)
        if not prose:
            continue

        for label, pat in _UNCONDITIONAL_HYPE_PATTERNS:
            for m in re.finditer(pat, prose, re.IGNORECASE):
                flags.append(
                    {
                        "file": sl.file,
                        "line": sl.line_no,
                        "term": label,
                        "matched": m.group(0),
                        "category": "hype_phrase",
                        "needs_review": True,
                        "reason": "Unsupported hype/overclaim phrasing; replace with calibrated, evidence-bounded language.",
                        "context": prose[max(0, m.start() - 50) : m.end() + 70].strip(),
                    }
                )

        for spec in _CONDITIONAL_HYPE_SPECS:
            for m in re.finditer(spec["pattern"], prose, re.IGNORECASE):
                window = prose[max(0, m.start() - 100) : m.end() + 120]
                rule = spec["rule"]
                justified = False
                reason = ""
                if rule == "requires_number_or_citation":
                    has_num = bool(_HAS_NUMBER_RE.search(window))
                    has_cite = "CITE[" in window
                    justified = has_num and has_cite
                    reason = (
                        "Claim quantified and cited; verify exact magnitude in raw JSON."
                        if justified
                        else "Missing explicit numeric magnitude and/or citation nearby."
                    )
                elif rule == "requires_formal_justification":
                    justified = bool(_HAS_FORMAL_JUST_RE.search(window))
                    reason = (
                        "Appears tied to formal/exact justification; verify scope boundary."
                        if justified
                        else "Claims zero/no error without formal/exact justification nearby."
                    )
                elif rule == "requires_named_baseline_or_cite":
                    justified = bool(_HAS_BASELINE_OR_CITE_RE.search(window))
                    reason = (
                        "Baseline/citation/table marker nearby; verify exact baseline identity & numbers."
                        if justified
                        else "Uses SOTA/state-of-the-art without named baseline, citation, or table reference nearby."
                    )

                flags.append(
                    {
                        "file": sl.file,
                        "line": sl.line_no,
                        "term": spec["label"],
                        "matched": m.group(0),
                        "category": rule,
                        "needs_review": not justified,
                        "reason": reason,
                        "context": window.strip(),
                    }
                )

    unjustified = [f for f in flags if f["needs_review"]]
    return {
        "total_flags": len(flags),
        "needs_review_count": len(unjustified),
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# Placeholder check (bonus hygiene info)
# ---------------------------------------------------------------------------

_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|XXX)\b|\?\?")


def detect_placeholders(lines: Sequence[SourceLine]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    for sl in lines:
        if not sl.clean.strip():
            continue
        for m in _PLACEHOLDER_RE.finditer(sl.clean):
            hits.append(
                {
                    "file": sl.file,
                    "line": sl.line_no,
                    "token": m.group(0),
                    "context": sl.clean.strip()[:140],
                }
            )
    return hits


# ---------------------------------------------------------------------------
# Orchestration & CLI
# ---------------------------------------------------------------------------

def run_audit(
    paper_dir: Path,
    explicit_log: Optional[Path] = None,
    overfull_threshold: float = 2.0,
    max_sentence_words: int = 50,
) -> Tuple[Dict[str, Any], int]:
    """Run full log + TeX style audit and return ``(report_dict, exit_code)``."""
    main_tex = paper_dir / "main.tex"
    log_path = explicit_log if explicit_log is not None else (paper_dir / "main.log")

    paper_exists = paper_dir.is_dir()
    tex_exists = main_tex.is_file()
    log_exists = log_path.is_file()

    # Pre-draft mode: paper dir / main.tex missing and no explicit --log
    if not tex_exists and not log_exists and explicit_log is None:
        report = {
            "status": "PRE_DRAFT",
            "paper_dir": str(paper_dir),
            "paper_dir_exists": paper_exists,
            "main_tex_exists": False,
            "log_exists": False,
            "message": "Paper not drafted yet (main.tex and main.log not found). Clean pre-draft dry run.",
            "hard_errors": [],
            "exit_code": 0,
        }
        return report, 0

    hard_errors: List[str] = []

    # 1. Log analysis
    if explicit_log is not None and not log_exists:
        log_report: Dict[str, Any] = {
            "log_path": str(log_path),
            "present": False,
            "has_hard_errors": True,
            "hard_error_reasons": [f"Explicit --log file not found: {log_path}"],
        }
        hard_errors.extend(log_report["hard_error_reasons"])
    elif log_exists:
        log_report = parse_latex_log(log_path, overfull_threshold=overfull_threshold)
        if log_report["has_hard_errors"]:
            hard_errors.extend(log_report["hard_error_reasons"])
    else:
        log_report = {
            "log_path": str(log_path),
            "present": False,
            "has_hard_errors": False,
            "hard_error_reasons": [],
            "note": "No compiler log found; run pdflatex/latexmk to enable log verification.",
        }

    # 2. TeX source analysis
    if tex_exists:
        missing_includes: List[Dict[str, Any]] = []
        expanded_lines, files_seen = expand_tex_sources(main_tex, paper_dir, missing_includes)
        floats_report = analyze_floats_and_refs(expanded_lines, paper_dir)
        structure_report = check_structural_completeness(expanded_lines, floats_report)
        acronym_report = detect_undefined_acronyms(expanded_lines)
        sentence_report = analyze_sentences_and_jargon(expanded_lines, max_sentence_words=max_sentence_words)
        overclaim_report = detect_overclaims(expanded_lines)
        placeholders = detect_placeholders(expanded_lines)

        tex_report: Dict[str, Any] = {
            "present": True,
            "entry_file": str(main_tex),
            "files_analyzed": files_seen,
            "total_expanded_lines": len(expanded_lines),
            "missing_includes": missing_includes,
            "placeholders": placeholders,
            "structure": structure_report,
            "floats_and_refs": floats_report,
            "acronyms": acronym_report,
            "sentences_and_jargon": sentence_report,
            "overclaims": overclaim_report,
        }
    else:
        tex_report = {
            "present": False,
            "entry_file": str(main_tex),
            "note": "main.tex not found; only compiler log was analyzed.",
        }

    status = "FAIL" if hard_errors else "PASS"
    exit_code = 1 if hard_errors else 0
    report = {
        "status": status,
        "paper_dir": str(paper_dir),
        "paper_dir_exists": paper_exists,
        "main_tex_exists": tex_exists,
        "log_exists": log_exists,
        "hard_errors": hard_errors,
        "log_audit": log_report,
        "tex_audit": tex_report,
        "exit_code": exit_code,
    }
    return report, exit_code


def print_summary(report: Dict[str, Any]) -> None:
    print(f"=== LaTeX Log & Style Audit: {report['status']} ===")
    print(f"Paper dir : {report['paper_dir']}")
    if report["status"] == "PRE_DRAFT":
        print(f"Note      : {report['message']}")
        return

    log_a = report["log_audit"]
    if log_a.get("present"):
        print(
            "Log       : "
            f"errors={len(log_a['latex_errors'])} "
            f"undef_cs={len(log_a['undefined_control_sequences'])} "
            f"undef_ref={len(log_a['undefined_references'])} "
            f"undef_cite={len(log_a['undefined_citations'])} "
            f"mult_lbl={len(log_a['multiply_defined_labels'])} "
            f"missing_char={len(log_a['missing_characters'])} "
            f"pkg_font_warn={len(log_a['package_font_warnings'])} "
            f"float_large={len(log_a['float_too_large'])} "
            f"overfull_hbox={len(log_a['overfull_hbox_all'])} "
            f"(>{log_a['overfull_threshold_pt']:.1f}pt: {len(log_a['overfull_hbox_flagged'])})"
        )
    else:
        print(f"Log       : not present ({log_a.get('log_path')})")

    tex_a = report["tex_audit"]
    if tex_a.get("present"):
        st = tex_a["structure"]
        fl = tex_a["floats_and_refs"]
        ac = tex_a["acronyms"]
        sn = tex_a["sentences_and_jargon"]
        oc = tex_a["overclaims"]
        print(f"TeX files : {len(tex_a['files_analyzed'])} ({', '.join(tex_a['files_analyzed'])})")
        print(
            f"Structure : missing={len(st['missing_elements'])} {st['missing_elements'] or ''} "
            f"weak={len(st['weak_elements'])} {st['weak_elements'] or ''}"
        )
        print(
            f"Floats    : figs={fl['figure_count']} tabs={fl['table_count']} "
            f"missing_cap={len(fl['missing_caption'])} missing_lbl={len(fl['missing_label'])} "
            f"unref={len(fl['unreferenced_floats'])} broken_img={len(fl['broken_graphics'])} "
            f"undef_ref_static={len(fl['undefined_refs'])} dup_lbl={len(fl['duplicate_labels'])}"
        )
        print(
            f"Clarity   : undef_acronyms={len(ac['undefined_acronyms'])} "
            f"sentences={sn['total_sentences']} avg_words={sn['average_sentence_words']} "
            f"long(>{sn['max_sentence_words_threshold']}w)={len(sn['long_sentences'])} "
            f"jargon_walls={len(sn['jargon_wall_sentences'])}"
        )
        print(
            f"Honesty   : overclaim_flags={oc['total_flags']} "
            f"(needs_review={oc['needs_review_count']}) "
            f"placeholders={len(tex_a['placeholders'])}"
        )

    if report["hard_errors"]:
        print("HARD ERRORS:")
        for reason in report["hard_errors"]:
            print(f"  - {reason}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze LaTeX compiler logs, structural completeness, clarity, and scientific overclaims."
    )
    parser.add_argument("--paper-dir", type=Path, required=True, help="Path to paper directory containing main.tex/main.log.")
    parser.add_argument("--log", type=Path, default=None, help="Explicit path to LaTeX .log file (defaults to <paper-dir>/main.log).")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write structured JSON report.")
    parser.add_argument("--overfull-threshold", type=float, default=2.0, help="Flag Overfull \\hbox strictly exceeding this pt value (default: 2.0).")
    parser.add_argument("--max-sentence-words", type=int, default=50, help="Flag prose sentences strictly exceeding this word count (default: 50).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report, exit_code = run_audit(
        paper_dir=args.paper_dir,
        explicit_log=args.log,
        overfull_threshold=args.overfull_threshold,
        max_sentence_words=args.max_sentence_words,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print_summary(report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
