#!/usr/bin/env python3
"""Round-1-to-Round-2 paper diff, artifact manifest, figure QA, and patch-closure verifier.

Parses itemized Round 1 issues (R1-XXX, [BLOCKER], [MAJOR], [MINOR], etc.) from
Round 1 audit reports, inspects final LaTeX/BibTeX/PDF/figure artifacts, compares
against an optional SHA-256 baseline manifest, and emits a structured Round 2
verification checklist in JSON (and optionally Markdown).

Example:
    python3 -B r2_diff_and_patch_verifier.py \
        --r1-reports audits/PAPER_AUDIT_R1_NUMS_CITES.md audits/PAPER_AUDIT_R1_REFEREE.md \
        --paper-dir /Users/gavin/Desktop/deducing/paper \
        --pdf /Users/gavin/Desktop/deducing/paper/main.pdf \
        --out-json /tmp/r2_checklist.json \
        --out-md /tmp/r2_checklist.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


SEVERITY_ORDER = ["BLOCKER", "CRITICAL", "MAJOR", "HIGH", "MINOR", "MEDIUM", "NIT", "LOW", "INFO"]
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITY_ORDER)}

# Matches R1 issue IDs such as R1-001, R1-NUM-03, R1-CITE-12, R1-REF-01a, R1-V2
ISSUE_ID_RE = re.compile(r"\b(R1-[A-Z0-9]+(?:-[A-Z0-9]+)*)\b")
SEVERITY_TAG_RE = re.compile(
    r"(?:\[(BLOCKER|CRITICAL|MAJOR|HIGH|MINOR|MEDIUM|NIT|LOW|INFO)\]"
    r"|\*\*(BLOCKER|CRITICAL|MAJOR|HIGH|MINOR|MEDIUM|NIT|LOW|INFO)\*\*"
    r"|(?:Severity|SEV)\s*[:=]\s*`?(BLOCKER|CRITICAL|MAJOR|HIGH|MINOR|MEDIUM|NIT|LOW|INFO)`?"
    r"|\|\s*(BLOCKER|CRITICAL|MAJOR|HIGH|MINOR|MEDIUM|NIT|LOW|INFO)\s*\|)",
    re.IGNORECASE,
)

INPUT_CMD_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
GRAPHICSPATH_RE = re.compile(r"\\graphicspath\s*\{((?:\{[^{}]*\}\s*)+)\}")
INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics\s*(?:\[([^\]]*)\])?\s*\{([^}]+)\}")
BIB_CMD_RE = re.compile(r"\\(?:bibliography|addbibresource)\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\s*\{([^}]+)\}")
REF_RE = re.compile(r"\\(?:ref|eqref|autoref|pageref|cref|Cref|vref|Ref|namecref)\s*\{([^}]+)\}")
CITE_RE = re.compile(
    r"\\(?:cite|citet|citep|citealt|citealp|citeauthor|citeyear|citeyearpar|citetext|parencite|textcite|autocite|nocite)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]+)\}"
)
BIB_ENTRY_RE = re.compile(r"@\s*(?!comment\b|preamble\b|string\b)([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)

TEX_PLACEHOLDER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("TODO", re.compile(r"\bTODO\b")),
    ("TBD", re.compile(r"\bTBD\b")),
    ("FIXME", re.compile(r"\bFIXME\b")),
    ("XXX", re.compile(r"\bXXX\b")),
    ("unresolved_cite_literal", re.compile(r"\[\?\]")),
    ("unresolved_ref_literal", re.compile(r"\?\?")),
]

PDF_PLACEHOLDER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("unresolved_citation", re.compile(r"\[\?\]")),
    ("unresolved_ref", re.compile(r"\?{2,}")),
    ("TODO", re.compile(r"\bTODO\b")),
    ("TBD", re.compile(r"\bTBD\b")),
    ("FIXME", re.compile(r"\bFIXME\b")),
    ("NaN", re.compile(r"(?<![A-Za-z])NaN(?![A-Za-z])")),
    ("undefined", re.compile(r"\bundefined\b", re.IGNORECASE)),
]

GRAPHICS_EXTENSIONS = [".pdf", ".eps", ".svg", ".png", ".jpg", ".jpeg", ".tif", ".tiff"]
VECTOR_EXTENSIONS = {".pdf", ".eps", ".svg"}
RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# Conservative fallback widths for estimating effective DPI from LaTeX width=...
DEFAULT_TEXTWIDTH_IN = 6.5
DEFAULT_COLUMNWIDTH_IN = 3.25


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: List[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def strip_latex_comments(text: str) -> str:
    """Remove LaTeX % comments while preserving escaped \\% literals and line numbers."""
    out_lines: List[str] = []
    for line in text.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _extract_severity(text: str) -> str:
    best: Optional[str] = None
    best_rank = 10_000
    for m in SEVERITY_TAG_RE.finditer(text):
        tok = next((g for g in m.groups() if g), "").upper()
        rank = SEVERITY_RANK.get(tok, 999)
        if rank < best_rank:
            best_rank = rank
            best = tok
    return best or "UNSPECIFIED"


def _normalize_issue_line(line: str) -> str:
    cleaned = line.strip()
    cleaned = re.sub(r"^[#>*\-\s|]+", "", cleaned)
    cleaned = re.sub(r"[|\s]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:220]


def _extract_search_tokens(text: str) -> Dict[str, List[str]]:
    refs = sorted(set(re.findall(r"(?:Section|Sec\.|Eq\.|Equation|Fig\.|Figure|Table|Tab\.|Appendix|App\.)\s*[A-Za-z0-9.()-]+", text)))
    cites = sorted(set(re.findall(r"`([A-Za-z][A-Za-z0-9:_-]{2,}(?:19|20)\d{2}[A-Za-z0-9_-]*)`", text)))
    lines = sorted(set(re.findall(r"\bL(\d+(?:-L?\d+)?)\b", text)))
    return {"sections_or_items": refs[:10], "cite_keys": cites[:10], "line_refs": lines[:10]}


def _has_digits(token: str) -> bool:
    return any(ch.isdigit() for ch in token)


def parse_r1_reports(report_paths: List[Path]) -> Dict[str, Any]:
    issues_by_id: Dict[str, Dict[str, Any]] = {}
    report_meta: List[Dict[str, Any]] = []
    unlabeled_counter = 0

    for rp in report_paths:
        if not rp.exists():
            report_meta.append({"path": str(rp), "exists": False, "sha256": None, "bytes": 0, "issues_found": 0})
            continue
        raw = rp.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        found_in_report = 0

        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            # Ignore pure markdown horizontal rules / header separator rows
            if set(stripped) <= {"-", "|", ":", " ", "="}:
                continue
            # Filter out prose words like R1-final/R1-to-R2 by requiring a digit after R1-
            # (or R1-XXX placeholder only if severity tag is also present).
            raw_ids = [tok for tok in ISSUE_ID_RE.findall(line) if _has_digits(tok[3:])]
            sev = _extract_severity(line)

            # Skip obvious summary/table-header lines that have no actual issue content
            low = stripped.lower()
            if (
                not raw_ids
                and sev != "UNSPECIFIED"
                and re.match(r"^(severity|count|summary|total|gate|status)\b", low)
            ):
                continue

            if raw_ids:
                # Look slightly ahead/behind (same line prioritized) for severity if missing
                if sev == "UNSPECIFIED":
                    window = " ".join(lines[max(0, lineno - 2) : min(len(lines), lineno + 1)])
                    sev = _extract_severity(window)
                # Also grab contiguous continuation lines for richer context (up to 2 lines)
                ctx_lines = [stripped]
                for offset in (1, 2):
                    if lineno - 1 + offset < len(lines):
                        nxt = lines[lineno - 1 + offset].strip()
                        if not nxt or nxt.startswith("#") or nxt.startswith("|") or ISSUE_ID_RE.search(nxt):
                            break
                        ctx_lines.append(nxt)
                full_ctx = " ".join(ctx_lines)
                title_src = stripped
                # If the heading/bullet only contains the ID and severity tag, pull the first continuation line
                remainder = ISSUE_ID_RE.sub("", SEVERITY_TAG_RE.sub("", stripped))
                remainder = re.sub(r"[#>*\-\s|:[\]()]+", "", remainder)
                if not remainder and len(ctx_lines) > 1:
                    title_src = f"{stripped} — {ctx_lines[1]}"

                for issue_id in dict.fromkeys(raw_ids):
                    existing = issues_by_id.get(issue_id)
                    if existing is None:
                        issues_by_id[issue_id] = {
                            "id": issue_id,
                            "severity": sev,
                            "source_report": str(rp),
                            "line": lineno,
                            "title": _normalize_issue_line(title_src),
                            "context": full_ctx[:600],
                            "tokens": _extract_search_tokens(full_ctx),
                            "r2_status": "PENDING_MANUAL_R2_AUDIT",
                            "mentions": 1,
                        }
                        found_in_report += 1
                    else:
                        existing["mentions"] += 1
                        if existing["severity"] == "UNSPECIFIED" and sev != "UNSPECIFIED":
                            existing["severity"] = sev
                        elif SEVERITY_RANK.get(sev, 999) < SEVERITY_RANK.get(existing["severity"], 999):
                            # Keep more specific/higher severity if first occurrence was just a reference
                            existing["severity"] = sev
                        # Prefer markdown heading or table definition line over prose cross-reference
                        if (stripped.startswith("#") or stripped.startswith("|") or stripped.startswith("- ") or stripped.startswith("* ")) and not (
                            existing["title"].startswith(issue_id)
                        ):
                            existing["source_report"] = str(rp)
                            existing["line"] = lineno
                            existing["title"] = _normalize_issue_line(title_src)
                            existing["context"] = full_ctx[:600]
                            existing["tokens"] = _extract_search_tokens(full_ctx)
            elif sev in {"BLOCKER", "CRITICAL", "MAJOR", "MINOR"}:
                # Only treat as standalone issue when line looks like a list item, heading, or table row
                if re.match(r"^(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+|\|)", stripped):
                    # Skip summary lines like "| BLOCKER | 0 |" or "- [BLOCKER] count: 0"
                    if re.search(r"\|\s*\d+\s*\|", stripped) and len(stripped) < 40:
                        continue
                    unlabeled_counter += 1
                    syn_id = f"UNLABELED-{unlabeled_counter:03d}"
                    issues_by_id[syn_id] = {
                        "id": syn_id,
                        "severity": sev,
                        "source_report": str(rp),
                        "line": lineno,
                        "title": _normalize_issue_line(stripped),
                        "context": stripped[:600],
                        "tokens": _extract_search_tokens(stripped),
                        "r2_status": "PENDING_MANUAL_R2_AUDIT",
                        "mentions": 1,
                    }
                    found_in_report += 1

        report_meta.append(
            {
                "path": str(rp),
                "exists": True,
                "sha256": sha256_file(rp),
                "bytes": rp.stat().st_size,
                "issues_found": found_in_report,
            }
        )

    issues = sorted(
        issues_by_id.values(),
        key=lambda x: (SEVERITY_RANK.get(x["severity"], 999), x["id"]),
    )
    counts_by_sev: Dict[str, int] = {}
    for item in issues:
        s = item["severity"]
        counts_by_sev[s] = counts_by_sev.get(s, 0) + 1

    return {
        "reports": report_meta,
        "total_issues": len(issues),
        "counts_by_severity": counts_by_sev,
        "issues": issues,
    }


def collect_tex_files(main_tex: Path) -> Tuple[List[Path], List[str], List[str]]:
    visited: List[Path] = []
    seen: Set[Path] = set()
    missing_inputs: List[str] = []
    warnings: List[str] = []

    def visit(tex_path: Path) -> None:
        resolved = tex_path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        visited.append(resolved)
        raw = resolved.read_text(encoding="utf-8", errors="replace")
        stripped = strip_latex_comments(raw)
        for m in INPUT_CMD_RE.finditer(stripped):
            target = m.group(1).strip()
            if not target or "\\" in target:
                warnings.append(f"Skipping dynamic input target {target!r} in {resolved.name}")
                continue
            candidates = [resolved.parent / target, main_tex.parent / target]
            if not target.endswith(".tex"):
                candidates.extend([resolved.parent / (target + ".tex"), main_tex.parent / (target + ".tex")])
            found = next((c for c in candidates if c.exists() and c.is_file()), None)
            if found is not None:
                visit(found)
            else:
                missing_inputs.append(f"{target} (from {resolved.name})")

    if main_tex.exists():
        visit(main_tex)
    return visited, missing_inputs, warnings


def parse_graphicspaths(tex_texts: List[str], paper_dir: Path) -> List[Path]:
    paths: List[Path] = [paper_dir]
    for stripped in tex_texts:
        for m in GRAPHICSPATH_RE.finditer(stripped):
            for brace in re.findall(r"\{([^{}]+)\}", m.group(1)):
                p = Path(brace.strip())
                resolved = p if p.is_absolute() else (paper_dir / p)
                paths.append(resolved)
    # Deduplicate preserving order
    unique: List[Path] = []
    seen: Set[str] = set()
    for p in paths:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def resolve_figure_path(raw_target: str, search_dirs: List[Path], source_dir: Path) -> Optional[Path]:
    target = raw_target.strip()
    if not target:
        return None
    dirs = [source_dir] + [d for d in search_dirs if d != source_dir]
    p_target = Path(target)
    if p_target.is_absolute():
        if p_target.exists() and p_target.is_file():
            return p_target.resolve()
        if not p_target.suffix:
            for ext in GRAPHICS_EXTENSIONS:
                cand = Path(str(p_target) + ext)
                if cand.exists() and cand.is_file():
                    return cand.resolve()
        return None

    for d in dirs:
        cand = d / target
        if cand.exists() and cand.is_file():
            return cand.resolve()
        if not cand.suffix:
            for ext in GRAPHICS_EXTENSIONS:
                cand_ext = d / (target + ext)
                if cand_ext.exists() and cand_ext.is_file():
                    return cand_ext.resolve()
    return None


def parse_latex_width_in(options: Optional[str]) -> Optional[float]:
    if not options:
        return None
    m = re.search(r"width\s*=\s*([0-9]*\.?[0-9]+)\s*(\\[A-Za-z]+|in|cm|mm|pt)", options)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "in":
        return val
    if unit == "cm":
        return val / 2.54
    if unit == "mm":
        return val / 25.4
    if unit == "pt":
        return val / 72.27
    if unit == r"\textwidth" or unit == r"\paperwidth":
        return val * DEFAULT_TEXTWIDTH_IN
    if unit == r"\columnwidth" or unit == r"\linewidth":
        return val * DEFAULT_COLUMNWIDTH_IN
    return None


def inspect_figure_file(fig_path: Path, options: Optional[str]) -> Dict[str, Any]:
    ext = fig_path.suffix.lower()
    size_bytes = fig_path.stat().st_size
    info: Dict[str, Any] = {
        "resolved_path": str(fig_path),
        "exists": True,
        "bytes": size_bytes,
        "sha256": sha256_file(fig_path) if size_bytes > 0 else None,
        "extension": ext,
        "format_class": "VECTOR" if ext in VECTOR_EXTENSIONS else ("RASTER" if ext in RASTER_EXTENSIONS else "OTHER"),
        "options": options or "",
        "quality_status": "PASS",
        "notes": [],
    }
    if size_bytes == 0:
        info["quality_status"] = "FAIL"
        info["notes"].append("Figure file is empty (0 bytes).")
        return info

    if ext in VECTOR_EXTENSIONS:
        if ext == ".pdf" and shutil.which("pdfimages"):
            proc = run_cmd([shutil.which("pdfimages"), "-list", str(fig_path)])  # type: ignore[arg-type]
            if proc.returncode == 0:
                lines = proc.stdout.splitlines()
                raster_ppis: List[float] = []
                for line in lines[2:]:
                    parts = line.split()
                    if len(parts) >= 14 and parts[2] == "image":
                        try:
                            w, h = int(parts[3]), int(parts[4])
                            xp, yp = float(parts[12]), float(parts[13])
                            if max(w, h) > 16:
                                raster_ppis.append(min(xp, yp))
                        except ValueError:
                            pass
                if raster_ppis:
                    min_ppi = min(raster_ppis)
                    info["embedded_raster_count"] = len(raster_ppis)
                    info["embedded_min_ppi"] = min_ppi
                    if min_ppi < 250:
                        info["quality_status"] = "WARN"
                        info["notes"].append(f"PDF wrapper contains embedded raster image down to {min_ppi:.0f} ppi.")
        return info

    if ext in RASTER_EXTENSIONS:
        try:
            from PIL import Image  # type: ignore

            with Image.open(fig_path) as im:
                w_px, h_px = im.size
                dpi_meta = im.info.get("dpi")
                info["width_px"] = w_px
                info["height_px"] = h_px
                if dpi_meta and len(dpi_meta) >= 2:
                    info["metadata_dpi"] = [round(float(dpi_meta[0]), 1), round(float(dpi_meta[1]), 1)]
                est_w_in = parse_latex_width_in(options)
                if est_w_in and est_w_in > 0:
                    eff_dpi = round(w_px / est_w_in, 1)
                    info["estimated_display_width_in"] = round(est_w_in, 3)
                    info["estimated_effective_dpi"] = eff_dpi
                    if eff_dpi < 200:
                        info["quality_status"] = "FAIL"
                        info["notes"].append(
                            f"Low estimated effective DPI ({eff_dpi} < 200; prefer vector PDF/EPS or >=300 DPI PNG)."
                        )
                    elif eff_dpi < 300:
                        info["quality_status"] = "WARN"
                        info["notes"].append(
                            f"Sub-300 estimated effective DPI ({eff_dpi}; prefer vector PDF/EPS or >=300 DPI PNG)."
                        )
                elif dpi_meta and min(float(dpi_meta[0]), float(dpi_meta[1])) < 300:
                    info["quality_status"] = "WARN"
                    info["notes"].append(
                        f"Raster metadata DPI {info['metadata_dpi']} < 300 (prefer vector PDF/EPS or >=300 DPI PNG)."
                    )
                elif w_px < 900:
                    info["quality_status"] = "WARN"
                    info["notes"].append(f"Raster width {w_px}px looks low without explicit width option; verify DPI.")
        except ImportError:
            info["notes"].append("PIL unavailable; raster pixel dimensions/DPI not inspected.")
            info["quality_status"] = "WARN"
        except Exception as exc:
            info["quality_status"] = "FAIL"
            info["notes"].append(f"Failed to read raster image: {exc}")
        return info

    info["quality_status"] = "WARN"
    info["notes"].append(f"Unusual figure extension {ext}; prefer vector PDF/EPS or >=300 DPI PNG.")
    return info


def parse_bib_files(bib_paths: List[Path]) -> Tuple[Set[str], List[str], List[Dict[str, Any]]]:
    keys: Set[str] = set()
    duplicate_keys: List[str] = []
    meta: List[Dict[str, Any]] = []
    for bp in bib_paths:
        if not bp.exists():
            continue
        raw = bp.read_text(encoding="utf-8", errors="replace")
        # Ignore % comments only at line starts (URLs in .bib rarely start with %, safe)
        cleaned = "\n".join(line for line in raw.splitlines() if not line.lstrip().startswith("%"))
        local_count = 0
        for m in BIB_ENTRY_RE.finditer(cleaned):
            key = m.group(2).strip()
            local_count += 1
            if key in keys:
                duplicate_keys.append(key)
            keys.add(key)
        meta.append(
            {
                "path": str(bp.resolve()),
                "bytes": bp.stat().st_size,
                "sha256": sha256_file(bp),
                "entry_count": local_count,
            }
        )
    return keys, sorted(set(duplicate_keys)), meta


def analyze_paper(paper_dir: Path, main_tex: Path, pdf_path: Path, repo_root: Path) -> Dict[str, Any]:
    tex_files, missing_inputs, tex_warnings = collect_tex_files(main_tex)
    tex_stripped_map: Dict[Path, str] = {}
    tex_raw_map: Dict[Path, str] = {}
    for tf in tex_files:
        raw = tf.read_text(encoding="utf-8", errors="replace")
        tex_raw_map[tf] = raw
        tex_stripped_map[tf] = strip_latex_comments(raw)

    graphics_dirs = parse_graphicspaths(list(tex_stripped_map.values()), paper_dir)

    # Labels, refs, cites, includegraphics, bib files, placeholders
    labels_seen: Dict[str, List[str]] = {}
    refs_used: List[Dict[str, Any]] = []
    cites_used: List[Dict[str, Any]] = []
    includegraphics_items: List[Dict[str, Any]] = []
    bib_targets: List[Path] = []
    tex_placeholders: List[Dict[str, Any]] = []

    default_bib = paper_dir / "references.bib"
    if default_bib.exists():
        bib_targets.append(default_bib.resolve())

    referenced_fig_paths: Set[Path] = set()

    for tf in tex_files:
        stripped = tex_stripped_map[tf]
        for lineno, line in enumerate(stripped.splitlines(), start=1):
            for m in LABEL_RE.finditer(line):
                lbl = m.group(1).strip()
                labels_seen.setdefault(lbl, []).append(f"{tf.name}:{lineno}")
            for m in REF_RE.finditer(line):
                for lbl in m.group(1).split(","):
                    lbl = lbl.strip()
                    if lbl:
                        refs_used.append({"key": lbl, "file": tf.name, "line": lineno})
            for m in CITE_RE.finditer(line):
                for key in m.group(1).split(","):
                    key = key.strip()
                    if key and key != "*":
                        cites_used.append({"key": key, "file": tf.name, "line": lineno})
            for m in BIB_CMD_RE.finditer(line):
                for entry in m.group(1).split(","):
                    name = entry.strip()
                    if not name:
                        continue
                    cands = [paper_dir / name, tf.parent / name]
                    if not name.endswith(".bib"):
                        cands.extend([paper_dir / (name + ".bib"), tf.parent / (name + ".bib")])
                    found = next((c.resolve() for c in cands if c.exists() and c.is_file()), None)
                    if found and found not in bib_targets:
                        bib_targets.append(found)
            for m in INCLUDEGRAPHICS_RE.finditer(line):
                opts = m.group(1)
                raw_target = m.group(2).strip()
                resolved = resolve_figure_path(raw_target, graphics_dirs, tf.parent)
                rec: Dict[str, Any] = {
                    "target": raw_target,
                    "source_file": tf.name,
                    "line": lineno,
                    "options": opts or "",
                }
                if resolved is None:
                    rec.update(
                        {
                            "exists": False,
                            "resolved_path": None,
                            "bytes": 0,
                            "sha256": None,
                            "format_class": "MISSING",
                            "quality_status": "FAIL",
                            "notes": [f"Target {raw_target!r} not found in search paths {[str(d) for d in graphics_dirs]}."],
                        }
                    )
                else:
                    referenced_fig_paths.add(resolved)
                    rec.update(inspect_figure_file(resolved, opts))
                includegraphics_items.append(rec)
            for code, pat in TEX_PLACEHOLDER_PATTERNS:
                for m in pat.finditer(line):
                    tex_placeholders.append(
                        {
                            "code": code,
                            "file": tf.name,
                            "line": lineno,
                            "match": m.group(0),
                            "snippet": line.strip()[:120],
                        }
                    )

    # Also record any .bib files directly in paper_dir not yet captured
    for bp in sorted(paper_dir.glob("*.bib")):
        rb = bp.resolve()
        if rb not in bib_targets:
            bib_targets.append(rb)

    bib_keys, dup_bib_keys, bib_meta = parse_bib_files(bib_targets)

    duplicate_labels = {k: v for k, v in labels_seen.items() if len(v) > 1}
    undefined_refs = [r for r in refs_used if r["key"] not in labels_seen]
    undefined_cites = [c for c in cites_used if c["key"] not in bib_keys]
    cited_key_set = {c["key"] for c in cites_used}
    unused_bib_keys = sorted(bib_keys - cited_key_set)

    # Artifact SHA-256 manifest
    artifacts: Dict[str, Dict[str, Any]] = {}

    def record_artifact(path: Path, role: str) -> None:
        if not path.exists() or not path.is_file():
            return
        rp = path.resolve()
        try:
            rel = str(rp.relative_to(repo_root.resolve()))
        except ValueError:
            rel = str(rp)
        artifacts[rel] = {
            "path": str(rp),
            "role": role,
            "bytes": rp.stat().st_size,
            "sha256": sha256_file(rp),
        }

    for tf in tex_files:
        record_artifact(tf, "tex")
    for bm in bib_meta:
        record_artifact(Path(bm["path"]), "bib")
    if pdf_path.exists() and pdf_path.is_file():
        record_artifact(pdf_path, "pdf")
    for bbl in sorted(paper_dir.glob("*.bbl")):
        record_artifact(bbl, "bbl")
    for fp in sorted(referenced_fig_paths):
        record_artifact(fp, "figure")

    # PDF quick text & page-count verification
    pdf_info: Dict[str, Any] = {
        "path": str(pdf_path),
        "exists": pdf_path.exists() and pdf_path.is_file(),
        "bytes": pdf_path.stat().st_size if pdf_path.exists() else 0,
        "sha256": sha256_file(pdf_path) if pdf_path.exists() and pdf_path.stat().st_size > 0 else None,
        "pages": None,
        "placeholder_hits": [],
        "warnings": [],
    }
    if pdf_info["exists"] and pdf_info["bytes"] > 0:
        if shutil.which("pdfinfo"):
            proc = run_cmd([shutil.which("pdfinfo"), str(pdf_path)])  # type: ignore[arg-type]
            if proc.returncode == 0:
                m = re.search(r"^Pages:\s*(\d+)", proc.stdout, re.MULTILINE)
                if m:
                    pdf_info["pages"] = int(m.group(1))
        if shutil.which("pdftotext"):
            proc = run_cmd([shutil.which("pdftotext"), "-enc", "UTF-8", str(pdf_path), "-"])  # type: ignore[arg-type]
            if proc.returncode == 0:
                for p_idx, p_text in enumerate(proc.stdout.split("\f"), start=1):
                    for code, pat in PDF_PLACEHOLDER_PATTERNS:
                        for m in pat.finditer(p_text):
                            pdf_info["placeholder_hits"].append(
                                {
                                    "page": p_idx,
                                    "code": code,
                                    "match": m.group(0),
                                    "snippet": re.sub(r"\s+", " ", p_text[max(0, m.start() - 35) : m.end() + 35]).strip(),
                                }
                            )
            else:
                pdf_info["warnings"].append(f"pdftotext failed: {proc.stderr.strip()}")
        else:
            pdf_info["warnings"].append("pdftotext unavailable; PDF placeholder scan skipped.")
    else:
        pdf_info["warnings"].append("PDF missing or empty.")

    # Optional log scan if a .log exists alongside main.pdf
    log_warnings: List[str] = []
    candidate_log = pdf_path.with_suffix(".log")
    if candidate_log.exists():
        log_txt = candidate_log.read_text(encoding="utf-8", errors="replace")
        for line in log_txt.splitlines():
            if any(
                tok in line
                for tok in (
                    "Undefined control sequence",
                    "Reference `",
                    "Citation `",
                    "multiply defined",
                    "LaTeX Warning: There were undefined",
                    "Overfull \\hbox",
                )
            ):
                log_warnings.append(line.strip()[:200])

    # Orphan figure discovery under paper_dir/figures or repo_root/figures (informational only)
    orphan_figures: List[str] = []
    for fig_dir in (paper_dir / "figures", repo_root / "figures"):
        if fig_dir.exists() and fig_dir.is_dir():
            for fp in sorted(fig_dir.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in GRAPHICS_EXTENSIONS:
                    if fp.resolve() not in referenced_fig_paths:
                        orphan_figures.append(str(fp.resolve()))

    fig_failures = [f for f in includegraphics_items if f["quality_status"] == "FAIL"]
    fig_warnings = [f for f in includegraphics_items if f["quality_status"] == "WARN"]

    return {
        "paper_dir": str(paper_dir),
        "main_tex": str(main_tex),
        "tex_files": [str(p) for p in tex_files],
        "missing_inputs": missing_inputs,
        "tex_warnings": tex_warnings,
        "bib_files": bib_meta,
        "pdf": pdf_info,
        "latex_log_present": candidate_log.exists(),
        "latex_log_warnings": log_warnings[:60],
        "graphics_search_paths": [str(p) for p in graphics_dirs],
        "figures": {
            "total_includegraphics": len(includegraphics_items),
            "unique_files_resolved": len(referenced_fig_paths),
            "failures": len(fig_failures),
            "warnings": len(fig_warnings),
            "items": includegraphics_items,
            "orphan_figures_informational": orphan_figures,
        },
        "latex_integrity": {
            "labels_total": sum(len(v) for v in labels_seen.values()),
            "unique_labels": len(labels_seen),
            "duplicate_labels": duplicate_labels,
            "refs_total": len(refs_used),
            "undefined_refs": undefined_refs,
            "cites_total": len(cites_used),
            "bib_entries_total": len(bib_keys),
            "duplicate_bib_keys": dup_bib_keys,
            "undefined_cites": undefined_cites,
            "unused_bib_keys_count": len(unused_bib_keys),
            "unused_bib_keys": unused_bib_keys,
            "tex_placeholders": tex_placeholders,
        },
        "artifacts": artifacts,
    }


def _load_baseline_hashes(baseline_path: Path) -> Dict[str, str]:
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    candidates: List[Any] = []
    if isinstance(data, dict):
        if isinstance(data.get("paper_audit"), dict) and isinstance(data["paper_audit"].get("artifacts"), dict):
            candidates.append(data["paper_audit"]["artifacts"])
        if isinstance(data.get("artifacts"), dict):
            candidates.append(data["artifacts"])
        if isinstance(data.get("files"), dict):
            candidates.append(data["files"])
    for mapping in candidates:
        for k, v in mapping.items():
            if isinstance(v, dict) and isinstance(v.get("sha256"), str):
                out[str(k)] = v["sha256"]
            elif isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{64}", v):
                out[str(k)] = v.lower()
        return out
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{64}", v):
                out[str(k)] = v.lower()
    return out


def compare_baseline(baseline_path: Optional[Path], current_artifacts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if baseline_path is None:
        return {"provided": False, "path": None}
    if not baseline_path.exists():
        return {"provided": True, "path": str(baseline_path), "error": "Baseline manifest file not found."}
    base = _load_baseline_hashes(baseline_path)
    curr = {k: v["sha256"] for k, v in current_artifacts.items()}
    modified = sorted(k for k in base.keys() & curr.keys() if base[k].lower() != curr[k].lower())
    unchanged = sorted(k for k in base.keys() & curr.keys() if base[k].lower() == curr[k].lower())
    added = sorted(curr.keys() - base.keys())
    removed = sorted(base.keys() - curr.keys())
    return {
        "provided": True,
        "path": str(baseline_path),
        "baseline_count": len(base),
        "current_count": len(curr),
        "modified": modified,
        "unchanged": unchanged,
        "added": added,
        "removed": removed,
    }


def collect_regressions(paper_audit: Dict[str, Any]) -> List[Dict[str, str]]:
    regs: List[Dict[str, str]] = []
    if not paper_audit["pdf"]["exists"] or paper_audit["pdf"]["bytes"] == 0:
        regs.append({"severity": "HIGH", "code": "PDF_MISSING", "message": "Target PDF missing or empty."})
    if paper_audit["missing_inputs"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "MISSING_TEX_INPUT",
                "message": f"Missing \\input/\\include targets: {paper_audit['missing_inputs']}",
            }
        )
    li = paper_audit["latex_integrity"]
    if li["duplicate_labels"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "DUPLICATE_LABELS",
                "message": f"Duplicate LaTeX labels: {list(li['duplicate_labels'].keys())}",
            }
        )
    if li["undefined_refs"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "UNDEFINED_REFS",
                "message": f"Undefined LaTeX refs: {[r['key'] for r in li['undefined_refs'][:20]]}",
            }
        )
    if li["duplicate_bib_keys"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "DUPLICATE_BIB_KEYS",
                "message": f"Duplicate BibTeX keys: {li['duplicate_bib_keys']}",
            }
        )
    if li["undefined_cites"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "UNDEFINED_CITES",
                "message": f"Undefined citations in .tex: {[c['key'] for c in li['undefined_cites'][:20]]}",
            }
        )
    if li["tex_placeholders"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "TEX_PLACEHOLDERS",
                "message": f"Found {len(li['tex_placeholders'])} placeholder token(s) in .tex sources.",
            }
        )
    if paper_audit["figures"]["failures"] > 0:
        bad = [f["target"] for f in paper_audit["figures"]["items"] if f["quality_status"] == "FAIL"]
        regs.append(
            {
                "severity": "HIGH",
                "code": "FIGURE_FAILURES",
                "message": f"{paper_audit['figures']['failures']} figure(s) failed existence/size/DPI check: {bad}",
            }
        )
    if paper_audit["figures"]["warnings"] > 0:
        warned = [f["target"] for f in paper_audit["figures"]["items"] if f["quality_status"] == "WARN"]
        regs.append(
            {
                "severity": "WARN",
                "code": "FIGURE_QUALITY_WARNINGS",
                "message": f"{paper_audit['figures']['warnings']} figure(s) have quality/DPI warnings: {warned}",
            }
        )
    if paper_audit["pdf"]["placeholder_hits"]:
        regs.append(
            {
                "severity": "HIGH",
                "code": "PDF_PLACEHOLDER_HITS",
                "message": f"Found {len(paper_audit['pdf']['placeholder_hits'])} placeholder/error hit(s) in PDF text.",
            }
        )
    return regs


def render_markdown_checklist(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    summ = report["summary"]
    r1 = report["r1_parsed"]
    pa = report["paper_audit"]
    li = pa["latex_integrity"]
    lines.append("# Round 2 Verification Checklist (Auto-Generated)")
    lines.append("")
    lines.append(f"- Generated (UTC): `{report['generated_at_utc']}`")
    lines.append(f"- Automated gate status: **{summ['auto_gate_status']}** (high_regressions={summ['high_regressions']}, warn_regressions={summ['warn_regressions']})")
    lines.append(f"- Round 1 issues parsed: **{r1['total_issues']}** ({r1['counts_by_severity']})")
    lines.append(f"- PDF: `{pa['pdf']['path']}` ({pa['pdf']['pages']} pages, {pa['pdf']['bytes']} bytes, sha256=`{str(pa['pdf']['sha256'])[:16]}...`)")
    lines.append("")
    lines.append("## 1. Automated Regression Checks")
    lines.append("")
    if not report["regressions"]:
        lines.append("- [x] **PASS**: Zero automated LaTeX, BibTeX, figure, or PDF placeholder regressions detected.")
    else:
        for reg in report["regressions"]:
            lines.append(f"- [ ] **[{reg['severity']}] {reg['code']}**: {reg['message']}")
    lines.append("")
    lines.append(
        f"- Labels: {li['unique_labels']} unique (dups={len(li['duplicate_labels'])}) | "
        f"Refs: {li['refs_total']} (undef={len(li['undefined_refs'])}) | "
        f"Cites: {li['cites_total']} / {li['bib_entries_total']} bib entries "
        f"(undef={len(li['undefined_cites'])}, dup_bib={len(li['duplicate_bib_keys'])}, unused={li['unused_bib_keys_count']})"
    )
    lines.append("")
    lines.append("## 2. Included Figures Audit")
    lines.append("")
    lines.append("| Target | Format | Bytes | Quality | Notes |")
    lines.append("|---|---|---:|---|---|")
    for fig in pa["figures"]["items"]:
        note = "; ".join(fig.get("notes", [])) or "OK"
        lines.append(
            f"| `{fig['target']}` | {fig['format_class']} | {fig['bytes']} | **{fig['quality_status']}** | {note} |"
        )
    if not pa["figures"]["items"]:
        lines.append("| *(none found)* | - | 0 | INFO | No `\\includegraphics` commands detected |")
    lines.append("")

    bd = report["baseline_diff"]
    if bd.get("provided"):
        lines.append("## 3. Baseline SHA-256 Diff")
        lines.append("")
        if "error" in bd:
            lines.append(f"- ERROR: {bd['error']}")
        else:
            lines.append(
                f"- Modified: {len(bd['modified'])} | Unchanged: {len(bd['unchanged'])} | "
                f"Added: {len(bd['added'])} | Removed: {len(bd['removed'])}"
            )
            for label in ("modified", "added", "removed"):
                if bd[label]:
                    lines.append(f"  - **{label}**: {', '.join(f'`{p}`' for p in bd[label])}")
        lines.append("")

    lines.append("## 4. Round 1 Issue Closure Checklist (Manual R2 Independent Verification)")
    lines.append("")
    lines.append("| Check | ID | Severity | Source | Summary | R2 Status |")
    lines.append("|---|---|---|---|---|---|")
    for iss in r1["issues"]:
        title_esc = iss["title"].replace("|", "\\|")
        src_name = Path(iss["source_report"]).name
        lines.append(
            f"| [ ] | `{iss['id']}` | {iss['severity']} | `{src_name}:{iss['line']}` | {title_esc} | `{iss['r2_status']}` |"
        )
    if not r1["issues"]:
        lines.append("| - | *(none)* | - | - | No Round 1 issues parsed | - |")
    lines.append("")
    lines.append("## 5. Final Artifact SHA-256 Manifest")
    lines.append("")
    lines.append("| Artifact | Role | Bytes | SHA-256 |")
    lines.append("|---|---|---:|---|")
    for rel, info in sorted(pa["artifacts"].items()):
        lines.append(f"| `{rel}` | {info['role']} | {info['bytes']} | `{info['sha256']}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Round 1 -> Round 2 paper patches, figure quality, cross-refs, and SHA-256 manifest."
    )
    parser.add_argument(
        "--r1-reports",
        type=Path,
        nargs="+",
        required=True,
        help="Paths to one or more Round 1 audit report markdown/text files.",
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=Path("/Users/gavin/Desktop/deducing/paper"),
        help="Path to paper directory containing main.tex and references.bib.",
    )
    parser.add_argument(
        "--main-tex",
        type=Path,
        default=None,
        help="Optional explicit path to main.tex (defaults to <paper-dir>/main.tex).",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("/Users/gavin/Desktop/deducing/paper/main.pdf"),
        help="Path to compiled PDF.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repo root for relative manifest paths (defaults to parent of paper-dir if named 'paper').",
    )
    parser.add_argument(
        "--baseline-manifest",
        type=Path,
        default=None,
        help="Optional JSON baseline manifest (prior verifier output or {path: sha256} map).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write full JSON checklist.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown verification checklist.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any HIGH-severity automated regression is found.",
    )
    args = parser.parse_args()

    paper_dir = args.paper_dir.expanduser().resolve()
    main_tex = args.main_tex.expanduser().resolve() if args.main_tex else (paper_dir / "main.tex")
    pdf_path = args.pdf.expanduser().resolve()
    repo_root = (
        args.repo_root.expanduser().resolve()
        if args.repo_root
        else (paper_dir.parent if paper_dir.name == "paper" else paper_dir)
    )
    r1_reports = [p.expanduser().resolve() for p in args.r1_reports]
    baseline_path = args.baseline_manifest.expanduser().resolve() if args.baseline_manifest else None

    if not paper_dir.exists() or not paper_dir.is_dir():
        print(f"ERROR: paper-dir does not exist: {paper_dir}", file=sys.stderr)
        return 2
    if not main_tex.exists():
        print(f"ERROR: main.tex not found: {main_tex}", file=sys.stderr)
        return 2

    r1_parsed = parse_r1_reports(r1_reports)
    paper_audit = analyze_paper(paper_dir, main_tex, pdf_path, repo_root)
    baseline_diff = compare_baseline(baseline_path, paper_audit["artifacts"])
    regressions = collect_regressions(paper_audit)

    high_regs = sum(1 for r in regressions if r["severity"] == "HIGH")
    warn_regs = sum(1 for r in regressions if r["severity"] != "HIGH")
    auto_gate = "FAIL" if high_regs > 0 else ("WARN" if warn_regs > 0 else "PASS")

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "r1_parsed": r1_parsed,
        "paper_audit": paper_audit,
        "baseline_diff": baseline_diff,
        "regressions": regressions,
        "summary": {
            "auto_gate_status": auto_gate,
            "high_regressions": high_regs,
            "warn_regressions": warn_regs,
            "r1_total_issues": r1_parsed["total_issues"],
            "r1_counts_by_severity": r1_parsed["counts_by_severity"],
            "artifacts_hashed": len(paper_audit["artifacts"]),
            "figures_total": paper_audit["figures"]["total_includegraphics"],
            "figures_failed": paper_audit["figures"]["failures"],
        },
    }

    if args.out_json:
        out_json = args.out_json.expanduser().resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = render_markdown_checklist(report)
    if args.out_md:
        out_md = args.out_md.expanduser().resolve()
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md + "\n", encoding="utf-8")

    print(md)
    if args.out_json:
        print(f"JSON written: {args.out_json.expanduser().resolve()}")
    if args.out_md:
        print(f"MD written:   {args.out_md.expanduser().resolve()}")

    if args.strict and high_regs > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
