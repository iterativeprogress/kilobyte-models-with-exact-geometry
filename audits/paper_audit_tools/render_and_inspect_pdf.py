#!/usr/bin/env python3
"""Independent PDF rendering, metadata/font/text auditing, and visual sanity tool.

Designed for Round 2 publication-grade visual QA of LaTeX-compiled PDFs without
polluting the repository tree (defaults to rendering under /tmp/...).

Example:
    python3 -B render_and_inspect_pdf.py \
        --pdf /Users/gavin/Desktop/deducing/paper/main.pdf \
        --out-dir /tmp/deducing_pdf_pages \
        --dpi 200 \
        --out-json /tmp/deducing_pdf_pages/report.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CLI_TOOLS = [
    "pdftoppm",
    "pdfinfo",
    "pdftotext",
    "pdffonts",
    "pdfimages",
    "gs",
    "qpdf",
    "mutool",
    "magick",
    "convert",
]

PYTHON_PACKAGES = [
    "PIL",
    "numpy",
    "pypdf",
    "PyPDF2",
    "fitz",
    "pdfplumber",
    "pdfminer",
    "pypdfium2",
]

CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\ufffe\uffff]")

TEXT_PATTERNS: List[Tuple[str, str, str, re.Pattern[str]]] = [
    ("unresolved_citation", "HIGH", "Unresolved citation marker [?]", re.compile(r"\[\?\]")),
    ("unresolved_ref", "HIGH", "Unresolved reference marker ??", re.compile(r"\?{2,}")),
    ("todo_marker", "HIGH", "TODO marker in PDF text", re.compile(r"\bTODO\b")),
    ("tbd_marker", "HIGH", "TBD marker in PDF text", re.compile(r"\bTBD\b")),
    ("fixme_marker", "HIGH", "FIXME marker in PDF text", re.compile(r"\bFIXME\b")),
    ("xxx_marker", "MEDIUM", "XXX placeholder marker in PDF text", re.compile(r"\bXXX\b")),
    ("nan_value", "HIGH", "NaN value in PDF text", re.compile(r"(?<![A-Za-z])NaN(?![A-Za-z])")),
    ("undefined_token", "HIGH", "'undefined' token in PDF text", re.compile(r"\bundefined\b", re.IGNORECASE)),
    (
        "latex_error_phrase",
        "HIGH",
        "LaTeX error / undefined sequence text",
        re.compile(r"Undefined control sequence|LaTeX Error|Fatal error occurred|No pages of output"),
    ),
    (
        "raw_latex_command",
        "HIGH",
        "Raw LaTeX command leaked into PDF text",
        re.compile(r"\\(?:cite[a-z]*|ref|eqref|autoref|cref|Cref|label|includegraphics|textbf|emph)\{"),
    ),
    ("error_word", "INFO", "Word 'Error' (review for genuine error vs. metric term)", re.compile(r"\bError\b")),
]

PAGE_SIZE_RE = re.compile(
    r"^\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts(?:\s*\(([^)]+)\))?",
    re.IGNORECASE,
)


def run_cmd(cmd: List[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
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


def first_version_line(cmd: List[str]) -> Optional[str]:
    try:
        proc = run_cmd(cmd, timeout=10)
    except Exception:
        return None
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if not combined:
        return None
    for line in combined.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def detect_toolchain() -> Dict[str, Any]:
    cli: Dict[str, Dict[str, Any]] = {}
    version_flags = {
        "pdftoppm": ["-v"],
        "pdfinfo": ["-v"],
        "pdftotext": ["-v"],
        "pdffonts": ["-v"],
        "pdfimages": ["-v"],
        "gs": ["--version"],
        "qpdf": ["--version"],
        "mutool": ["-v"],
        "magick": ["-version"],
        "convert": ["-version"],
    }
    for name in CLI_TOOLS:
        path = shutil.which(name)
        version = first_version_line([path, *version_flags[name]]) if path else None
        cli[name] = {"available": bool(path), "path": path, "version": version}

    py_pkgs: Dict[str, Dict[str, Any]] = {}
    for mod_name in PYTHON_PACKAGES:
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            py_pkgs[mod_name] = {"available": False, "version": None}
            continue
        version: Optional[str] = None
        try:
            mod = __import__(mod_name)
            version = str(getattr(mod, "__version__", getattr(mod, "VERSION", "unknown")))
        except Exception as exc:
            py_pkgs[mod_name] = {"available": False, "version": None, "error": str(exc)}
            continue
        py_pkgs[mod_name] = {"available": True, "version": version}

    return {
        "python_version": sys.version.split()[0],
        "cli": cli,
        "python_packages": py_pkgs,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_pdfinfo(pdf_path: Path, toolchain: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "source": None,
        "pages": None,
        "pdf_version": None,
        "page_size_raw": None,
        "page_width_pts": None,
        "page_height_pts": None,
        "page_width_in": None,
        "page_height_in": None,
        "mixed_page_sizes": False,
        "per_page_sizes_pts": [],
        "raw_fields": {},
        "warnings": [],
    }
    if toolchain["cli"]["pdfinfo"]["available"]:
        proc = run_cmd([toolchain["cli"]["pdfinfo"]["path"], str(pdf_path)])
        if proc.returncode == 0:
            meta["source"] = "pdfinfo"
            fields: Dict[str, str] = {}
            for line in proc.stdout.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                fields[k.strip()] = v.strip()
            meta["raw_fields"] = fields
            if "Pages" in fields:
                try:
                    meta["pages"] = int(fields["Pages"])
                except ValueError:
                    pass
            meta["pdf_version"] = fields.get("PDF version")
            if "Page size" in fields:
                meta["page_size_raw"] = fields["Page size"]
                m = PAGE_SIZE_RE.match(fields["Page size"])
                if m:
                    w = float(m.group(1))
                    h = float(m.group(2))
                    meta["page_width_pts"] = w
                    meta["page_height_pts"] = h
                    meta["page_width_in"] = round(w / 72.0, 4)
                    meta["page_height_in"] = round(h / 72.0, 4)
            # Check per-page sizes for mixed layouts
            if meta["pages"] and meta["pages"] > 1:
                proc_all = run_cmd(
                    [toolchain["cli"]["pdfinfo"]["path"], "-f", "1", "-l", str(meta["pages"]), str(pdf_path)]
                )
                if proc_all.returncode == 0:
                    sizes: List[Tuple[float, float]] = []
                    for line in proc_all.stdout.splitlines():
                        m = re.match(r"Page\s+\d+\s+size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts", line)
                        if m:
                            sizes.append((float(m.group(1)), float(m.group(2))))
                    if sizes:
                        meta["per_page_sizes_pts"] = [[w, h] for w, h in sizes]
                        rounded = {(round(w, 1), round(h, 1)) for w, h in sizes}
                        if len(rounded) > 1:
                            meta["mixed_page_sizes"] = True
                            meta["warnings"].append(f"Mixed page sizes detected: {sorted(rounded)}")
            return meta
        meta["warnings"].append(f"pdfinfo failed (rc={proc.returncode}): {proc.stderr.strip()}")

    # Fallbacks
    if toolchain["cli"]["qpdf"]["available"]:
        proc = run_cmd([toolchain["cli"]["qpdf"]["path"], "--show-npages", str(pdf_path)])
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            meta["source"] = "qpdf"
            meta["pages"] = int(proc.stdout.strip())
            return meta

    if toolchain["python_packages"]["fitz"]["available"]:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        meta["source"] = "fitz"
        meta["pages"] = len(doc)
        meta["pdf_version"] = (doc.metadata or {}).get("format")
        if len(doc) > 0:
            rect = doc[0].rect
            meta["page_width_pts"] = float(rect.width)
            meta["page_height_pts"] = float(rect.height)
            meta["page_width_in"] = round(rect.width / 72.0, 4)
            meta["page_height_in"] = round(rect.height / 72.0, 4)
            sizes = [(round(p.rect.width, 1), round(p.rect.height, 1)) for p in doc]
            meta["per_page_sizes_pts"] = [list(s) for s in sizes]
            meta["mixed_page_sizes"] = len(set(sizes)) > 1
        doc.close()
        return meta

    for pkg in ("pypdf", "PyPDF2"):
        if toolchain["python_packages"][pkg]["available"]:
            mod = __import__(pkg)
            reader = mod.PdfReader(str(pdf_path))
            meta["source"] = pkg
            meta["pages"] = len(reader.pages)
            if reader.pages:
                box = reader.pages[0].mediabox
                w, h = float(box.width), float(box.height)
                meta["page_width_pts"] = w
                meta["page_height_pts"] = h
                meta["page_width_in"] = round(w / 72.0, 4)
                meta["page_height_in"] = round(h / 72.0, 4)
            return meta

    meta["warnings"].append("No metadata extractor (pdfinfo/qpdf/fitz/pypdf) available.")
    return meta


def check_pdf_structure(pdf_path: Path, toolchain: Dict[str, Any]) -> Dict[str, Any]:
    if not toolchain["cli"]["qpdf"]["available"]:
        return {"available": False, "ok": None, "output": None}
    proc = run_cmd([toolchain["cli"]["qpdf"]["path"], "--check", str(pdf_path)])
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return {
        "available": True,
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
        "warnings_only": proc.returncode == 3,
        "output": combined[:4000],
    }


def _slice_column_spans(sep_line: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"-+", sep_line):
        spans.append((m.start(), m.end()))
    return spans


def audit_fonts(pdf_path: Path, toolchain: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "available": False,
        "source": None,
        "total_fonts": 0,
        "embedded_count": 0,
        "non_embedded_fonts": [],
        "type3_fonts": [],
        "missing_tounicode_fonts": [],
        "fonts": [],
        "flags": [],
    }
    if not toolchain["cli"]["pdffonts"]["available"]:
        result["flags"].append({"severity": "WARN", "message": "pdffonts unavailable; font embedding not checked."})
        return result

    proc = run_cmd([toolchain["cli"]["pdffonts"]["path"], str(pdf_path)])
    if proc.returncode != 0:
        result["flags"].append(
            {"severity": "WARN", "message": f"pdffonts failed (rc={proc.returncode}): {proc.stderr.strip()}"}
        )
        return result

    result["available"] = True
    result["source"] = "pdffonts"
    lines = proc.stdout.splitlines()
    if len(lines) < 2:
        return result

    header_line = lines[0]
    sep_line = lines[1]
    if not set(sep_line.replace(" ", "")) <= {"-"}:
        result["flags"].append({"severity": "WARN", "message": "Unexpected pdffonts header format."})
        return result

    spans = _slice_column_spans(sep_line)
    headers = [header_line[s:e].strip().lower() for s, e in spans]
    # Handle case where font name extends past dashed header width (pdffonts pads dynamically,
    # and shifts subsequent columns? Actually pdffonts expands columns to match separator line).
    fonts: List[Dict[str, str]] = []
    for row in lines[2:]:
        if not row.strip():
            continue
        entry: Dict[str, str] = {}
        for idx, (col_name, (s, e)) in enumerate(zip(headers, spans)):
            if idx == len(spans) - 1:
                entry[col_name] = row[s:].strip()
            else:
                entry[col_name] = row[s:e].strip()
        fonts.append(entry)

    result["fonts"] = fonts
    result["total_fonts"] = len(fonts)
    for f in fonts:
        name = f.get("name", "<unnamed>")
        ftype = f.get("type", "")
        emb = f.get("emb", "").lower()
        uni = f.get("uni", "").lower()
        if emb == "yes":
            result["embedded_count"] += 1
        elif emb == "no":
            result["non_embedded_fonts"].append({"name": name, "type": ftype, "object_id": f.get("object id", "")})
            result["flags"].append(
                {"severity": "HIGH", "code": "NON_EMBEDDED_FONT", "message": f"Non-embedded font: {name} ({ftype})"}
            )
        if "type 3" in ftype.lower():
            result["type3_fonts"].append({"name": name, "type": ftype, "object_id": f.get("object id", "")})
            result["flags"].append(
                {"severity": "HIGH", "code": "TYPE3_FONT", "message": f"Type 3 (bitmap) font detected: {name}"}
            )
        if uni == "no":
            result["missing_tounicode_fonts"].append({"name": name, "type": ftype})
    return result


def audit_embedded_images(pdf_path: Path, toolchain: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "available": False,
        "total_images": 0,
        "low_dpi_images": [],
        "images": [],
    }
    if not toolchain["cli"]["pdfimages"]["available"]:
        return result
    proc = run_cmd([toolchain["cli"]["pdfimages"]["path"], "-list", str(pdf_path)])
    if proc.returncode != 0:
        return result
    result["available"] = True
    lines = proc.stdout.splitlines()
    if len(lines) < 3:
        return result
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 14:
            continue
        try:
            page = int(parts[0])
            num = int(parts[1])
            img_type = parts[2]
            width = int(parts[3])
            height = int(parts[4])
            x_ppi = float(parts[12])
            y_ppi = float(parts[13])
        except ValueError:
            continue
        rec = {
            "page": page,
            "num": num,
            "type": img_type,
            "width_px": width,
            "height_px": height,
            "x_ppi": x_ppi,
            "y_ppi": y_ppi,
        }
        result["images"].append(rec)
        # Skip tiny mask/decorative pixels (<= 16px)
        if img_type in {"image"} and max(width, height) > 16 and min(x_ppi, y_ppi) < 250:
            severity = "HIGH" if min(x_ppi, y_ppi) < 150 else "WARN"
            result["low_dpi_images"].append({**rec, "severity": severity})
    result["total_images"] = len(result["images"])
    return result


def extract_text_pages(pdf_path: Path, toolchain: Dict[str, Any]) -> Tuple[Optional[str], List[str], List[str]]:
    warnings: List[str] = []
    if toolchain["cli"]["pdftotext"]["available"]:
        proc = run_cmd([toolchain["cli"]["pdftotext"]["path"], "-enc", "UTF-8", str(pdf_path), "-"])
        if proc.returncode == 0:
            raw = proc.stdout
            pages = raw.split("\f")
            # pdftotext appends trailing form-feed after last page
            if pages and pages[-1] == "":
                pages = pages[:-1]
            return "pdftotext", pages, warnings
        warnings.append(f"pdftotext failed (rc={proc.returncode}): {proc.stderr.strip()}")

    if toolchain["python_packages"]["fitz"]["available"]:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "fitz", pages, warnings

    for pkg in ("pypdf", "PyPDF2"):
        if toolchain["python_packages"][pkg]["available"]:
            mod = __import__(pkg)
            reader = mod.PdfReader(str(pdf_path))
            pages = [(p.extract_text() or "") for p in reader.pages]
            return pkg, pages, warnings

    warnings.append("No text extractor (pdftotext/fitz/pypdf) available.")
    return None, [], warnings


def _make_snippet(text: str, start: int, end: int, radius: int = 45) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    snippet = text[lo:hi].replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", snippet).strip()


def scan_text(pdf_path: Path, toolchain: Dict[str, Any]) -> Dict[str, Any]:
    source, pages, warnings = extract_text_pages(pdf_path, toolchain)
    findings: List[Dict[str, Any]] = []
    counts_by_code: Dict[str, int] = {}
    per_page_chars: List[int] = []
    total_words = 0

    for page_idx, page_text in enumerate(pages, start=1):
        per_page_chars.append(len(page_text.strip()))
        total_words += len(page_text.split())
        for code, severity, desc, pattern in TEXT_PATTERNS:
            for m in pattern.finditer(page_text):
                counts_by_code[code] = counts_by_code.get(code, 0) + 1
                if len([f for f in findings if f["code"] == code]) < 50:
                    findings.append(
                        {
                            "code": code,
                            "severity": severity,
                            "page": page_idx,
                            "match": m.group(0),
                            "description": desc,
                            "snippet": _make_snippet(page_text, m.start(), m.end()),
                        }
                    )
        for m in CONTROL_CHAR_RE.finditer(page_text):
            ch = m.group(0)
            counts_by_code["garbled_control_char"] = counts_by_code.get("garbled_control_char", 0) + 1
            if len([f for f in findings if f["code"] == "garbled_control_char"]) < 50:
                findings.append(
                    {
                        "code": "garbled_control_char",
                        "severity": "HIGH",
                        "page": page_idx,
                        "match": f"U+{ord(ch):04X}",
                        "description": "Garbled control or replacement character in extracted text",
                        "snippet": _make_snippet(page_text, m.start(), m.end()),
                    }
                )

    high_count = sum(v for k, v in counts_by_code.items() if k not in {"error_word", "xxx_marker"})
    return {
        "available": source is not None,
        "source": source,
        "pages_extracted": len(pages),
        "total_words": total_words,
        "per_page_nonspace_chars": per_page_chars,
        "counts_by_code": counts_by_code,
        "high_severity_total": high_count,
        "findings": findings,
        "warnings": warnings,
    }


def _clean_old_rendered_pages(out_dir: Path) -> int:
    removed = 0
    for item in out_dir.iterdir():
        if item.is_file() and re.match(r"^page[-_]\d+\.png$", item.name):
            item.unlink()
            removed += 1
    return removed


def _normalize_rendered_names(out_dir: Path, prefix: str, pad_width: int) -> List[Path]:
    raw_files = sorted(out_dir.glob(f"{prefix}-*.png"))
    if not raw_files:
        raw_files = sorted(out_dir.glob(f"{prefix}_*.png"))
    numbered: List[Tuple[int, Path]] = []
    for p in raw_files:
        m = re.search(r"(\d+)\.png$", p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort(key=lambda t: t[0])

    # Move through temp names first to prevent any collision
    staged: List[Tuple[int, Path]] = []
    for idx, p in numbered:
        tmp = out_dir / f".__tmp_render_{idx:0{pad_width}d}.png"
        p.rename(tmp)
        staged.append((idx, tmp))

    final_paths: List[Path] = []
    for idx, tmp in staged:
        dst = out_dir / f"page_{idx:0{pad_width}d}.png"
        tmp.rename(dst)
        final_paths.append(dst)
    return final_paths


def render_pages(
    pdf_path: Path,
    out_dir: Path,
    dpi: int,
    expected_pages: Optional[int],
    toolchain: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    removed_stale = _clean_old_rendered_pages(out_dir)
    pad_width = max(2, len(str(expected_pages or 99)))
    prefix = "__rawpage"

    renderer_used: Optional[str] = None
    rendered_paths: List[Path] = []
    errors: List[str] = []

    if toolchain["cli"]["pdftoppm"]["available"]:
        cmd = [
            toolchain["cli"]["pdftoppm"]["path"],
            "-png",
            "-r",
            str(dpi),
            str(pdf_path),
            str(out_dir / prefix),
        ]
        proc = run_cmd(cmd, timeout=300)
        if proc.returncode == 0:
            renderer_used = "pdftoppm"
            rendered_paths = _normalize_rendered_names(out_dir, prefix, pad_width)
        else:
            errors.append(f"pdftoppm failed (rc={proc.returncode}): {proc.stderr.strip()}")

    if not rendered_paths and toolchain["python_packages"]["fitz"]["available"]:
        try:
            import fitz  # type: ignore

            doc = fitz.open(str(pdf_path))
            pad_width = max(2, len(str(len(doc))))
            scale = dpi / 72.0
            mat = fitz.Matrix(scale, scale)
            for i, page in enumerate(doc, start=1):
                pix = page.get_pixmap(matrix=mat, alpha=False)
                dst = out_dir / f"page_{i:0{pad_width}d}.png"
                pix.save(str(dst))
                rendered_paths.append(dst)
            doc.close()
            renderer_used = "fitz"
        except Exception as exc:
            errors.append(f"fitz render failed: {exc}")

    if not rendered_paths and toolchain["python_packages"]["pypdfium2"]["available"]:
        try:
            import pypdfium2 as pdfium  # type: ignore

            pdf = pdfium.PdfDocument(str(pdf_path))
            pad_width = max(2, len(str(len(pdf))))
            scale = dpi / 72.0
            for i in range(len(pdf)):
                page = pdf[i]
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                dst = out_dir / f"page_{i + 1:0{pad_width}d}.png"
                pil_img.save(str(dst))
                rendered_paths.append(dst)
            renderer_used = "pypdfium2"
        except Exception as exc:
            errors.append(f"pypdfium2 render failed: {exc}")

    if not rendered_paths and toolchain["cli"]["gs"]["available"]:
        out_pattern = str(out_dir / f"{prefix}-%04d.png")
        cmd = [
            toolchain["cli"]["gs"]["path"],
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=png16m",
            f"-r{dpi}",
            f"-sOutputFile={out_pattern}",
            str(pdf_path),
        ]
        proc = run_cmd(cmd, timeout=300)
        if proc.returncode == 0:
            renderer_used = "gs"
            rendered_paths = _normalize_rendered_names(out_dir, prefix, pad_width)
        else:
            errors.append(f"gs render failed (rc={proc.returncode}): {proc.stderr.strip()}")

    if not rendered_paths and toolchain["cli"]["mutool"]["available"]:
        out_pattern = str(out_dir / f"{prefix}-%04d.png")
        cmd = [
            toolchain["cli"]["mutool"]["path"],
            "draw",
            "-r",
            str(dpi),
            "-o",
            out_pattern,
            str(pdf_path),
        ]
        proc = run_cmd(cmd, timeout=300)
        if proc.returncode == 0:
            renderer_used = "mutool"
            rendered_paths = _normalize_rendered_names(out_dir, prefix, pad_width)
        else:
            errors.append(f"mutool render failed (rc={proc.returncode}): {proc.stderr.strip()}")

    # Re-pad cleanly if expected_pages was None and rendered >= 100
    if rendered_paths and expected_pages is None and len(rendered_paths) >= 100:
        new_pad = len(str(len(rendered_paths)))
        renamed: List[Path] = []
        for idx, p in enumerate(rendered_paths, start=1):
            dst = out_dir / f"page_{idx:0{new_pad}d}.png"
            if p != dst:
                p.rename(dst)
            renamed.append(dst)
        rendered_paths = renamed

    page_count_match = (expected_pages is None) or (len(rendered_paths) == expected_pages)
    return {
        "renderer": renderer_used,
        "dpi_requested": dpi,
        "out_dir": str(out_dir),
        "removed_stale_pngs": removed_stale,
        "rendered_count": len(rendered_paths),
        "expected_pages": expected_pages,
        "page_count_match": page_count_match,
        "pages": [str(p) for p in rendered_paths],
        "errors": errors,
    }


def _hist_non_white(hist: List[int], threshold: int) -> int:
    # threshold exclusive: pixels with luminance < threshold count as ink
    return sum(hist[:threshold])


def inspect_pixels(
    rendered_pages: List[str],
    meta: Dict[str, Any],
    dpi_requested: int,
    border_px: int,
    ink_threshold: int,
    near_blank_ratio: float,
    toolchain: Dict[str, Any],
) -> Dict[str, Any]:
    if not toolchain["python_packages"]["PIL"]["available"]:
        return {
            "available": False,
            "reason": "PIL (Pillow) not installed; pixel-level checks skipped.",
            "pages": [],
            "flags": [],
        }

    from PIL import Image  # type: ignore

    per_page_sizes = meta.get("per_page_sizes_pts") or []
    default_w_in = meta.get("page_width_in")
    default_h_in = meta.get("page_height_in")

    page_reports: List[Dict[str, Any]] = []
    flags: List[Dict[str, Any]] = []

    for idx, png_path_str in enumerate(rendered_pages, start=1):
        png_path = Path(png_path_str)
        rec: Dict[str, Any] = {
            "page": idx,
            "path": png_path_str,
            "file_bytes": png_path.stat().st_size if png_path.exists() else 0,
        }
        try:
            with Image.open(png_path) as im:
                rec["mode"] = im.mode
                w, h = im.size
                rec["width_px"] = w
                rec["height_px"] = h

                # Determine effective DPI against PDF page dimensions
                if idx - 1 < len(per_page_sizes):
                    pw_in = per_page_sizes[idx - 1][0] / 72.0
                    ph_in = per_page_sizes[idx - 1][1] / 72.0
                else:
                    pw_in = default_w_in
                    ph_in = default_h_in
                if pw_in and ph_in and pw_in > 0 and ph_in > 0:
                    eff_x = round(w / pw_in, 1)
                    eff_y = round(h / ph_in, 1)
                    rec["effective_dpi"] = [eff_x, eff_y]
                    if abs(eff_x - dpi_requested) > max(5.0, 0.05 * dpi_requested) or abs(
                        eff_y - dpi_requested
                    ) > max(5.0, 0.05 * dpi_requested):
                        flags.append(
                            {
                                "page": idx,
                                "code": "RESOLUTION_MISMATCH",
                                "severity": "WARN",
                                "message": f"Page {idx} effective DPI ({eff_x}, {eff_y}) differs from requested {dpi_requested}.",
                            }
                        )

                gray = im.convert("L")
                total_px = w * h
                hist = gray.histogram()
                non_white = _hist_non_white(hist, ink_threshold)
                ink_ratio = non_white / total_px if total_px else 0.0
                mean_lum = (sum(i * c for i, c in enumerate(hist)) / total_px) if total_px else 255.0

                rec["ink_pixels"] = non_white
                rec["ink_ratio"] = round(ink_ratio, 6)
                rec["mean_luminance"] = round(mean_lum, 2)

                is_blank = non_white == 0
                is_near_blank = (not is_blank) and (ink_ratio < near_blank_ratio)
                rec["blank"] = is_blank
                rec["near_blank"] = is_near_blank
                rec["suspiciously_dark"] = mean_lum < 30.0

                if is_blank:
                    flags.append(
                        {
                            "page": idx,
                            "code": "BLANK_PAGE",
                            "severity": "HIGH",
                            "message": f"Page {idx} is completely blank (0 ink pixels).",
                        }
                    )
                elif is_near_blank:
                    flags.append(
                        {
                            "page": idx,
                            "code": "NEAR_BLANK_PAGE",
                            "severity": "HIGH",
                            "message": f"Page {idx} is near-blank (ink_ratio={ink_ratio:.6f} < {near_blank_ratio}).",
                        }
                    )
                if rec["suspiciously_dark"]:
                    flags.append(
                        {
                            "page": idx,
                            "code": "SUSPICIOUSLY_DARK_PAGE",
                            "severity": "HIGH",
                            "message": f"Page {idx} has very low mean luminance ({mean_lum:.1f}).",
                        }
                    )

                # Compute ink bounding box via inverted mask thresholded at ink_threshold
                # Any pixel < ink_threshold becomes 255; >= ink_threshold becomes 0.
                lut = [255 if v < ink_threshold else 0 for v in range(256)]
                mask = gray.point(lut, mode="1")
                bbox = mask.getbbox()
                if bbox is not None:
                    left_m, top_m, right_x, bottom_y = bbox
                    rec["min_margins_px"] = {
                        "left": left_m,
                        "top": top_m,
                        "right": w - right_x,
                        "bottom": h - bottom_y,
                    }
                else:
                    rec["min_margins_px"] = None

                # Edge-strip margin clipping check (outer border_px pixels)
                bp = max(1, min(border_px, w // 4, h // 4))
                strips = {
                    "top": gray.crop((0, 0, w, bp)),
                    "bottom": gray.crop((0, h - bp, w, h)),
                    "left": gray.crop((0, 0, bp, h)),
                    "right": gray.crop((w - bp, 0, w, h)),
                }
                edge_ink: Dict[str, int] = {}
                clipped_edges: List[str] = []
                for edge_name, strip in strips.items():
                    s_ink = _hist_non_white(strip.histogram(), ink_threshold)
                    edge_ink[edge_name] = s_ink
                    if s_ink > 0:
                        clipped_edges.append(edge_name)
                rec["border_px_checked"] = bp
                rec["edge_ink_pixels"] = edge_ink
                rec["margin_clipping_detected"] = bool(clipped_edges)
                rec["clipped_edges"] = clipped_edges
                if clipped_edges:
                    flags.append(
                        {
                            "page": idx,
                            "code": "MARGIN_CLIPPING",
                            "severity": "HIGH",
                            "message": f"Page {idx} has ink within outer {bp}px border on edges: {clipped_edges} ({edge_ink}).",
                        }
                    )
        except Exception as exc:
            rec["error"] = str(exc)
            flags.append(
                {
                    "page": idx,
                    "code": "PNG_READ_ERROR",
                    "severity": "HIGH",
                    "message": f"Failed to inspect PNG for page {idx}: {exc}",
                }
            )
        page_reports.append(rec)

    return {
        "available": True,
        "engine": "PIL",
        "numpy_available": bool(toolchain["python_packages"]["numpy"]["available"]),
        "border_px": border_px,
        "ink_threshold": ink_threshold,
        "near_blank_ratio": near_blank_ratio,
        "pages": page_reports,
        "flags": flags,
    }


def compute_verdict(report: Dict[str, Any]) -> Tuple[str, int, int]:
    high_issues = 0
    warn_issues = 0

    struct = report["structure_check"]
    if struct.get("available") and struct.get("ok") is False:
        if struct.get("warnings_only"):
            warn_issues += 1
        else:
            high_issues += 1

    if not report["render"]["rendered_count"] or not report["render"]["page_count_match"]:
        high_issues += 1
    if report["metadata"].get("mixed_page_sizes"):
        warn_issues += 1

    for fl in report["fonts"].get("flags", []):
        if fl.get("severity") == "HIGH":
            high_issues += 1
        else:
            warn_issues += 1

    for im in report["embedded_images"].get("low_dpi_images", []):
        if im.get("severity") == "HIGH":
            high_issues += 1
        else:
            warn_issues += 1

    high_issues += int(report["text_scan"].get("high_severity_total", 0))
    warn_issues += int(report["text_scan"].get("counts_by_code", {}).get("xxx_marker", 0))

    for fl in report["visual_checks"].get("flags", []):
        if fl.get("severity") == "HIGH":
            high_issues += 1
        else:
            warn_issues += 1

    if high_issues > 0:
        return "FAIL", high_issues, warn_issues
    if warn_issues > 0:
        return "WARN", high_issues, warn_issues
    return "PASS", high_issues, warn_issues


def print_summary(report: Dict[str, Any], json_path: Optional[Path]) -> None:
    pdf_info = report["pdf"]
    meta = report["metadata"]
    fonts = report["fonts"]
    imgs = report["embedded_images"]
    txt = report["text_scan"]
    vis = report["visual_checks"]
    rend = report["render"]
    struct = report["structure_check"]
    verdict = report["summary"]["verdict"]

    print("=" * 72)
    print(f"PDF RENDER & INSPECTION REPORT — VERDICT: {verdict}")
    print("=" * 72)
    print(f"PDF:       {pdf_info['path']} ({pdf_info['bytes']} bytes, sha256={pdf_info['sha256'][:16]}...)")
    print(
        f"Metadata:  pages={meta['pages']} | size={meta['page_size_raw']} "
        f"| version={meta['pdf_version']} | source={meta['source']}"
    )
    if struct.get("available"):
        st = "OK" if struct["ok"] else ("WARN_ONLY" if struct.get("warnings_only") else "FAIL")
        print(f"qpdf:      {st} (rc={struct.get('returncode')})")
    print(f"Toolchain: Python {report['toolchain']['python_version']} | CLI available: "
          + ", ".join(k for k, v in report["toolchain"]["cli"].items() if v["available"])
          + " | Py available: "
          + (", ".join(k for k, v in report["toolchain"]["python_packages"].items() if v["available"]) or "none"))
    print(
        f"Fonts:     total={fonts['total_fonts']} embedded={fonts['embedded_count']} "
        f"non_embedded={len(fonts['non_embedded_fonts'])} type3={len(fonts['type3_fonts'])} "
        f"no_tounicode={len(fonts['missing_tounicode_fonts'])}"
    )
    if imgs.get("available"):
        print(f"Images:    total={imgs['total_images']} low_dpi_flagged={len(imgs['low_dpi_images'])}")
    print(
        f"Text scan: source={txt['source']} pages={txt['pages_extracted']} words={txt['total_words']} "
        f"high_hits={txt['high_severity_total']} counts={txt['counts_by_code']}"
    )
    for finding in txt["findings"][:15]:
        print(f"  - [{finding['severity']}] p.{finding['page']} {finding['code']}: {finding['match']!r} | {finding['snippet']}")
    if len(txt["findings"]) > 15:
        print(f"  ... ({len(txt['findings']) - 15} more text findings in JSON)")

    if vis.get("available"):
        print(f"Visual QA: checked {len(vis['pages'])} rendered PNG(s) (border_px={vis['border_px']}, ink<{vis['ink_threshold']})")
        for fl in vis["flags"]:
            print(f"  - [{fl['severity']}] {fl['code']}: {fl['message']}")
    else:
        print(f"Visual QA: skipped ({vis.get('reason')})")

    print(
        f"Rendered:  {rend['rendered_count']}/{rend['expected_pages']} pages via {rend['renderer']} "
        f"@ {rend['dpi_requested']} DPI -> {rend['out_dir']}"
    )
    for p in rend["pages"]:
        print(f"  PNG: {p}")
    print(
        f"Summary:   verdict={verdict} high_issues={report['summary']['high_issues']} "
        f"warn_issues={report['summary']['warn_issues']}"
    )
    if json_path is not None:
        print(f"JSON:      {json_path}")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render PDF pages to PNG and run automated visual/text/font QA.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("/Users/gavin/Desktop/deducing/paper/main.pdf"),
        help="Path to PDF file to inspect.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/deducing_pdf_pages"),
        help="Directory for rendered PNGs (default under /tmp to keep repo clean).",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Rendering DPI (default: 200).")
    parser.add_argument(
        "--border-px",
        type=int,
        default=8,
        help="Outer border width in pixels to check for margin clipping (default: 8).",
    )
    parser.add_argument(
        "--ink-threshold",
        type=int,
        default=240,
        help="Grayscale value (0-255); pixels strictly darker count as ink (default: 240).",
    )
    parser.add_argument(
        "--near-blank-ratio",
        type=float,
        default=0.0005,
        help="Ink ratio below which a non-empty page is flagged near-blank (default: 0.0005).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional explicit output path for structured JSON report (defaults to <out-dir>/inspect_report.json).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any HIGH-severity finding is detected.",
    )
    args = parser.parse_args()

    pdf_path = args.pdf.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if not pdf_path.exists() or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        print(f"ERROR: PDF does not exist or is empty: {pdf_path}", file=sys.stderr)
        return 2
    if args.dpi < 36 or args.dpi > 1200:
        print(f"ERROR: --dpi must be between 36 and 1200, got {args.dpi}", file=sys.stderr)
        return 2

    toolchain = detect_toolchain()
    meta = parse_pdfinfo(pdf_path, toolchain)
    structure = check_pdf_structure(pdf_path, toolchain)
    fonts = audit_fonts(pdf_path, toolchain)
    images = audit_embedded_images(pdf_path, toolchain)
    text_scan = scan_text(pdf_path, toolchain)
    render_res = render_pages(pdf_path, out_dir, args.dpi, meta.get("pages"), toolchain)

    if not render_res["pages"]:
        print(f"ERROR: Failed to render any PDF pages. Errors: {render_res['errors']}", file=sys.stderr)
        return 2

    visual = inspect_pixels(
        render_res["pages"],
        meta,
        args.dpi,
        args.border_px,
        args.ink_threshold,
        args.near_blank_ratio,
        toolchain,
    )

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pdf": {
            "path": str(pdf_path),
            "bytes": pdf_path.stat().st_size,
            "sha256": sha256_file(pdf_path),
        },
        "toolchain": toolchain,
        "metadata": meta,
        "structure_check": structure,
        "fonts": fonts,
        "embedded_images": images,
        "text_scan": text_scan,
        "render": render_res,
        "visual_checks": visual,
    }
    verdict, high_issues, warn_issues = compute_verdict(report)
    report["summary"] = {
        "verdict": verdict,
        "high_issues": high_issues,
        "warn_issues": warn_issues,
    }

    json_path = args.out_json.expanduser().resolve() if args.out_json else (out_dir / "inspect_report.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print_summary(report, json_path)

    if args.strict and verdict == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
