#!/usr/bin/env python3
"""Standalone QA verifier for pure-black-and-white NeurIPS/arXiv papers.

Verifies:
  1. Strict pixel-level pure black-and-white (max(|R-G|, |G-B|, |R-B|) == 0)
     across all figures/fig*.png, rasterized figures/fig*.pdf, and (in full
     mode) every rasterized page of the compiled PDF.
  2. Vector font and PDF integrity via pdffonts (0 Type 3, 0 unembedded),
     pdfinfo (exact 612 x 792 pt US Letter for compiled PDF), and qpdf --check.
  3. Clean Tectonic compilation in an isolated temporary directory (0 LaTeX
     errors, 0 undefined refs/cites/labels, 0 multiply defined labels,
     0 missing characters, 0 missing files/graphics, 0 overfull hbox/vbox,
     and 0 stray '??' / '[?]' markers in pdftotext output).
  5. In --mode paper-bw-figs-color: allows refined editorial color inside
     embedded figures/fig*.pdf while enforcing pure B&W style/markup guards
     (zero xcolor/color/tcolorbox/colorlinks=true/\\textcolor/\\colorbox,
     hidelinks required), strict max_channel_diff == 0 on every non-figure
     compiled page, zero stderr/.log warnings, zero underfull/overfull boxes,
     qpdf --check on every figure PDF + main PDF, and extra leak checks.

Dependencies: Python 3 stdlib + Pillow (optional NumPy fast path) and Poppler
tools (pdftoppm, pdffonts, pdfinfo, pdftotext), tectonic, and optional qpdf.
All temporary raster/build directories are cleaned up automatically.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None

try:
    from PIL import Image, ImageChops
except ImportError as exc:  # pragma: no cover - runtime guard
    sys.stderr.write(
        "ERROR: Pillow (PIL) is required to run scripts/qa_neurips_bw.py.\n"
        "Use /Users/gavin/Desktop/deducing/.venv_paper/bin/python -B "
        "or install Pillow.\n"
    )
    raise SystemExit(2) from exc


PREFERRED_BIN_DIRS = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/Library/TeX/texbin",
)

US_LETTER_W_PT = 612.0
US_LETTER_H_PT = 792.0
PAGE_SIZE_TOL_PT = 0.5
MAIN_BODY_MIN_PAGES = 8
MAIN_BODY_MAX_PAGES = 10
APPENDIX_MAX_PAGES = 4
APPENDIX_TARGET_MIN_PAGES = 2

# Hard-fail forbidden terms (case-insensitive; '_' also matches LaTeX '\_';
# whitespace matches cross-line runs; '---' also matches em-dash variants).
FORBIDDEN_TERMS: tuple[str, ...] = (
    "FALSIFIED",
    "16 failure",
    "honestbox",
    "takeaway",
    "tcolorbox",
    "SYNC_SHA256SUMS",
    "LOCAL_POST_TEARDOWN",
    "orx instance",
    "146.79",
    "146.7898",
    "146.50",
    "150.00",
    "EXPERIMENT_AUDIT_R1_R2",
    "TRIPLE_KERNEL_AUDIT",
    "FINAL_AUDIT_CERTIFICATE",
    "ORX_COMPUTE_RECEIPT",
    "SIGN-OFF GRANTED",
    "Gate 1",
    "Gate 2",
    "Gate 3",
    "Gate 4",
    "Phase 1",
    "Phase 2",
    "Phase 3",
    "max_abs_diff",
    "Vast.ai",
    "Deducing Research Swarm",
    "falsification_verdict",
    "arXiv Preprint --- Quad-Kernel Audited",
)

# Advisory AI-slop word patterns (case-insensitive, word-boundary matched).
ADVISORY_SLOP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Crucially", re.compile(r"\bcrucially\b", re.IGNORECASE)),
    ("Notably", re.compile(r"\bnotably\b", re.IGNORECASE)),
    ("Remarkably", re.compile(r"\bremarkably\b", re.IGNORECASE)),
    ("Rigorously", re.compile(r"\brigorously\b", re.IGNORECASE)),
    ("Transparently", re.compile(r"\btransparently\b", re.IGNORECASE)),
    ("Importantly", re.compile(r"\bimportantly\b", re.IGNORECASE)),
    ("Indeed", re.compile(r"\bindeed\b", re.IGNORECASE)),
    ("delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("tapestry", re.compile(r"\btapestr(?:y|ies)\b", re.IGNORECASE)),
    ("testament", re.compile(r"\btestaments?\b", re.IGNORECASE)),
    ("underscore", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
)

# Log / compilation patterns.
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
MISSING_CHAR_RE = re.compile(r"Missing character:\s+There is no .*")
MISSING_FILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"! LaTeX Error:\s+File\s+[`']([^'`]+)[`']\s+not found\.", re.IGNORECASE),
    re.compile(r"LaTeX Warning:\s+File\s+[`']([^'`]+)[`']\s+not found", re.IGNORECASE),
    re.compile(r"Package\s+\S+\s+Warning:\s+File\s+[`']([^'`]+)[`']\s+not found", re.IGNORECASE),
    re.compile(r"Unable to load picture or PDF file\s+[`']([^'`]+)[`']", re.IGNORECASE),
    re.compile(r"Cannot determine size of graphic in\s+(\S+)", re.IGNORECASE),
)
TECTONIC_ERR_RE = re.compile(r"^error:\s+(.+)$", re.IGNORECASE)
TECTONIC_WARN_RE = re.compile(r"^warning:\s+(.+)$", re.IGNORECASE)
LOG_GENERIC_WARN_RE = re.compile(
    r"^(?:LaTeX|Package\s+\S+|Class\s+\S+|pdfTeX|XeTeX)\s+Warning:\s+.*"
)
TEX_BANG_ERR_RE = re.compile(r"^!\s+(.+)$")
FILE_LINE_ERR_RE = re.compile(r"^([^\s:]+\.(?:tex|sty|cls|bib|bbl|aux|def)):(\d+):\s+(.+)$")
RERUN_RE = re.compile(r"(?:LaTeX|Package\s+\S+)\s+Warning:\s+.*\bRerun\b.*", re.IGNORECASE)

# Extra internal-leak checks enabled in --mode paper-bw-figs-color.
EXTRA_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("v2", re.compile(r"(?<![A-Za-z0-9_])v2(?![A-Za-z0-9_])", re.IGNORECASE)),
    ("bc diff", re.compile(r"\bbc\s+diff\b", re.IGNORECASE)),
    ("B0_s", re.compile(r"B0(?:\\_|_)s\b")),
)

# Pure B&W style/markup guard patterns for --mode paper-bw-figs-color.
PKG_IMPORT_RE = re.compile(
    r"\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\s*\{([^}]*)\}"
)
FORBIDDEN_COLOR_PACKAGES: frozenset[str] = frozenset(
    {"xcolor", "color", "colortbl", "tcolorbox"}
)
FORBIDDEN_COLOR_MARKUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("colorlinks=true", re.compile(r"\bcolorlinks\s*=\s*true\b", re.IGNORECASE)),
    ("textcolor", re.compile(r"\\textcolor\b")),
    ("colorbox", re.compile(r"\\colorbox\b")),
    ("fcolorbox", re.compile(r"\\fcolorbox\b")),
    ("pagecolor", re.compile(r"\\pagecolor\b")),
    ("color_cmd", re.compile(r"\\color(?:\[[^\]]*\])?\s*\{")),
    ("honestbox", re.compile(r"\bhonestbox\b", re.IGNORECASE)),
    ("takeaway", re.compile(r"\btakeaway\b", re.IGNORECASE)),
    ("tcolorbox_env", re.compile(r"\btcolorbox\b", re.IGNORECASE)),
)
HIDELINKS_RE = re.compile(r"\bhidelinks\b", re.IGNORECASE)
AUX_LOF_FIG_RE = re.compile(
    r"\\@writefile\{lof\}\{\\contentsline\s*\{figure\}.*?\}\{(\d+)\}"
)
PDFTEXT_FIG_CAPTION_RE = re.compile(r"^\s*Figure\s+\d+\s*:", re.MULTILINE)

# Stray unresolved references/citations in extracted text.
STRAY_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("str_question_pair", re.compile(r"\?\?")),
    ("str_missing_cite", re.compile(r"\[\s*\?\s*\]")),
    ("str_missing_cite_list", re.compile(r"\[[^\]]*(?:,\s*\?|\?\s*,)[^\]]*\]")),
)

# LaTeX include / package scanning.
INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
USEPACKAGE_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\s*\{([^}]+)\}")
SECTION_TITLE_RE = re.compile(r"\\section\*?\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}")
EMDASH_TEX_RE = re.compile(r"(?<!-)---(?!-)")
EMDASH_UNICODE_RE = re.compile("\u2014")
BOLD_BULLET_RE = re.compile(r"\\item(?:\[[^\]]*\])?\s*\\textbf\{")
APPENDIX_CMD_RE = re.compile(r"\\appendix\b")
PAGE_SIZE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*x\s*([0-9]+(?:\.[0-9]+)?)\s*pts")
PDFFONTS_ROW_TAIL_RE = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<type>CID TrueType|CID Type 0C|CID Type 0|Type 1C|Type 1|Type 3|TrueType|MMType1|Unknown)\s+"
    r"(?P<encoding>\S+)\s+"
    r"(?P<emb>yes|no)\s+"
    r"(?P<sub>yes|no)\s+"
    r"(?P<uni>yes|no)\s+"
    r"(?P<obj>\d+\s+\d+)\s*$"
)


def find_tool(name: str) -> str | None:
    """Resolve binary preferring /opt/homebrew/bin, then standard dirs, then PATH."""
    for directory in PREFERRED_BIN_DIRS:
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess capturing UTF-8 text output cleanly."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def natural_sort_key(path: Path) -> list[int | str]:
    """Natural sort key so fig2 precedes fig10."""
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _compile_forbidden_pattern(term: str) -> re.Pattern[str]:
    """Compile a flexible regex for a forbidden literal term in LaTeX source."""
    pieces: list[str] = []
    # Split on '---' first so em-dash variants are handled uniformly.
    segments = re.split(r"(\s*---\s*)", term)
    for seg in segments:
        if re.fullmatch(r"\s*---\s*", seg):
            pieces.append(r"(?:\s*(?:---|\u2014|\\textemdash\b)\s*)")
            continue
        if not seg:
            continue
        tokens = seg.split(" ")
        sub_parts: list[str] = []
        for tok in tokens:
            escaped = re.escape(tok).replace("_", r"(?:\\_|_)")
            sub_parts.append(escaped)
        pieces.append(r"\s+".join(sub_parts))
    pattern = "".join(pieces)
    if term and term[-1].isdigit():
        pattern += r"\b"
    return re.compile(pattern, re.IGNORECASE)


COMPILED_FORBIDDEN: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (term, _compile_forbidden_pattern(term)) for term in FORBIDDEN_TERMS
)


@dataclass
class PixelStats:
    """Pixel-level RGB grayscale verification result."""

    path: str
    page: int | None
    width: int
    height: int
    mode: str
    had_alpha: bool
    max_channel_diff: int
    chroma_pixels: int
    total_pixels: int
    example_pixel: dict[str, Any] | None = None
    passed: bool = True

    @property
    def pct_chroma(self) -> float:
        return (100.0 * self.chroma_pixels / self.total_pixels) if self.total_pixels else 0.0


@dataclass
class FontEntry:
    name: str
    font_type: str
    encoding: str
    emb: str
    sub: str
    uni: str
    obj_id: str


@dataclass
class FontAudit:
    path: str
    font_count: int
    type3_fonts: list[str] = field(default_factory=list)
    unembedded_fonts: list[str] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)
    passed: bool = True


@dataclass
class PdfInfoResult:
    path: str
    pages: int | None
    width_pt: float | None
    height_pt: float | None
    page_size_raw: str | None
    pdf_version: str | None
    is_us_letter: bool | None = None
    qpdf_available: bool = False
    qpdf_exit_code: int | None = None
    qpdf_output: str = ""
    passed: bool = True


@dataclass
class CompileResult:
    tex_path: str
    compiler: str
    exit_code: int
    pdf_path: str | None
    errors: list[str] = field(default_factory=list)
    undefined_refs: list[str] = field(default_factory=list)
    undefined_cites: list[str] = field(default_factory=list)
    bibtex_missing: list[str] = field(default_factory=list)
    multiply_defined_labels: list[str] = field(default_factory=list)
    missing_chars: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    overfull_hbox: list[str] = field(default_factory=list)
    overfull_vbox: list[str] = field(default_factory=list)
    underfull_hbox_count: int = 0
    underfull_vbox_count: int = 0
    rerun_warnings: list[str] = field(default_factory=list)
    stderr_warnings: list[str] = field(default_factory=list)
    log_warnings: list[str] = field(default_factory=list)
    stray_text_markers: list[dict[str, Any]] = field(default_factory=list)
    extracted_text_chars: int = 0
    passed: bool = True


@dataclass
class LintHit:
    term: str
    file: str
    line: int
    snippet: str


@dataclass
class TexLintResult:
    files_scanned: list[str]
    forbidden_hits: list[LintHit] = field(default_factory=list)
    slop_counts: dict[str, int] = field(default_factory=dict)
    slop_locations: dict[str, list[str]] = field(default_factory=dict)
    emdash_tex_count: int = 0
    emdash_unicode_count: int = 0
    bold_bullet_count: int = 0
    total_pages: int | None = None
    references_start_page: int | None = None
    appendix_start_page: int | None = None
    main_body_pages: int | None = None
    pre_appendix_pages: int | None = None
    appendix_pages: int | None = None
    main_body_target_ok: bool | None = None
    appendix_target_ok: bool | None = None
    page_budget_ok: bool | None = None
    main_body_method: str | None = None
    passed: bool = True


def _load_rgb_image(path: Path) -> tuple[Image.Image, str, bool]:
    """Load an image as RGB, compositing any alpha onto pure white."""
    with Image.open(path) as img:
        orig_mode = img.mode
        has_transparency_meta = "transparency" in img.info and orig_mode in ("P", "L", "RGB")
        had_alpha = orig_mode in ("RGBA", "LA", "PA", "RGBa", "La") or has_transparency_meta
        if had_alpha:
            rgba = img.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")
        return rgb, orig_mode, had_alpha


def check_image_pure_bw(path: Path, *, page: int | None = None) -> PixelStats:
    """Assert max(|R-G|, |G-B|, |R-B|) == 0 across every pixel in an image."""
    rgb, orig_mode, had_alpha = _load_rgb_image(path)
    width, height = rgb.size
    total_pixels = width * height

    example_pixel: dict[str, Any] | None = None
    if np is not None:
        arr = np.asarray(rgb, dtype=np.int16)
        rg = np.abs(arr[:, :, 0] - arr[:, :, 1])
        gb = np.abs(arr[:, :, 1] - arr[:, :, 2])
        rb = np.abs(arr[:, :, 0] - arr[:, :, 2])
        diff = np.maximum(np.maximum(rg, gb), rb)
        max_diff = int(diff.max()) if diff.size else 0
        chroma_pixels = int(np.count_nonzero(diff))
        if max_diff > 0:
            ys, xs = np.nonzero(diff == max_diff)
            y0, x0 = int(ys[0]), int(xs[0])
            r0, g0, b0 = (int(arr[y0, x0, c]) for c in range(3))
            example_pixel = {"x": x0, "y": y0, "rgb": [r0, g0, b0], "diff": max_diff}
    else:
        r, g, b = rgb.split()
        rg = ImageChops.difference(r, g)
        gb = ImageChops.difference(g, b)
        rb = ImageChops.difference(r, b)
        max_diff = max(
            rg.getextrema()[1],
            gb.getextrema()[1],
            rb.getextrema()[1],
        )
        diff_img = ImageChops.lighter(ImageChops.lighter(rg, gb), rb)
        hist = diff_img.histogram()
        chroma_pixels = total_pixels - hist[0]
        if max_diff > 0:
            # Find first pixel achieving max_diff.
            data = rgb.tobytes()
            for idx in range(total_pixels):
                base = idx * 3
                r0, g0, b0 = data[base], data[base + 1], data[base + 2]
                d = max(abs(r0 - g0), abs(g0 - b0), abs(r0 - b0))
                if d == max_diff:
                    example_pixel = {
                        "x": idx % width,
                        "y": idx // width,
                        "rgb": [r0, g0, b0],
                        "diff": d,
                    }
                    break

    return PixelStats(
        path=str(path),
        page=page,
        width=width,
        height=height,
        mode=orig_mode,
        had_alpha=had_alpha,
        max_channel_diff=max_diff,
        chroma_pixels=chroma_pixels,
        total_pixels=total_pixels,
        example_pixel=example_pixel,
        passed=(max_diff == 0),
    )


def rasterize_pdf_check_bw(
    pdf_path: Path,
    *,
    dpi: int,
    pdftoppm_bin: str,
    label_path: str | None = None,
) -> list[PixelStats]:
    """Rasterize every page of a PDF to PNG in a temp dir and verify pure B&W."""
    results: list[PixelStats] = []
    display_path = label_path or str(pdf_path)
    with tempfile.TemporaryDirectory(prefix="qa_bw_raster_") as tmpdir:
        prefix = Path(tmpdir) / "page"
        proc = run_cmd([pdftoppm_bin, "-png", "-r", str(dpi), str(pdf_path), str(prefix)])
        if proc.returncode != 0:
            raise RuntimeError(
                f"pdftoppm failed on {pdf_path} (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        pages = sorted(Path(tmpdir).glob("page-*.png"), key=natural_sort_key)
        if not pages:
            raise RuntimeError(f"pdftoppm produced 0 PNG pages for {pdf_path}")
        for idx, page_png in enumerate(pages, start=1):
            stat = check_image_pure_bw(page_png, page=idx)
            stat.path = display_path
            results.append(stat)
    return results


def check_pdf_fonts(pdf_path: Path, pdffonts_bin: str) -> FontAudit:
    """Run pdffonts and assert 0 Type 3 fonts and 0 unembedded fonts."""
    proc = run_cmd([pdffonts_bin, str(pdf_path)])
    if proc.returncode != 0:
        return FontAudit(
            path=str(pdf_path),
            font_count=0,
            parse_warnings=[f"pdffonts failed (rc={proc.returncode}): {proc.stderr.strip()}"],
            passed=False,
        )

    lines = proc.stdout.splitlines()
    entries: list[FontEntry] = []
    parse_warnings: list[str] = []

    dash_idx: int | None = None
    for i, line in enumerate(lines):
        if re.fullmatch(r"[\s-]+", line) and "---" in line:
            dash_idx = i
            break

    data_lines = lines[dash_idx + 1 :] if dash_idx is not None else lines
    for raw in data_lines:
        if not raw.strip():
            continue
        m = PDFFONTS_ROW_TAIL_RE.match(raw)
        if m:
            entries.append(
                FontEntry(
                    name=m.group("name").strip(),
                    font_type=m.group("type").strip(),
                    encoding=m.group("encoding").strip(),
                    emb=m.group("emb").strip(),
                    sub=m.group("sub").strip(),
                    uni=m.group("uni").strip(),
                    obj_id=m.group("obj").strip(),
                )
            )
        else:
            parse_warnings.append(f"Unparsed pdffonts row: {raw.strip()}")

    type3_fonts = [
        f"{e.name} ({e.font_type}, obj {e.obj_id})"
        for e in entries
        if "type 3" in e.font_type.lower()
    ]
    unembedded_fonts = [
        f"{e.name} ({e.font_type}, emb={e.emb}, obj {e.obj_id})"
        for e in entries
        if e.emb.lower() != "yes"
    ]
    passed = not type3_fonts and not unembedded_fonts and not parse_warnings
    return FontAudit(
        path=str(pdf_path),
        font_count=len(entries),
        type3_fonts=type3_fonts,
        unembedded_fonts=unembedded_fonts,
        parse_warnings=parse_warnings,
        passed=passed,
    )


def check_pdf_info_and_qpdf(
    pdf_path: Path,
    *,
    pdfinfo_bin: str,
    qpdf_bin: str | None,
    require_us_letter: bool,
) -> PdfInfoResult:
    """Inspect PDF metadata/page size via pdfinfo and structure via qpdf --check."""
    proc = run_cmd([pdfinfo_bin, str(pdf_path)])
    if proc.returncode != 0:
        return PdfInfoResult(
            path=str(pdf_path),
            pages=None,
            width_pt=None,
            height_pt=None,
            page_size_raw=None,
            pdf_version=None,
            is_us_letter=False if require_us_letter else None,
            qpdf_available=bool(qpdf_bin),
            passed=False,
        )

    pages: int | None = None
    width_pt: float | None = None
    height_pt: float | None = None
    page_size_raw: str | None = None
    pdf_version: str | None = None

    for line in proc.stdout.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        if key == "pages":
            try:
                pages = int(val)
            except ValueError:
                pass
        elif key == "page size":
            page_size_raw = val
            m = PAGE_SIZE_RE.search(val)
            if m:
                width_pt = float(m.group(1))
                height_pt = float(m.group(2))
        elif key == "pdf version":
            pdf_version = val

    is_us_letter: bool | None = None
    passed = True
    if require_us_letter:
        is_us_letter = (
            width_pt is not None
            and height_pt is not None
            and abs(width_pt - US_LETTER_W_PT) <= PAGE_SIZE_TOL_PT
            and abs(height_pt - US_LETTER_H_PT) <= PAGE_SIZE_TOL_PT
        )
        if not is_us_letter:
            passed = False

    qpdf_rc: int | None = None
    qpdf_out = ""
    if qpdf_bin:
        qproc = run_cmd([qpdf_bin, "--check", str(pdf_path)])
        qpdf_rc = qproc.returncode
        qpdf_out = (qproc.stdout + ("\n" + qproc.stderr if qproc.stderr else "")).strip()
        if qpdf_rc != 0:
            passed = False

    return PdfInfoResult(
        path=str(pdf_path),
        pages=pages,
        width_pt=width_pt,
        height_pt=height_pt,
        page_size_raw=page_size_raw,
        pdf_version=pdf_version,
        is_us_letter=is_us_letter,
        qpdf_available=bool(qpdf_bin),
        qpdf_exit_code=qpdf_rc,
        qpdf_output=qpdf_out,
        passed=passed,
    )


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.strip()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _parse_compile_logs(
    log_text: str,
    console_text: str,
    result: CompileResult,
    *,
    stderr_text: str = "",
) -> None:
    """Parse LaTeX/Tectonic .log, console, and stderr output for warnings and errors."""
    log_lines = log_text.splitlines() if log_text else []
    console_lines = console_text.splitlines() if console_text else []
    stderr_lines = stderr_text.splitlines() if stderr_text else []

    errors: list[str] = []
    undef_refs: list[str] = []
    undef_cites: list[str] = []
    bibtex_missing: list[str] = []
    mult_labels: list[str] = []
    missing_chars: list[str] = []
    missing_files: list[str] = []
    overfull_hbox: list[str] = []
    overfull_vbox: list[str] = []
    underfull_hbox = 0
    underfull_vbox = 0
    rerun_warnings: list[str] = []
    stderr_warnings: list[str] = []
    log_warnings: list[str] = []

    def scan_lines(lines: list[str], *, is_console: bool) -> None:
        nonlocal underfull_hbox, underfull_vbox
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            # Hard errors (checked in both .log and console).
            if is_console:
                m_tec = TECTONIC_ERR_RE.match(line)
                if m_tec:
                    errors.append(line)
                    continue
            if TEX_BANG_ERR_RE.match(line):
                errors.append(line)
            elif FILE_LINE_ERR_RE.match(line):
                if "warning" not in line.lower():
                    errors.append(line)

            # BibTeX missing database entries appear on console (not in .log).
            if m := BIBTEX_MISSING_RE.search(line):
                bibtex_missing.append(m.group(1))

            # Tectonic `-p` prints intermediate passes (e.g. Pass 1 before .aux/.bbl
            # exists). When the final-pass .log is available, read LaTeX warnings
            # and box diagnostics strictly from .log so resolved Pass-1 warnings
            # never trigger false positives.
            if is_console and log_lines:
                continue

            if LOG_GENERIC_WARN_RE.search(line):
                log_warnings.append(line)

            if UNDEF_REF_RE.search(line) or UNDEF_REF_SUMMARY_RE.search(line):
                undef_refs.append(line)

            if UNDEF_CITE_RE.search(line) or UNDEF_CITE_SUMMARY_RE.search(line):
                undef_cites.append(line)

            if MULT_LABEL_RE.search(line):
                mult_labels.append(line)

            if MISSING_CHAR_RE.search(line):
                missing_chars.append(line)

            for pat in MISSING_FILE_PATTERNS:
                if pat.search(line):
                    missing_files.append(line)
                    break

            if OVERFULL_HBOX_RE.search(line):
                overfull_hbox.append(line)
            if OVERFULL_VBOX_RE.search(line):
                overfull_vbox.append(line)
            if UNDERFULL_HBOX_RE.search(line):
                underfull_hbox += 1
            if UNDERFULL_VBOX_RE.search(line):
                underfull_vbox += 1
            if RERUN_RE.search(line):
                rerun_warnings.append(line)

    # Scan .log first, then console (deduplication merges overlaps cleanly).
    if log_lines:
        scan_lines(log_lines, is_console=False)
    scan_lines(console_lines, is_console=True)

    for raw in stderr_lines:
        sline = raw.strip()
        if not sline:
            continue
        if TECTONIC_WARN_RE.match(sline):
            stderr_warnings.append(sline)
        elif "warning" in sline.lower() and not sline.lower().startswith("note:"):
            stderr_warnings.append(sline)

    result.errors = _dedupe_preserve_order(errors)
    result.undefined_refs = _dedupe_preserve_order(undef_refs)
    result.undefined_cites = _dedupe_preserve_order(undef_cites)
    result.bibtex_missing = _dedupe_preserve_order(bibtex_missing)
    result.multiply_defined_labels = _dedupe_preserve_order(mult_labels)
    result.missing_chars = _dedupe_preserve_order(missing_chars)
    result.missing_files = _dedupe_preserve_order(missing_files)
    result.overfull_hbox = _dedupe_preserve_order(overfull_hbox)
    result.overfull_vbox = _dedupe_preserve_order(overfull_vbox)
    result.underfull_hbox_count = underfull_hbox
    result.underfull_vbox_count = underfull_vbox
    result.rerun_warnings = _dedupe_preserve_order(rerun_warnings)
    result.stderr_warnings = _dedupe_preserve_order(stderr_warnings)
    result.log_warnings = _dedupe_preserve_order(log_warnings)


def _check_pdftotext_stray_markers(
    pdf_path: Path, pdftotext_bin: str
) -> tuple[str, list[dict[str, Any]]]:
    """Extract PDF text via pdftotext and scan for stray '??' or '[?]' markers."""
    proc = run_cmd([pdftotext_bin, str(pdf_path), "-"])
    if proc.returncode != 0:
        raise RuntimeError(
            f"pdftotext failed on {pdf_path} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    text = proc.stdout
    hits: list[dict[str, Any]] = []
    pages = text.split("\f")
    for page_idx, page_text in enumerate(pages, start=1):
        for line_no, line in enumerate(page_text.splitlines(), start=1):
            for label, pat in STRAY_TEXT_PATTERNS:
                for m in pat.finditer(line):
                    start = max(0, m.start() - 25)
                    end = min(len(line), m.end() + 25)
                    hits.append(
                        {
                            "kind": label,
                            "page": page_idx,
                            "line": line_no,
                            "match": m.group(0),
                            "context": line[start:end].strip(),
                        }
                    )
    return text, hits


def _detect_page_sections(
    tex_text_no_comments: str,
    aux_text: str,
    pdf_text: str,
    total_pages: int | None,
) -> tuple[int | None, int | None, int | None, str | None]:
    """Return (references_start_page, appendix_start_page, main_body_pages, method).

    main_body_pages counts Sections 1..N strictly excluding References and
    Appendix: if References begins at the very top of page R (0 non-empty lines
    above it; neurips_arxiv.sty has zero running headers), main body ended on
    page R-1; otherwise main body spilled onto page R so main_body_pages = R.
    """
    app_match = APPENDIX_CMD_RE.search(tex_text_no_comments)
    first_app_title: str | None = None
    if app_match:
        tail = tex_text_no_comments[app_match.end() :]
        sec_m = SECTION_TITLE_RE.search(tail)
        if sec_m:
            first_app_title = re.sub(r"\s+", " ", sec_m.group(1)).strip()

    pages: list[str] = []
    if pdf_text:
        pages = pdf_text.split("\f")
        if pages and not pages[-1].strip():
            pages = pages[:-1]

    # 1. Detect References start page.
    references_start: int | None = None
    if aux_text:
        ref_toc_re = re.compile(
            r"\\@writefile\{toc\}\{\\contentsline\s*\{section\}"
            r"\{[^}]*\bReferences\b[^}]*\}\{(\d+)\}",
            re.IGNORECASE,
        )
        m_ref = ref_toc_re.search(aux_text)
        if m_ref:
            references_start = int(m_ref.group(1))
    if references_start is None and pages:
        for idx, page in enumerate(pages, start=1):
            if re.search(r"^\s*References\s*$", page, re.MULTILINE):
                references_start = idx
                break

    # 2. Detect Appendix start page (exact .aux TOC first, pdftotext fallback).
    appendix_start: int | None = None
    method: str | None = None
    if aux_text:
        toc_re = re.compile(
            r"\\@writefile\{toc\}\{\\contentsline\s*\{section\}"
            r"\{\\numberline\s*\{A\}(.*?)\}\{(\d+)\}"
        )
        m = toc_re.search(aux_text)
        if m:
            appendix_start = int(m.group(2))
            method = "aux_toc_section_A"
        elif first_app_title:
            escaped_title = re.escape(first_app_title).replace(r"\ ", r"\s+")
            toc_title_re = re.compile(
                r"\\@writefile\{toc\}\{\\contentsline\s*\{(?:section|part)\}"
                r"\{[^}]*" + escaped_title + r"[^}]*\}\{(\d+)\}",
                re.IGNORECASE,
            )
            m2 = toc_title_re.search(aux_text)
            if m2:
                appendix_start = int(m2.group(1))
                method = "aux_toc_title"

    if appendix_start is None and pages:
        if first_app_title:
            plain_title = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", first_app_title)
            plain_title = re.sub(r"[\{\}$]", "", plain_title)
            plain_title = re.sub(r"\s+", " ", plain_title).strip()
            if plain_title:
                pat = re.compile(
                    r"(?:^|\n)\s*(?:A\.?\s+)?" + re.escape(plain_title).replace(r"\ ", r"\s+"),
                    re.IGNORECASE,
                )
                for idx, page in enumerate(pages, start=1):
                    if pat.search(page):
                        appendix_start = idx
                        method = "pdftotext_first_appendix_title"
                        break
        if appendix_start is None:
            for idx, page in enumerate(pages, start=1):
                if re.search(r"^\s*Appendix\s*$", page, re.MULTILINE):
                    appendix_start = idx
                    method = "pdftotext_appendix_heading"
                    break
                if re.search(r"^\s*A\s{1,4}[A-Z][A-Za-z]", page, re.MULTILINE):
                    appendix_start = idx
                    method = "pdftotext_section_A_heading"
                    break

    # 3. Compute main_body_pages excluding References & Appendix.
    main_body_pages: int | None = None
    if references_start is not None and (
        appendix_start is None or references_start <= appendix_start
    ):
        starts_at_top = True
        if pages and 1 <= references_start <= len(pages):
            ref_page_lines = pages[references_start - 1].splitlines()
            nonempty_before = 0
            for ln in ref_page_lines:
                if re.fullmatch(r"\s*References\s*", ln):
                    break
                if ln.strip():
                    nonempty_before += 1
            # Zero running headers in neurips_arxiv.sty: any non-empty line
            # above References on page R means main-body prose spilled onto R.
            starts_at_top = nonempty_before == 0
        if starts_at_top:
            main_body_pages = max(0, references_start - 1)
            method = f"refs_top_p{references_start}" + (f"+{method}" if method else "")
        else:
            main_body_pages = references_start
            method = f"refs_mid_p{references_start}" + (f"+{method}" if method else "")
    elif appendix_start is not None and appendix_start >= 1:
        main_body_pages = appendix_start - 1
        method = method or "pre_appendix"
    elif total_pages is not None and not APPENDIX_CMD_RE.search(tex_text_no_comments):
        main_body_pages = total_pages
        method = "no_appendix_total_pages"
    elif total_pages is not None:
        method = "not_found"

    return references_start, appendix_start, main_body_pages, method


def strip_latex_comments(text: str) -> str:
    """Strip unescaped LaTeX '%' comments while preserving line count."""
    out_lines: list[str] = []
    for line in text.splitlines():
        cut: int | None = None
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut] if cut is not None else line)
    return "\n".join(out_lines)


def _collect_tex_files(entry_path: Path) -> list[Path]:
    """Collect entry .tex file plus local \\input/\\include .tex and local .sty files."""
    collected: list[Path] = []
    visited: set[Path] = set()
    root_dir = entry_path.parent.resolve()

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited or not resolved.is_file():
            return
        visited.add(resolved)
        collected.append(resolved)
        if resolved.suffix.lower() != ".tex":
            return
        cleaned = strip_latex_comments(resolved.read_text(encoding="utf-8", errors="replace"))
        for m in INPUT_RE.finditer(cleaned):
            raw_target = m.group(1).strip()
            if not raw_target or "\\" in raw_target:
                continue
            cand = (resolved.parent / raw_target)
            if not cand.suffix:
                cand = cand.with_suffix(".tex")
            if not cand.is_file():
                alt = root_dir / raw_target
                if not alt.suffix:
                    alt = alt.with_suffix(".tex")
                cand = alt
            if cand.is_file() and cand.suffix.lower() == ".tex":
                visit(cand)
        for m in USEPACKAGE_RE.finditer(cleaned):
            for pkg in m.group(1).split(","):
                pkg_name = pkg.strip()
                if not pkg_name:
                    continue
                sty_cand = root_dir / f"{pkg_name}.sty"
                if sty_cand.is_file():
                    visit(sty_cand)

    visit(entry_path)
    return collected


def _line_number_at(line_starts: list[int], offset: int) -> int:
    return bisect.bisect_right(line_starts, offset)


def _detect_figure_pages(
    aux_text: str,
    pdf_text: str,
    total_pages: int | None,
) -> tuple[set[int], str]:
    """Identify 1-indexed PDF pages containing embedded figures."""
    if aux_text:
        fig_pages = {int(m.group(1)) for m in AUX_LOF_FIG_RE.finditer(aux_text)}
        if fig_pages:
            return fig_pages, "aux_lof"
    if pdf_text:
        pages = pdf_text.split("\f")
        if pages and not pages[-1].strip():
            pages = pages[:-1]
        fig_pages = {
            idx
            for idx, page in enumerate(pages, start=1)
            if PDFTEXT_FIG_CAPTION_RE.search(page)
        }
        if fig_pages:
            return fig_pages, "pdftotext_fig_caption"
    return set(), "none_found" if total_pages is not None else "unavailable"


EXPECTED_ARXIV_FILES: frozenset[str] = frozenset(
    {
        "main.tex",
        "neurips_arxiv.sty",
        "main.bbl",
        "references.bib",
        "figures/fig1_architecture.pdf",
        "figures/fig2_pipeline.pdf",
        "figures/fig3_pareto_id.pdf",
        "figures/fig4_ood256_stability.pdf",
        "figures/fig5_ablations_xray.pdf",
        "figures/fig6_silicon_hardware.pdf",
    }
)
ARXIV_FIG_PATHS: tuple[str, ...] = tuple(
    sorted(p for p in EXPECTED_ARXIV_FILES if p.startswith("figures/"))
)
XETEX_PDFOUTPUT_GUARD = r"\ifdefined\XeTeXversion\else\pdfoutput=1\fi"


def check_files_pure_ascii(paths: list[Path]) -> dict[str, Any]:
    """Assert 0 bytes > 127 across raw file contents (incl. comments)."""
    violations: list[dict[str, Any]] = []
    scanned: list[str] = []
    total_bad_bytes = 0

    for path in paths:
        if not path.is_file():
            continue
        scanned.append(str(path))
        raw = path.read_bytes()
        if all(b <= 127 for b in raw):
            continue
        # Decode line-by-line with byte-accurate column reporting.
        for lineno, raw_line in enumerate(raw.splitlines(), start=1):
            if all(b <= 127 for b in raw_line):
                continue
            bad_positions = [i for i, b in enumerate(raw_line) if b > 127]
            total_bad_bytes += len(bad_positions)
            decoded = raw_line.decode("utf-8", errors="replace")
            # Walk UTF-8 sequences to report exact byte column + character.
            byte_col = 1
            for ch in decoded:
                encoded = ch.encode("utf-8", errors="replace")
                if any(b > 127 for b in encoded):
                    hex_bytes = " ".join(f"0x{b:02X}" for b in encoded)
                    violations.append(
                        {
                            "file": str(path),
                            "line": lineno,
                            "col": byte_col,
                            "char": repr(ch),
                            "hex": hex_bytes,
                        }
                    )
                byte_col += len(encoded)
            # Also catch lone non-UTF-8 raw bytes if decode replaced them cleanly above.
            if not any(ord(c) > 127 for c in decoded):
                pos0 = bad_positions[0]
                violations.append(
                    {
                        "file": str(path),
                        "line": lineno,
                        "col": pos0 + 1,
                        "char": "raw_byte",
                        "hex": f"0x{raw_line[pos0]:02X}",
                    }
                )

    return {
        "files_scanned": scanned,
        "non_ascii_bytes": total_bad_bytes,
        "violations": violations,
        "passed": (total_bad_bytes == 0),
    }


def _print_ascii_report(ascii_res: dict[str, Any]) -> None:
    print(f"=== PURE-ASCII CHECK ({len(ascii_res['files_scanned'])} files) ===")
    print(
        f"[{'PASS' if ascii_res['passed'] else 'FAIL'}] "
        f"non_ascii_bytes={ascii_res['non_ascii_bytes']} "
        f"hits={len(ascii_res['violations'])}"
    )
    for v in ascii_res["violations"][:20]:
        print(
            f"  [FAIL] {Path(v['file']).name}:{v['line']}:{v['col']} "
            f"{v['char']} ({v['hex']})"
        )
    if len(ascii_res["violations"]) > 20:
        print(f"  ... (+{len(ascii_res['violations']) - 20} more)")


def _check_arxiv_tarball(
    tarball_path: Path,
    *,
    tectonic_bin: str,
    pdffonts_bin: str,
    pdfinfo_bin: str,
    pdftotext_bin: str,
    qpdf_bin: str | None,
    expected_pages: int = 13,
) -> tuple[bool, dict[str, Any]]:
    """Validate flat-root arXiv AutoTeX submission tarball and test-compile it."""
    issues: list[str] = []
    if not tarball_path.is_file():
        return False, {"tarball": str(tarball_path), "issues": ["Tarball not found"], "passed": False}

    unsafe_members: list[str] = []
    junk_members: list[str] = []
    regular_files: set[str] = set()
    dir_entries: set[str] = set()

    with tarfile.open(tarball_path, mode="r:*") as tf:
        members = tf.getmembers()
        for m in members:
            raw_name = m.name
            if raw_name.startswith("/") or raw_name.startswith("\\"):
                unsafe_members.append(f"absolute:{raw_name}")
                continue
            parts = Path(raw_name).parts
            if ".." in parts:
                unsafe_members.append(f"traversal:{raw_name}")
                continue
            norm = raw_name.removeprefix("./").rstrip("/")
            if not norm or norm == ".":
                continue
            base = Path(norm).name
            if (
                base == ".DS_Store"
                or base.startswith("._")
                or "__MACOSX" in Path(norm).parts
            ):
                junk_members.append(raw_name)
                continue
            if m.issym() or m.islnk() or m.isdev() or m.isfifo():
                unsafe_members.append(f"non_regular:{raw_name}")
                continue
            if m.isdir():
                dir_entries.add(norm)
            elif m.isfile():
                regular_files.add(norm)

        missing_files = sorted(EXPECTED_ARXIV_FILES - regular_files)
        extra_files = sorted(regular_files - EXPECTED_ARXIV_FILES)
        if unsafe_members:
            issues.append(f"Unsafe members: {unsafe_members}")
        if junk_members:
            issues.append(f"macOS/junk members: {junk_members}")
        if missing_files:
            issues.append(f"Missing expected files: {missing_files}")
        if extra_files:
            issues.append(f"Unexpected extra files: {extra_files}")

        line1_ok = False
        line1_actual = ""
        no_parent_fig_paths = False
        all_six_figs_referenced = False
        ascii_res: dict[str, Any] = {"files_scanned": [], "non_ascii_bytes": 0, "violations": [], "passed": False}
        compile_res: dict[str, Any] | None = None
        pdf_info_dict: dict[str, Any] | None = None
        pdf_fonts_dict: dict[str, Any] | None = None

        if not unsafe_members and not missing_files:
            with tempfile.TemporaryDirectory(prefix="qa_arxiv_tar_") as td:
                unpack_dir = Path(td) / "src"
                build_dir = Path(td) / "build"
                unpack_dir.mkdir(parents=True)
                build_dir.mkdir(parents=True)
                for m in members:
                    raw_name = m.name
                    norm = raw_name.removeprefix("./").rstrip("/")
                    if not norm or norm == "." or norm not in (regular_files | dir_entries):
                        continue
                    dest = unpack_dir / norm
                    if m.isdir():
                        dest.mkdir(parents=True, exist_ok=True)
                    elif m.isfile():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        extracted = tf.extractfile(m)
                        if extracted is not None:
                            dest.write_bytes(extracted.read())

                tex_file = unpack_dir / "main.tex"
                tex_raw = tex_file.read_text(encoding="utf-8", errors="replace")
                lines = tex_raw.splitlines()
                line1_actual = lines[0].rstrip("\r") if lines else ""
                line1_ok = line1_actual == r"\pdfoutput=1"
                if not line1_ok:
                    issues.append(
                        f"Line 1 of bundled main.tex must be literal '\\pdfoutput=1'; got {line1_actual!r}"
                    )

                no_parent_fig_paths = "../figures/" not in tex_raw
                if not no_parent_fig_paths:
                    issues.append("Bundled main.tex still references '../figures/'")

                missing_refs = [fp for fp in ARXIV_FIG_PATHS if fp not in tex_raw]
                all_six_figs_referenced = not missing_refs
                if missing_refs:
                    issues.append(f"Bundled main.tex missing figure path refs: {missing_refs}")

                ascii_res = check_files_pure_ascii(
                    [
                        unpack_dir / "main.tex",
                        unpack_dir / "neurips_arxiv.sty",
                        unpack_dir / "references.bib",
                        unpack_dir / "main.bbl",
                    ]
                )
                if not ascii_res["passed"]:
                    issues.append(
                        f"Bundled TeX/Sty/Bib/Bbl has {ascii_res['non_ascii_bytes']} non-ASCII byte(s)"
                    )

                # Swap line 1 in temp unpack ONLY so Tectonic (XeTeX) can test-compile cleanly.
                if lines:
                    temp_tex = "\n".join([XETEX_PDFOUTPUT_GUARD] + lines[1:]) + (
                        "\n" if tex_raw.endswith("\n") else ""
                    )
                    tex_file.write_text(temp_tex, encoding="utf-8")

                proc = run_cmd(
                    [
                        tectonic_bin,
                        "-k",
                        "--keep-logs",
                        "--color",
                        "never",
                        "-p",
                        "-o",
                        str(build_dir),
                        str(tex_file),
                    ],
                    cwd=unpack_dir,
                )
                console_out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
                log_path = build_dir / "main.log"
                log_text = (
                    log_path.read_text(encoding="utf-8", errors="replace")
                    if log_path.is_file()
                    else ""
                )
                cand_pdf = build_dir / "main.pdf"
                comp = CompileResult(
                    tex_path="tarball:main.tex",
                    compiler=tectonic_bin,
                    exit_code=proc.returncode,
                    pdf_path=str(cand_pdf) if cand_pdf.is_file() else None,
                )
                _parse_compile_logs(log_text, console_out, comp, stderr_text=proc.stderr)
                if cand_pdf.is_file():
                    pdf_text, stray_hits = _check_pdftotext_stray_markers(
                        cand_pdf, pdftotext_bin
                    )
                    comp.extracted_text_chars = len(pdf_text)
                    comp.stray_text_markers = stray_hits
                    font_audit = check_pdf_fonts(cand_pdf, pdffonts_bin)
                    pdf_info = check_pdf_info_and_qpdf(
                        cand_pdf,
                        pdfinfo_bin=pdfinfo_bin,
                        qpdf_bin=qpdf_bin,
                        require_us_letter=True,
                    )
                    pdf_fonts_dict = asdict(font_audit)
                    pdf_info_dict = asdict(pdf_info)
                    if pdf_info.pages != expected_pages:
                        issues.append(
                            f"Tarball PDF page count {pdf_info.pages} != expected {expected_pages}"
                        )
                    if not pdf_info.passed:
                        issues.append(
                            f"Tarball PDF info/qpdf failed: letter={pdf_info.is_us_letter} qpdf_rc={pdf_info.qpdf_exit_code}"
                        )
                    if not font_audit.passed:
                        issues.append(
                            f"Tarball PDF fonts failed: type3={len(font_audit.type3_fonts)} unembedded={len(font_audit.unembedded_fonts)}"
                        )
                else:
                    issues.append("Tarball test compile did not emit main.pdf")

                comp.passed = (
                    comp.exit_code == 0
                    and cand_pdf.is_file()
                    and not comp.errors
                    and not comp.undefined_refs
                    and not comp.undefined_cites
                    and not comp.bibtex_missing
                    and not comp.multiply_defined_labels
                    and not comp.missing_chars
                    and not comp.missing_files
                    and not comp.overfull_hbox
                    and not comp.overfull_vbox
                    and not comp.rerun_warnings
                    and not comp.stderr_warnings
                    and not comp.log_warnings
                    and not comp.stray_text_markers
                    and comp.underfull_hbox_count == 0
                    and comp.underfull_vbox_count == 0
                )
                if not comp.passed:
                    issues.append("Tarball test compile had errors/warnings/stray markers")
                compile_res = asdict(comp)

    passed = not issues
    return passed, {
        "tarball": str(tarball_path),
        "regular_files": sorted(regular_files),
        "missing_files": missing_files,
        "extra_files": extra_files,
        "unsafe_members": unsafe_members,
        "junk_members": junk_members,
        "line1_actual": line1_actual,
        "line1_ok": line1_ok,
        "no_parent_fig_paths": no_parent_fig_paths,
        "all_six_figs_referenced": all_six_figs_referenced,
        "ascii": ascii_res,
        "compile": compile_res,
        "pdf_info": pdf_info_dict,
        "pdf_fonts": pdf_fonts_dict,
        "issues": issues,
        "passed": passed,
    }


def _print_arxiv_report(data: dict[str, Any]) -> None:
    print(f"=== ARXIV SUBMISSION TARBALL QA ({data['tarball']}) ===")
    print(f"[{'PASS' if data['passed'] else 'FAIL'}] tarball files={len(data.get('regular_files', []))}")
    print(
        f"  [{'PASS' if data.get('line1_ok') else 'FAIL'}] main.tex line 1 == \\pdfoutput=1 "
        f"(got {data.get('line1_actual', '')!r})"
    )
    print(
        f"  [{'PASS' if data.get('no_parent_fig_paths') else 'FAIL'}] no '../figures/' paths | "
        f"[{'PASS' if data.get('all_six_figs_referenced') else 'FAIL'}] all 6 figures/fig*.pdf referenced"
    )
    if "ascii" in data:
        _print_ascii_report(data["ascii"])
    comp = data.get("compile")
    if comp:
        print(
            f"  [{'PASS' if comp['passed'] else 'FAIL'}] test_compile rc={comp['exit_code']} "
            f"err={len(comp['errors'])} stderr_w={len(comp['stderr_warnings'])} "
            f"log_w={len(comp['log_warnings'])} undef_ref={len(comp['undefined_refs'])} "
            f"undef_cite={len(comp['undefined_cites'])} missing_files={len(comp['missing_files'])} "
            f"over_h={len(comp['overfull_hbox'])} under_h={comp['underfull_hbox_count']} "
            f"stray={len(comp['stray_text_markers'])}"
        )
    info = data.get("pdf_info")
    if info:
        print(
            f"  [{'PASS' if info['passed'] else 'FAIL'}] pdfinfo pages={info['pages']} "
            f"size={info['page_size_raw']} qpdf_rc={info['qpdf_exit_code']}"
        )
    fonts = data.get("pdf_fonts")
    if fonts:
        print(
            f"  [{'PASS' if fonts['passed'] else 'FAIL'}] pdffonts fonts={fonts['font_count']} "
            f"type3={len(fonts['type3_fonts'])} unembedded={len(fonts['unembedded_fonts'])}"
        )
    for iss in data.get("issues", []):
        print(f"  [FAIL] {iss}")


def check_bw_latex_style(tex_path: Path) -> dict[str, Any]:
    """Verify pure B&W text/rules/link rules in .tex and local .sty files."""
    files = _collect_tex_files(tex_path)
    violations: list[dict[str, Any]] = []
    hidelinks_files: list[str] = []
    sty_checked: list[str] = []

    for fpath in files:
        if fpath.suffix.lower() == ".sty":
            sty_checked.append(str(fpath))
        cleaned = strip_latex_comments(
            fpath.read_text(encoding="utf-8", errors="replace")
        )
        lines = cleaned.splitlines()
        line_starts: list[int] = []
        pos = 0
        for ln in lines:
            line_starts.append(pos)
            pos += len(ln) + 1

        if HIDELINKS_RE.search(cleaned):
            hidelinks_files.append(str(fpath))

        for m in PKG_IMPORT_RE.finditer(cleaned):
            lineno = _line_number_at(line_starts, m.start())
            snippet = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else m.group(0)
            for pkg in m.group(1).split(","):
                pkg_name = pkg.strip().lower()
                if pkg_name in FORBIDDEN_COLOR_PACKAGES:
                    violations.append(
                        {
                            "kind": f"package:{pkg_name}",
                            "file": str(fpath),
                            "line": lineno,
                            "snippet": snippet,
                        }
                    )

        for label, pat in FORBIDDEN_COLOR_MARKUP_PATTERNS:
            for m in pat.finditer(cleaned):
                lineno = _line_number_at(line_starts, m.start())
                snippet = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else m.group(0)
                violations.append(
                    {
                        "kind": label,
                        "file": str(fpath),
                        "line": lineno,
                        "snippet": snippet,
                    }
                )

    neurips_sty = tex_path.parent.resolve() / "neurips_arxiv.sty"
    if neurips_sty.is_file():
        hidelinks_ok = str(neurips_sty) in hidelinks_files
    else:
        hidelinks_ok = bool(hidelinks_files)

    passed = (not violations) and hidelinks_ok
    return {
        "files_checked": [str(f) for f in files],
        "sty_checked": sty_checked,
        "hidelinks_found_in": hidelinks_files,
        "hidelinks_ok": hidelinks_ok,
        "violations": violations,
        "passed": passed,
    }


def lint_tex_source(
    tex_path: Path,
    *,
    aux_text: str = "",
    pdf_text: str = "",
    total_pages: int | None = None,
    include_extra_leaks: bool = False,
) -> TexLintResult:
    """Run forbidden-term and advisory style linting on comment-stripped LaTeX."""
    files = _collect_tex_files(tex_path)
    forbidden_hits: list[LintHit] = []
    slop_counts: dict[str, int] = {name: 0 for name, _ in ADVISORY_SLOP_PATTERNS}
    slop_locations: dict[str, list[str]] = {name: [] for name, _ in ADVISORY_SLOP_PATTERNS}
    emdash_tex_count = 0
    emdash_unicode_count = 0
    bold_bullet_count = 0
    entry_stripped = ""

    patterns_to_check = COMPILED_FORBIDDEN + (
        EXTRA_LEAK_PATTERNS if include_extra_leaks else ()
    )

    for fpath in files:
        raw_text = fpath.read_text(encoding="utf-8", errors="replace")
        cleaned = strip_latex_comments(raw_text)
        if fpath.resolve() == tex_path.resolve():
            entry_stripped = cleaned

        lines = cleaned.splitlines()
        line_starts: list[int] = []
        pos = 0
        for ln in lines:
            line_starts.append(pos)
            pos += len(ln) + 1

        # Hard-fail forbidden terms (full text scan catches cross-line phrases).
        for term, pat in patterns_to_check:
            for m in pat.finditer(cleaned):
                lineno = _line_number_at(line_starts, m.start())
                snippet = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else m.group(0)
                if len(snippet) > 120:
                    snippet = snippet[:117] + "..."
                forbidden_hits.append(
                    LintHit(term=term, file=str(fpath), line=lineno, snippet=snippet)
                )

        # Advisory AI-slop terms (only count in .tex files, skip .sty macros).
        if fpath.suffix.lower() == ".tex":
            for label, pat in ADVISORY_SLOP_PATTERNS:
                for m in pat.finditer(cleaned):
                    slop_counts[label] += 1
                    lineno = _line_number_at(line_starts, m.start())
                    slop_locations[label].append(f"{fpath.name}:{lineno}")
            emdash_tex_count += len(EMDASH_TEX_RE.findall(cleaned))
            emdash_unicode_count += len(EMDASH_UNICODE_RE.findall(cleaned))
            bold_bullet_count += len(BOLD_BULLET_RE.findall(cleaned))

    # Concatenate entry + input .tex (in order) for \appendix detection.
    combined_tex = entry_stripped
    if not APPENDIX_CMD_RE.search(combined_tex):
        tex_chunks = [
            strip_latex_comments(f.read_text(encoding="utf-8", errors="replace"))
            for f in files
            if f.suffix.lower() == ".tex"
        ]
        combined_tex = "\n".join(tex_chunks)

    references_start: int | None = None
    appendix_start: int | None = None
    main_body_pages: int | None = None
    pre_appendix_pages: int | None = None
    appendix_pages: int | None = None
    main_body_target_ok: bool | None = None
    appendix_target_ok: bool | None = None
    page_budget_ok: bool | None = None
    main_body_method: str | None = None
    if total_pages is not None or aux_text or pdf_text:
        references_start, appendix_start, main_body_pages, main_body_method = (
            _detect_page_sections(combined_tex, aux_text, pdf_text, total_pages)
        )
        if appendix_start is not None and appendix_start >= 1:
            pre_appendix_pages = appendix_start - 1
            if total_pages is not None and total_pages >= appendix_start:
                appendix_pages = total_pages - appendix_start + 1
                appendix_target_ok = appendix_pages <= APPENDIX_MAX_PAGES
        if main_body_pages is not None:
            main_body_target_ok = MAIN_BODY_MIN_PAGES <= main_body_pages <= MAIN_BODY_MAX_PAGES
        if main_body_target_ok is not None or appendix_target_ok is not None:
            page_budget_ok = (main_body_target_ok is not False) and (
                appendix_target_ok is not False
            )

    return TexLintResult(
        files_scanned=[str(f) for f in files],
        forbidden_hits=forbidden_hits,
        slop_counts=slop_counts,
        slop_locations=slop_locations,
        emdash_tex_count=emdash_tex_count,
        emdash_unicode_count=emdash_unicode_count,
        bold_bullet_count=bold_bullet_count,
        total_pages=total_pages,
        references_start_page=references_start,
        appendix_start_page=appendix_start,
        main_body_pages=main_body_pages,
        pre_appendix_pages=pre_appendix_pages,
        appendix_pages=appendix_pages,
        main_body_target_ok=main_body_target_ok,
        appendix_target_ok=appendix_target_ok,
        page_budget_ok=page_budget_ok,
        main_body_method=main_body_method,
        passed=(len(forbidden_hits) == 0 and page_budget_ok is not False),
    )


def run_figures_checks(
    figures_dir: Path,
    *,
    dpi: int,
    pdftoppm_bin: str,
    pdffonts_bin: str,
    qpdf_bin: str | None = None,
    check_bw: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Run font/qpdf integrity (and optional strict B&W pixel checks) on figures/fig*."""
    pngs = sorted(figures_dir.glob("fig*.png"), key=natural_sort_key)
    pdfs = sorted(figures_dir.glob("fig*.pdf"), key=natural_sort_key)

    png_stats = [check_image_pure_bw(p) for p in pngs] if check_bw else []
    pdf_bw_stats: list[PixelStats] = []
    pdf_bw_errors: list[str] = []
    pdf_fonts: list[FontAudit] = []
    pdf_qpdf: list[dict[str, Any]] = []

    for pdf in pdfs:
        if check_bw:
            try:
                pdf_bw_stats.extend(
                    rasterize_pdf_check_bw(pdf, dpi=dpi, pdftoppm_bin=pdftoppm_bin)
                )
            except Exception as exc:
                pdf_bw_errors.append(str(exc))
        pdf_fonts.append(check_pdf_fonts(pdf, pdffonts_bin))
        if qpdf_bin:
            qproc = run_cmd([qpdf_bin, "--check", str(pdf)])
            pdf_qpdf.append(
                {
                    "path": str(pdf),
                    "exit_code": qproc.returncode,
                    "passed": (qproc.returncode == 0),
                    "output": (
                        qproc.stdout + ("\n" + qproc.stderr if qproc.stderr else "")
                    ).strip(),
                }
            )

    bw_ok = (
        (len(pngs) > 0 and all(s.passed for s in png_stats) and all(s.passed for s in pdf_bw_stats) and not pdf_bw_errors)
        if check_bw
        else True
    )
    qpdf_ok = all(q["passed"] for q in pdf_qpdf)
    passed = (
        len(pdfs) > 0
        and bw_ok
        and all(f.passed for f in pdf_fonts)
        and qpdf_ok
    )
    payload = {
        "figures_dir": str(figures_dir),
        "check_bw": check_bw,
        "png_count": len(pngs),
        "pdf_count": len(pdfs),
        "png_bw": [asdict(s) for s in png_stats],
        "pdf_bw": [asdict(s) for s in pdf_bw_stats],
        "pdf_bw_errors": pdf_bw_errors,
        "pdf_fonts": [asdict(f) for f in pdf_fonts],
        "pdf_qpdf": pdf_qpdf,
        "passed": passed,
    }
    return passed, payload


def compile_and_check_full(
    tex_path: Path,
    *,
    dpi: int,
    tectonic_bin: str,
    pdftoppm_bin: str,
    pdffonts_bin: str,
    pdfinfo_bin: str,
    pdftotext_bin: str,
    qpdf_bin: str | None,
    existing_pdf: Path | None = None,
    allow_figure_page_color: bool = False,
    strict_zero_warnings: bool = False,
    include_extra_leaks: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Compile tex_path in an isolated temp dir (or inspect existing_pdf) and verify everything."""
    with tempfile.TemporaryDirectory(prefix="qa_tectonic_build_") as tmpdir:
        out_dir = Path(tmpdir)
        aux_text = ""
        pdf_text = ""

        if existing_pdf is not None:
            compiled_pdf = existing_pdf.resolve()
            comp = CompileResult(
                tex_path=str(tex_path),
                compiler="skipped (--no-compile)",
                exit_code=0,
                pdf_path=str(compiled_pdf) if compiled_pdf.is_file() else None,
            )
            if not compiled_pdf.is_file():
                comp.errors.append(f"Existing PDF not found: {compiled_pdf}")
                comp.passed = False
        else:
            cmd = [
                tectonic_bin,
                "-k",
                "--keep-logs",
                "--color",
                "never",
                "-p",
                "-o",
                str(out_dir),
                str(tex_path.resolve()),
            ]
            proc = run_cmd(cmd, cwd=tex_path.resolve().parent)
            console_out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
            candidate_pdf = out_dir / f"{tex_path.stem}.pdf"
            log_path = out_dir / f"{tex_path.stem}.log"
            aux_path = out_dir / f"{tex_path.stem}.aux"
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            aux_text = aux_path.read_text(encoding="utf-8", errors="replace") if aux_path.is_file() else ""

            comp = CompileResult(
                tex_path=str(tex_path),
                compiler=tectonic_bin,
                exit_code=proc.returncode,
                pdf_path=str(candidate_pdf) if candidate_pdf.is_file() else None,
            )
            _parse_compile_logs(log_text, console_out, comp, stderr_text=proc.stderr)
            if proc.returncode != 0 and not comp.errors:
                comp.errors.append(f"tectonic exited with code {proc.returncode}")
            if not candidate_pdf.is_file():
                comp.errors.append(f"Compiled PDF missing: {candidate_pdf}")
            compiled_pdf = candidate_pdf

        page_bw_stats: list[PixelStats] = []
        page_bw_errors: list[str] = []
        font_audit: FontAudit | None = None
        pdf_info: PdfInfoResult | None = None
        figure_pages: set[int] = set()
        figure_pages_method = "not_applicable"
        non_figure_bw_ok = True

        if compiled_pdf.is_file():
            try:
                pdf_text, stray_hits = _check_pdftotext_stray_markers(compiled_pdf, pdftotext_bin)
                comp.extracted_text_chars = len(pdf_text)
                comp.stray_text_markers = stray_hits
                if not pdf_text.strip():
                    comp.errors.append("pdftotext extracted empty text from compiled PDF")
            except Exception as exc:
                comp.errors.append(str(exc))

            try:
                page_bw_stats = rasterize_pdf_check_bw(
                    compiled_pdf,
                    dpi=dpi,
                    pdftoppm_bin=pdftoppm_bin,
                    label_path=f"{tex_path.stem}.pdf",
                )
            except Exception as exc:
                page_bw_errors.append(str(exc))

            font_audit = check_pdf_fonts(compiled_pdf, pdffonts_bin)
            pdf_info = check_pdf_info_and_qpdf(
                compiled_pdf,
                pdfinfo_bin=pdfinfo_bin,
                qpdf_bin=qpdf_bin,
                require_us_letter=True,
            )

            if allow_figure_page_color:
                figure_pages, figure_pages_method = _detect_figure_pages(
                    aux_text, pdf_text, pdf_info.pages if pdf_info else None
                )
                non_fig_stats = [
                    s for s in page_bw_stats if s.page not in figure_pages
                ]
                non_figure_bw_ok = (
                    bool(page_bw_stats)
                    and bool(non_fig_stats)
                    and not page_bw_errors
                    and all(s.passed for s in non_fig_stats)
                )

        strict_warn_ok = True
        if strict_zero_warnings:
            strict_warn_ok = (
                not comp.stderr_warnings
                and not comp.log_warnings
                and not comp.rerun_warnings
                and comp.underfull_hbox_count == 0
                and comp.underfull_vbox_count == 0
            )

        comp.passed = (
            comp.exit_code == 0
            and compiled_pdf.is_file()
            and not comp.errors
            and not comp.undefined_refs
            and not comp.undefined_cites
            and not comp.bibtex_missing
            and not comp.multiply_defined_labels
            and not comp.missing_chars
            and not comp.missing_files
            and not comp.overfull_hbox
            and not comp.overfull_vbox
            and not comp.stray_text_markers
            and strict_warn_ok
        )

        lint_res = lint_tex_source(
            tex_path,
            aux_text=aux_text,
            pdf_text=pdf_text,
            total_pages=pdf_info.pages if pdf_info else None,
            include_extra_leaks=include_extra_leaks,
        )

        style_guard = check_bw_latex_style(tex_path) if allow_figure_page_color else None
        ascii_res: dict[str, Any] | None = None
        if strict_zero_warnings:
            ascii_paths = _collect_tex_files(tex_path)
            bib_cand = tex_path.resolve().parent / "references.bib"
            if bib_cand.is_file():
                ascii_paths.append(bib_cand)
            bbl_cand = out_dir / f"{tex_path.stem}.bbl"
            if bbl_cand.is_file():
                ascii_paths.append(bbl_cand)
            ascii_res = check_files_pure_ascii(ascii_paths)
        bw_ok = (
            non_figure_bw_ok
            if allow_figure_page_color
            else (bool(page_bw_stats) and all(s.passed for s in page_bw_stats) and not page_bw_errors)
        )
        fonts_ok = bool(font_audit and font_audit.passed)
        info_ok = bool(pdf_info and pdf_info.passed)
        style_ok = True if style_guard is None else bool(style_guard["passed"])
        ascii_ok = True if ascii_res is None else bool(ascii_res["passed"])
        passed = (
            comp.passed
            and bw_ok
            and fonts_ok
            and info_ok
            and lint_res.passed
            and style_ok
            and ascii_ok
        )

        payload = {
            "compile": asdict(comp),
            "allow_figure_page_color": allow_figure_page_color,
            "strict_zero_warnings": strict_zero_warnings,
            "figure_pages": sorted(figure_pages),
            "figure_pages_method": figure_pages_method,
            "style_guard": style_guard,
            "ascii": ascii_res,
            "pages_bw": [asdict(s) for s in page_bw_stats],
            "pages_bw_errors": page_bw_errors,
            "pdf_fonts": asdict(font_audit) if font_audit else None,
            "pdf_info": asdict(pdf_info) if pdf_info else None,
            "lint": asdict(lint_res),
            "passed": passed,
        }
        return passed, payload


def _print_figures_report(data: dict[str, Any]) -> None:
    print(f"=== FIGURES QA ({data['figures_dir']}) ===")
    print(f"PNG files: {data['png_count']} | PDF files: {data['pdf_count']}")
    if data.get("check_bw", True) and data["png_count"] == 0:
        print("  [FAIL] No fig*.png files found")
    if data["pdf_count"] == 0:
        print("  [FAIL] No fig*.pdf files found")

    if data.get("check_bw", True):
        for section, label in (("png_bw", "PNG B&W"), ("pdf_bw", "PDF B&W")):
            rows = data[section]
            fails = [r for r in rows if not r["passed"]]
            print(f"[{'PASS' if not fails else 'FAIL'}] {label}: {len(rows) - len(fails)}/{len(rows)} pure B&W (max_diff == 0)")
            for r in rows:
                tag = "PASS" if r["passed"] else "FAIL"
                pg = f" p{r['page']}" if r["page"] is not None else ""
                extra = ""
                if r["example_pixel"]:
                    ex = r["example_pixel"]
                    extra = f" example=({ex['x']},{ex['y']}) rgb={ex['rgb']} chroma_px={r['chroma_pixels']}/{r['total_pixels']}"
                alpha_note = " [alpha->white]" if r["had_alpha"] else ""
                print(
                    f"  [{tag}] {Path(r['path']).name}{pg}: {r['width']}x{r['height']} "
                    f"mode={r['mode']}{alpha_note} max_channel_diff={r['max_channel_diff']}{extra}"
                )
        for err in data["pdf_bw_errors"]:
            print(f"  [FAIL] Rasterize error: {err}")
    else:
        print("[INFO] Figure pixel check skipped (color figures allowed in this mode)")

    font_rows = data["pdf_fonts"]
    font_fails = [r for r in font_rows if not r["passed"]]
    print(f"[{'PASS' if not font_fails else 'FAIL'}] PDF Fonts: {len(font_rows) - len(font_fails)}/{len(font_rows)} clean")
    for r in font_rows:
        tag = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{tag}] {Path(r['path']).name}: fonts={r['font_count']} "
            f"type3={len(r['type3_fonts'])} unembedded={len(r['unembedded_fonts'])}"
        )
        for bad in r["type3_fonts"]:
            print(f"    Type 3: {bad}")
        for bad in r["unembedded_fonts"]:
            print(f"    Unembedded: {bad}")
        for warn in r["parse_warnings"]:
            print(f"    Parse warning: {warn}")

    qpdf_rows = data.get("pdf_qpdf", [])
    if qpdf_rows:
        qfails = [r for r in qpdf_rows if not r["passed"]]
        print(f"[{'PASS' if not qfails else 'FAIL'}] Figure qpdf --check: {len(qpdf_rows) - len(qfails)}/{len(qpdf_rows)} OK")
        for r in qfails:
            print(f"  [FAIL] {Path(r['path']).name}: rc={r['exit_code']} {r['output']}")


def _print_lint_report(lint: dict[str, Any]) -> None:
    print(f"=== TEX LINT ({len(lint['files_scanned'])} files scanned) ===")
    for f in lint["files_scanned"]:
        print(f"  - {f}")
    hits = lint["forbidden_hits"]
    print(f"[{'PASS' if not hits else 'FAIL'}] Forbidden terms: {len(hits)} hit(s)")
    for h in hits:
        print(f"  [FAIL] {Path(h['file']).name}:{h['line']} [{h['term']}]: {h['snippet']}")

    nonzero_slop = {k: v for k, v in lint["slop_counts"].items() if v > 0}
    print(f"[INFO] Advisory slop words: {sum(lint['slop_counts'].values())} total")
    if nonzero_slop:
        for k, v in sorted(nonzero_slop.items(), key=lambda kv: (-kv[1], kv[0])):
            locs = ", ".join(lint["slop_locations"][k][:6])
            more = f" (+{v - 6} more)" if v > 6 else ""
            print(f"  {k}: {v} [{locs}{more}]")
    print(
        f"[INFO] Style metrics: tex_emdash(---)={lint['emdash_tex_count']} "
        f"unicode_emdash={lint['emdash_unicode_count']} "
        f"bold_bullets={lint['bold_bullet_count']}"
    )
    if lint["total_pages"] is not None:
        mb = lint["main_body_pages"]
        ap = lint["appendix_pages"]
        mb_ok = lint["main_body_target_ok"]
        ap_ok = lint["appendix_target_ok"]
        mb_tag = "PASS" if mb_ok else ("FAIL" if mb_ok is False else "UNKNOWN")
        ap_tag = "PASS" if ap_ok else ("FAIL" if ap_ok is False else "UNKNOWN")
        print(
            f"[{mb_tag}] Main-body pages (excl. Refs/Appendix): {mb} "
            f"(required {MAIN_BODY_MIN_PAGES}-{MAIN_BODY_MAX_PAGES}; "
            f"refs_start={lint['references_start_page']}, "
            f"pre_appendix={lint['pre_appendix_pages']}, via={lint['main_body_method']})"
        )
        print(
            f"[{ap_tag}] Appendix pages: {ap} "
            f"(required <= {APPENDIX_MAX_PAGES}, target {APPENDIX_TARGET_MIN_PAGES}-{APPENDIX_MAX_PAGES}; "
            f"appendix_start={lint['appendix_start_page']}, total={lint['total_pages']})"
        )


def _print_full_report(data: dict[str, Any]) -> None:
    comp = data["compile"]
    print(f"=== COMPILE & LOG CHECK ({Path(comp['tex_path']).name}) ===")
    print(f"[{'PASS' if comp['passed'] else 'FAIL'}] compiler={comp['compiler']} exit_code={comp['exit_code']}")
    checks = (
        ("errors", comp["errors"]),
        ("undefined_refs", comp["undefined_refs"]),
        ("undefined_cites", comp["undefined_cites"]),
        ("bibtex_missing", comp["bibtex_missing"]),
        ("multiply_defined_labels", comp["multiply_defined_labels"]),
        ("missing_chars", comp["missing_chars"]),
        ("missing_files", comp["missing_files"]),
        ("overfull_hbox", comp["overfull_hbox"]),
        ("overfull_vbox", comp["overfull_vbox"]),
    )
    for label, items in checks:
        print(f"  [{'PASS' if not items else 'FAIL'}] {label}: {len(items)}")
        for item in items[:20]:
            print(f"    - {item}")
        if len(items) > 20:
            print(f"    ... (+{len(items) - 20} more)")
    stray = comp["stray_text_markers"]
    print(f"  [{'PASS' if not stray else 'FAIL'}] stray_pdftotext_markers: {len(stray)} (text_chars={comp['extracted_text_chars']})")
    for s in stray[:20]:
        print(f"    - p{s['page']}:L{s['line']} [{s['kind']}] {s['match']!r} in {s['context']!r}")
    strict_w = bool(data.get("strict_zero_warnings", False))
    print(
        f"  [{'PASS' if (not strict_w or (comp['underfull_hbox_count'] == 0 and comp['underfull_vbox_count'] == 0 and not comp['rerun_warnings'] and not comp['stderr_warnings'] and not comp['log_warnings'])) else 'FAIL'}] "
        f"underfull_hbox={comp['underfull_hbox_count']} "
        f"underfull_vbox={comp['underfull_vbox_count']} "
        f"rerun_warnings={len(comp['rerun_warnings'])} "
        f"stderr_warnings={len(comp['stderr_warnings'])} "
        f"log_warnings={len(comp['log_warnings'])}"
    )
    if strict_w:
        for w in comp["stderr_warnings"][:20]:
            print(f"    - stderr: {w}")
        for w in comp["log_warnings"][:20]:
            print(f"    - log: {w}")
        for w in comp["rerun_warnings"][:20]:
            print(f"    - rerun: {w}")

    style_guard = data.get("style_guard")
    if style_guard is not None:
        print("=== PURE B&W STYLE & MARKUP GUARD ===")
        print(
            f"  [{'PASS' if style_guard['passed'] else 'FAIL'}] "
            f"hidelinks_ok={style_guard['hidelinks_ok']} "
            f"violations={len(style_guard['violations'])}"
        )
        for v in style_guard["violations"][:20]:
            print(f"    [FAIL] {Path(v['file']).name}:{v['line']} [{v['kind']}]: {v['snippet']}")

    print("=== COMPILED PDF INTEGRITY & PURE B&W ===")
    info = data["pdf_info"]
    if info:
        print(
            f"  [{'PASS' if info['passed'] else 'FAIL'}] pdfinfo: pages={info['pages']} "
            f"size={info['page_size_raw']} us_letter={info['is_us_letter']} "
            f"pdf_v={info['pdf_version']} qpdf_rc={info['qpdf_exit_code']}"
        )
        if info["qpdf_exit_code"] not in (None, 0):
            print(f"    qpdf: {info['qpdf_output']}")
    fonts = data["pdf_fonts"]
    if fonts:
        print(
            f"  [{'PASS' if fonts['passed'] else 'FAIL'}] pdffonts: fonts={fonts['font_count']} "
            f"type3={len(fonts['type3_fonts'])} unembedded={len(fonts['unembedded_fonts'])}"
        )
        for bad in fonts["type3_fonts"]:
            print(f"    Type 3: {bad}")
        for bad in fonts["unembedded_fonts"]:
            print(f"    Unembedded: {bad}")
        for warn in fonts["parse_warnings"]:
            print(f"    Parse warning: {warn}")

    pbw = data["pages_bw"]
    if data.get("allow_figure_page_color", False):
        fig_pages = set(data.get("figure_pages", []))
        non_fig = [r for r in pbw if r["page"] not in fig_pages]
        fig_rows = [r for r in pbw if r["page"] in fig_pages]
        non_fig_fails = [r for r in non_fig if not r["passed"]]
        print(
            f"  [{'PASS' if (pbw and non_fig and not non_fig_fails and not data['pages_bw_errors']) else 'FAIL'}] "
            f"non_figure_pages_bw: {len(non_fig) - len(non_fig_fails)}/{len(non_fig)} pure B&W "
            f"(max_diff == 0; fig_pages={sorted(fig_pages)} via={data.get('figure_pages_method')})"
        )
        for r in non_fig_fails:
            ex = r["example_pixel"]
            ex_str = f" example=({ex['x']},{ex['y']}) rgb={ex['rgb']}" if ex else ""
            print(
                f"    [FAIL] non-fig p{r['page']}: {r['width']}x{r['height']} "
                f"max_channel_diff={r['max_channel_diff']} chroma_px={r['chroma_pixels']}{ex_str}"
            )
        if fig_rows:
            summary = ", ".join(
                f"p{r['page']}(max_diff={r['max_channel_diff']},chroma_px={r['chroma_pixels']})"
                for r in fig_rows
            )
            print(f"  [INFO] figure_pages (color allowed): {summary}")
    else:
        fails = [r for r in pbw if not r["passed"]]
        print(
            f"  [{'PASS' if (pbw and not fails and not data['pages_bw_errors']) else 'FAIL'}] "
            f"compiled_pages_bw: {len(pbw) - len(fails)}/{len(pbw)} pure B&W (max_diff == 0)"
        )
        for r in fails:
            ex = r["example_pixel"]
            ex_str = f" example=({ex['x']},{ex['y']}) rgb={ex['rgb']}" if ex else ""
            print(
                f"    [FAIL] p{r['page']}: {r['width']}x{r['height']} "
                f"max_channel_diff={r['max_channel_diff']} chroma_px={r['chroma_pixels']}{ex_str}"
            )
    for err in data["pages_bw_errors"]:
        print(f"    [FAIL] Rasterize error: {err}")

    if data.get("ascii") is not None:
        _print_ascii_report(data["ascii"])
    _print_lint_report(data["lint"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pure-B&W pixel, font, Tectonic build, and anti-slop QA verifier."
    )
    parser.add_argument(
        "--mode",
        choices=("figures", "full", "lint", "paper-bw-figs-color"),
        default=None,
        help=(
            "Verification mode: figures, full (strict B&W everywhere), "
            "paper-bw-figs-color (B&W paper + editorial color figures + 0 warnings), "
            "or lint."
        ),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("figures"),
        help="Directory containing fig*.png and fig*.pdf (default: figures).",
    )
    parser.add_argument(
        "--tex",
        type=Path,
        default=None,
        help="Path to main LaTeX file (required for --mode full).",
    )
    parser.add_argument(
        "--lint-tex",
        type=Path,
        default=None,
        help="Shortcut to lint a .tex file for forbidden terms and slop metrics.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Rasterization DPI for pdftoppm B&W verification (default: 150).",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="In --mode full, skip Tectonic compilation and inspect --pdf (or <tex_stem>.pdf).",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Existing PDF path when --no-compile is used.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="In --mode full, skip re-checking figures/fig*.{png,pdf}.",
    )
    parser.add_argument(
        "--check-arxiv-tarball",
        type=Path,
        default=None,
        help="Validate flat-root arXiv AutoTeX submission tarball (structure, ASCII, \\pdfoutput=1, test compile).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write a structured JSON QA report.",
    )
    args = parser.parse_args(argv)

    if args.mode is None:
        if args.lint_tex is not None:
            args.mode = "lint"
        elif args.tex is not None:
            args.mode = "full"
        elif args.check_arxiv_tarball is not None:
            args.mode = "arxiv"
        else:
            args.mode = "figures"
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dpi <= 0:
        sys.stderr.write("ERROR: --dpi must be a positive integer.\n")
        return 2

    backend = "numpy+PIL" if np is not None else "PIL"
    report: dict[str, Any] = {"mode": args.mode, "dpi": args.dpi, "pixel_backend": backend}
    overall_passed = True

    if args.mode == "lint":
        target = args.lint_tex or args.tex
        if target is None or not target.is_file():
            sys.stderr.write(f"ERROR: Valid --lint-tex (or --tex) path required; got {target}\n")
            return 2
        lint_res = lint_tex_source(target)
        ascii_paths = _collect_tex_files(target)
        bib_cand = target.resolve().parent / "references.bib"
        if bib_cand.is_file():
            ascii_paths.append(bib_cand)
        ascii_res = check_files_pure_ascii(ascii_paths)
        report["lint"] = asdict(lint_res)
        report["ascii"] = ascii_res
        _print_ascii_report(ascii_res)
        _print_lint_report(report["lint"])
        overall_passed = lint_res.passed and ascii_res["passed"]

    elif args.mode == "figures":
        pdftoppm_bin = find_tool("pdftoppm")
        pdffonts_bin = find_tool("pdffonts")
        if not pdftoppm_bin or not pdffonts_bin:
            sys.stderr.write("ERROR: pdftoppm and pdffonts are required for --mode figures.\n")
            return 2
        if not args.figures_dir.is_dir():
            sys.stderr.write(f"ERROR: figures directory not found: {args.figures_dir}\n")
            return 2
        fig_ok, fig_data = run_figures_checks(
            args.figures_dir,
            dpi=args.dpi,
            pdftoppm_bin=pdftoppm_bin,
            pdffonts_bin=pdffonts_bin,
        )
        report["figures"] = fig_data
        _print_figures_report(fig_data)
        overall_passed = fig_ok

        if args.lint_tex is not None:
            if not args.lint_tex.is_file():
                sys.stderr.write(f"ERROR: --lint-tex file not found: {args.lint_tex}\n")
                return 2
            lint_res = lint_tex_source(args.lint_tex)
            report["lint"] = asdict(lint_res)
            _print_lint_report(report["lint"])
            overall_passed = overall_passed and lint_res.passed

    elif args.mode in ("full", "paper-bw-figs-color"):
        is_color_figs = args.mode == "paper-bw-figs-color"
        tex_path = args.tex or args.lint_tex
        if tex_path is None or not tex_path.is_file():
            sys.stderr.write(
                f"ERROR: Valid --tex path required for --mode {args.mode}; got {tex_path}\n"
            )
            return 2

        tectonic_bin = find_tool("tectonic")
        pdftoppm_bin = find_tool("pdftoppm")
        pdffonts_bin = find_tool("pdffonts")
        pdfinfo_bin = find_tool("pdfinfo")
        pdftotext_bin = find_tool("pdftotext")
        qpdf_bin = find_tool("qpdf")
        missing = [
            name
            for name, path in (
                ("pdftoppm", pdftoppm_bin),
                ("pdffonts", pdffonts_bin),
                ("pdfinfo", pdfinfo_bin),
                ("pdftotext", pdftotext_bin),
            )
            if not path
        ]
        if not args.no_compile and not tectonic_bin:
            missing.append("tectonic")
        if missing:
            sys.stderr.write(f"ERROR: Missing required tools: {', '.join(missing)}\n")
            return 2

        if not args.skip_figures:
            if not args.figures_dir.is_dir():
                sys.stderr.write(f"ERROR: figures directory not found: {args.figures_dir}\n")
                return 2
            fig_ok, fig_data = run_figures_checks(
                args.figures_dir,
                dpi=args.dpi,
                pdftoppm_bin=pdftoppm_bin,  # type: ignore[arg-type]
                pdffonts_bin=pdffonts_bin,  # type: ignore[arg-type]
                qpdf_bin=qpdf_bin,
                check_bw=(not is_color_figs),
            )
            report["figures"] = fig_data
            _print_figures_report(fig_data)
            overall_passed = overall_passed and fig_ok

        existing_pdf = None
        if args.no_compile:
            existing_pdf = args.pdf or tex_path.with_suffix(".pdf")

        full_ok, full_data = compile_and_check_full(
            tex_path,
            dpi=args.dpi,
            tectonic_bin=tectonic_bin or "",
            pdftoppm_bin=pdftoppm_bin,  # type: ignore[arg-type]
            pdffonts_bin=pdffonts_bin,  # type: ignore[arg-type]
            pdfinfo_bin=pdfinfo_bin,  # type: ignore[arg-type]
            pdftotext_bin=pdftotext_bin,  # type: ignore[arg-type]
            qpdf_bin=qpdf_bin,
            existing_pdf=existing_pdf,
            allow_figure_page_color=is_color_figs,
            strict_zero_warnings=is_color_figs,
            include_extra_leaks=is_color_figs,
        )
        report["full"] = full_data
        _print_full_report(full_data)
        overall_passed = overall_passed and full_ok

    if args.check_arxiv_tarball is not None:
        tectonic_bin = find_tool("tectonic")
        pdffonts_bin = find_tool("pdffonts")
        pdfinfo_bin = find_tool("pdfinfo")
        pdftotext_bin = find_tool("pdftotext")
        qpdf_bin = find_tool("qpdf")
        missing = [
            name
            for name, path in (
                ("tectonic", tectonic_bin),
                ("pdffonts", pdffonts_bin),
                ("pdfinfo", pdfinfo_bin),
                ("pdftotext", pdftotext_bin),
            )
            if not path
        ]
        if missing:
            sys.stderr.write(
                f"ERROR: Missing required tools for --check-arxiv-tarball: {', '.join(missing)}\n"
            )
            return 2
        tar_ok, tar_data = _check_arxiv_tarball(
            args.check_arxiv_tarball,
            tectonic_bin=tectonic_bin,  # type: ignore[arg-type]
            pdffonts_bin=pdffonts_bin,  # type: ignore[arg-type]
            pdfinfo_bin=pdfinfo_bin,  # type: ignore[arg-type]
            pdftotext_bin=pdftotext_bin,  # type: ignore[arg-type]
            qpdf_bin=qpdf_bin,
        )
        report["arxiv_tarball"] = tar_data
        _print_arxiv_report(tar_data)
        overall_passed = overall_passed and tar_ok

    report["overall_passed"] = overall_passed
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== OVERALL: {'PASS' if overall_passed else 'FAIL'} (backend={backend}, dpi={args.dpi}) ===")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
