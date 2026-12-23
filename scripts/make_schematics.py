#!/usr/bin/env python3
"""Generate restrained editorial-color vector schematics (SVG -> outlined PDF + PNG).

Natively sized for the 5.50 in NeurIPS 2017 (Attention Is All You Need) single-column
text width (396 pt), matching the black-and-white manuscript typography with soft
Vaswani-style pastel block fills and a cohesive Nature palette:
  Deep Navy (#1D3557), Warm Vermilion (#C84B31), Sage Teal (#2A9D8F),
  Muted Amber (#D49A2A), and Slate (#5C6B73).

Produces:
  - fig1_architecture.{svg,pdf,png}: Metriplectic Cl_{3,0} closure network (a) and
                                     four-stage hybrid operator-split stepper (b).
  - fig2_pipeline.{svg,pdf,png}:     5-stage architecture-to-silicon workflow:
                                     General Architecture -> Quad-Kernel Lean 4 ->
                                     Helical MHD Example -> X-Ray -> Bare-Metal Silicon.

Rendered via rsvg-convert followed by Ghostscript -dNoOutputFonts vector outlining
so pdffonts reports 0 Type 3 / 0 unembedded fonts and qpdf --check passes cleanly.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

# ---------------------------------------------------------------------------
# Toolchain & Typography
# ---------------------------------------------------------------------------

RSVG_CONVERT = "/opt/homebrew/bin/rsvg-convert"
GHOSTSCRIPT = "/opt/homebrew/bin/gs"
DEFAULT_OUT_DIR = Path("/Users/gavin/Desktop/deducing/figures")

# Verified local macOS fonts with full Greek + math Unicode coverage
FONT_SANS = "Helvetica Neue, Arial Unicode MS, Apple Symbols, sans-serif"
FONT_MATH = "STIX Two Text, STIX Two Math, STIXGeneral, Arial Unicode MS, serif"
FONT_MONO = "Menlo, Courier New, monospace"

# Restrained Nature / Vaswani editorial palette
C: Dict[str, str] = {
    # Deep Navy — Geometry / Clifford Lift / Primary
    "navy": "#1D3557",
    "navy_mid": "#3E5C76",
    "navy_bg": "#EEF3F8",
    "navy_chip": "#DCE6F0",
    "navy_border": "#6F8BA4",
    # Muted Amber / Ochre — Zero-LayerNorm Rotor Core / Worked Example
    "amber": "#D49A2A",
    "amber_dark": "#8A6010",
    "amber_bg": "#FBF6E8",
    "amber_chip": "#F3E6C3",
    "amber_border": "#D1A954",
    # Sage Teal — Reversible Skew Engine L_theta / Lean 4 Verification
    "teal": "#2A9D8F",
    "teal_dark": "#1B6B61",
    "teal_bg": "#EDF7F5",
    "teal_chip": "#D4EDE8",
    "teal_border": "#6CB2A8",
    # Warm Vermilion / Coral — Dissipative PSD Metric M_theta / Reservoir r / X-Ray
    "coral": "#C84B31",
    "coral_dark": "#8F311E",
    "coral_bg": "#FDF0ED",
    "coral_chip": "#F6D9D2",
    "coral_border": "#D48472",
    # Slate Neutral — Fused Projection (S4) / Structural Dividers
    "slate": "#5C6B73",
    "slate_dark": "#3A454B",
    "slate_bg": "#F4F5F6",
    "slate_chip": "#E5E7EB",
    "slate_border": "#4B5563",
    # Ink & White
    "ink": "#1C2126",
    "muted": "#526069",
    "white": "#FFFFFF",
}

# ---------------------------------------------------------------------------
# Lightweight _{sub} / ^{sup} SVG markup parser
# ---------------------------------------------------------------------------

_MARKUP_RE = re.compile(r"([_^])\{([^}]+)\}")


def _parse_markup_spans(text: str, base_size: float) -> List[Tuple[str, float, float]]:
    out: List[Tuple[str, float, float]] = []
    pos = 0
    sub_size = max(4.2, base_size * 0.72)
    for m in _MARKUP_RE.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], base_size, 0.0))
        kind, inner = m.group(1), m.group(2)
        shift = base_size * (0.23 if kind == "_" else -0.32)
        out.append((inner, sub_size, shift))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], base_size, 0.0))
    return out


def _preserve_edge_spaces(s: str) -> str:
    if not s:
        return s
    leading = len(s) - len(s.lstrip(" "))
    trailing = len(s) - len(s.rstrip(" "))
    if leading == len(s):
        return "\u00A0" * leading
    core = s[leading:len(s) - trailing if trailing else len(s)]
    return ("\u00A0" * leading) + core + ("\u00A0" * trailing)


# ---------------------------------------------------------------------------
# Minimal SVG Builder (1 viewBox unit == 1 pt at 5.50 in = 396 pt)
# ---------------------------------------------------------------------------

class SVGBuilder:
    def __init__(self, width_pt: int, height_pt: int, title: str) -> None:
        self.width = width_pt
        self.height = height_pt
        self.phys_w = width_pt / 72.0
        self.phys_h = height_pt / 72.0
        self.title = title
        self.defs: List[str] = []
        self.body: List[str] = []
        self._register_markers()

    def _register_markers(self) -> None:
        for name, color, mw, mh in (
            ("arr-ink", C["ink"], 4.6, 3.9),
            ("arr-navy", C["navy"], 4.6, 3.9),
            ("arr-teal", C["teal_dark"], 4.6, 3.9),
            ("arr-coral", C["coral_dark"], 4.6, 3.9),
            ("arr-amber", C["amber_dark"], 4.6, 3.9),
            ("arr-slate", C["slate_dark"], 4.6, 3.9),
        ):
            self.defs.append(
                f'<marker id="{name}" viewBox="0 0 10 8" refX="8.4" refY="4" '
                f'markerWidth="{mw}" markerHeight="{mh}" orient="auto-start-reverse">'
                f'<path d="M 0 0.9 L 9.0 4 L 0 7.1 L 1.8 4 Z" fill="{color}"/>'
                f'</marker>'
            )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = C["white"],
        stroke: Optional[str] = C["navy"],
        sw: float = 0.78,
        rx: float = 0.0,
        dash: Optional[str] = None,
    ) -> None:
        attrs = [
            f'x="{x:.2f}"', f'y="{y:.2f}"',
            f'width="{w:.2f}"', f'height="{h:.2f}"',
            f'fill="{fill}"',
        ]
        if rx > 0:
            attrs.append(f'rx="{rx:.2f}" ry="{rx:.2f}"')
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{sw:.2f}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.body.append(f'<rect {" ".join(attrs)}/>')

    def top_band(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        rx: float = 3.0,
    ) -> None:
        r = min(rx, h)
        d = (
            f"M {x:.2f} {y + h:.2f} "
            f"L {x:.2f} {y + r:.2f} "
            f"Q {x:.2f} {y:.2f} {x + r:.2f} {y:.2f} "
            f"L {x + w - r:.2f} {y:.2f} "
            f"Q {x + w:.2f} {y:.2f} {x + w:.2f} {y + r:.2f} "
            f"L {x + w:.2f} {y + h:.2f} Z"
        )
        self.path(d, fill=fill, stroke=None)

    def left_tab(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        rx: float = 3.0,
    ) -> None:
        r = min(rx, w, h / 2.0)
        d = (
            f"M {x + w:.2f} {y:.2f} "
            f"L {x + r:.2f} {y:.2f} "
            f"Q {x:.2f} {y:.2f} {x:.2f} {y + r:.2f} "
            f"L {x:.2f} {y + h - r:.2f} "
            f"Q {x:.2f} {y + h:.2f} {x + r:.2f} {y + h:.2f} "
            f"L {x + w:.2f} {y + h:.2f} Z"
        )
        self.path(d, fill=fill, stroke=None)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = C["slate_dark"],
        sw: float = 0.78,
        dash: Optional[str] = None,
        marker_end: Optional[str] = None,
        cap: str = "butt",
    ) -> None:
        attrs = [
            f'x1="{x1:.2f}"', f'y1="{y1:.2f}"',
            f'x2="{x2:.2f}"', f'y2="{y2:.2f}"',
            f'stroke="{stroke}" stroke-width="{sw:.2f}" stroke-linecap="{cap}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if marker_end:
            attrs.append(f'marker-end="url(#{marker_end})"')
        self.body.append(f'<line {" ".join(attrs)}/>')

    def path(
        self,
        d: str,
        fill: str = "none",
        stroke: Optional[str] = C["slate_dark"],
        sw: float = 0.78,
        dash: Optional[str] = None,
        marker_end: Optional[str] = None,
        join: str = "round",
        cap: str = "butt",
    ) -> None:
        attrs = [f'd="{d}"', f'fill="{fill}"']
        if stroke:
            attrs.append(
                f'stroke="{stroke}" stroke-width="{sw:.2f}" '
                f'stroke-linejoin="{join}" stroke-linecap="{cap}"'
            )
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if marker_end:
            attrs.append(f'marker-end="url(#{marker_end})"')
        self.body.append(f'<path {" ".join(attrs)}/>')

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = C["white"],
        stroke: Optional[str] = C["navy"],
        sw: float = 0.75,
    ) -> None:
        attrs = [f'cx="{cx:.2f}"', f'cy="{cy:.2f}"', f'r="{r:.2f}"', f'fill="{fill}"']
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{sw:.2f}"')
        self.body.append(f'<circle {" ".join(attrs)}/>')

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 7.0,
        fill: str = C["ink"],
        weight: str = "400",
        anchor: str = "start",
        family: str = FONT_SANS,
        style: str = "normal",
    ) -> None:
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{family}" '
            f'font-size="{size:.2f}" font-weight="{weight}" font-style="{style}" '
            f'text-anchor="{anchor}" fill="{fill}">{escape(content)}</text>'
        )

    def mtext(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 7.0,
        fill: str = C["ink"],
        weight: str = "400",
        anchor: str = "start",
        family: str = FONT_MATH,
        style: str = "normal",
    ) -> None:
        chunks = _parse_markup_spans(content, size)
        if len(chunks) == 1 and chunks[0][2] == 0.0:
            self.text(
                x, y, content, size=size, fill=fill, weight=weight,
                anchor=anchor, family=family, style=style,
            )
            return
        cur_shift = 0.0
        parts: List[str] = []
        for chunk, csize, shift in chunks:
            chunk = _preserve_edge_spaces(chunk)
            dy = shift - cur_shift
            attrs = [f'font-size="{csize:.2f}"']
            if abs(dy) > 1e-3:
                attrs.append(f'dy="{dy:.2f}"')
            parts.append(f'<tspan {" ".join(attrs)}>{escape(chunk)}</tspan>')
            cur_shift = shift
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" xml:space="preserve" font-family="{family}" '
            f'font-size="{size:.2f}" font-weight="{weight}" font-style="{style}" '
            f'text-anchor="{anchor}" fill="{fill}">{"".join(parts)}</text>'
        )

    def render(self) -> str:
        defs_str = "\n  ".join(self.defs)
        body_str = "\n  ".join(self.body)
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{self.phys_w:.4f}in" height="{self.phys_h:.4f}in" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f'  <title>{escape(self.title)}</title>\n'
            f'  <defs>\n  {defs_str}\n  </defs>\n'
            f'  {body_str}\n'
            f'</svg>\n'
        )


# ---------------------------------------------------------------------------
# Figure 1: Iconic Vaswani-Style Pastel-Coded Architecture + 4-Stage Stepper
# ---------------------------------------------------------------------------

def build_fig1_svg() -> str:
    # Exact 5.50 in = 396 pt width, balanced height 306 pt
    W, H = 396, 306
    svg = SVGBuilder(W, H, title="Metriplectic Cl_{3,0} Closure and Four-Stage Stepper")
    svg.rect(0, 0, W, H, fill=C["white"], stroke=None)

    # Column geometry: generous center routing channel (x=180..216, 36 pt)
    ax, aw = 6.0, 174.0     # (a) x=6..180, center=93
    acx = ax + aw / 2.0
    bx, bw = 216.0, 174.0   # (b) x=216..390, center=303
    bcx = bx + bw / 2.0

    # Column headers
    svg.mtext(acx, 12.5, "(a) Metriplectic Cl_{3,0} Closure Network", size=7.8, fill=C["navy"], weight="700", anchor="middle", family=FONT_SANS)
    svg.text(bcx, 12.5, "(b) Four-Stage Operator-Split Stepper", size=7.8, fill=C["navy"], weight="700", anchor="middle")
    svg.line(ax, 17.0, ax + aw, 17.0, stroke=C["navy_border"], sw=0.8)
    svg.line(bx, 17.0, bx + bw, 17.0, stroke=C["navy_border"], sw=0.8)

    # =================== COLUMN (a): Closure Network ===================
    # Block 1: Coarse fields & reservoir (clean white + navy outline)
    y1, h1 = 24.5, 29.5
    svg.rect(ax + 6, y1, aw - 12, h1, fill=C["white"], stroke=C["navy"], sw=0.82, rx=3.2)
    svg.text(acx, y1 + 11.4, "Coarse Fields & Energy Reservoir", size=6.8, fill=C["navy"], weight="700", anchor="middle")
    svg.mtext(acx, y1 + 23.0, "(ū, b̄) ∈ im(P_{2/3}P_{spec}),   r = √(2e_{sgs}) ≥ 0", size=6.5, fill=C["ink"], anchor="middle", family=FONT_MATH)

    svg.line(acx, y1 + h1, acx, 65.0, stroke=C["navy"], sw=0.8, marker_end="arr-navy")

    # Block 2: Geometry / Clifford Lift (soft blue #EEF3F8)
    y2, h2 = 66.0, 50.5
    svg.rect(ax + 2, y2, aw - 4, h2, fill=C["navy_bg"], stroke=C["navy"], sw=0.82, rx=3.4)
    svg.text(acx, y2 + 11.2, "1-Voxel Filter G & Pin(3) Grade-Pure Lift", size=6.8, fill=C["navy"], weight="700", anchor="middle")
    svg.mtext(acx, y2 + 22.8, "G = (¼, ½, ¼)^{⊗3}  →  L̃^{u},  L̃^{ℰ},  q_{Germ}^{2}", size=6.5, fill=C["ink"], anchor="middle", family=FONT_MATH)

    # 4 harmonious grade-blade pills
    blades = [
        ("Λ^{0}: 19", C["white"], C["navy"], C["navy"], 1.18),
        ("Λ^{1}: 8", C["teal_chip"], C["teal_dark"], C["teal_dark"], 0.96),
        ("Λ^{2}: 4", C["amber_chip"], C["amber_dark"], C["amber_dark"], 0.90),
        ("Λ^{3}: 4", C["navy"], C["navy"], C["white"], 0.90),
    ]
    bgap = 3.5
    barea = aw - 20.0
    u_w = (barea - bgap * (len(blades) - 1)) / sum(b[4] for b in blades)
    cur_x = ax + 10.0
    for lbl, fcol, scol, tcol, wt in blades:
        w_i = u_w * wt
        svg.rect(cur_x, y2 + 29.5, w_i, 15.0, fill=fcol, stroke=scol, sw=0.68, rx=2.2)
        svg.mtext(cur_x + w_i / 2.0, y2 + 39.7, lbl, size=6.25, fill=tcol, weight="700", anchor="middle", family=FONT_MATH)
        cur_x += w_i + bgap

    svg.line(acx, y2 + h2, acx, 129.0, stroke=C["amber_dark"], sw=0.8, marker_end="arr-amber")

    # Block 3: Zero-LayerNorm Rotor Core (soft ochre #FBF6E8)
    # Pill shifted cleanly left (x=10..84) so vertical arrow at acx=93 clears it by 9 pt!
    cy, ch = 130.0, 79.5
    svg.rect(ax, cy, aw, ch, fill=C["amber_bg"], stroke=C["amber_dark"], sw=0.80, rx=4.2, dash="3.0,2.0")
    svg.rect(ax + 4, cy - 5.2, 74, 10.4, fill=C["white"], stroke=C["amber_dark"], sw=0.62, rx=2.2)
    svg.text(ax + 41, cy + 2.2, "ZERO-LAYERNORM CORE", size=5.35, fill=C["amber_dark"], weight="700", anchor="middle")

    # Sub-block 3a (runs FIRST in _apply_internal_equilibrium_core): Rational Rodrigues-Cayley rotor
    svg.rect(ax + 8, cy + 10.5, aw - 16, 28.2, fill=C["amber_chip"], stroke=C["amber_dark"], sw=0.78, rx=2.6)
    svg.text(acx, cy + 20.9, "Rational Rodrigues–Cayley Rotor", size=6.6, fill=C["ink"], weight="700", anchor="middle")
    svg.mtext(acx, cy + 32.5, "R_{k} = (1 + ½Ω_{k})(1 − ½Ω_{k})^{−1},   M_{k+1} = R_{k}M_{k}R_{k}^{−1}", size=6.0, fill=C["ink"], anchor="middle", family=FONT_MATH)

    svg.line(acx, cy + 38.7, acx, cy + 45.4, stroke=C["amber_dark"], sw=0.72, marker_end="arr-amber")

    # Sub-block 3b (runs SECOND): Pin(3)-Linear + Bilinear Cl_{3,0} grade products
    svg.rect(ax + 8, cy + 46.4, aw - 16, 27.0, fill=C["white"], stroke=C["amber_border"], sw=0.78, rx=2.6)
    svg.mtext(acx, cy + 56.7, "Pin(3)-Linear + Bilinear Grade Products", size=6.4, fill=C["ink"], weight="700", anchor="middle", family=FONT_SANS)
    svg.mtext(acx, cy + 67.7, "Λ^{1}Λ^{2} → Λ^{1,3}  ·  Λ^{2}Λ^{3} → Λ^{1}  ·  Λ^{1}Λ^{3} → Λ^{2}", size=6.2, fill=C["amber_dark"], anchor="middle", family=FONT_MATH)

    # Fork -> Two Equivariant Heads (PSD left coral -> S3; Rev right teal -> S2a: ZERO crossings!)
    hy, hh = 222.0, 32.5
    hw = 79.0
    lx_h = ax + 5.0
    rx_h = ax + aw - 5.0 - hw

    svg.line(acx, cy + ch, acx, 215.0, stroke=C["slate_dark"], sw=0.78)
    svg.line(lx_h + hw / 2.0, 215.0, acx, 215.0, stroke=C["coral_dark"], sw=0.78)
    svg.line(acx, 215.0, rx_h + hw / 2.0, 215.0, stroke=C["teal_dark"], sw=0.78)
    svg.line(lx_h + hw / 2.0, 215.0, lx_h + hw / 2.0, hy - 0.8, stroke=C["coral_dark"], sw=0.78, marker_end="arr-coral")
    svg.line(rx_h + hw / 2.0, 215.0, rx_h + hw / 2.0, hy - 0.8, stroke=C["teal_dark"], sw=0.78, marker_end="arr-teal")

    # Left Head: PSD Metric (soft coral)
    svg.rect(lx_h, hy, hw, hh, fill=C["coral_bg"], stroke=C["coral"], sw=0.82, rx=2.8)
    svg.text(lx_h + hw / 2.0, hy + 10.6, "PSD Metric Head", size=6.3, fill=C["coral_dark"], weight="700", anchor="middle")
    svg.mtext(lx_h + hw / 2.0, hy + 23.0, "ν_{ω,θ} ≽ 0,   η_{θ} ≽ 0", size=6.6, fill=C["ink"], anchor="middle", family="STIX Two Math, STIX Two Text, serif")

    # Right Head: Reversible Potentials (soft teal)
    svg.rect(rx_h, hy, hw, hh, fill=C["teal_bg"], stroke=C["teal"], sw=0.82, rx=2.8)
    svg.text(rx_h + hw / 2.0, hy + 10.6, "Reversible Head", size=6.3, fill=C["teal_dark"], weight="700", anchor="middle")
    svg.mtext(rx_h + hw / 2.0, hy + 23.0, "Ψ̂_{θ}^{rev},   ℰ̂_{θ}^{rev}", size=6.6, fill=C["ink"], anchor="middle", family=FONT_MATH)

    # =================== COLUMN (b): 4-Stage Stepper ===================
    svg.rect(bcx - 52, 23.2, 104, 14.5, fill=C["navy_bg"], stroke=C["navy"], sw=0.74, rx=7.2)
    svg.mtext(bcx, 32.9, "Z_{n} = (ū_{n}, b̄_{n}, r_{n})", size=6.5, fill=C["navy"], weight="700", anchor="middle", family=FONT_MATH)
    svg.line(bcx, 37.7, bcx, 45.2, stroke=C["navy"], sw=0.78, marker_end="arr-navy")

    tab_w = 22.0

    def _stage_box(y: float, h: float, tag: str, tab_fill: str, border_col: str, box_fill: str) -> None:
        svg.rect(bx, y, bw, h, fill=box_fill, stroke=border_col, sw=0.82, rx=3.0)
        svg.left_tab(bx, y, tab_w, h, fill=tab_fill, rx=3.0)
        svg.line(bx + tab_w, y, bx + tab_w, y + h, stroke=border_col, sw=0.65)
        svg.text(bx + tab_w / 2.0, y + h / 2.0 + 2.4, tag, size=6.5, fill=C["white"], weight="700", anchor="middle", family=FONT_MONO)

    # S1: Spectral Ideal MHD (navy tab, soft blue wash)
    sy1, sh1 = 46.2, 32.0
    _stage_box(sy1, sh1, "S1", C["navy"], C["navy"], C["navy_bg"])
    svg.text(bx + tab_w + 5.5, sy1 + 12.2, "Spectral Ideal MHD", size=6.7, fill=C["navy"], weight="700")
    svg.mtext(bx + tab_w + 5.5, sy1 + 24.0, "Guarded RRK4,   i k,   2/3-dealiased", size=6.35, fill=C["ink"], family=FONT_MATH)
    svg.line(bcx, sy1 + sh1, bcx, sy1 + sh1 + 9.2, stroke=C["slate_dark"], sw=0.78, marker_end="arr-slate")

    # S2a: Reversible Backscatter L_theta (sage teal)
    sy2, sh2 = 88.4, 38.5
    _stage_box(sy2, sh2, "S2a", C["teal"], C["teal_dark"], C["teal_bg"])
    svg.mtext(bx + tab_w + 5.5, sy2 + 11.8, "Reversible Backscatter L_{θ} (0-FFT)", size=6.45, fill=C["teal_dark"], weight="700", family=FONT_SANS)
    svg.mtext(bx + tab_w + 5.5, sy2 + 23.0, "Skew-RRK2 · ΔE_{tot} = 0 · ∇_{h}·Δ = 0", size=6.05, fill=C["ink"], family=FONT_MATH)
    svg.mtext(bx + tab_w + 5.5, sy2 + 33.0, "∇_{h}×(rΨ̂^{rev}),   ∇_{h}×(rℰ̂^{rev})", size=6.0, fill=C["teal_dark"], family=FONT_MATH)
    svg.line(bcx, sy2 + sh2, bcx, sy2 + sh2 + 9.2, stroke=C["slate_dark"], sw=0.78, marker_end="arr-slate")

    # S3: Curl-Curl PSD Metric M_theta (warm vermilion / coral)
    sy3, sh3 = 137.1, 39.0
    _stage_box(sy3, sh3, "S3", C["coral"], C["coral_dark"], C["coral_bg"])
    svg.mtext(bx + tab_w + 5.5, sy3 + 11.8, "Curl–Curl PSD Metric M_{θ} (0-FFT)", size=6.45, fill=C["coral_dark"], weight="700", family=FONT_SANS)
    svg.mtext(bx + tab_w + 5.5, sy3 + 23.2, "∇_{h}×(ν_{ω,θ}∇_{h}×ū), ∇_{h}×(η_{θ}∇_{h}×b̄)", size=5.40, fill=C["ink"], family=FONT_MATH)
    svg.mtext(bx + tab_w + 82.0, sy3 + 23.2, "·  ν, η ≽ 0", size=5.40, fill=C["ink"], family="STIX Two Math, STIX Two Text, serif")
    svg.mtext(bx + tab_w + 5.5, sy3 + 33.4, "δe_{sgs} = ΔE_{diss} ≥ 0   (e_{sgs} = ½r^{2}, r ≥ 0)", size=5.85, fill=C["coral_dark"], family=FONT_MATH)
    svg.line(bcx, sy3 + sh3, bcx, sy3 + sh3 + 9.2, stroke=C["slate_dark"], sw=0.78, marker_end="arr-slate")

    # S4: Fused 1-FFT Pair Projection & Diffusion (clean neutral gray)
    sy4, sh4 = 186.3, 45.5
    _stage_box(sy4, sh4, "S4", C["slate"], C["slate_dark"], C["slate_bg"])
    svg.text(bx + tab_w + 5.5, sy4 + 11.4, "Fused 1-FFT Pair: Project & Diffuse", size=6.45, fill=C["slate_dark"], weight="700")
    pills = [
        ("P_{2/3}P_{spec}", "Q_{filt} ≥ 0", 0.96),
        ("Craya–Herring", "Cayley", 1.18),
        ("Spec. CN", "Q_{mol} ≥ 0", 0.92),
    ]
    pgap = 2.8
    px_area = bw - tab_w - 9.0
    pu = (px_area - pgap * 2.0) / sum(p[2] for p in pills)
    px_c = bx + tab_w + 4.5
    for top_t, bot_t, wt in pills:
        pw_i = pu * wt
        svg.rect(px_c, sy4 + 16.8, pw_i, 23.0, fill=C["white"], stroke=C["slate_border"], sw=0.68, rx=2.2)
        is_ch = "Craya" in top_t
        svg.mtext(
            px_c + pw_i / 2.0, sy4 + 26.2, top_t,
            size=5.35 if is_ch else 5.6, fill=C["ink"], weight="700", anchor="middle",
            family=FONT_SANS if is_ch else FONT_MATH,
        )
        svg.mtext(
            px_c + pw_i / 2.0, sy4 + 35.6, bot_t,
            size=5.35, fill=C["muted"], anchor="middle",
            family=FONT_SANS if bot_t == "Cayley" else FONT_MATH,
        )
        px_c += pw_i + pgap

    svg.line(bcx, sy4 + sh4, bcx, sy4 + sh4 + 7.2, stroke=C["navy"], sw=0.78, marker_end="arr-navy")
    svg.rect(bcx - 56, 240.0, 112, 14.8, fill=C["navy_bg"], stroke=C["navy"], sw=0.74, rx=7.4)
    svg.mtext(bcx, 249.9, "Z_{n+1} = (ū_{n+1}, b̄_{n+1}, r_{n+1})", size=6.45, fill=C["navy"], weight="700", anchor="middle", family=FONT_MATH)

    # =========== Crossing-Free Coupling Connectors (a) -> (b) ===========
    # Reversible head (teal) -> inner rail x=191 -> S2a
    svg.path(
        "M 175.0 238.2 L 191.0 238.2 L 191.0 107.6 L 215.0 107.6",
        stroke=C["teal_dark"], sw=0.82, marker_end="arr-teal",
    )
    svg.rect(193.0, 94.0, 21.0, 10.6, fill=C["white"], stroke=None)
    svg.mtext(199.6, 102.2, "Ψ", size=6.0, fill=C["teal_dark"], weight="700", anchor="middle", family=FONT_MATH)
    svg.path("M 197.9 96.8 L 199.6 95.3 L 201.3 96.8", stroke=C["teal_dark"], sw=0.6)
    svg.text(202.7, 102.2, ",", size=6.0, fill=C["teal_dark"], weight="700", anchor="middle", family=FONT_MATH)
    svg.mtext(207.2, 102.2, "ℰ", size=6.0, fill=C["teal_dark"], weight="700", anchor="middle", family=FONT_MATH)
    svg.path("M 205.5 96.8 L 207.2 95.3 L 208.9 96.8", stroke=C["teal_dark"], sw=0.6)

    # PSD metric head (coral) -> bottom rail y=262.5 -> outer rail x=202.5 -> S3
    svg.path(
        "M 50.5 254.5 L 50.5 262.5 L 202.5 262.5 L 202.5 156.6 L 215.0 156.6",
        stroke=C["coral_dark"], sw=0.82, dash="3.0,1.8", marker_end="arr-coral",
    )
    svg.rect(193.2, 144.0, 20.5, 9.6, fill=C["white"], stroke=None)
    svg.mtext(203.4, 151.0, "ν, η", size=6.0, fill=C["coral_dark"], weight="700", anchor="middle", family=FONT_MATH)

    # =================== Bottom Invariant Strip ===================
    iy, ih = 273.5, 22.8
    svg.rect(ax, iy, W - 2 * ax, ih, fill=C["navy"], stroke=C["navy"], sw=0.85, rx=3.0)
    svg.mtext(
        127.0, iy + 14.2,
        "Unforced: E_{tot}(Z_{n+1}) + Q_{mol} + Q_{filt} = E_{tot}(Z_{n})",
        size=6.65, fill=C["white"], weight="700", anchor="middle", family=FONT_MATH,
    )
    svg.text(215.0, iy + 14.2, "·", size=7.2, fill=C["white"], weight="700", anchor="middle", family=FONT_MATH)
    svg.mtext(
        256.0, iy + 14.2,
        "div_{spec}(ū, b̄) = 0",
        size=6.65, fill=C["white"], weight="700", anchor="middle", family=FONT_MATH,
    )
    svg.text(297.0, iy + 14.2, "·", size=7.2, fill=C["white"], weight="700", anchor="middle", family=FONT_MATH)
    svg.mtext(
        328.0, iy + 14.2,
        "r_{n+1} ≥ 0",
        size=6.65, fill=C["white"], weight="700", anchor="middle", family=FONT_MATH,
    )

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 2: Architecture-to-Silicon 5-Stage Horizontal Workflow (5.50 in)
# ---------------------------------------------------------------------------

def build_fig2_svg() -> str:
    # Exact 5.50 in = 396 pt width, sleek ~3.3:1 aspect (396 x 120 pt)
    W, H = 396, 120
    svg = SVGBuilder(W, H, title="End-to-End Architecture-to-Silicon Workflow")
    svg.rect(0, 0, W, H, fill=C["white"], stroke=None)

    stages = [
        (
            "1", "General Architecture",
            C["navy_bg"], C["navy"], C["navy"], C["navy_chip"],
            ["Pin(3) Cl_{3,0} lift", "Zero-LayerNorm rotor", "Skew L_{θ} + PSD M_{θ}", "Reservoir r ≥ 0"],
            "Domain-general",
        ),
        (
            "2", "Quad-Kernel Lean 4",
            C["amber_bg"], C["amber_dark"], C["amber_dark"], C["amber_chip"],
            ["75 Core + 36 MHD", "111 theorems, pure Init", "lean · nanoda_bin", "lean4checker, lean4lean"],
            "4/4 proof kernels",
        ),
        (
            "3", "Helical MHD Example",
            C["teal_bg"], C["teal_dark"], C["teal_dark"], C["teal_chip"],
            ["276 fp64 DNS runs", "128^{3} ID, 256^{3} OOD", "100 τ_{0} horizon", "0/660 OOD blow-ups"],
            "Flagship test",
        ),
        (
            "4", "Principal-Axis X-Ray",
            C["coral_bg"], C["coral_dark"], C["coral_dark"], C["coral_chip"],
            ["Schur → JADE / SVD", "STLSQ pruning", "7-term plasma law", "Pm_{t} ≈ 1.80"],
            "512 B law",
        ),
        (
            "5", "Bare-Metal Silicon",
            C["navy"], C["white"], C["navy"], C["navy_bg"],
            ["Zero-heap C11", "AVX-512 SIMD", "Hopper sm_90 CUDA", "Weights in .rodata"],
            "CPU↔GPU B^{*}=512",
        ),
    ]

    pad_x = 4.5
    gap = 8.5
    cw = (W - 2.0 * pad_x - 4.0 * gap) / 5.0  # 70.6 pt each
    cy = 11.0
    ch = 98.0
    hdr_h = 23.0

    for idx, (num, title, hfill, htcol, border_c, pill_bg, lines, footer) in enumerate(stages):
        x = pad_x + idx * (cw + gap)
        cx = x + cw / 2.0

        svg.rect(x, cy, cw, ch, fill=C["white"], stroke=border_c, sw=0.84, rx=3.2)
        svg.top_band(x, cy, cw, hdr_h, fill=hfill, rx=3.2)
        svg.line(x, cy + hdr_h, x + cw, cy + hdr_h, stroke=border_c, sw=0.68)

        # Crisp circular step badge straddling top border
        bc = C["white"] if idx == 4 else border_c
        bt = C["navy"] if idx == 4 else C["white"]
        svg.circle(cx, cy, 6.2, fill=bc, stroke=border_c, sw=0.78)
        svg.text(cx, cy + 2.3, num, size=6.1, fill=bt, weight="700", anchor="middle")

        # Title (strip _{...}/^{...} markup before measuring visible character length)
        vis_title = re.sub(r"[_^]\{([^}]+)\}", r"\1", title)
        tfs = 5.75 if len(vis_title) >= 20 else 6.15
        svg.mtext(cx, cy + 16.2, title, size=tfs, fill=htcol, weight="700", anchor="middle", family=FONT_SANS)

        # Consistent sans body lines
        for li, ln in enumerate(lines):
            ly = cy + 36.2 + li * 11.6
            vis_ln = re.sub(r"[_^]\{([^}]+)\}", r"\1", ln)
            fs = 5.35 if len(vis_ln) >= 22 else 5.85
            svg.mtext(cx, ly, ln, size=fs, fill=C["ink"], anchor="middle", family=FONT_SANS)

        # Bottom chip
        svg.line(x + 6, cy + ch - 19.0, x + cw - 6, cy + ch - 19.0, stroke=C["slate_chip"], sw=0.6)
        svg.rect(x + 4.5, cy + ch - 15.0, cw - 9.0, 11.2, fill=pill_bg, stroke=border_c, sw=0.52, rx=5.6)
        vis_foot = re.sub(r"[_^]\{([^}]+)\}", r"\1", footer)
        ffs = 5.15 if len(vis_foot) >= 16 else 5.65
        svg.mtext(cx, cy + ch - 7.3, footer, size=ffs, fill=C["navy"] if idx == 4 else htcol, weight="700", anchor="middle", family=FONT_SANS)

        # Arrow to next stage
        if idx < len(stages) - 1:
            ay = cy + ch / 2.0
            svg.line(x + cw + 0.5, ay, x + cw + gap - 0.8, ay, stroke=C["slate_dark"], sw=0.85, marker_end="arr-slate")

    return svg.render()


# ---------------------------------------------------------------------------
# Rendering & CLI
# ---------------------------------------------------------------------------

def render_svg_bundle(svg_text: str, out_dir: Path, stem: str, dpi: int = 300) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{stem}.svg"
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"

    svg_path.write_text(svg_text, encoding="utf-8")

    # rsvg-convert -> Ghostscript -dNoOutputFonts (PRESERVES full editorial color!)
    # so pdffonts reports 0 Type 3 / 0 unembedded fonts.
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_f:
        raw_pdf_path = Path(tmp_f.name)
    try:
        subprocess.run([RSVG_CONVERT, "-f", "pdf", "-o", str(raw_pdf_path), str(svg_path)], check=True)
        subprocess.run(
            [
                GHOSTSCRIPT, "-q", "-dNOPAUSE", "-dBATCH",
                "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
                "-dNoOutputFonts",
                f"-sOutputFile={pdf_path}", str(raw_pdf_path),
            ],
            check=True,
        )
        pdf_path.chmod(0o644)
    finally:
        raw_pdf_path.unlink(missing_ok=True)

    subprocess.run(
        [RSVG_CONVERT, "-f", "png", "--dpi-x", str(dpi), "--dpi-y", str(dpi), "-o", str(png_path), str(svg_path)],
        check=True,
    )
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build editorial-color vector schematics Fig 1 & Fig 2.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--only", choices=["all", "fig1", "fig2"], default="all")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not Path(RSVG_CONVERT).is_file():
        print(f"ERROR: rsvg-convert not found at {RSVG_CONVERT}", file=sys.stderr)
        return 1
    if not Path(GHOSTSCRIPT).is_file():
        print(f"ERROR: gs not found at {GHOSTSCRIPT}", file=sys.stderr)
        return 1

    outputs: List[Path] = []
    if args.only in ("all", "fig1"):
        outputs.extend(render_svg_bundle(build_fig1_svg(), args.out_dir, "fig1_architecture", dpi=args.dpi).values())
    if args.only in ("all", "fig2"):
        outputs.extend(render_svg_bundle(build_fig2_svg(), args.out_dir, "fig2_pipeline", dpi=args.dpi).values())

    for path in outputs:
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
