"""Publication-grade editorial-color Matplotlib styling utilities.

Shared styling module tailored for the single-column NeurIPS 2017
(Attention Is All You Need) 5.50 in text width. The surrounding manuscript
stays strictly black-and-white (neurips_arxiv.sty), while figures use a
restrained, colorblind-safe Nature/Vaswani editorial palette paired with
redundant line styles, marker shapes/fills, and hatching for grayscale legibility.

Enforces:
- TrueType vector text embedding (pdf.fonttype=42, ps.fonttype=42; zero Type 3).
- Matched STIX serif + STIX mathtext typography consistent with Times body text.
- Restrained editorial palette: Deep Navy, Warm Vermilion, Sage Teal, Muted Amber, Slate.
- Dual vector PDF + 300 DPI PNG export helper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# Standard publication dimensions (inches)
# ---------------------------------------------------------------------------
NEURIPS_WIDTH: float = 5.50
SINGLE_COL_WIDTH: float = 3.35
DOUBLE_COL_WIDTH: float = NEURIPS_WIDTH

# ---------------------------------------------------------------------------
# Restrained editorial colorblind-safe palette (Nature / Vaswani style)
# ---------------------------------------------------------------------------
PALETTE: Dict[str, str] = {
    "navy": "#1D3557",
    "navy_mid": "#3E5C76",
    "navy_bg": "#EEF3F8",
    "navy_border": "#8FA7BF",
    "vermilion": "#C84B31",
    "vermilion_dark": "#963420",
    "vermilion_bg": "#FDF0ED",
    "vermilion_border": "#DF9C8E",
    "teal": "#2A9D8F",
    "teal_dark": "#1C6E64",
    "teal_bg": "#EDF7F5",
    "teal_border": "#87C7BF",
    "amber": "#D49A2A",
    "amber_dark": "#946814",
    "amber_bg": "#FBF6E8",
    "amber_border": "#E3C581",
    "plum": "#6D597A",
    "plum_dark": "#4F3F59",
    "plum_bg": "#F3EFF6",
    "plum_border": "#B2A4BC",
    "slate": "#5C6B73",
    "slate_dark": "#3A454B",
    "slate_mid": "#7F8C94",
    "slate_light": "#B8C2C7",
    "slate_pale": "#DCE3E8",
    "slate_bg": "#F2F4F6",
    "ink": "#1C2126",
    "black": "#000000",
    "white": "#FFFFFF",
}

# Structural accents
GRID_COLOR: str = "#E2E6EA"
SPINE_COLOR: str = "#2B3137"
THRESHOLD_COLOR: str = "#4E5B62"
BAND_LEFT_COLOR: str = "#EEF3F8"
BAND_RIGHT_COLOR: str = "#EDF7F5"
CALLOUT_BG: str = "#F7F9FB"
CALLOUT_EDGE: str = "#8FA7BF"
ANNOTATION_MUTED: str = "#4E5B62"

# ---------------------------------------------------------------------------
# Consistent visual encoding across paper figures (color + shape + linestyle)
# ---------------------------------------------------------------------------
METHOD_STYLES: Dict[str, Dict[str, object]] = {
    "metriplectic": {
        "color": PALETTE["navy"],
        "marker": "o",
        "markerfacecolor": PALETTE["navy"],
        "markeredgecolor": PALETTE["ink"],
        "linestyle": "-",
        "linewidth": 1.65,
        "markersize": 4.4,
        "zorder": 6,
    },
    "b7_unconstrained": {
        "color": PALETTE["plum"],
        "marker": "D",
        "markerfacecolor": PALETTE["plum"],
        "markeredgecolor": PALETTE["ink"],
        "linestyle": (0, (3, 1.5)),
        "linewidth": 1.25,
        "markersize": 4.0,
        "zorder": 4,
    },
    "b3_fno": {
        "color": PALETTE["teal_dark"],
        "marker": "^",
        "markerfacecolor": PALETTE["teal"],
        "markeredgecolor": PALETTE["ink"],
        "linestyle": "-.",
        "linewidth": 1.25,
        "markersize": 4.4,
        "zorder": 4,
    },
    "b5_swin": {
        "color": PALETTE["amber_dark"],
        "marker": "s",
        "markerfacecolor": PALETTE["amber"],
        "markeredgecolor": PALETTE["ink"],
        "linestyle": "--",
        "linewidth": 1.25,
        "markersize": 4.0,
        "zorder": 4,
    },
    "b4_cnext": {
        "color": PALETTE["vermilion_dark"],
        "marker": "v",
        "markerfacecolor": PALETTE["vermilion"],
        "markeredgecolor": PALETTE["ink"],
        "linestyle": ":",
        "linewidth": 1.35,
        "markersize": 4.4,
        "zorder": 3,
    },
    "classical": {
        "color": PALETTE["slate_mid"],
        "marker": "P",
        "markerfacecolor": PALETTE["slate_pale"],
        "markeredgecolor": PALETTE["slate_dark"],
        "linestyle": (0, (2, 1.2, 1, 1.2)),
        "linewidth": 1.15,
        "markersize": 4.2,
        "zorder": 2,
    },
}

_FALLBACK_COLORS: Tuple[str, ...] = ("navy", "vermilion", "teal", "amber", "slate", "navy_mid")
_FALLBACK_MARKERS: Tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")
_FALLBACK_LINESTYLES: Tuple[object, ...] = (
    "-",
    "--",
    "-.",
    ":",
    (0, (4, 1.5)),
    (0, (2, 1.2, 1, 1.2)),
)


def get_method_style(key: str, index: int = 0) -> Dict[str, object]:
    """Return a consistent editorial style dict for a method key."""
    if key in METHOD_STYLES:
        return dict(METHOD_STYLES[key])
    col = PALETTE[_FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]]
    return {
        "color": col,
        "marker": _FALLBACK_MARKERS[index % len(_FALLBACK_MARKERS)],
        "markerfacecolor": col if index % 2 == 0 else PALETTE["white"],
        "markeredgecolor": PALETTE["ink"],
        "linestyle": _FALLBACK_LINESTYLES[index % len(_FALLBACK_LINESTYLES)],
        "linewidth": 1.3,
        "markersize": 4.2,
        "zorder": 3,
    }


def apply_publication_style(font_family: str = "serif", base_fontsize: float = 7.6) -> None:
    """Configure global Matplotlib rcParams for crisp editorial vector PDFs."""
    if font_family == "serif":
        family_list = ["STIXGeneral", "Times New Roman", "DejaVu Serif"]
        mathtext_fontset = "stix"
    elif font_family == "sans":
        family_list = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
        mathtext_fontset = "stixsans"
    else:
        raise ValueError(f"Unsupported font_family={font_family!r}; expected 'serif' or 'sans'.")

    mpl.rcParams.update(
        {
            # TrueType vector font embedding (zero Type 3 bitmaps)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.use14corefonts": False,
            "svg.fonttype": "none",
            # Typography (legible 6.5–8.5 pt at native 5.50 in width)
            "font.family": font_family,
            f"font.{font_family}": family_list,
            "mathtext.fontset": mathtext_fontset,
            "font.size": base_fontsize,
            "axes.titlesize": base_fontsize + 0.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 5.0,
            "axes.titlecolor": PALETTE["ink"],
            "axes.labelsize": base_fontsize,
            "axes.labelcolor": PALETTE["ink"],
            "axes.labelpad": 3.2,
            "xtick.labelsize": base_fontsize - 0.7,
            "ytick.labelsize": base_fontsize - 0.7,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            # Axes & spines
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.68,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": False,
            # Ticks
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.9,
            "ytick.major.size": 2.9,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.major.pad": 2.2,
            "ytick.major.pad": 2.2,
            # Grid
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.48,
            "grid.linestyle": "-",
            "grid.alpha": 1.0,
            # Hatching crispness
            "hatch.linewidth": 0.45,
            "hatch.color": PALETTE["navy"],
            # Lines & error bars
            "lines.linewidth": 1.35,
            "lines.markersize": 4.2,
            "lines.markeredgewidth": 0.6,
            "errorbar.capsize": 2.0,
            # Legends
            "legend.fontsize": base_fontsize - 1.0,
            "legend.title_fontsize": base_fontsize - 0.6,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["white"],
            "legend.edgecolor": PALETTE["slate_light"],
            "legend.framealpha": 0.98,
            "legend.borderpad": 0.30,
            "legend.labelspacing": 0.28,
            "legend.handlelength": 1.7,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 0.9,
            # Figure & export
            "figure.facecolor": PALETTE["white"],
            "axes.facecolor": PALETTE["white"],
            "savefig.facecolor": PALETTE["white"],
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def figsize_single(aspect: float = 0.72) -> Tuple[float, float]:
    """Compact half-width figure size (width = 3.35 in)."""
    return (SINGLE_COL_WIDTH, SINGLE_COL_WIDTH * aspect)


def figsize_neurips(aspect: float = 0.56) -> Tuple[float, float]:
    """Native NeurIPS 2017 single-column text-width figure (width = 5.50 in)."""
    return (NEURIPS_WIDTH, NEURIPS_WIDTH * aspect)


def despine(ax: Axes, top: bool = True, right: bool = True, trim: bool = False) -> None:
    """Remove top/right spines cleanly."""
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    if trim:
        ax.spines["left"].set_bounds(*ax.get_ylim())
        ax.spines["bottom"].set_bounds(*ax.get_xlim())


def add_subtle_grid(ax: Axes, axis: str = "y", which: str = "major") -> None:
    """Add faint background gridlines behind plotted artists."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, which=which, color=GRID_COLOR, linewidth=0.48, linestyle="-", alpha=1.0)


def add_panel_label(
    ax: Axes,
    label: str,
    x: float = 0.0,
    y: float = 1.05,
    fontsize: float = 8.4,
) -> None:
    """Place a crisp bold panel label (e.g., '(a)') cleanly at top-left."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )


def style_legend(
    fig_or_ax: Figure | Axes,
    handles: Optional[Sequence[object]] = None,
    labels: Optional[Sequence[str]] = None,
    loc: str = "lower center",
    ncol: int = 3,
    bbox_to_anchor: Optional[Tuple[float, float]] = None,
    frameon: bool = True,
    fontsize: Optional[float] = None,
    **kwargs: object,
):
    """Create a clean, compact legend on a Figure or Axes."""
    leg_kwargs: Dict[str, object] = {
        "loc": loc,
        "ncol": ncol,
        "frameon": frameon,
        "facecolor": PALETTE["white"],
        "edgecolor": PALETTE["slate_light"],
        "framealpha": 0.98,
        "borderpad": 0.28,
        "columnspacing": 0.95,
        "handlelength": 1.8,
        "handletextpad": 0.45,
    }
    if bbox_to_anchor is not None:
        leg_kwargs["bbox_to_anchor"] = bbox_to_anchor
    if fontsize is not None:
        leg_kwargs["fontsize"] = fontsize
    leg_kwargs.update(kwargs)

    if handles is not None and labels is not None:
        leg = fig_or_ax.legend(handles, labels, **leg_kwargs)
    else:
        leg = fig_or_ax.legend(**leg_kwargs)

    if frameon and leg.get_frame() is not None:
        leg.get_frame().set_linewidth(0.55)
    return leg


def save_figure(
    fig: Figure,
    out_dir: Path | str,
    stem: str,
    dpi: int = 300,
    formats: Iterable[str] = ("pdf", "png"),
    pad_inches: float = 0.04,
    close: bool = True,
) -> Dict[str, Path]:
    """Save figure as vector color PDF (TrueType embedded) and 300 DPI PNG."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        out_path = target_dir / f"{stem}.{ext}"
        save_kwargs: Dict[str, object] = {
            "format": ext,
            "bbox_inches": "tight",
            "pad_inches": pad_inches,
            "facecolor": PALETTE["white"],
            "transparent": False,
        }
        if ext == "png":
            save_kwargs["dpi"] = dpi
        elif ext == "pdf":
            save_kwargs["metadata"] = {"CreationDate": None}
        fig.savefig(out_path, **save_kwargs)
        out_path.chmod(0o644)
        saved[ext] = out_path

    if close:
        plt.close(fig)
    return saved
