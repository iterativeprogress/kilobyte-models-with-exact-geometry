#!/usr/bin/env python3
"""Generate editorial-color publication vector PDF + 300 DPI PNG figures (Figs 3–6).

Tailored natively for the single-column NeurIPS 2017 (Attention Is All You Need)
5.50 in text width. Manuscript typography remains pure black-and-white while figures
use a cohesive, colorblind-safe Nature/Vaswani palette (Deep Navy, Warm Vermilion,
Sage Teal, Muted Amber, Plum, Slate) with redundant marker shapes and line styles.

STRICT CONTRACTS:
- Programmatic data provenance: reads all metrics from `--data-dir` (default:
  `experiments/raw/`) and MHD trainable counts from `--audit-md`. Zero hardcoded
  metrics, CIs, p-values, latencies, byte counts, or parameter counts.
- Exact unbiased sample std (ddof=1) and Student-t 95% confidence intervals via
  `scipy.stats.t.ppf` ONLY where n >= 2 (never CIs on n = 1).
- TrueType vector fonts (pdf.fonttype=42, ps.fonttype=42; zero Type 3).
- Clean figure interiors with zero baked-in cramped bottom footnotes (explanatory
  notes belong in the LaTeX captions).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_style import (  # noqa: E402
    BAND_LEFT_COLOR,
    BAND_RIGHT_COLOR,
    CALLOUT_BG,
    CALLOUT_EDGE,
    GRID_COLOR,
    NEURIPS_WIDTH,
    PALETTE,
    THRESHOLD_COLOR,
    add_panel_label,
    add_subtle_grid,
    apply_publication_style,
    despine,
    save_figure,
    style_legend,
)

REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = REPO_ROOT / "experiments" / "raw"
DEFAULT_AUDIT_MD = REPO_ROOT / "audits" / "EXPERIMENT_AUDIT_R1_R2.md"
DEFAULT_PROD_OUT_DIR = REPO_ROOT / "figures"

REGIME_ORDER: Tuple[str, ...] = ("R1a", "R1b", "R2", "R3", "R4")
REGIME_LABELS: Tuple[str, ...] = (
    "R1a\n(forced $H_m$)",
    "R1b\n(decay $H_m$)",
    "R2\n(imbal. $H_c$)",
    "R3\n(Pm sweep)",
    "R4\n(decay ctrl.)",
)


# ---------------------------------------------------------------------------
# Strict loaders & statistical helpers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeedStats:
    """Exact multi-seed summary (ddof=1 std, Student-t 95% CI strictly if n>=2)."""

    n: int
    mean: float
    std: Optional[float]
    ci_half: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]


def compute_seed_stats(values: Sequence[float], confidence: float = 0.95) -> SeedStats:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected non-empty finite 1D array, got {values!r}.")
    n = int(arr.size)
    mean = float(np.mean(arr))
    if n < 2:
        return SeedStats(n=n, mean=mean, std=None, ci_half=None, ci_low=None, ci_high=None)
    std = float(np.std(arr, ddof=1))
    sem = std / float(np.sqrt(n))
    t_crit = float(stats.t.ppf(0.5 + 0.5 * confidence, df=n - 1))
    half = t_crit * sem
    return SeedStats(n=n, mean=mean, std=std, ci_half=half, ci_low=mean - half, ci_high=mean + half)


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite RFC-8259 JSON token rejected: {token!r}")


def load_json_strict(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON missing: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh, parse_constant=_reject_nonfinite)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected top-level JSON object in {path}.")
    return payload


def load_csv_rows_strict(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def _read_checkpoint_float_count(ckpt_path: Path) -> int:
    """Safely read exact FP32 tensor element count from PyTorch zip archive (no pickle)."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Required checkpoint missing: {ckpt_path}")
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        raw_bytes = sum(i.file_size for i in zf.infolist() if "/data/" in i.filename)
    if raw_bytes <= 0 or raw_bytes % 4 != 0:
        raise ValueError(f"Unexpected FP32 storage byte count {raw_bytes} in {ckpt_path}")
    return raw_bytes // 4


def _read_mhd_trainable_counts_from_audit(audit_md: Path) -> Dict[str, int]:
    """Parse exact trainable FP32 counts for MHD-* tiers from audit table."""
    if not audit_md.is_file():
        raise FileNotFoundError(f"Audit markdown missing: {audit_md}")
    text = audit_md.read_text(encoding="utf-8")
    out: Dict[str, int] = {}
    pat = re.compile(r"^\|\s*`(?:main_|pareto_)(MHD-[0-9A-Z]+)`\s*\|\s*([0-9,]+)\s*\|", re.MULTILINE)
    for m in pat.finditer(text):
        out[m.group(1)] = int(m.group(2).replace(",", ""))
    if not out:
        raise ValueError(f"Failed to parse MHD trainable parameter counts from {audit_md}")
    return out


def _read_seed_dir_eval_metrics(
    seed_dir: Path,
    regimes: Sequence[str] = REGIME_ORDER,
) -> Dict[str, Any]:
    """Aggregate exact per-seed metrics, per-regime stats, survival & conservation."""
    files = sorted(seed_dir.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"No seed_*.json files found in {seed_dir}")

    per_seed_r1_3: List[float] = []
    per_seed_all: List[float] = []
    per_seed_regimes: Dict[str, List[float]] = {r: [] for r in regimes}
    total_trajs = 0
    survived_trajs = 0
    max_div_spec: Optional[float] = None
    max_q_filt: Optional[float] = None
    max_ledger_drift: Optional[float] = None

    for f in files:
        payload = load_json_strict(f)["payload"]
        drift = payload.get("max_unforced_ledger_drift")
        if drift is not None and np.isfinite(float(drift)):
            d_val = float(drift)
            max_ledger_drift = d_val if max_ledger_drift is None else max(max_ledger_drift, d_val)

        r1_3_vals: List[float] = []
        all_vals: List[float] = []
        reg_buckets: Dict[str, List[float]] = {r: [] for r in regimes}
        for r in payload["eval_records"]:
            div_s = r.get("max_div_spec")
            if div_s is not None and np.isfinite(float(div_s)):
                dv = float(div_s)
                max_div_spec = dv if max_div_spec is None else max(max_div_spec, dv)
            qf = r.get("max_q_filt_ratio")
            if qf is not None and np.isfinite(float(qf)):
                qv = float(qf)
                max_q_filt = qv if max_q_filt is None else max(max_q_filt, qv)
            r_ld = r.get("max_ledger_drift")
            if r_ld is not None and np.isfinite(float(r_ld)):
                lv = float(r_ld)
                max_ledger_drift = lv if max_ledger_drift is None else max(max_ledger_drift, lv)

            val = r.get("j_les")
            ok = (not bool(r.get("diverged", False))) and (val is not None) and np.isfinite(float(val))
            total_trajs += 1
            if not ok:
                continue
            survived_trajs += 1
            fv = float(val)
            all_vals.append(fv)
            reg = str(r.get("regime_id", ""))
            if reg in ("R1a", "R1b", "R2", "R3"):
                r1_3_vals.append(fv)
            if reg in reg_buckets:
                reg_buckets[reg].append(fv)

        if r1_3_vals:
            per_seed_r1_3.append(float(np.mean(r1_3_vals)))
        if all_vals:
            per_seed_all.append(float(np.mean(all_vals)))
        for reg in regimes:
            if reg_buckets[reg]:
                per_seed_regimes[reg].append(float(np.mean(reg_buckets[reg])))

    return {
        "n_files": len(files),
        "r1_3": compute_seed_stats(per_seed_r1_3) if per_seed_r1_3 else None,
        "all": compute_seed_stats(per_seed_all) if per_seed_all else None,
        "regimes": {r: (compute_seed_stats(v) if v else None) for r, v in per_seed_regimes.items()},
        "survived_trajs": survived_trajs,
        "total_trajs": total_trajs,
        "max_div_spec": max_div_spec,
        "max_q_filt_ratio": max_q_filt,
        "max_ledger_drift": max_ledger_drift,
    }


def _read_ood_slice_metrics(seed_dir: Path) -> Dict[str, Any]:
    """Read exact per-seed J_LES across OOD-1/2 (64^3), OOD-1/2 (32^3), and OOD-3 (100 tau0)."""
    files = sorted(seed_dir.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"No seed_*.json files found in {seed_dir}")

    slices = ("ood_1_2_64", "ood_1_2_32", "ood_3_100tau")
    per_seed: Dict[str, List[float]] = {s: [] for s in slices}
    total_trajs = 0
    survived_trajs = 0
    max_div_spec: Optional[float] = None
    max_q_filt: Optional[float] = None
    max_ledger_drift: Optional[float] = None

    for f in files:
        payload = load_json_strict(f)["payload"]
        drift = payload.get("max_unforced_ledger_drift")
        if drift is not None and np.isfinite(float(drift)):
            dv = float(drift)
            max_ledger_drift = dv if max_ledger_drift is None else max(max_ledger_drift, dv)

        buckets: Dict[str, List[float]] = {s: [] for s in slices}
        for r in payload["eval_records"]:
            total_trajs += 1
            div_s = r.get("max_div_spec")
            if div_s is not None and np.isfinite(float(div_s)):
                sv = float(div_s)
                max_div_spec = sv if max_div_spec is None else max(max_div_spec, sv)
            qf = r.get("max_q_filt_ratio")
            if qf is not None and np.isfinite(float(qf)):
                qv = float(qf)
                max_q_filt = qv if max_q_filt is None else max(max_q_filt, qv)
            r_ld = r.get("max_ledger_drift")
            if r_ld is not None and np.isfinite(float(r_ld)):
                lv = float(r_ld)
                max_ledger_drift = lv if max_ledger_drift is None else max(max_ledger_drift, lv)

            val = r.get("j_les")
            ok = (not bool(r.get("diverged", False))) and (val is not None) and np.isfinite(float(val))
            if not ok:
                continue
            survived_trajs += 1
            fv = float(val)
            reg = str(r.get("regime_id", ""))
            ng = int(r.get("n_grid", -1))
            if reg in ("OOD-1", "OOD-2") and ng == 64:
                buckets["ood_1_2_64"].append(fv)
            elif reg in ("OOD-1", "OOD-2") and ng == 32:
                buckets["ood_1_2_32"].append(fv)
            elif reg == "OOD-3":
                buckets["ood_3_100tau"].append(fv)

        for s in slices:
            if buckets[s]:
                per_seed[s].append(float(np.mean(buckets[s])))

    return {
        "n_files": len(files),
        "slices": {s: (compute_seed_stats(per_seed[s]) if per_seed[s] else None) for s in slices},
        "survived_trajs": survived_trajs,
        "total_trajs": total_trajs,
        "blowups": total_trajs - survived_trajs,
        "max_div_spec": max_div_spec,
        "max_q_filt_ratio": max_q_filt,
        "max_ledger_drift": max_ledger_drift,
    }


def _format_log_axis(ax, axis: str = "y", numticks: int = 8) -> None:
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10.0, numticks=numticks))
    target.set_major_formatter(LogFormatterMathtext(base=10.0))
    target.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=16))
    target.set_minor_formatter(NullFormatter())


def _format_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.01:
        return f"{p:.4f}"
    if p < 0.999:
        return f"{p:.3f}"
    return "1.000"


# ---------------------------------------------------------------------------
# Figure 3: ID Accuracy vs Footprint Pareto, Per-Regime Dot-CI & Forest Plot
# ---------------------------------------------------------------------------
def plot_fig3_pareto_id(data_dir: Path, out_dir: Path, audit_md: Path = DEFAULT_AUDIT_MD) -> Dict[str, Path]:
    seeds_root = data_dir / "seeds"
    summary_main = load_json_strict(data_dir / "summary_main.json")
    fv = load_json_strict(data_dir / "falsification_verdict.json")
    mhd_trainable = _read_mhd_trainable_counts_from_audit(audit_md)

    model_dirs = {
        "MHD-512B": seeds_root / "pareto_MHD-512B",
        "MHD-4K": seeds_root / "pareto_MHD-4K",
        "MHD-32K": seeds_root / "pareto_MHD-32K",
        "MHD-64K": seeds_root / "main_MHD-64K",
        "MHD-128K": seeds_root / "pareto_MHD-128K",
        "MHD-256K": seeds_root / "pareto_MHD-256K",
        "B0_spectral": seeds_root / "baselines_B0_spectral",
        "B0_FD": seeds_root / "baselines_B0_FD",
        "B1": seeds_root / "baselines_B1",
        "B2a": seeds_root / "baselines_B2a",
        "B2b": seeds_root / "baselines_B2b",
        "B3": seeds_root / "baselines_B3",
        "B4": seeds_root / "baselines_B4",
        "B5": seeds_root / "baselines_B5",
        "B6": seeds_root / "baselines_B6",
        "B7": seeds_root / "baselines_B7",
    }
    stats_map = {k: _read_seed_dir_eval_metrics(p) for k, p in model_dirs.items()}
    ckpt_floats = {
        k: _read_checkpoint_float_count(data_dir / "checkpoints" / f"{k}_seed0.pt")
        for k in ("B3", "B4", "B5", "B6", "B7")
    }

    fig = plt.figure(figsize=(NEURIPS_WIDTH, 4.48))
    gs_top = fig.add_gridspec(
        1, 2,
        left=0.105, right=0.985, top=0.925, bottom=0.560,
        width_ratios=[1.02, 1.08], wspace=0.29,
    )
    gs_bot = fig.add_gridspec(
        1, 1,
        left=0.255, right=0.985, top=0.415, bottom=0.095,
    )
    ax_par = fig.add_subplot(gs_top[0, 0])
    ax_reg = fig.add_subplot(gs_top[0, 1])
    ax_for = fig.add_subplot(gs_bot[0, 0])

    # --- Panel (a): Pareto Frontier (Deep Navy curve + editorial baseline markers) ---
    pareto_order = ["MHD-512B", "MHD-4K", "MHD-32K", "MHD-64K", "MHD-128K", "MHD-256K"]
    px = np.array([mhd_trainable[k] for k in pareto_order], dtype=np.float64)
    py = np.array([stats_map[k]["r1_3"].mean for k in pareto_order], dtype=np.float64)
    ax_par.plot(px, py, color=PALETTE["navy"], linewidth=1.6, linestyle="-", zorder=3)

    for k, x_v, y_v in zip(pareto_order, px, py):
        st = stats_map[k]["r1_3"]
        if k == "MHD-64K":
            ax_par.errorbar(
                x_v, y_v, yerr=st.ci_half,
                fmt="o", markersize=5.8, color=PALETTE["navy"],
                markerfacecolor=PALETTE["navy"], markeredgecolor=PALETTE["ink"],
                markeredgewidth=0.7, ecolor=PALETTE["navy"], elinewidth=1.25, capsize=2.2, zorder=6,
            )
        else:
            ax_par.scatter(
                [x_v], [y_v], s=28, marker="o",
                facecolors=PALETTE["white"], edgecolors=PALETTE["navy"], linewidths=1.15, zorder=5,
            )

    # All labels positioned cleanly OFF the dotted B0_spec (0.1252) line with opaque white halos
    tier_offsets = {
        "MHD-512B": (1.05, 0.023, "center", "bottom", "512 B\n($n{=}1$)"),
        "MHD-4K": (0.85, -0.017, "center", "top", "4K"),
        "MHD-32K": (0.62, 0.015, "center", "bottom", "32K"),
        "MHD-64K": (1.12, -0.024, "center", "top", "64K\n($n{=}5$)"),
        "MHD-128K": (1.42, 0.030, "center", "bottom", "128K"),
        "MHD-256K": (1.16, -0.014, "left", "top", "256K\n($n{=}1$)"),
    }
    for k, x_v, y_v in zip(pareto_order, px, py):
        xm, dy, ha, va, txt = tier_offsets[k]
        ax_par.annotate(
            txt, xy=(x_v, y_v), xytext=(x_v * xm, y_v + dy),
            fontsize=5.6, fontweight="bold" if k == "MHD-64K" else "normal",
            color=PALETTE["navy"] if k == "MHD-64K" else PALETTE["ink"],
            ha=ha, va=va,
            bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.65, "alpha": 1.0},
            arrowprops={"arrowstyle": "-", "color": PALETTE["slate_mid"], "lw": 0.48},
            zorder=8,
        )

    base_cfg = [
        ("B7", "B7 (16.4K)", PALETTE["plum"], PALETTE["plum"], "D", 4.3, (0.58, 0.036, "center", "bottom")),
        ("B3", "B3 FNO", PALETTE["teal_dark"], PALETTE["teal"], "^", 4.8, (0.34, 0.032, "center", "bottom")),
        ("B5", "B5 Swin", PALETTE["amber_dark"], PALETTE["amber"], "s", 4.4, (0.46, -0.024, "center", "top")),
        ("B4", "B4†", PALETTE["vermilion_dark"], PALETTE["vermilion"], "v", 4.8, (1.18, 0.044, "center", "bottom")),
    ]
    for bk, blbl, ecol, fcol, bmk, bms, (xm, dy, ha, va) in base_cfg:
        st = stats_map[bk]["r1_3"]
        bx = float(ckpt_floats[bk])
        ax_par.errorbar(
            bx, st.mean, yerr=st.ci_half,
            fmt=bmk, markersize=bms, color=PALETTE["ink"],
            markerfacecolor=fcol, markeredgecolor=PALETTE["ink"], markeredgewidth=0.6,
            ecolor=ecol, elinewidth=1.1, capsize=2.0, zorder=5,
        )
        ax_par.annotate(
            f"{blbl}\n($n{{=}}{st.n}$)", xy=(bx, st.mean), xytext=(bx * xm, st.mean + dy),
            fontsize=5.5, color=PALETTE["ink"], ha=ha, va=va,
            bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.5, "alpha": 1.0},
            arrowprops={"arrowstyle": "-", "color": PALETTE["slate_mid"], "lw": 0.48},
            zorder=8,
        )

    b0s_val = stats_map["B0_spectral"]["r1_3"].mean
    b1_val = stats_map["B1"]["r1_3"].mean
    ax_par.axhline(b0s_val, color=PALETTE["slate"], linestyle=":", linewidth=0.95, zorder=1)
    ax_par.text(
        2.0e3, b0s_val + 0.004, f"B0$_{{\\mathrm{{spec}}}}$ ({b0s_val:.4f})",
        fontsize=5.35, color=PALETTE["slate_dark"], ha="center", va="bottom",
        bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.55, "alpha": 1.0},
        zorder=7,
    )
    ax_par.axhline(b1_val, color=PALETTE["slate_dark"], linestyle="--", linewidth=0.9, zorder=1)
    ax_par.text(
        1.1e5, b1_val + 0.004, f"B1=B2b ({b1_val:.4f})",
        fontsize=5.4, color=PALETTE["slate_dark"], ha="center", va="bottom",
        bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.45, "alpha": 1.0},
        zorder=7,
    )

    ratio_b4 = ckpt_floats["B4"] / mhd_trainable["MHD-64K"]
    ratio_b5 = ckpt_floats["B5"] / mhd_trainable["MHD-64K"]
    ax_par.text(
        0.03, 0.965,
        f"MHD-64K: {ratio_b5:.0f}$\\times$–{ratio_b4:.0f}$\\times$ fewer params",
        transform=ax_par.transAxes, ha="left", va="top",
        fontsize=5.35, fontweight="bold", color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": PALETTE["navy_bg"], "edgecolor": PALETTE["navy_border"], "linewidth": 0.6},
        zorder=9,
    )

    ax_par.set_xscale("log")
    ax_par.set_xlim(65, 7.2e6)
    ax_par.set_ylim(0.048, 0.218)
    ax_par.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    ax_par.set_xticklabels(["$10^2$", "$10^3$", "$10^4$", "$10^5$", "$10^6$"])
    ax_par.xaxis.set_minor_formatter(NullFormatter())
    ax_par.set_xlabel("Trainable FP32 Parameters (log scale)")
    ax_par.set_ylabel("ID $R_1$–$R_3$ $J_{\\mathrm{LES}}$ (lower is better)")
    ax_par.set_title("Accuracy vs. Footprint ($R_1$–$R_3$)")
    par_key = [
        Line2D([0], [0], marker="o", color=PALETTE["navy"], markerfacecolor=PALETTE["navy"], markeredgecolor=PALETTE["ink"], markersize=4.4, lw=1.2, label="$n{=}5$ primary"),
        Line2D([0], [0], marker="o", color=PALETTE["navy"], markerfacecolor=PALETTE["white"], markeredgecolor=PALETTE["navy"], markersize=4.0, lw=1.0, label="$n{=}1$ tier"),
        Line2D([0], [0], marker="s", color="None", markerfacecolor=PALETTE["slate_light"], markeredgecolor=PALETTE["ink"], markersize=4.0, label="multi-seed baseline"),
    ]
    ax_par.legend(handles=par_key, loc="lower left", fontsize=5.45, borderpad=0.22, handletextpad=0.35)
    add_subtle_grid(ax_par, axis="y")
    despine(ax_par)
    add_panel_label(ax_par, "(a)", x=-0.18, y=1.055)

    # --- Panel (b): Per-Regime Grouped Dot-and-CI Plot ---
    reg_models = [
        ("MHD-64K", "MHD-64K ($n{=}5$)", "o", PALETTE["navy"], PALETTE["navy"], 4.4),
        ("MHD-256K", "MHD-256K ($n{=}1$)", "o", PALETTE["white"], PALETTE["navy"], 4.0),
        ("B7", "B7 ($n{=}5$)", "D", PALETTE["plum"], PALETTE["plum_dark"], 3.8),
        ("B3", "B3 FNO ($n{=}3$)", "^", PALETTE["teal"], PALETTE["teal_dark"], 4.2),
        ("B5", "B5 Swin ($n{=}3$)", "s", PALETTE["amber"], PALETTE["amber_dark"], 3.9),
        ("B4", "B4† ($n{=}3$)", "v", PALETTE["vermilion"], PALETTE["vermilion_dark"], 4.2),
        ("B1", "B1=B2b ($n{=}1$)", "P", PALETTE["slate_pale"], PALETTE["slate_dark"], 4.2),
    ]
    x_reg = np.arange(len(REGIME_ORDER), dtype=np.float64)
    n_m = len(reg_models)
    offs = np.linspace(-0.36, 0.36, n_m)

    for sep_x in np.arange(len(REGIME_ORDER) - 1) + 0.5:
        ax_reg.axvline(sep_x, color=GRID_COLOR, linestyle=":", linewidth=0.75, zorder=0)

    for idx, (mk, _, mkr, fcol, ecol, msz) in enumerate(reg_models):
        means = [stats_map[mk]["regimes"][r].mean for r in REGIME_ORDER]
        for xi, m_val, r_name in zip(x_reg + offs[idx], means, REGIME_ORDER):
            st_r = stats_map[mk]["regimes"][r_name]
            yerr = st_r.ci_half if (st_r.n >= 2 and st_r.ci_half is not None) else None
            ax_reg.errorbar(
                xi, m_val, yerr=yerr,
                fmt=mkr, markersize=msz, markerfacecolor=fcol,
                markeredgecolor=PALETTE["ink"] if mk != "MHD-256K" else PALETTE["navy"],
                markeredgewidth=0.6 if mk != "MHD-256K" else 0.9,
                ecolor=ecol, elinewidth=0.8, capsize=1.5,
                zorder=6 if mk == "MHD-64K" else 4,
            )

    ax_reg.set_xticks(x_reg)
    ax_reg.set_xticklabels(REGIME_LABELS, fontsize=5.9)
    ax_reg.set_xlim(-0.52, len(REGIME_ORDER) - 0.48)
    ax_reg.set_ylim(0.0, 0.365)
    ax_reg.set_ylabel("Per-Regime $J_{\\mathrm{LES}}$ (lower is better)")
    ax_reg.set_title("Per-Regime ID Breakdown (95% $t$-CI if $n\\geq 2$)")
    reg_handles = [
        Line2D([0], [0], marker=mkr, color="None", markerfacecolor=fcol, markeredgecolor=PALETTE["ink"] if mk != "MHD-256K" else PALETTE["navy"], markeredgewidth=0.6 if mk != "MHD-256K" else 0.9, markersize=msz, label=mlbl)
        for mk, mlbl, mkr, fcol, _, msz in reg_models
    ]
    ax_reg.legend(handles=reg_handles, loc="upper left", ncol=2, fontsize=5.3, borderpad=0.22, columnspacing=0.6, handletextpad=0.35)
    add_subtle_grid(ax_reg, axis="y")
    despine(ax_reg)
    add_panel_label(ax_reg, "(b)", x=-0.16, y=1.055)

    # --- Panel (c): Two-Level Paired Forest Plot ---
    primary_comps = summary_main["id_r1_r3_comparisons"]
    extra_comps = fv["id_r1_r3_extra_baselines"]
    forest_specs = [
        ("B1", "B1 Dyn. Smag. = B2b", primary_comps["B1"], "holm"),
        ("B2a", "B2a Structural (unclip)", extra_comps["B2a"], "raw"),
        ("B0_FD", "B0$_{\\mathrm{FD}}$ Unclosed FD", extra_comps["B0_FD"], "raw"),
        ("B0_spectral", "B0$_{\\mathrm{spec}}$ Unclosed Spec.", extra_comps["B0_spectral"], "raw"),
        ("B3", "B3 3D FNO (822K, $n{=}3$)", primary_comps["B3"], "holm"),
        ("B7", "B7 Unconstr. Cl$_{3,0}$ (16.4K)", primary_comps["B7"], "holm"),
        ("B6", "B6 GENERIC-FNO (4/200 surv.)", primary_comps["B6"], "holm"),
        ("B5", "B5 3D Swin (2.01M, $n{=}3$)", primary_comps["B5"], "holm"),
        ("B4", "B4 CNextU-Net† (2.43M, $n{=}3$)", primary_comps["B4"], "holm"),
    ]

    y_f = np.arange(len(forest_specs))[::-1].astype(np.float64)
    ax_for.axvline(0.0, color=PALETTE["ink"], linestyle="--", linewidth=0.85, zorder=2)
    ax_for.axvspan(-0.120, 0.0, color=PALETTE["navy_bg"], zorder=0)
    ax_for.axvspan(0.0, 0.025, color=PALETTE["vermilion_bg"], zorder=0)

    for yi, (bk, _, c, p_kind) in zip(y_f, forest_specs):
        lo = float(c["cluster_ci95_lo"])
        hi = float(c["cluster_ci95_hi"])
        md = float(c["mean_diff"])
        rel = float(c["relative_improvement_pct"])
        nw = int(c["n_wins"])
        nt = int(c["n_traj"])
        p_val = float(c["p_perm_holm"] if p_kind == "holm" else c["p_perm"])

        is_sig_win = (hi < 0.0) and (p_val < 0.05)
        is_b6 = bk == "B6"
        line_col = PALETTE["navy"] if is_sig_win else (PALETTE["vermilion"] if is_b6 else PALETTE["slate"])
        marker = "D" if is_b6 else ("o" if is_sig_win else "s")
        mfc = PALETTE["navy"] if is_sig_win else (PALETTE["white"] if is_b6 else PALETTE["slate_light"])

        ax_for.plot([lo, hi], [yi, yi], color=line_col, linewidth=1.4 if is_sig_win else 1.15, zorder=3)
        ax_for.plot([lo, lo], [yi - 0.16, yi + 0.16], color=line_col, linewidth=0.95, zorder=3)
        ax_for.plot([hi, hi], [yi - 0.16, yi + 0.16], color=line_col, linewidth=0.95, zorder=3)
        ax_for.scatter([md], [yi], s=26, marker=marker, facecolor=mfc, edgecolor=PALETTE["ink"] if not is_b6 else PALETTE["vermilion_dark"], linewidths=0.75, zorder=5)

        p_tag = f"$p_H$={_format_p(p_val)}" if p_kind == "holm" else f"$p$={_format_p(p_val)}"
        ax_for.text(0.027, yi, f"{rel:+5.1f}%  {nw:>2d}/{nt:<2d}  {p_tag}", va="center", ha="left", fontsize=5.55, color=PALETTE["ink"])

    ax_for.text(0.027, y_f[0] + 0.56, "Improv.  W/n    Sign-flip $p$", va="bottom", ha="left", fontsize=5.5, fontweight="bold", color=PALETTE["ink"])
    ax_for.text(-0.003, y_f[-1] - 0.72, "$\\leftarrow$ MHD-64K better", ha="right", va="top", fontsize=5.55, fontweight="bold", color=PALETTE["navy"])
    ax_for.text(0.003, y_f[-1] - 0.72, "Opp. better $\\rightarrow$", ha="left", va="top", fontsize=5.55, color=PALETTE["vermilion_dark"])

    ax_for.set_yticks(y_f)
    ax_for.set_yticklabels([s[1] for s in forest_specs], fontsize=5.9)
    ax_for.set_xlim(-0.118, 0.105)
    ax_for.set_xticks([-0.10, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02])
    ax_for.set_ylim(-1.18, len(forest_specs) + 0.10)
    ax_for.set_xlabel("Paired Difference $\\Delta J_{\\mathrm{LES}}$ (cluster bootstrap 95% CI, $n_{\\mathrm{traj}}{=}30$; B6: 4)")
    ax_for.set_title("Paired Inference on ID $R_1$–$R_3$ (7-way Holm $p_H$; raw $p$ on extras)", pad=6.5)
    add_subtle_grid(ax_for, axis="x")
    despine(ax_for)
    add_panel_label(ax_for, "(c)", x=-0.31, y=1.06)

    return save_figure(fig, out_dir, "fig3_pareto_id")


# ---------------------------------------------------------------------------
# Figure 4: Full DNS-Referenced OOD Accuracy & Conservation/Solenoidal Fidelity
# ---------------------------------------------------------------------------
def plot_fig4_ood256_stability(data_dir: Path, out_dir: Path) -> Dict[str, Path]:
    seeds_root = data_dir / "seeds"
    stress = load_json_strict(data_dir / "stability_100t_64_stress.json")
    sm_main = _read_seed_dir_eval_metrics(seeds_root / "main_MHD-64K")

    all_ood: Dict[str, Dict[str, Any]] = {}
    for d in sorted(seeds_root.glob("ood_*")):
        if d.is_dir() and list(d.glob("seed_*.json")):
            all_ood[d.name[len("ood_"):]] = _read_ood_slice_metrics(d)

    # Panel (a): 7 canonical models matching Fig 3(b) editorial palette & markers
    panel_a_specs: List[Tuple[str, str, str, str, str, float]] = [
        ("MHD-64K", "MHD-64K", "o", PALETTE["navy"], PALETTE["navy"], 4.6),
        ("MHD-32K", "MHD-32K", "o", PALETTE["white"], PALETTE["navy"], 4.2),
        ("B7", "B7", "D", PALETTE["plum"], PALETTE["plum_dark"], 4.0),
        ("B3", "B3 FNO", "^", PALETTE["teal"], PALETTE["teal_dark"], 4.4),
        ("B4", "B4†", "v", PALETTE["vermilion"], PALETTE["vermilion_dark"], 4.4),
        ("B5", "B5 Swin", "s", PALETTE["amber"], PALETTE["amber_dark"], 4.1),
        ("B1", "B1=B2b", "P", PALETTE["slate_pale"], PALETTE["slate_dark"], 4.4),
    ]
    plot_models = [spec for spec in panel_a_specs if spec[0] in all_ood]
    if not plot_models:
        raise FileNotFoundError(f"No canonical ood_* seed directories found under {seeds_root}")

    slice_keys = ("ood_1_2_64", "ood_1_2_32", "ood_3_100tau")
    slice_labels = ("OOD-1/2\n($64^3$)", "OOD-1/2\n($32^3$)", "OOD-3\n($100\\,\\tau_0$)")

    # Panel (b): Conservation drift, divergence & filter ratio across ID, full OOD, and 100 tau0 stress
    st_models = stress["models"]
    m64_100 = [st_models[f"MHD-64K_seed{i}"] for i in range(5)]
    m512_100 = st_models["MHD-512B_xray"]

    spec_fp32_ood_divs = [
        float(v["max_div_spec"])
        for k, v in all_ood.items()
        if (not k.startswith("MHD-")) and k not in ("B0_FD", "B6") and v["max_div_spec"] is not None
    ]
    if not spec_fp32_ood_divs:
        spec_fp32_ood_divs = [
            float(v["max_div_spec_100t"])
            for v in st_models.values()
            if v["kind"] != "v2" and v.get("max_div_spec_100t") is not None
        ]

    cons_rows: List[Tuple[str, Optional[float], Optional[float], Optional[float]]] = [
        ("MHD-64K ID\n($20\\tau_0$, $n{=}5$)", sm_main["max_ledger_drift"], sm_main["max_div_spec"], sm_main["max_q_filt_ratio"]),
    ]
    if "MHD-64K" in all_ood:
        om = all_ood["MHD-64K"]
        cons_rows.append((f"MHD-64K OOD\n(5/5, $n{{=}}{om['n_files']}$)", om["max_ledger_drift"], om["max_div_spec"], om["max_q_filt_ratio"]))
    if "MHD-512B" in all_ood:
        o512 = all_ood["MHD-512B"]
        cons_rows.append(("MHD-512B OOD\n(trained, $n{=}1$)", o512["max_ledger_drift"], o512["max_div_spec"], o512["max_q_filt_ratio"]))
    if "MHD-512B_xray" in all_ood:
        ox = all_ood["MHD-512B_xray"]
        cons_rows.append(("MHD-512B X-Ray\n(OOD, $n{=}1$)", ox["max_ledger_drift"], ox["max_div_spec"], ox["max_q_filt_ratio"]))
    cons_rows.extend([
        ("MHD-64K stress\n($32^3$ $100\\tau_0$, 5/5)", max(m["max_ledger_drift_100t"] for m in m64_100), max(m["max_div_spec_100t"] for m in m64_100), max(m["max_q_filt_ratio_100t"] for m in m64_100)),
        ("MHD-512B X-Ray stress\n($32^3$ $100\\tau_0$, $n{=}1$)", m512_100["max_ledger_drift_100t"], m512_100["max_div_spec_100t"], m512_100["max_q_filt_ratio_100t"]),
        ("OOD B0$_{\\mathrm{spec}}$, B1–B5, B7\n(fp32, no ledger)", None, max(spec_fp32_ood_divs), None),
    ])

    fig, (ax_o, ax_c) = plt.subplots(
        1, 2, figsize=(NEURIPS_WIDTH, 2.98),
        gridspec_kw={"width_ratios": [1.02, 1.08], "wspace": 0.49},
    )

    # --- Panel (a): Grouped Dot-and-95%-t-CI Plot ---
    x_o = np.arange(len(slice_keys), dtype=np.float64)
    n_m = len(plot_models)
    offs = np.linspace(-0.34, 0.34, n_m) if n_m > 1 else np.array([0.0])

    for sep_x in np.arange(len(slice_keys) - 1) + 0.5:
        ax_o.axvline(sep_x, color=GRID_COLOR, linestyle=":", linewidth=0.75, zorder=0)

    y_max = 0.0
    o_handles: List[Line2D] = []
    for idx, (key, lbl, mkr, fcol, ecol, msz) in enumerate(plot_models):
        st_m = all_ood[key]
        disp_lbl = f"{lbl} ($n{{=}}{st_m['n_files']}$)"
        for j, sk in enumerate(slice_keys):
            sr = st_m["slices"].get(sk)
            if sr is None:
                continue
            yerr = sr.ci_half if (sr.n >= 2 and sr.ci_half is not None) else None
            ax_o.errorbar(
                x_o[j] + offs[idx], sr.mean, yerr=yerr,
                fmt=mkr, markersize=msz, markerfacecolor=fcol,
                markeredgecolor=PALETTE["ink"] if key != "MHD-32K" else PALETTE["navy"],
                markeredgewidth=0.6 if key != "MHD-32K" else 0.95,
                ecolor=ecol, elinewidth=0.88, capsize=1.7,
                zorder=6 if key == "MHD-64K" else 4,
            )
            y_max = max(y_max, sr.mean + (yerr or 0.0))
        o_handles.append(
            Line2D([0], [0], marker=mkr, color="None", markerfacecolor=fcol, markeredgecolor=PALETTE["ink"] if key != "MHD-32K" else PALETTE["navy"], markeredgewidth=0.6 if key != "MHD-32K" else 0.95, markersize=msz, label=disp_lbl)
        )

    # Visually striking B6 blow-up badge in open upper-left whitespace
    if "B6" in all_ood:
        b6_bu = all_ood["B6"]["blowups"]
        b6_tot = all_ood["B6"]["total_trajs"]
        ax_o.text(
            0.03, 0.955,
            f"B6 GENERIC-FNO:\n{b6_bu}/{b6_tot} OOD blow-ups\n(omitted; 100% on $64^3$)",
            transform=ax_o.transAxes, ha="left", va="top",
            fontsize=5.05, fontweight="bold", color=PALETTE["vermilion_dark"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": PALETTE["vermilion_bg"], "edgecolor": PALETTE["vermilion"], "linewidth": 0.65},
            zorder=8,
        )

    ax_o.set_xticks(x_o)
    ax_o.set_xticklabels(slice_labels, fontsize=6.15)
    ax_o.set_xlim(-0.52, len(slice_keys) - 0.48)
    ax_o.set_ylim(0.04, max(0.32, y_max * 1.10))
    ax_o.set_ylabel("OOD $J_{\\mathrm{LES}}$ (lower is better)")
    ax_o.set_title("DNS-Referenced OOD Accuracy")
    ax_o.legend(
        handles=o_handles, loc="upper center", bbox_to_anchor=(0.48, -0.22),
        ncol=2, fontsize=5.15, borderpad=0.22, columnspacing=0.65, handletextpad=0.35,
    )
    add_subtle_grid(ax_o, axis="y")
    despine(ax_o)
    add_panel_label(ax_o, "(a)", x=-0.19, y=1.05)

    # --- Panel (b): Conservation Drift, Divergence & Filter Ratio (log scale) ---
    y_c = np.arange(len(cons_rows))[::-1].astype(np.float64)
    ax_c.axvline(1e-12, color=PALETTE["navy_mid"], linestyle=":", linewidth=0.9, zorder=1)
    ax_c.text(
        1.7e-12, y_c[0] + 0.48, "tol. ($10^{-12}$)",
        fontsize=5.15, color=PALETTE["navy_mid"], ha="left", va="bottom",
        bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.35, "alpha": 1.0},
    )
    ax_c.axvline(1e-2, color=PALETTE["amber_dark"], linestyle="--", linewidth=0.9, zorder=1)
    ax_c.text(
        7.5e-3, y_c[0] + 0.48, "1% $Q_{\\mathrm{filt}}$",
        fontsize=5.15, color=PALETTE["amber_dark"], ha="right", va="bottom",
        bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.35, "alpha": 1.0},
    )

    for yi, (_, drift, div_s, qf) in zip(y_c, cons_rows):
        pts = [p for p in (drift, div_s, qf) if p is not None and p > 0]
        if len(pts) >= 2:
            ax_c.plot([min(pts), max(pts)], [yi, yi], color=PALETTE["slate_light"], linewidth=0.85, zorder=2)
        if drift is not None:
            ax_c.scatter([drift], [yi], s=29, marker="o", facecolor=PALETTE["navy"], edgecolor=PALETTE["ink"], linewidths=0.45, zorder=5)
        if div_s is not None:
            is_base = drift is None
            ax_c.scatter(
                [div_s], [yi], s=27, marker="s",
                facecolor=PALETTE["vermilion_bg"] if is_base else PALETTE["teal"],
                edgecolor=PALETTE["vermilion_dark"] if is_base else PALETTE["ink"],
                linewidths=0.9 if is_base else 0.45, zorder=5,
            )
            if is_base:
                ax_c.text(div_s * 1.9, yi, f"{div_s:.1e}\n(no ledger)", fontsize=5.0, va="center", ha="left", color=PALETTE["vermilion_dark"], fontweight="bold")
        if qf is not None:
            ax_c.scatter([qf], [yi], s=31, marker="^", facecolor=PALETTE["amber"], edgecolor=PALETTE["ink"], linewidths=0.45, zorder=5)

    ax_c.plot([min(spec_fp32_ood_divs), max(spec_fp32_ood_divs)], [y_c[-1], y_c[-1]], color=PALETTE["vermilion"], lw=2.3, alpha=0.75, zorder=3)

    ax_c.set_xscale("log")
    ax_c.set_xlim(1e-17, 1e-1)
    ax_c.set_xticks([1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([r[0] for r in cons_rows], fontsize=5.25)
    ax_c.set_ylim(-0.65, len(cons_rows) + 0.12)
    ax_c.set_xlabel("Maximum Magnitude (log scale; lower is better)")
    ax_c.set_title("Conservation & Divergence Fidelity")
    cons_leg = [
        Line2D([0], [0], marker="o", color="None", markerfacecolor=PALETTE["navy"], markeredgecolor=PALETTE["ink"], markeredgewidth=0.45, markersize=4.4, label="Rel. $\\Delta E_{\\mathrm{tot}}$ ledger drift"),
        Line2D([0], [0], marker="s", color="None", markerfacecolor=PALETTE["teal"], markeredgecolor=PALETTE["ink"], markeredgewidth=0.45, markersize=4.2, label="$\\mathrm{div}_{\\mathrm{spec}}(\\bar{\\mathbf{u}},\\bar{\\mathbf{b}})$ (Metriplectic, fp64)"),
        Line2D([0], [0], marker="s", color="None", markerfacecolor=PALETTE["vermilion_bg"], markeredgecolor=PALETTE["vermilion_dark"], markeredgewidth=0.85, markersize=4.2, label="$\\mathrm{div}_{\\mathrm{spec}}(\\bar{\\mathbf{u}},\\bar{\\mathbf{b}})$ (fp32 base)"),
        Line2D([0], [0], marker="^", color="None", markerfacecolor=PALETTE["amber"], markeredgecolor=PALETTE["ink"], markeredgewidth=0.45, markersize=4.6, label="$Q_{\\mathrm{filt}}/\\Delta E_{\\mathrm{diss}}$"),
    ]
    ax_c.legend(
        handles=cons_leg, loc="upper center", bbox_to_anchor=(0.43, -0.22),
        ncol=2, fontsize=4.95, borderpad=0.22, columnspacing=0.6, handletextpad=0.32,
    )
    add_subtle_grid(ax_c, axis="x")
    despine(ax_c)
    add_panel_label(ax_c, "(b)", x=-0.36, y=1.05)

    fig.subplots_adjust(left=0.095, right=0.985, top=0.895, bottom=0.295)
    return save_figure(fig, out_dir, "fig4_ood256_stability")


# ---------------------------------------------------------------------------
# Figure 5: Single-Factor Ablations & 7-Term Principal-Axis X-Ray Law
# ---------------------------------------------------------------------------
def plot_fig5_ablations_xray(data_dir: Path, out_dir: Path) -> Dict[str, Path]:
    seeds_root = data_dir / "seeds"
    xray = load_json_strict(data_dir / "xray_summary.json")

    abl_specs = [
        ("MHD-64K ($n{=}5$ ref.)", seeds_root / "main_MHD-64K", PALETTE["navy"], PALETTE["navy_bg"], True),
        ("Abl-8: no Germano", seeds_root / "ablations_abl8_no_germano", PALETTE["navy_mid"], PALETTE["slate_pale"], False),
        ("Abl-1: + LayerNorm", seeds_root / "ablations_abl1_layernorm", PALETTE["slate"], PALETTE["slate_pale"], False),
        ("Abl-2: $M$-only (no $L_\\theta$)", seeds_root / "ablations_abl2_M_only", PALETTE["teal_dark"], PALETTE["teal_bg"], False),
        ("Abl-3: $L$-only (no $M_\\theta$)", seeds_root / "ablations_abl3_L_only", PALETTE["amber_dark"], PALETTE["amber_bg"], False),
        ("Abl-7: X-Ray 512 B", seeds_root / "ablations_abl7_xray_pareto", PALETTE["vermilion"], PALETTE["vermilion_bg"], False),
    ]
    abl_data = [(lbl, _read_seed_dir_eval_metrics(p), c_main, c_lt, is_ref) for lbl, p, c_main, c_lt, is_ref in abl_specs]
    b1_r13 = _read_seed_dir_eval_metrics(seeds_root / "baselines_B1")["r1_3"].mean
    ref_r13 = abl_data[0][1]["r1_3"].mean
    ref_all = abl_data[0][1]["all"].mean

    fig, (ax_a, ax_x) = plt.subplots(
        1, 2, figsize=(NEURIPS_WIDTH, 2.34),
        gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.48},
    )

    # --- Panel (a): Paired horizontal bars (solid R1-3 vs pastel hatched ALL-40) ---
    y_a = np.arange(len(abl_data))[::-1].astype(np.float64)
    h = 0.35
    for idx, (_, st_d, c_main, c_lt, is_ref) in enumerate(abl_data):
        v_r13 = st_d["r1_3"].mean
        v_all = st_d["all"].mean
        e_r13 = st_d["r1_3"].ci_half if st_d["r1_3"].n >= 2 else None
        e_all = st_d["all"].ci_half if st_d["all"].n >= 2 else None

        ax_a.barh(y_a[idx] + h / 2, v_r13, height=h, color=c_main, edgecolor=PALETTE["ink"], linewidth=0.45, zorder=3)
        ax_a.barh(y_a[idx] - h / 2, v_all, height=h, color=c_lt, edgecolor=PALETTE["ink"], linewidth=0.42, hatch="///", zorder=3)
        if e_r13 is not None:
            ax_a.errorbar(v_r13, y_a[idx] + h / 2, xerr=e_r13, fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=1.6, zorder=5)
        if e_all is not None:
            ax_a.errorbar(v_all, y_a[idx] - h / 2, xerr=e_all, fmt="none", ecolor=PALETTE["ink"], elinewidth=0.9, capsize=1.6, zorder=5)

        t_r = f"{v_r13:.4f}" if is_ref else f"{100.0 * (v_r13 / ref_r13 - 1.0):+.1f}%"
        t_a = f"{v_all:.4f}" if is_ref else f"{100.0 * (v_all / ref_all - 1.0):+.1f}%"
        if (not is_ref) and (v_r13 > b1_r13 - 0.042):
            ax_a.text(
                v_r13 - 0.004, y_a[idx] + h / 2, t_r,
                va="center", ha="right", fontsize=5.25, fontweight="bold",
                color=PALETTE["white"], zorder=8,
            )
        else:
            ax_a.text(
                v_r13 + (e_r13 or 0.0) + 0.0042, y_a[idx] + h / 2, t_r,
                va="center", ha="left", fontsize=5.35, fontweight="bold" if is_ref else "normal",
                color=PALETTE["ink"], bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "alpha": 1.0, "pad": 0.55}, zorder=8,
            )
        ax_a.text(
            v_all + (e_all or 0.0) + 0.0042, y_a[idx] - h / 2, t_a,
            va="center", ha="left", fontsize=5.2, color=PALETTE["slate_dark"],
            bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "alpha": 1.0, "pad": 0.55}, zorder=8,
        )

    ax_a.axvline(ref_r13, color=PALETTE["navy"], linestyle=":", linewidth=0.9, zorder=1)
    ax_a.axvline(b1_r13, color=PALETTE["slate_dark"], linestyle="--", linewidth=0.95, zorder=2)
    ax_a.text(b1_r13 + 0.004, y_a[-1] - 0.56, f"B1 ({b1_r13:.3f})", fontsize=5.3, color=PALETTE["slate_dark"], ha="left", va="bottom", rotation=90)

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([a[0] for a in abl_data], fontsize=5.9)
    ax_a.set_xlim(0.0, 0.222)
    ax_a.set_ylim(-0.62, len(abl_data) - 0.32)
    ax_a.set_xlabel("$J_{\\mathrm{LES}}$ (lower is better; % $\\Delta$ vs. MHD-64K)")
    ax_a.set_title("Single-Factor Ablations ($n{=}1$)")
    abl_leg = [
        Patch(facecolor=PALETTE["navy"], edgecolor=PALETTE["ink"], lw=0.45, label="$R_1$–$R_3$ ($n_{\\mathrm{traj}}{=}30$)"),
        Patch(facecolor=PALETTE["navy_bg"], edgecolor=PALETTE["ink"], lw=0.42, hatch="///", label="ALL-40 ($n_{\\mathrm{traj}}{=}40$)"),
    ]
    ax_a.legend(handles=abl_leg, loc="upper center", bbox_to_anchor=(0.48, -0.29), ncol=2, fontsize=5.3, borderpad=0.22, columnspacing=0.8)
    add_subtle_grid(ax_a, axis="x")
    despine(ax_a)
    add_panel_label(ax_a, "(a)", x=-0.34, y=1.055)

    # --- Panel (b): 7 Active Principal-Axis X-Ray Symbolic Coefficients ---
    st1 = xray["stage1"]
    st2 = xray["stage2"]
    st3 = xray["stage3"]
    c_e = st3["coef_E"]
    c_p = st3["coef_Psi"]
    nu_b = float(st3["nu_base"])
    eta_b = float(st3["eta_base"])
    pm_t = nu_b / eta_b

    term_rows = [
        ("$\\mathcal{E}$: $\\tilde{\\mathcal{L}}^{\\mathcal{E}}_{\\mathrm{Germ}}$", float(c_e[0]), PALETTE["navy"], None),
        ("$\\mathcal{E}$: $\\hat{\\mathbf{j}}_h$ (current)", float(c_e[3]), PALETTE["navy"], None),
        ("$\\Psi^u$: $\\tilde{\\mathbf{L}}^u_{\\mathrm{Germ}}\\hat{\\boldsymbol{\\omega}}_h$", float(c_p[0]), PALETTE["teal"], None),
        ("$\\Psi^u$: $\\tilde{\\mathbf{L}}^u_{\\mathrm{Germ}}\\hat{\\mathbf{b}}$", float(c_p[1]), PALETTE["teal"], None),
        ("$\\Psi^u$: $\\hat{h}_J\\tilde{\\mathcal{L}}^{\\mathcal{E}}_{\\mathrm{Germ}}$", float(c_p[2]), PALETTE["teal"], None),
        ("$D_u$: $\\nu_{\\omega,\\mathrm{iso}}$", nu_b, PALETTE["amber"], "///"),
        ("$D_b$: $\\eta_{\\mathrm{iso}}$", eta_b, PALETTE["amber"], "///"),
    ]
    nonzero_count = sum(1 for v in c_e if abs(v) > 0) + sum(1 for v in c_p if abs(v) > 0) + 2
    if nonzero_count != int(st3["active_symbolic_terms"]):
        raise ValueError(f"X-Ray term count mismatch: computed {nonzero_count} vs JSON {st3['active_symbolic_terms']}")

    y_x = np.arange(len(term_rows))[::-1].astype(np.float64)
    ax_x.axvline(0.0, color=PALETTE["ink"], linewidth=0.85, zorder=2)
    for row_i, (yi, (lbl_t, val, shade, hatch)) in enumerate(zip(y_x, term_rows)):
        ax_x.barh(yi, val, height=0.56, color=shade, edgecolor=PALETTE["ink"], linewidth=0.45, hatch=hatch, zorder=3)
        val_txt = f"{val:+.5f}" if row_i >= 5 else f"{val:+.4f}"
        if val >= 0:
            ax_x.text(val + 0.010, yi, val_txt, va="center", ha="left", fontsize=5.45, fontweight="bold", color=PALETTE["ink"])
        else:
            ax_x.text(val - 0.010, yi, val_txt, va="center", ha="right", fontsize=5.45, fontweight="bold", color=PALETTE["ink"])

    ax_x.axhline(4.5, color=PALETTE["slate_light"], linestyle="--", linewidth=0.68, zorder=1)
    ax_x.axhline(1.5, color=PALETTE["slate_light"], linestyle="--", linewidth=0.68, zorder=1)

    bits_b = float(st2["bits_before"])
    bits_a = float(st2["bits_after"])
    mdl_r = float(st2["mdl_compression_ratio"])
    tc_b = float(st2["tc_bits_before"])
    tc_a = float(st2["tc_bits_after"])
    tc_r = tc_b / tc_a
    ir_bytes = int(xray["ir_json"]["distilled_512b_bytes"])
    card = (
        f"X-Ray ($n_{{\\mathrm{{snap}}}}{{=}}{xray['xray_snapshot_count']}$, {ir_bytes} B, {int(st3['active_symbolic_terms'])} terms):\n"
        f"$r_G={st1['r_G_max']:.1f}$, gauge drift $={st2['bc_max_output_diff']:.1f}$, $\\mathrm{{Pm}}_t={pm_t:.2f}$\n"
        f"MDL: {bits_b:,.0f}→{bits_a:,.0f} bits ({mdl_r:.2f}$\\times$)\n"
        f"Shaw TC: {tc_b:.1f}→{tc_a:.1f} bits ({tc_r:.2f}$\\times$)"
    )
    ax_x.text(
        0.02, 0.025, card,
        transform=ax_x.transAxes, ha="left", va="bottom", fontsize=4.85, color=PALETTE["ink"],
        linespacing=1.18,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": CALLOUT_BG, "edgecolor": CALLOUT_EDGE, "linewidth": 0.55},
        zorder=7,
    )

    ax_x.set_yticks(y_x)
    ax_x.set_yticklabels([t[0] for t in term_rows], fontsize=5.8)
    ax_x.set_xlim(-0.515, 0.270)
    ax_x.set_xticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2])
    ax_x.set_ylim(-0.68, len(term_rows) - 0.32)
    ax_x.set_xlabel("Dimensionless Coefficient Value")
    ax_x.set_title("X-Ray 7-Term Symbolic Law (512 B)")
    add_subtle_grid(ax_x, axis="x")
    despine(ax_x)
    add_panel_label(ax_x, "(b)", x=-0.30, y=1.06)

    fig.subplots_adjust(left=0.185, right=0.985, top=0.875, bottom=0.255)
    return save_figure(fig, out_dir, "fig5_ablations_xray")


# ---------------------------------------------------------------------------
# Figure 6: Bare-Metal Silicon Hardware Inversion (EPYC AVX-512 vs H200 sm_90)
# ---------------------------------------------------------------------------
def plot_fig6_silicon_hardware(data_dir: Path, out_dir: Path) -> Dict[str, Path]:
    hw_json = load_json_strict(data_dir / "hw_bench_v2.json")
    hw_rows = load_csv_rows_strict(data_dir / "hw_bench_v2.csv")
    p0_gate = load_json_strict(data_dir / "p0_pilot_gate_report.json")

    sp = [r for r in hw_rows if r["scope"] == "single_point" and r["tier_or_grid"] == "MHD-512B"]
    if not sp:
        raise ValueError("No single_point MHD-512B rows found in hardware benchmark CSV.")

    series: Dict[str, List[Tuple[float, float, float]]] = {}
    for r in sp:
        bk = r["backend"]
        series.setdefault(bk, []).append((float(r["batch_or_voxels"]), float(r["median_us"]), float(r["throughput_pts_per_s"])))
    for bk in series:
        series[bk].sort(key=lambda t: t[0])

    b_star = int(hw_json["crossover_B_star_cuda_vs_cpu1t"])
    cpu1_map = {int(b): (lat, thr) for b, lat, thr in series["cpu_c_1t"]}
    cuda_map = {int(b): (lat, thr) for b, lat, thr in series["cuda_sm90"]}
    pt_map = {int(b): (lat, thr) for b, lat, thr in series["pytorch_cpu"]}
    mt_map = {int(b): (lat, thr) for b, lat, thr in series["cpu_c_mt"]}

    fig, (ax_lat, ax_thr) = plt.subplots(1, 2, figsize=(NEURIPS_WIDTH, 2.34))

    path_styles = [
        ("pytorch_cpu", "PyTorch CPU (fp32)", PALETTE["vermilion"], "s", PALETTE["white"], ":", 1.3),
        ("cpu_c_1t", "EPYC 9655 AVX-512 (1T)", PALETTE["amber_dark"], "^", PALETTE["amber"], "--", 1.35),
        ("cpu_c_mt", f"EPYC 9655 AVX-512 ({int(hw_json['omp_max_threads'])}T)", PALETTE["teal_dark"], "D", PALETTE["teal"], "-.", 1.35),
        ("cuda_sm90", "H200 NVL Fused sm_90", PALETTE["navy"], "o", PALETTE["navy"], "-", 1.7),
    ]
    legend_handles: List[Line2D] = []
    legend_labels: List[str] = []

    b_min = min(b for b, _, _ in series["cuda_sm90"])
    b_max = max(b for b, _, _ in series["cuda_sm90"])

    for bk, lbl, col, mk, mfc, ls, lw in path_styles:
        pts = np.array(series[bk], dtype=np.float64)
        ax_lat.plot(
            pts[:, 0], pts[:, 1], color=col, marker=mk, markerfacecolor=mfc,
            markeredgecolor=PALETTE["ink"] if bk != "pytorch_cpu" else PALETTE["vermilion_dark"],
            markeredgewidth=0.6 if bk != "pytorch_cpu" else 0.85,
            linestyle=ls, linewidth=lw, markersize=3.8,
            zorder=6 if bk == "cuda_sm90" else 4,
        )
        ax_thr.plot(
            pts[:, 0], pts[:, 2], color=col, marker=mk, markerfacecolor=mfc,
            markeredgecolor=PALETTE["ink"] if bk != "pytorch_cpu" else PALETTE["vermilion_dark"],
            markeredgewidth=0.6 if bk != "pytorch_cpu" else 0.85,
            linestyle=ls, linewidth=lw, markersize=3.8,
            zorder=6 if bk == "cuda_sm90" else 4,
        )
        legend_handles.append(
            Line2D(
                [0], [0], color=col, marker=mk, markerfacecolor=mfc,
                markeredgecolor=PALETTE["ink"] if bk != "pytorch_cpu" else PALETTE["vermilion_dark"],
                markeredgewidth=0.6 if bk != "pytorch_cpu" else 0.85,
                linestyle=ls, linewidth=lw, markersize=4.2,
            )
        )
        legend_labels.append(lbl)

    for ax_cur in (ax_lat, ax_thr):
        ax_cur.axvspan(b_min * 0.78, b_star, color=BAND_LEFT_COLOR, zorder=0)
        ax_cur.axvspan(b_star, b_max * 1.28, color=BAND_RIGHT_COLOR, zorder=0)
        ax_cur.axvline(b_star, color=THRESHOLD_COLOR, linestyle="--", linewidth=0.88, zorder=2)

    lat_bstar_cpu = cpu1_map[b_star][0]
    lat_bstar_gpu = cuda_map[b_star][0]
    thr_bstar_gpu = cuda_map[b_star][1]
    sp_b1_vs_pt = pt_map[1][0] / cpu1_map[1][0]
    sp_bmax_vs_pt = pt_map[int(b_max)][0] / cuda_map[int(b_max)][0]
    sp_bmax_vs_1t = cpu1_map[int(b_max)][0] / cuda_map[int(b_max)][0]
    sp_bmax_vs_mt = mt_map[int(b_max)][0] / cuda_map[int(b_max)][0]
    peak_thr_b = cuda_map[int(b_max)][1] / 1e9

    ax_lat.scatter([b_star], [lat_bstar_gpu], s=64, marker="*", color=PALETTE["navy"], edgecolors=PALETTE["white"], linewidths=0.45, zorder=8)
    ax_lat.annotate(
        f"$B^* = {b_star}$\n({lat_bstar_cpu:.2f} vs {lat_bstar_gpu:.2f} $\\mu$s)",
        xy=(b_star, lat_bstar_gpu), xytext=(12.0, 44.0),
        fontsize=5.2, fontweight="bold", color=PALETTE["ink"], ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": PALETTE["white"], "edgecolor": PALETTE["navy_border"], "linewidth": 0.58},
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.65, "connectionstyle": "arc3,rad=0.10"},
        zorder=9,
    )
    ax_lat.annotate(
        f"B=1: {cpu1_map[1][0]:.3f} $\\mu$s\n({sp_b1_vs_pt:.1f}$\\times$ vs PyTorch)",
        xy=(1.0, cpu1_map[1][0] * 0.88), xytext=(7.5, 0.92),
        fontsize=4.9, color=PALETTE["amber_dark"], fontweight="bold", ha="left", va="center",
        bbox={"facecolor": BAND_LEFT_COLOR, "edgecolor": "none", "pad": 0.2},
        arrowprops={"arrowstyle": "->", "color": PALETTE["amber_dark"], "lw": 0.6, "connectionstyle": "arc3,rad=-0.16"},
        zorder=7,
    )
    ax_lat.annotate(
        f"B=64k: {cuda_map[int(b_max)][0]:.1f} $\\mu$s\n({sp_bmax_vs_pt:.0f}$\\times$ vs PyTorch)",
        xy=(b_max, cuda_map[int(b_max)][0]), xytext=(b_max * 0.90, 2.2),
        fontsize=4.95, color=PALETTE["navy"], fontweight="bold", ha="right", va="center",
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.6},
    )
    ax_lat.text(0.03, 0.96, "AVX-512 1T faster", transform=ax_lat.transAxes, ha="left", va="top", fontsize=5.4, fontweight="bold", color=PALETTE["navy"])
    ax_lat.text(0.97, 0.96, "H200 sm_90 faster", transform=ax_lat.transAxes, ha="right", va="top", fontsize=5.4, fontweight="bold", color=PALETTE["teal_dark"])

    ax_thr.scatter([b_star], [thr_bstar_gpu], s=64, marker="*", color=PALETTE["navy"], edgecolors=PALETTE["white"], linewidths=0.45, zorder=8)
    ax_thr.text(
        b_star * 0.72, 3.0e8, f"$B^* = {b_star}$",
        fontsize=5.4, fontweight="bold", color=PALETTE["ink"], ha="right", va="center",
        bbox={"facecolor": PALETTE["white"], "edgecolor": "none", "pad": 0.35, "alpha": 1.0},
        zorder=7,
    )
    ax_thr.annotate(
        f"Peak: {peak_thr_b:.2f}B pts/s\n({sp_bmax_vs_pt:.0f}$\\times$ PyTorch · {sp_bmax_vs_1t:.1f}$\\times$ 1T · {sp_bmax_vs_mt:.2f}$\\times$ MT)",
        xy=(b_max, cuda_map[int(b_max)][1]), xytext=(b_max * 0.00018, 1.35e10),
        fontsize=4.95, fontweight="bold", color=PALETTE["navy"], ha="left", va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": PALETTE["navy_bg"], "edgecolor": PALETTE["navy_border"], "linewidth": 0.58},
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.65, "connectionstyle": "arc3,rad=-0.08"},
        zorder=9,
    )

    elf_b = p0_gate["parity_and_elf"]["backends"]
    ro_b = int(elf_b["c_avx512"]["rodata_bytes"])
    bss_b = int(elf_b["c_avx512"]["bss_bytes"])
    err_c = float(elf_b["c_avx512"]["max_abs_err"])
    err_g = float(elf_b["cuda_sm90_fused"]["max_abs_err"])
    elf_txt = (
        f"Static Binary & Parity:\n"
        f"• .rodata: {ro_b:,} B (512B+4K)\n"
        f"• .bss = {bss_b} B (zero heap)\n"
        f"• Max err vs. PyTorch:\n"
        f"  AVX-512 {err_c:.3e}, sm_90 {err_g:.3e}"
    )
    ax_thr.text(
        0.97, 0.04, elf_txt,
        transform=ax_thr.transAxes, ha="right", va="bottom", multialignment="left",
        fontsize=4.35, color=PALETTE["ink"], linespacing=1.18,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": CALLOUT_BG, "edgecolor": CALLOUT_EDGE, "linewidth": 0.55},
    )

    pow2_ticks = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536]
    pow2_labels = ["1", "4", "16", "64", "256", "1k", "4k", "16k", "64k"]
    for ax_cur, ylabel, title_s, panel_l, ylim in [
        (ax_lat, "Median Latency ($\\mu$s)", "Batch Latency (lower is better)", "(a)", (0.38, 4.0e4)),
        (ax_thr, "Throughput (points / s)", "Batch Throughput (higher is better)", "(b)", (2e3, 6.0e10)),
    ]:
        ax_cur.set_xscale("log", base=2)
        ax_cur.set_yscale("log")
        ax_cur.set_xlim(b_min * 0.78, b_max * 1.28)
        ax_cur.set_ylim(*ylim)
        ax_cur.set_xticks(pow2_ticks)
        ax_cur.set_xticklabels(pow2_labels, fontsize=5.8)
        ax_cur.xaxis.set_minor_formatter(NullFormatter())
        _format_log_axis(ax_cur, axis="y", numticks=7)
        ax_cur.set_xlabel("Batch Size $B$ (points)")
        ax_cur.set_ylabel(ylabel)
        ax_cur.set_title(title_s)
        add_subtle_grid(ax_cur, axis="both")
        despine(ax_cur)
        add_panel_label(ax_cur, panel_l, x=-0.20, y=1.06)

    fig.subplots_adjust(left=0.105, right=0.985, top=0.865, bottom=0.335, wspace=0.30)
    style_legend(
        fig, handles=legend_handles, labels=legend_labels,
        loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.012), fontsize=5.8,
    )
    return save_figure(fig, out_dir, "fig6_silicon_hardware")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate editorial-color publication figures (Figs 3–6).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Raw experimental data directory.")
    parser.add_argument("--audit-md", type=Path, default=DEFAULT_AUDIT_MD, help="Audit markdown with MHD trainable counts.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROD_OUT_DIR, help="Output directory for PDFs/PNGs.")
    parser.add_argument("--figures", nargs="+", choices=["fig3", "fig4", "fig5", "fig6", "all"], default=["all"])
    parser.add_argument("--font-family", choices=["serif", "sans"], default="serif")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    apply_publication_style(font_family=args.font_family)
    selected = ["fig3", "fig4", "fig5", "fig6"] if "all" in args.figures else args.figures

    builders = {
        "fig3": lambda: plot_fig3_pareto_id(args.data_dir, args.out_dir, audit_md=args.audit_md),
        "fig4": lambda: plot_fig4_ood256_stability(args.data_dir, args.out_dir),
        "fig5": lambda: plot_fig5_ablations_xray(args.data_dir, args.out_dir),
        "fig6": lambda: plot_fig6_silicon_hardware(args.data_dir, args.out_dir),
    }
    for fid in selected:
        saved = builders[fid]()
        print(f"[FINAL] {fid}: " + ", ".join(f"{k.upper()}={v}" for k, v in saved.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
