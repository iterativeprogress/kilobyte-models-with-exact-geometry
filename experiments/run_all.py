#!/usr/bin/env python3
"""Resumable multi-seed master experiment & ablation runner.

Domain-agnostic scaffolding: experiments register via ``register_experiment``
with an ``ExperimentSpec``. Built-in ``--mode smoke`` executes a pure-Python
deterministic self-test tagged ``smoke_synthetic`` (and refuses to write into
the default ``experiments/raw`` directory).
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import random
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Support both `python3 experiments/run_all.py` and `python3 -m experiments.run_all`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from checkpoint import (  # type: ignore[import-not-found]
        CheckpointManager,
        collect_hardware_info,
        collect_versions,
        compute_code_hash,
        utc_now_iso,
    )
    from stats_utils import (  # type: ignore[import-not-found]
        atomic_write_bytes,
        compare_paired_seeds,
        dump_json_strict,
        holm_bonferroni,
        sanitize_and_validate_json,
        sha256_file,
        summarize_seeds,
    )
else:
    from .checkpoint import (
        CheckpointManager,
        collect_hardware_info,
        collect_versions,
        compute_code_hash,
        utc_now_iso,
    )
    from .stats_utils import (
        atomic_write_bytes,
        compare_paired_seeds,
        dump_json_strict,
        holm_bonferroni,
        sanitize_and_validate_json,
        sha256_file,
        summarize_seeds,
    )

VALID_MODES: Tuple[str, ...] = ("smoke", "pilot", "main", "ablations", "ood", "hw_bench")
CLI_MODES: Tuple[str, ...] = VALID_MODES + ("all",)
# `--mode all` runs scientific modes only and never mixes in synthetic smoke data.
ALL_SCIENTIFIC_MODES: Tuple[str, ...] = ("pilot", "main", "ablations", "ood", "hw_bench")
DEFAULT_SEEDS: List[int] = [0, 1, 2, 3, 4]
DEFAULT_OUT_DIR = Path("/Users/gavin/Desktop/deducing/experiments/raw")


ExperimentFn = Callable[[int, Dict[str, Any], Path], Dict[str, Any]]


@dataclass(frozen=True)
class ExperimentSpec:
    """Metadata and callable contract for a registered experiment or ablation."""

    exp_id: str
    modes: Tuple[str, ...]
    fn: ExperimentFn
    primary_metrics: Tuple[str, ...]
    lower_is_better: Dict[str, bool] = field(default_factory=dict)
    baseline_id: Optional[str] = None
    group: str = "default"
    description: str = ""
    default_config: Dict[str, Any] = field(default_factory=dict)
    is_synthetic: bool = False

    def metric_lower_is_better(self, metric: str) -> bool:
        return bool(self.lower_is_better.get(metric, True))


REGISTRY: Dict[str, ExperimentSpec] = {}


def register_experiment(spec: ExperimentSpec, *, overwrite: bool = False) -> ExperimentSpec:
    """Register an ``ExperimentSpec`` in the global runner registry."""
    if not spec.exp_id:
        raise ValueError("ExperimentSpec.exp_id must be non-empty")
    if not spec.modes:
        raise ValueError(f"ExperimentSpec {spec.exp_id!r} must declare at least one mode")
    bad_modes = [m for m in spec.modes if m not in VALID_MODES]
    if bad_modes:
        raise ValueError(f"ExperimentSpec {spec.exp_id!r} has invalid modes: {bad_modes}")
    if not spec.primary_metrics:
        raise ValueError(f"ExperimentSpec {spec.exp_id!r} must declare primary_metrics")
    if spec.exp_id in REGISTRY and not overwrite:
        raise ValueError(f"Experiment {spec.exp_id!r} is already registered")
    REGISTRY[spec.exp_id] = spec
    return spec


def clear_registry() -> None:
    """Clear all registered experiments (intended for isolated unit tests)."""
    REGISTRY.clear()


def get_registry() -> Dict[str, ExperimentSpec]:
    """Return a shallow copy of the current experiment registry."""
    return dict(REGISTRY)


# ---------------------------------------------------------------------------
# Built-in Pure-Python Smoke Self-Test (clearly tagged `smoke_synthetic`)
# ---------------------------------------------------------------------------


def _run_smoke_synthetic_baseline(
    seed: int,
    config: Dict[str, Any],
    work_dir: Path,
) -> Dict[str, Any]:
    del work_dir
    rng = random.Random(10_000 + seed)
    # Pure deterministic synthetic numbers strictly for runner pipeline verification.
    n_samples = int(config.get("n_samples", 32))
    noise = [rng.gauss(0.0, 0.05) for _ in range(n_samples)]
    loss = 1.00 + sum(noise) / len(noise)
    accuracy = max(0.0, min(1.0, 0.72 - 0.15 * (loss - 1.00) + rng.gauss(0.0, 0.01)))
    latency_ms = 12.5 + abs(rng.gauss(0.0, 0.4))
    return {
        "synthetic": True,
        "tag": "smoke_synthetic",
        "metrics": {
            "loss": loss,
            "accuracy": accuracy,
            "latency_ms": latency_ms,
        },
        "config": dict(config),
    }


def _run_smoke_synthetic_method(
    seed: int,
    config: Dict[str, Any],
    work_dir: Path,
) -> Dict[str, Any]:
    del work_dir
    rng = random.Random(10_000 + seed)
    n_samples = int(config.get("n_samples", 32))
    noise = [rng.gauss(0.0, 0.05) for _ in range(n_samples)]
    effect = float(config.get("loss_reduction", 0.18))
    loss = 1.00 - effect + sum(noise) / len(noise) + rng.gauss(0.0, 0.01)
    accuracy = max(0.0, min(1.0, 0.84 - 0.15 * (loss - (1.00 - effect)) + rng.gauss(0.0, 0.01)))
    latency_ms = 9.8 + abs(rng.gauss(0.0, 0.35))
    return {
        "synthetic": True,
        "tag": "smoke_synthetic",
        "metrics": {
            "loss": loss,
            "accuracy": accuracy,
            "latency_ms": latency_ms,
        },
        "config": dict(config),
    }


def register_builtin_smoke_experiments(*, overwrite: bool = False) -> None:
    """Register the pure-Python deterministic smoke_synthetic self-test pair."""
    register_experiment(
        ExperimentSpec(
            exp_id="smoke_synthetic_baseline",
            modes=("smoke",),
            fn=_run_smoke_synthetic_baseline,
            primary_metrics=("loss", "accuracy", "latency_ms"),
            lower_is_better={"loss": True, "accuracy": False, "latency_ms": True},
            baseline_id=None,
            group="smoke_synthetic",
            description="Deterministic pure-Python synthetic baseline for runner self-test only.",
            default_config={"n_samples": 32},
            is_synthetic=True,
        ),
        overwrite=overwrite,
    )
    register_experiment(
        ExperimentSpec(
            exp_id="smoke_synthetic_method",
            modes=("smoke",),
            fn=_run_smoke_synthetic_method,
            primary_metrics=("loss", "accuracy", "latency_ms"),
            lower_is_better={"loss": True, "accuracy": False, "latency_ms": True},
            baseline_id="smoke_synthetic_baseline",
            group="smoke_synthetic",
            description="Deterministic pure-Python synthetic candidate method for runner self-test only.",
            default_config={"n_samples": 32, "loss_reduction": 0.18},
            is_synthetic=True,
        ),
        overwrite=overwrite,
    )


register_builtin_smoke_experiments(overwrite=True)


# ---------------------------------------------------------------------------
# CLI Parsing & Helpers
# ---------------------------------------------------------------------------


def parse_seeds(spec: str) -> List[int]:
    """Parse a comma-separated seed list (e.g., '0,1,2,3,4') preserving order."""
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    if not parts:
        raise ValueError("Seed list cannot be empty")
    seeds: List[int] = []
    seen = set()
    for p in parts:
        try:
            s = int(p)
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed {p!r} in {spec!r}") from exc
        if s in seen:
            raise ValueError(f"Duplicate seed {s} in {spec!r}")
        seen.add(s)
        seeds.append(s)
    return seeds


def _is_inside_default_raw(out_dir: Path) -> bool:
    resolved = out_dir.resolve()
    raw_resolved = DEFAULT_OUT_DIR.resolve()
    return resolved == raw_resolved or raw_resolved in resolved.parents


def select_experiments(
    mode: str,
    filter_regex: Optional[str] = None,
    registry: Optional[Dict[str, ExperimentSpec]] = None,
) -> List[ExperimentSpec]:
    """Select registered experiments matching ``mode`` and optional regex filter."""
    reg = registry if registry is not None else REGISTRY
    target_modes = set(ALL_SCIENTIFIC_MODES) if mode == "all" else {mode}
    pattern = re.compile(filter_regex) if filter_regex else None

    selected: List[ExperimentSpec] = []
    for exp_id in sorted(reg.keys()):
        spec = reg[exp_id]
        if mode == "all" and spec.is_synthetic:
            continue
        if not (target_modes & set(spec.modes)):
            continue
        if pattern is not None and not pattern.search(exp_id):
            continue
        selected.append(spec)
    return selected


def _extract_metrics(exp_id: str, seed: int, payload: Dict[str, Any]) -> Dict[str, float]:
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"Result payload for {exp_id} seed {seed} missing 'metrics' dict")
    out: Dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(
                f"Metric {k!r} for {exp_id} seed {seed} must be int/float, got {type(v).__name__} ({v!r})"
            )
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Metric {k!r} for {exp_id} seed {seed} is non-finite: {fv!r}")
        out[k] = 0.0 if fv == 0.0 else fv
    return out


CSV_COLUMNS: Tuple[str, ...] = (
    "mode",
    "exp_id",
    "group",
    "is_synthetic",
    "metric",
    "lower_is_better",
    "n",
    "mean",
    "std_ddof1",
    "sem",
    "ci95_halfwidth",
    "ci95_low",
    "ci95_high",
    "median",
    "q25",
    "q75",
    "iqr",
    "min",
    "max",
    "baseline_id",
    "mean_diff",
    "relative_improvement",
    "hedges_g_paired",
    "p_perm",
    "p_perm_holm",
    "p_paired_t",
    "p_paired_t_holm",
)


def _csv_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Refusing to emit non-finite value {val!r} to CSV")
        return f"{val:.12g}"
    return str(val)


def _write_summary_csv(
    csv_path: Path,
    mode: str,
    specs: Sequence[ExperimentSpec],
    per_exp_metrics: Dict[str, Dict[str, Any]],
    comparisons_by_key: Dict[Tuple[str, str], Dict[str, Any]],
) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for spec in specs:
        exp_metrics = per_exp_metrics.get(spec.exp_id, {})
        for metric in spec.primary_metrics:
            entry = exp_metrics.get(metric)
            if entry is None:
                continue
            stats = entry["stats"]
            comp = comparisons_by_key.get((spec.exp_id, metric))
            row = {
                "mode": mode,
                "exp_id": spec.exp_id,
                "group": spec.group,
                "is_synthetic": spec.is_synthetic,
                "metric": metric,
                "lower_is_better": spec.metric_lower_is_better(metric),
                "n": stats["n"],
                "mean": stats["mean"],
                "std_ddof1": stats["std"],
                "sem": stats["sem"],
                "ci95_halfwidth": stats["ci95_halfwidth"],
                "ci95_low": stats["ci95_low"],
                "ci95_high": stats["ci95_high"],
                "median": stats["median"],
                "q25": stats["q25"],
                "q75": stats["q75"],
                "iqr": stats["iqr"],
                "min": stats["min"],
                "max": stats["max"],
                "baseline_id": comp["baseline_id"] if comp else (spec.baseline_id or ""),
                "mean_diff": comp["mean_diff"] if comp else None,
                "relative_improvement": comp["relative_improvement"] if comp else None,
                "hedges_g_paired": comp["hedges_g_paired"] if comp else None,
                "p_perm": comp["p_perm"] if comp else None,
                "p_perm_holm": comp.get("p_perm_holm") if comp else None,
                "p_paired_t": comp["paired_t_pvalue"] if comp else None,
                "p_paired_t_holm": comp.get("p_paired_t_holm") if comp else None,
            }
            writer.writerow({k: _csv_cell(v) for k, v in row.items()})
    return atomic_write_bytes(csv_path, buf.getvalue().encode("utf-8"))


def _aggregate_results(
    mode: str,
    specs: Sequence[ExperimentSpec],
    seeds: Sequence[int],
    results_by_exp_seed: Dict[str, Dict[int, Dict[str, Any]]],
    run_log: List[Dict[str, Any]],
    failed_runs: List[Dict[str, Any]],
    manifest_verification: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    per_exp_metrics: Dict[str, Dict[str, Any]] = {}
    experiments_summary: Dict[str, Any] = {}

    for spec in specs:
        seed_map = results_by_exp_seed.get(spec.exp_id, {})
        ordered_seeds = sorted(seed_map.keys())
        metric_entries: Dict[str, Any] = {}
        for metric in spec.primary_metrics:
            vals: List[float] = []
            used_seeds: List[int] = []
            for sd in ordered_seeds:
                metrics = _extract_metrics(spec.exp_id, sd, seed_map[sd])
                if metric in metrics:
                    vals.append(metrics[metric])
                    used_seeds.append(sd)
            if vals:
                metric_entries[metric] = {
                    "lower_is_better": spec.metric_lower_is_better(metric),
                    "seeds": used_seeds,
                    "values": vals,
                    "stats": summarize_seeds(vals),
                }
        per_exp_metrics[spec.exp_id] = metric_entries
        experiments_summary[spec.exp_id] = {
            "exp_id": spec.exp_id,
            "group": spec.group,
            "description": spec.description,
            "baseline_id": spec.baseline_id,
            "is_synthetic": spec.is_synthetic,
            "completed_seeds": ordered_seeds,
            "metrics": metric_entries,
        }

    # Paired comparisons against designated primary baselines.
    paired_comparisons: List[Dict[str, Any]] = []
    comparisons_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for spec in specs:
        if not spec.baseline_id:
            continue
        base_map = results_by_exp_seed.get(spec.baseline_id)
        ours_map = results_by_exp_seed.get(spec.exp_id)
        if not base_map or not ours_map:
            continue
        shared_seeds = sorted(set(ours_map.keys()) & set(base_map.keys()))
        if not shared_seeds:
            continue
        for metric in spec.primary_metrics:
            ours_vals: List[float] = []
            base_vals: List[float] = []
            used_seeds: List[int] = []
            for sd in shared_seeds:
                om = _extract_metrics(spec.exp_id, sd, ours_map[sd])
                bm = _extract_metrics(spec.baseline_id, sd, base_map[sd])
                if metric in om and metric in bm:
                    ours_vals.append(om[metric])
                    base_vals.append(bm[metric])
                    used_seeds.append(sd)
            if not used_seeds:
                continue
            comp = compare_paired_seeds(
                ours_vals,
                base_vals,
                lower_is_better=spec.metric_lower_is_better(metric),
            )
            comp["exp_id"] = spec.exp_id
            comp["baseline_id"] = spec.baseline_id
            comp["metric"] = metric
            comp["seeds"] = used_seeds
            paired_comparisons.append(comp)
            comparisons_by_key[(spec.exp_id, metric)] = comp

    # Holm-Bonferroni correction across paired comparison p-values.
    if paired_comparisons:
        perm_pvals = [c["p_perm"] for c in paired_comparisons]
        perm_holm = holm_bonferroni(perm_pvals)
        for comp, adj in zip(paired_comparisons, perm_holm):
            comp["p_perm_holm"] = adj

        t_indices = [
            i for i, c in enumerate(paired_comparisons) if c["paired_t_pvalue"] is not None
        ]
        if t_indices:
            t_holm = holm_bonferroni([paired_comparisons[i]["paired_t_pvalue"] for i in t_indices])
            for idx, adj in zip(t_indices, t_holm):
                paired_comparisons[idx]["p_paired_t_holm"] = adj
        for comp in paired_comparisons:
            comp.setdefault("p_paired_t_holm", None)

    executed_count = sum(
        1 for r in run_log if r["action"] == "executed" and r["status"] == "ok"
    )
    resumed_count = sum(1 for r in run_log if r["action"] == "skipped_resumed")
    attempted_count = executed_count + len(failed_runs)
    synthetic_only = bool(specs) and all(spec.is_synthetic for spec in specs)

    summary = sanitize_and_validate_json(
        {
            "schema_version": 1,
            "generated_utc": utc_now_iso(),
            "mode": mode,
            "seeds_requested": list(seeds),
            "synthetic_only": synthetic_only,
            "ddof": 1,
            "total_planned": len(specs) * len(seeds),
            "attempted_count": attempted_count,
            "executed_count": executed_count,
            "resumed_count": resumed_count,
            "failed_count": len(failed_runs),
            "failed_runs": failed_runs,
            "experiments": experiments_summary,
            "paired_comparisons": paired_comparisons,
            "manifest_verification": manifest_verification,
        }
    )
    return summary, per_exp_metrics, comparisons_by_key


def run_experiments(
    *,
    mode: str,
    seeds: Sequence[int],
    out_dir: Path,
    resume: bool = False,
    filter_regex: Optional[str] = None,
    fail_fast: bool = False,
    registry: Optional[Dict[str, ExperimentSpec]] = None,
    argv: Optional[Sequence[str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Execute selected experiments across seeds with atomic checkpointing and aggregation."""
    if mode not in CLI_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {CLI_MODES}")

    if mode == "smoke" and _is_inside_default_raw(out_dir):
        raise ValueError(
            "Refusing to write synthetic --mode smoke outputs into "
            f"{DEFAULT_OUT_DIR}. Pass a dedicated temp directory via --out-dir."
        )

    started_utc = utc_now_iso()
    t0 = time.perf_counter()

    specs = select_experiments(mode=mode, filter_regex=filter_regex, registry=registry)
    ckpt = CheckpointManager(out_dir)

    results_by_exp_seed: Dict[str, Dict[int, Dict[str, Any]]] = {spec.exp_id: {} for spec in specs}
    run_log: List[Dict[str, Any]] = []
    failed_runs: List[Dict[str, Any]] = []
    aborted = False

    for spec in specs:
        if aborted:
            break
        for sd in seeds:
            if resume and ckpt.is_complete(spec.exp_id, sd, verify_hash=True):
                payload = ckpt.load_result(spec.exp_id, sd, verify_hash=True)
                results_by_exp_seed[spec.exp_id][sd] = payload
                run_log.append(
                    {
                        "exp_id": spec.exp_id,
                        "seed": sd,
                        "action": "skipped_resumed",
                        "status": "ok",
                        "duration_sec": 0.0,
                    }
                )
                continue

            work_dir = out_dir / "work" / spec.exp_id / f"seed_{sd}"
            run_start = time.perf_counter()
            try:
                raw_payload = spec.fn(sd, dict(spec.default_config), work_dir)
                duration_sec = time.perf_counter() - run_start
                if not isinstance(raw_payload, dict):
                    raise ValueError(
                        f"Experiment {spec.exp_id} seed {sd} returned {type(raw_payload).__name__}, expected dict"
                    )
                # Ensure metrics exist and are strictly finite before saving.
                _extract_metrics(spec.exp_id, sd, raw_payload)
                entry = ckpt.save_result(
                    spec.exp_id,
                    sd,
                    raw_payload,
                    metadata={
                        "mode": mode,
                        "group": spec.group,
                        "is_synthetic": spec.is_synthetic,
                        "duration_sec": duration_sec,
                    },
                )
                results_by_exp_seed[spec.exp_id][sd] = ckpt.load_result(
                    spec.exp_id, sd, verify_hash=True
                )
                run_log.append(
                    {
                        "exp_id": spec.exp_id,
                        "seed": sd,
                        "action": "executed",
                        "status": "ok",
                        "duration_sec": duration_sec,
                        "sha256": entry["sha256"],
                    }
                )
            except Exception as exc:
                duration_sec = time.perf_counter() - run_start
                err_rec = {
                    "exp_id": spec.exp_id,
                    "seed": sd,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "duration_sec": duration_sec,
                }
                failed_runs.append(err_rec)
                run_log.append(
                    {
                        "exp_id": spec.exp_id,
                        "seed": sd,
                        "action": "executed",
                        "status": "failed",
                        "duration_sec": duration_sec,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if fail_fast:
                    aborted = True
                    break

    manifest_verification = ckpt.verify_manifest()
    summary, per_exp_metrics, comparisons_by_key = _aggregate_results(
        mode=mode,
        specs=specs,
        seeds=seeds,
        results_by_exp_seed=results_by_exp_seed,
        run_log=run_log,
        failed_runs=failed_runs,
        manifest_verification=manifest_verification,
    )

    summary_json_path = out_dir / f"summary_{mode}.json"
    summary_csv_path = out_dir / f"summary_{mode}.csv"
    metadata_path = out_dir / "run_metadata.json"

    summary_json_sha = dump_json_strict(summary_json_path, summary)
    summary_csv_sha = _write_summary_csv(
        summary_csv_path, mode, specs, per_exp_metrics, comparisons_by_key
    )

    finished_utc = utc_now_iso()
    wall_time_sec = time.perf_counter() - t0
    cli_argv = list(argv) if argv is not None else list(sys.argv)
    metadata = sanitize_and_validate_json(
        {
            "schema_version": 1,
            "cmdline": " ".join(cli_argv),
            "argv": cli_argv,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "wall_time_sec": wall_time_sec,
            "mode": mode,
            "seeds": list(seeds),
            "filter": filter_regex,
            "resume": bool(resume),
            "fail_fast": bool(fail_fast),
            "aborted": aborted,
            "synthetic_only": summary["synthetic_only"],
            "selected_experiments": [s.exp_id for s in specs],
            "hardware": collect_hardware_info(),
            "versions": collect_versions(),
            "code_hash": compute_code_hash(),
            "manifest_verification": manifest_verification,
            "artifacts": {
                summary_json_path.name: summary_json_sha,
                summary_csv_path.name: summary_csv_sha,
                "manifest.json": sha256_file(ckpt.manifest_path),
            },
            "run_log": run_log,
        }
    )
    dump_json_strict(metadata_path, metadata)

    exit_code = 0 if (not failed_runs and manifest_verification["ok"]) else 1
    return exit_code, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable multi-seed master experiment & ablation runner."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=CLI_MODES,
        help="Experiment suite mode (use 'smoke' only with a non-raw --out-dir).",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated integer seeds (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output root directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed, SHA-256-verified (exp_id, seed) runs.",
    )
    parser.add_argument(
        "--filter",
        dest="filter_regex",
        default=None,
        help="Optional regex filter applied to exp_id.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately after the first failed experiment/seed.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
        exit_code, summary = run_experiments(
            mode=args.mode,
            seeds=seeds,
            out_dir=args.out_dir,
            resume=args.resume,
            filter_regex=args.filter_regex,
            fail_fast=args.fail_fast,
            argv=sys.argv if argv is None else [sys.argv[0], *argv],
        )
    except ValueError as exc:
        print(f"[run_all] ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"[run_all] mode={summary['mode']} planned={summary['total_planned']} "
        f"executed={summary['executed_count']} resumed={summary['resumed_count']} "
        f"failed={summary['failed_count']} manifest_ok={summary['manifest_verification']['ok']} "
        f"out_dir={args.out_dir}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
