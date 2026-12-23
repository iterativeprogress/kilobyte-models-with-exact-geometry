#!/usr/bin/env python3
"""Unified runner for the 2-Round Paper, Citation, Visual-QA & Repo Audit Suite.

Invokes the modular zero-trust audit scripts under `audits/paper_audit_tools/`
using `python3 -B` (avoiding `__pycache__` pollution inside the repository) and
aggregates pass/fail gate results into a single JSON report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


TOOLS_DIR = Path(__file__).resolve().parent


def run_step(name: str, cmd: list[str], cwd: Path) -> dict[str, Any]:
    """Run one audit sub-tool cleanly and capture exit code and output."""
    start = dt.datetime.now(dt.timezone.utc)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_s = (dt.datetime.now(dt.timezone.utc) - start).total_seconds()
    return {
        "name": name,
        "command": cmd,
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "elapsed_seconds": round(elapsed_s, 3),
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the 2-Round Paper, Citation, Visual-QA & Repo Audit Suite."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/Users/gavin/Desktop/deducing"),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("dryrun", "round1", "round2"),
        default="dryrun",
        help="Audit stage to execute.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI for PDF page rendering (stored under /tmp).",
    )
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=Path("/tmp/deducing_pdf_pages"),
        help="Output directory for rendered PDF pages (must stay outside repo).",
    )
    parser.add_argument(
        "--check-orx",
        action="store_true",
        help="Include live read-only ORX instance/budget verification in repo check.",
    )
    parser.add_argument(
        "--orx-project",
        default="01a19e77-33f5-7a11-9ae9-984cff718ca5",
        help="ORX project ID for live empty-instance check.",
    )
    parser.add_argument(
        "--budget-cap",
        type=float,
        default=50.0,
        help="Maximum allowed ORX spend in USD.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write the aggregated JSON report.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    paper_dir = root / "paper"
    exp_dir = root / "experiments"
    lean_dir = root / "lean"
    audits_dir = root / "audits"
    bib_path = paper_dir / "references.bib"
    pdf_path = paper_dir / "main.pdf"

    # Guard against accidentally writing rendered pages into the repository.
    try:
        args.render_dir.resolve().relative_to(root)
        print(
            f"[ERROR] --render-dir ({args.render_dir}) must be outside repo root ({root}).",
            file=sys.stderr,
        )
        return 2
    except ValueError:
        pass

    py = [sys.executable, "-B"]
    steps: list[tuple[str, list[str]]] = []

    if args.mode in ("dryrun", "round1", "round2"):
        steps.append(
            (
                "tex_numbers_and_refs",
                py
                + [
                    str(TOOLS_DIR / "check_tex_numbers_and_refs.py"),
                    "--paper-dir",
                    str(paper_dir),
                    "--exp-dir",
                    str(exp_dir),
                    "--lean-dir",
                    str(lean_dir),
                    "--audits-dir",
                    str(audits_dir),
                ],
            )
        )
        steps.append(
            (
                "bib_integrity",
                py
                + [
                    str(TOOLS_DIR / "check_bib_integrity.py"),
                    "--bib",
                    str(bib_path),
                ],
            )
        )
        steps.append(
            (
                "latex_log_and_style",
                py
                + [
                    str(TOOLS_DIR / "check_latex_log_and_style.py"),
                    "--paper-dir",
                    str(paper_dir),
                ],
            )
        )

    if args.mode in ("round1", "round2") and pdf_path.exists():
        steps.append(
            (
                "render_and_inspect_pdf",
                py
                + [
                    str(TOOLS_DIR / "render_and_inspect_pdf.py"),
                    "--pdf",
                    str(pdf_path),
                    "--out-dir",
                    str(args.render_dir),
                    "--dpi",
                    str(args.dpi),
                ],
            )
        )

    if args.mode == "round2":
        r1_candidates = [
            audits_dir / "PAPER_AUDIT_R1_NUMS_CITES.md",
            audits_dir / "PAPER_AUDIT_R1_REFEREE.md",
        ]
        existing_r1 = [str(p) for p in r1_candidates if p.exists()]
        if existing_r1:
            steps.append(
                (
                    "r2_diff_and_patch_verifier",
                    py
                    + [
                        str(TOOLS_DIR / "r2_diff_and_patch_verifier.py"),
                        "--r1-reports",
                        *existing_r1,
                        "--paper-dir",
                        str(paper_dir),
                        "--pdf",
                        str(pdf_path),
                    ],
                )
            )
        repo_cmd = py + [
            str(TOOLS_DIR / "check_repo_hygiene.py"),
            "--root",
            str(root),
            "--orx-project",
            args.orx_project,
            "--budget-cap",
            str(args.budget_cap),
        ]
        if args.check_orx:
            repo_cmd.append("--check-orx")
        steps.append(("repo_hygiene", repo_cmd))
    elif args.mode == "dryrun":
        steps.append(
            (
                "repo_hygiene_dryrun",
                py
                + [
                    str(TOOLS_DIR / "check_repo_hygiene.py"),
                    "--root",
                    str(root),
                ],
            )
        )

    results: list[dict[str, Any]] = []
    missing_scripts: list[str] = []
    for name, cmd in steps:
        script_path = Path(cmd[2])
        if not script_path.exists():
            missing_scripts.append(str(script_path))
            results.append(
                {
                    "name": name,
                    "command": cmd,
                    "returncode": 127,
                    "passed": False,
                    "elapsed_seconds": 0.0,
                    "stdout_tail": "",
                    "stderr_tail": f"Missing audit script: {script_path}",
                }
            )
            continue
        results.append(run_step(name, cmd, root))

    all_passed = all(r["passed"] for r in results) and not missing_scripts
    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": args.mode,
        "root": str(root),
        "all_passed": all_passed,
        "missing_scripts": missing_scripts,
        "steps": results,
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"=== Paper & Repo Audit Suite [{args.mode}] ===")
    for r in results:
        status = "PASS" if r["passed"] else f"FAIL (rc={r['returncode']})"
        print(f"  - {r['name']:28s} : {status} ({r['elapsed_seconds']:.2f}s)")
    print(f"Overall: {'PASS' if all_passed else 'FAIL'}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
