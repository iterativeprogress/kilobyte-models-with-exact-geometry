# Round 1 Zero-Trust Code, Leakage, Fairness & Provenance Audit

- **Auditor**: `ae-r1-code` (Round 1 Code/Leakage/Fairness Auditor)
- **Timestamp (UTC)**: `2026-12-22T15:30:00Z`
- **Verdict**: **`FIXES-REQUIRED`** *(Disclosure, naming, and provenance-manifest fixes required before Round 2 / paper drafting — **0 BLOCKERs**)*
- **Findings Summary**: `0 BLOCKER` | `4 MAJOR` | `6 MINOR` | `5 INFO`

## Executive Summary

| Gate | Status | Key Evidence |
|---|---|---|
| Train / Val / Test / OOD Leakage | **PASS** | `mhd_zero_leakage_cert.json == PASS` (`276` samples, `37` splits, `666/666` pairwise disjoint, `270/270` OOD checks); `train_floors` strictly from `train`; val-only HPO (`B2b` 5×5 = 25 trials); val-only `tier_lock.json` (`MHD-64K` `0.08345 < MHD-128K 0.09938`); X-Ray strictly 8 `train` mid-rollout snapshots |
| Zero-LayerNorm Contract | **PASS** | Canonical `MHD-512B..256K` contain `0` norm layers and match exact 6-tier FP32 parameter counts (`128; 996; 8,043; 16,198; 32,297; 62,294`); `nn.LayerNorm` appears solely inside `if ablation_mode == "abl1_layernorm":` |
| Raw Artifact SHA-256 & Strict JSON | **PASS (with note)** | `141/141` immutable H200 files match `SYNC_SHA256SUMS.txt` byte-for-byte; `6` mismatches are **all** post-teardown local re-aggregations (`15:00:17–27Z` vs teardown `14:56:43Z`); `108/108` `.json` files pass strict `parse_constant` rejecting `NaN`/`Infinity`/`-Infinity` |
| Live ORX Teardown & Budget | **PASS (with `$0.29` note)** | Live `orx instance list 01a19e77-33f5-7a11-9ae9-984cff718ca5` returns `No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5.`; final spend `$146.7898 <= $150.00` user credit pool (`+$0.2898` past `$146.50` manifest cap during teardown sync) |
| Baseline Fairness & Precision | **DISCLOSURE REQUIRED** | CFL substepping (`#480`) and batched eval (`#490`) apply symmetrically to ALL models; however **(1)** v2 evaluates with `fp64` stepper vs `fp32` baselines while labeled `v2_max_ledger_drift_fp32`, **(2)** `B4` hit `CUDA OOM` at steps `717/592/567` of `800` (NOT loss spikes!), and **(3)** cap cut `Abl-4,5,6` and 5/11 `ood_*` JSONs |
| Quad-Kernel Lean & `hw_bench` | **PASS** | `raw/triple_kernel_audit.json` byte-identical to `audits/triple_kernel_audit.json` (`PASS`, `111/111`, `4/4` kernels); `hw_bench_v2.json` confirms real `EPYC 9655 AVX-512` (`192t`) + `H200 sm_90`, `B*=512`, `B=1` CPU 1T `3.105 µs` |

---

## Itemized Findings

### MAJOR (4)

- **`R1-CODE-MAJ-01`** — `experiments/run_mhd_campaign.py:2482` *(also `:1898,:2035,:2075,:2134,:2922,:3061`)*
  - **Evidence**: All Metriplectic v2 models (`MHD-*`, `Abl-*`) run evaluation with `stepper_dtype=torch.float64` (honestly tagged `stepper_precision: "fp64_stepper_fp32_closure"` in seed envelopes), whereas baselines `B0..B7` use `fp32` (`stepper_dtype=None`). Yet `run_mhd_campaign.py:2482` (and `falsification_verdict.json`) writes the `5.9688e-14` drift under the misleading key **`v2_max_ledger_drift_fp32`**.
  - **Remediation**: Rename/add `v2_max_ledger_drift_fp64_stepper` (plus `v2_stepper_precision`) and state FP64-stepper vs FP32-baseline-stepper precision explicitly in the manuscript; do not report `5.97e-14` as pure-FP32 stepper drift.

- **`R1-CODE-MAJ-02`** — `experiments/raw/seeds/baselines_B4/seed_{0,1,2}.json` & `experiments/run_mhd_campaign.py:313-324`
  - **Evidence**: `B4` (`3D CNextU-Net`, `2.43M` params) did **NOT** have numerical loss spikes — all 3 seeds hit **`CUDA OutOfMemoryError`** (`139.75–139.77 / 139.79 GiB` on H200 NVL) at steps **`717/800` (`89.6%`)**, **`592/800` (`74.0%`)**, and **`567/800` (`70.9%`)** because `_should_checkpoint_model` (`:313-324`) enables activation checkpointing **only** for `MHD-256K`, not `B4`. Pre-OOM `.pt` checkpoints exist, survived **`40/40`** ID test rollouts (`eval_mean_j = 0.08141, 0.07456, 0.08216`), and ARE included in `falsification_verdict.json` (`rel_imp = -0.0106`, `p_perm_holm = 1.0`), while `summary_baselines.json` lists `survived=0, div=3, mean=None` and `seed_1`/`seed_2` lack `val_mean`.
  - **Remediation**: Disclose `B4` accurately as pre-OOM checkpoints trained `717/592/567` of `800` steps (never call them "loss spikes"); separate `train_oom_stopped` from `eval_diverged` in summary reporting and paper tables.

- **`R1-CODE-MAJ-03`** — `experiments/raw/falsification_verdict.json` & `experiments/raw/seeds/`
  - **Evidence**: Budget-driven incomplete coverage (zero cherry-picking): `MHD-64K`/`B6`/`B7` have `n=5`, `B3`/`B4`/`B5` have `n=3`, `MHD-512B/4K/32K/128K/256K` and `Abl-1,2,3,7,8` have `n=1`, `Abl-4,5,6` were omitted, and only `6/11` `ood_*` JSONs flushed before teardown (`B0_spectral`, `B0_FD`, `B1`, `B2a`, `B5`, `B6 [58/60 diverged]`; `ood_MHD-64K`, `ood_B4`, `ood_B7`, `ood_B3`, `ood_B2b` did not flush). `falsification_verdict.json` honestly returns **`FALSIFIED`** (`16` failure reasons: `6` missing OOD opponents + `B3/B4/B5/B7` below `20%` margin).
  - **Remediation**: Keep `verdict="FALSIFIED"` verbatim; disclose exact `n`, omitted `Abl-4,5,6`, and missing OOD models explicitly. Never attach multi-seed CIs to `n=1` rows.

- **`R1-CODE-MAJ-04`** — `audits/orx_receipt.json` & `experiments/raw/SYNC_SHA256SUMS.txt`
  - **Evidence**:
    1. `$146.50` watchdog triggered at `14:56:04Z` (`$146.5035`), ran a `147/147` SHA-256 pre-delete sync, and deleted `01a29d43-9df2-7232-af3f-82785bf844f3` at `14:56:43Z`: final spend **`$146.7898`** (`+$0.2898` past `$146.50` manifest cap during teardown sync; `$3.2102` under user's `$150.00` credit pool; `0` running).
    2. `141/141` immutable raw H200 files match `SYNC_SHA256SUMS.txt` byte-for-byte. All `6` mismatches (`summary_{ablations,baselines,main,ood,pareto}.json`, `tier_lock.json`) have `mtime_utc = 2026-12-22T15:00:17Z–27Z` (~3.5 min post-teardown) from local re-aggregation overwriting synced summary JSONs. *(All `5` `summary_*.csv` matched `SYNC_SHA256SUMS.txt` byte-for-byte.)*
  - **Remediation**: Disclose `+$0.29` teardown-sync overshoot transparently; record post-teardown re-aggregated JSONs in a separate `LOCAL_REAGG_SHA256SUMS.txt` leaving H200 `SYNC_SHA256SUMS.txt` untouched.

### MINOR (6)

- **`R1-CODE-MIN-01`** (`experiments/run_mhd_campaign.py:2329`): `except Exception: continue` in `aggregate_mode_results` silently skips corrupt seed files. Verified `0` seeds skipped in this archive (all `51` seed JSONs valid).
- **`R1-CODE-MIN-02`** (`experiments/raw/tier_lock.json`): `sm90_32_latency_us_by_tier` stores `{MHD-128K: null, MHD-64K: null}`. Decision unaffected (`MHD-64K` won val `0.08345 < 0.09938`).
- **`R1-CODE-MIN-03`** (`experiments/raw/`): Stray temp/lock/superseded entries (`.env_fingerprint.json.tmp.1482`, `.manifest.lock`, `p0_v1_superseded/`, `p0_v2_superseded/`, unused `hpo/abl5_cartesian_6ch_tuning_cert.json`). Clean after Round 2.
- **`R1-CODE-MIN-04`** (`experiments/raw/hpo/`): `B2b` full `5×5` (`25`-trial) val-only grid picked `(c_L_u=0.0, c_L_b=0.0)` (`val=0.192432`, collapsing to `B1` Dynamic Smagorinsky). `abl{1,2,3,5,8}` inherited `MHD-64K`'s val-tuned `lr=0.0015, wd=0.0001` (appropriate for ablation isolation; disclose explicitly).
- **`R1-CODE-MIN-05`** (`experiments/raw/dns_generation_summary.json`): For the `3` CFL-refined `OOD-1/R2` trajectories (`ood1_r2_traj_000{1,2,3}.npz`, `dt_dns: 0.003436 -> 0.001374`), reason prose says `max_times_diff <= 1e-3`, whereas numeric `max_times_diff_vs_traj0 = 0.001707`. Cite exact `1.71e-3`.
- **`R1-CODE-MIN-06`** (`experiments/raw/seeds/pareto_MHD-64K/`): Reuses `main_MHD-64K` checkpoints via `resumed_from_pt` (identical `j_les` across all 5 seeds); never count as 10 independent seeds. Superseded P0 scripts (`run_m7_verify_gpu0.py`, `run_p0v2_pilot_live.py`) triggered `SEED-007/008`.

---

## Static Scanner Adjudication (`r1_code_leakage_audit.py`: 42 Alerts → 0 True Violations)

| Scanner Category | Raw Alerts | Adjudication |
|---|---|---|
| `architecture_contract` | 1 CRIT, 6 INFO | `ARCH-001` (`src/models/mhd_cl30_closure.py:569`) is inside `if ablation_mode == "abl1_layernorm":` (intentional ablation). 6 `INFO` are standard norm layers in baselines `B3/B4/B5`. |
| `nan_masking` | 4 CRIT | `NANM-001..004` (`src/data/splits.py:119-162`) canonicalize `NaN -> NaN` (`-NaN`/`payload` normalization) strictly for deterministic SHA-256 sample fingerprinting — zero NaN suppression. |
| `silent_fallback` | 8 CRIT, 13 HIGH | `FALL-001..008`: version probes (`checkpoint.py`), optional `torch` import guards (`bench_sweep.py`, `mhd_parity_bench.py`, `parity_harness.py`), `cudnn` seed guard (`run_mhd_campaign.py:251`), intentional exception→`diverged=True` capture (`:1246`, `:3026`). `FALL-009..021`: `unlink` cleanup, `FlopCounterMode` fallback, tamper-verify returning `False`, optional cache load, and `FALL-011` (`R1-CODE-MIN-01`). |
| `seed_hacking` | 8 HIGH | `SEED-001..006`: unused Phase 1 `run_plans/` templates (`ablation_matrix_template.json`, `manifest_schema.py` selftest); real campaign used sequential `[0,1,2,3,4]`. `SEED-007..008`: superseded P0 scripts. |
| `static_memory_budget` | 2 HIGH | `MEMB-001..002` (`src/kernels/mhd_weights_v2.h:165,167`): struct field declarations inside `typedef struct MhdWeights256K` (NOT stack allocations; compiled ELF `.rodata.weights_v2` verified read-only, `0 B` `.bss`). |

## Verified Clean Checks

- **X-Ray & `Abl-7` Integrity**: `xray_summary.json` used `8` strictly `train`-split mid-rollout snapshots (`2` per regime family), `r_G_max = 0.0`, `pin3_block_pure = true`, `bc_max_output_diff = 0.0`, `MDL: 14,912.9 -> 13,812.4 bits (1.080×)`, `7` active terms. `MHD-512B_xray.pt` SHA-256 (`0daebc3ff20bcffe9a8eccc70698399b89863ef6b0bfc83af88e8a58edb63a1e`) equals `abl7_xray_pareto_seed0.pt` identically with `steps_completed = 0` (`xray_distilled_zero_retrain`).
- **CFL & Batched Eval Symmetry**: `run_mhd_campaign.py:834` applies identical causal `cfl_dt = max(5e-3, 1.60 / max(k_c * v_max, 1.0))` and `:1467` `_eval_trajs_batched` (with automatic `B=1` isolation retry on divergence) across all models.
- **ORX Compute Receipt**: User-authorized `8× H200_NVL` upgrade (`#462`) under `$150.00` credit pool; total `$146.7898` (`8.2847 h`: `2× H100` `$11.2602`, `4× H100` `$1.4808`, `8× H200` `$134.0488`), live `orx instance list` confirmed empty (`0` active).
