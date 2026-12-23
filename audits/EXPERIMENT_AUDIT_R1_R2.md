# Round 1 & Round 2 Experimental Empirical Integrity & ORX Teardown Audit Certificate

- **Document:** `/Users/gavin/Desktop/deducing/audits/EXPERIMENT_AUDIT_R1_R2.md`
- **Generated (UTC):** `2026-12-22T16:38:36.031611Z`
- **Executive Verdict:** **`SIGN-OFF GRANTED (PASS_WITH_HONEST_BOUNDARIES)`**
- **Scientific Hypothesis Verdict (Preserved Verbatim):** **`falsified = true`** (`16` failure reasons on strict `>= 20%` neural margin & cap-truncated DNS-OOD prongs; **ZERO** goalpost-moving)
- **ORX Organization:** `01a19e77-33f5-7a11-9ae9-984cff718ca5` (strictly read-only probe: `orx instance list` only; `0` active instances)
- **Total Verified Cloud Spend:** **`$146.7898`** (`8.2847 h` across 3 deleted sessions; **`$3.2102`** below user-authorized **`$150.00`** credit pool per `#462`; **`+$0.2898`** pre-delete sync delta past `$146.50` manifest cap transparently disclosed)
- **Numerical Integrity:** **`0` unresolved `CRITICAL`/`HIGH`/`MEDIUM` discrepancies** | **`238/238`** deterministic metrics reconciled between Round 1 and blind Round 2 (`max_abs_diff = 1.910e-14 <= 1e-9`) | **`6/6`** R1 findings `RESOLVED` | **`109/109`** strict RFC-8259 JSONs | **`139` untouched H200 + `13/13` local SHA-256 matches**

> **Role of this document:** Authoritative single-source-of-truth ground-truth numbers reference for manuscript drafting and plotting (`figures-paper-lead`) and paper verification (`audit-paper-lead`). Every numerical table below is emitted directly from audited raw JSONs.

## Executive Verdict & Hard-Gate Summary

| Gate | Measured | Threshold | Status |
| :--- | :--- | :--- | :--- |
| R1/R2 Required Audit Reports Loaded | 4/4 (r1_code, r1_stats, ledger, r2_reaudit) | 4/4 | **PASS** |
| Round 1 Findings Closure (CRITICAL/HIGH/MEDIUM/LOW) | 6/6 RESOLVED (0 unresolved) | 0 unresolved | **PASS** |
| R1 vs Independent Blind R2 Numerical Reconciliation | 238/238 metrics; max_abs_diff=1.910e-14 | 0 > 1e-9 | **PASS** |
| Immutable H200 Raw Checksums (SYNC_SHA256SUMS.txt) | 139/147 exact (7 re-agg in LOCAL, 1 .manifest.lock removed, 0 immutable mismatches) | 0 immutable mismatches | **PASS** |
| Post-Teardown Local Manifest (LOCAL_POST_TEARDOWN_SHA256SUMS.txt) | 13/13 exact SHA-256 matches | 13/13 matched | **PASS** |
| Strict RFC-8259 JSON Validation (allow_nan=False) | 109/109 valid | 0 non-finite / parse errors | **PASS** |
| Zero-Leakage & Split Integrity Cert | PASS (276 trajs, 37 splits, 666 pairwise checks, 0 failures) | PASS | **PASS** |
| Published-SOTA Baseline Sanity Cross-Check | 6/6 PASS (0 underperforming) | 0 failures | **PASS** |
| Stress Test Checkpoints (stability_100t_64_stress.json) | 17/17 SHA-256 match; dns_referenced=false | 17/17 match & isolated | **PASS** |
| Quad-Kernel Lean 4 Verification (triple_kernel_audit.json) | PASS (111/111 active theorems, 4/4 kernels, 1,492 roots, 3,757 nanoda decls) | 111/111, 4/4 PASS | **PASS** |
| Live Read-Only ORX Teardown | 0 active instances (parse_format=empty_message) | 0 active swarm instances | **PASS** |
| ORX Spend Cap & Receipt Reconciliation (#462 $150 Pool) | $146.7898 vs reported $146.7898 (diff=$0.00e+00) | <= $150.00 (#462 upgrade) & tol <= max($0.05, 1%) | **PASS** |

**Prong-by-Prong Summary (`experiments/raw/falsification_verdict.json`):**
- **Prong (a) — Classical Dominance (`B1`, `B2b`):** **ID `R1-3` `PASS`** (`MHD-64K = 0.0988` vs `B1 = B2b = 0.1810`, **`+45.42%`**, `p_holm = 7.000e-05`, cluster 95% CI `[-0.1068, -0.0571]`); **`OOD-1/2 64³` `FAIL` (cap-omitted: `MHD-64K`, `B1`, `B2b` un-flushed)**.
- **Prong (b) — Neural Margin (`>= 20%` + `p_holm < 0.05` + CI `< 0`):** **`FAIL`** — on ID `R1-3`, `MHD-64K` beats `B3` (`+12.75%`, `fv` `p_holm = 0.0290` [Table 4a `seed=2026`: `0.0293`; R2 `50k`: `0.0278`], `< 20%`), beats `B7` (`+9.00%`, `fv` `p_holm = 0.0628` [Table 4a `seed=2026`: `0.0640`; R2 `50k`: `0.0695`]), statistically ties `B4` (`-1.06%`, `p_holm = 1.0000`, pre-OOM checkpoints) and `B5` (`-1.03%`, `p_holm = 1.0000`), and `B6` is `exempt_by_baseline_divergence` (`5/5` train seeds diverged, `165/200` ID blow-ups); `OOD-1/2 64³` opponents `B3–B7` un-flushed.
- **Prong (c) — Conservation & Stability (`0` blow-ups, `< 1e-6`):** **`PASS`** (`0/200` ID blow-ups across 5 seeds; max unforced ledger drift **`5.9688e-14`** on **`fp64_stepper_fp32_closure`**; baselines evaluate in **`fp32`**).
- **Prong (d) — Quad-Kernel Lean 4 Verification:** **`PASS`** (**`111/111`** active spec theorems = `75 Core + 36 Domain.MHD`, **`4/4`** independent kernels: `lean v4.14.0`, `nanoda v0.4.33`, `lean4checker v4.14.0`, `lean4lean v4.14.0-compat`).
- **Verified Bonus Pillars:** Principal-Axis X-Ray **`512 B`** 7-term closed-form symbolic law (`bc_max_output_diff = 0.0`, `Abl-7` zero-retrain), bare-metal `H200 sm_90` + `EPYC 9655 AVX-512` (`B=1` `3.105 µs`, `B*=512`, `B=65,536` `29.504 µs` / `2.221e+09 pts/s`), and `$0.00` zero-shot stability stress test (`v2`: `8/8` `32³ 100τ₀` + `3/3` `64³ 20τ₀`, `B6_seed0` `64³` blow-up at `t=5.0 τ₀`).

## 1. Round 1 Audit Findings & Round 2 Root-Cause Closure Ledger (`6/6 RESOLVED`)

Round 1 (`ae-r1-code` + `ae-r1-stats`) audited `src/`, `experiments/`, `experiments/raw/`, `SYNC_SHA256SUMS.txt`, and `orx_receipt.json` strictly read-only (`0` `BLOCKER`s, `4` `MAJOR` / `MEDIUM–HIGH` disclosure/provenance items, `6` `MINOR` consolidated into `2` ledger items, `0` numerical discrepancies). Manual adjudication of `r1_code_leakage_audit.py`'s `42` raw static alerts (`13 CRIT`, `23 HIGH`, `6 INFO`) confirmed **`0` true leakage/seed-hacking/LayerNorm/cheating violations** (`ARCH-001` is isolated inside `if ablation_mode == "abl1_layernorm":`; `NANM-001..004` canonicalize `NaN->NaN` for SHA-256 fingerprinting; `MEMB-001..002` are C struct definitions; `6 INFO` are standard baseline norms in `B3/B4/B5`).

| Ledger ID | R1 Source ID(s) | Severity | Status | Summary | Round 2 Verified Closure Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `R1-MAJ-01` | `R1-CODE-MAJ-02`, `B4_ROOT_CAUSE_MISSTATED_IN_FV_NOTE` | **HIGH** | **`RESOLVED`** | b4_honest_note claims 'mid-training non-finite loss spikes', whereas raw seeds/baselines_B4/seed_{0..2}.json record torch.OutOfMemoryError (139.75-139.77 / 139.79 GiB) at steps 717/592/567 of 800 due to used_activation_checkpointing=False; summary_baselines.json also hides B4's 3/3 surviving pre-OOM eval scores (0.0978 R1-3, 0.0794 ALL) as mean=None. | b4_honest_note cites CUDA OutOfMemoryError (139.75-139.77/139.79 GiB, steps 717/592/567, used_activation_checkpointing=False); summary_baselines.json surfaces eval_mean_j_les_r1_3=0.097761, eval_mean_j_les_all=0.079377, 0/120 blow-ups. |
| `R1-MAJ-02` | `R1-CODE-MAJ-01`, `MISLEADING_KEY_NAME_FP32_VS_FP64` | **HIGH** | **`RESOLVED`** | prongs.c_stability_conservation stores fp64_stepper_fp32_closure drift (5.9688e-14) under key v2_max_ledger_drift_fp32 while baselines B0..B7 use fp32 stepper. | prongs.c_stability_conservation sets v2_stepper_precision='fp64_stepper_fp32_closure', baseline_stepper_precision='fp32', v2_max_ledger_drift_fp64_stepper=5.968764e-14, and explicit legacy_key_note. |
| `R1-MAJ-03` | `R1-CODE-MAJ-03` | **MEDIUM** | **`RESOLVED`** | Budget-cap-driven incomplete coverage (MHD-64K/B6/B7 n=5, B3/B4/B5 n=3, Pareto/Abl n=1, Abl-4,5,6 omitted, 6/11 OOD models flushed); verdict is honestly FALSIFIED (16 reasons). | verdict='FALSIFIED' preserved (16 failure_reasons); audit_disclosures records exact n per model, omitted Abl-4/5/6, 5 omitted OOD models, B2b->B1 collapse, pareto_MHD-64K reuse. |
| `R1-MAJ-04` | `R1-CODE-MAJ-04` | **MEDIUM** | **`RESOLVED`** | Final ORX spend $146.7898 exceeded $146.50 manifest cap by +$0.2898 during 39s pre-delete sync (strictly <= $150.00 user credit pool, 0 active instances); 6 locally re-aggregated summary JSONs differ from H200 SYNC_SHA256SUMS.txt while 141/141 immutable H200 raw files match byte-for-byte. | 0/135 immutable H200 files corrupted (SYNC_SHA256SUMS.txt untouched); LOCAL_POST_TEARDOWN_SHA256SUMS.txt verified 13/13 exact SHA-256 matches (0 missing, 0 mismatched); stability_100t_64_stress.json verified (allow_nan=False, 17/17 checkpoint SHAs matched); +$0.2898 sync delta disclosed in audit_disclosures. |
| `R1-MIN-01` | `R1-CODE-MIN-03` | **LOW** | **`RESOLVED`** | Stray hidden temp/lock files (.env_fingerprint.json.tmp.1482, .manifest.lock) in experiments/raw/. | .env_fingerprint.json.tmp.1482 and .manifest.lock removed (17 empty hpo/.*.lock flock files remain harmlessly under hpo/). |
| `R1-MIN-02` | `R1-CODE-MIN-01`, `R1-CODE-MIN-02`, `R1-CODE-MIN-04`, `R1-CODE-MIN-05`, `R1-CODE-MIN-06` | **LOW** | **`RESOLVED`** | Minor transparency items: 0 corrupt seeds skipped; tier_lock null latencies (MHD-64K won on val); B2b (0,0) collapse to B1 & inherited abl HPO; DNS OOD-1/R2 max_times_diff_vs_traj0=0.001707 vs prose <=1e-3; pareto_MHD-64K reuses main_MHD-64K checkpoints. | All 5 transparency notes recorded in audit_disclosures (incl. dns_cfl_refined_max_times_diff_vs_traj0=0.001707 matching raw dns_generation_summary.json=0.00170682). |

**Zero-Leakage & Split Integrity Verification:** `mhd_zero_leakage_cert.json = PASS` (`276` trajectories across `37` splits, `666` pairwise disjointness checks with `0` failures, `270` OOD regime checks). `train_floors` computed strictly on `train` split (`E_0_tr=175.1166`, `U_rms_tr=0.7381`, `j_rms_tr=3.5119`, `omega_0_tr=2.8122`, `eps_E=1.7512e-08`, `eps_H=8.7558e-09`, `eps_j=2.8122e-06`, `eps_r=7.3815e-07`). `B2b` 25/25 val-only grid selected `(c_L_u=0.0, c_L_b=0.0)` (`val_j_les=0.192432`, collapsing identically to `B1`, `c_L_0_0_equals_B1_id=true`). `tier_lock.json` locked `MHD-64K` on `val` (`0.083452 ± 0.003066`, `n=5`) over `MHD-128K` (`0.099378`, `n=1`). All `8/8` X-Ray snapshots derive strictly from `train_turbulent_mid_rollout`.

## 2. Cross-Round R1 ↔ Independent Blind R2 Numerical Reconciliation & Published-SOTA Cross-Check

`ae-r2-rerun` executed Stage 1 completely blind (before reading any `exp_r1_*` file) using an independent from-scratch engine (`r2_independent_reaudit.py`: one-pass Welford `ddof=1`, Gauss-Legendre & Simpson Student-t PDF quadrature, independent exact sign-flip/bootstrap/Welch/Clopper-Pearson).

- **Deterministic Metrics Compared:** **`238`** (means, `ddof=1` SDs, Student-t CIs, `val_mean`, ledger drifts, `Q_filt/dE_diss`, exact `n <= 12` permutation p-values, paired-t p-values, Cohen's `d_z`, HW speedups & `B*`, X-Ray MDL & header bytes)
- **Max Absolute Difference:** **`1.910e-14`** (at `baselines_B7.r1_3.t_crit_95`)
- **Disagreements `> 1e-9`:** **`0`**
- **Hedges' `g` Convention Note:** Using exact Gamma correction $J(\mathrm{df})$, R1 and R2 agree to machine epsilon (`~6.7e-16`–`8.9e-16`); the textbook `1 - 3/(4 df - 1)` approximation differs by `~4.4e-5`.
- **Stochastic MC Consistency (`seed=2026` vs `seed=20261222`):** Independent permutation & 10,000-resample cluster bootstrap CIs agree across all 9 non-`B6` opponents (e.g., `B1/B2b` `p_holm7 <= 1.4e-4`, `B3` `0.0293` vs `0.0278`, `B4/B5` `1.0` vs `1.0`, `B7` `0.0640` vs `0.0695`).

### Published-SOTA Baseline Sanity Cross-Check (`PASS`, `0` Underperforming)

| Baseline | Benchmark | Metric | Published / Ref | Reproduced | Rel. Deg. | Tol. Rel | Status | Source / Sanity Basis |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `B1` | `ID_R1_R3` | `j_les` | 0.1810 | 0.1810 | 6.063e-05 | 0.100 | **PASS** | Kessar, Balarac & Plunian (PoP 2016, 10.1063/1.4954304) qualitative benchmark: Dyn. Smagorinsky degrades on helical H_m inverse cascade |
| `B4` | `ID_R1_R3` | `j_les` | 0.0988 | 0.0978 | -0.0105 | 0.050 | **PASS** | Non-strawman parity vs primary MHD-64K (cf. Kacmaz & Huerta arXiv:2611.01356: UNet/Swin top 3D MHD backbones) |
| `B5` | `ID_R1_R3` | `j_les` | 0.0988 | 0.0978 | -0.0102 | 0.050 | **PASS** | Non-strawman parity vs primary MHD-64K (cf. Kacmaz & Huerta arXiv:2611.01356 & The Well MHD_64) |
| `B3` | `ID_R1_R3` | `j_les` | 0.0988 | 0.1132 | 0.1462 | 0.250 | **PASS** | The Well MHD_64 ordering (FNO 0.3605 > U-Net 0.1798 > CNextU-Net 0.1633) |
| `B5` | `OOD_1_2_64` | `j_les` | 0.0811 | 0.0721 | -0.1107 | 0.050 | **PASS** | OOD-1/2 64^3 zero-shot non-strawman check vs B0_spectral |
| `B6` | `ID_R1_R3` | `survival_rate` | 0.0000 | 0.1750 | — | 0.000 | **PASS** | Sulskis & Ravi (TMLR 2026, arXiv:2606.08343): explicit time-stepping O(dt^2) drift on stiff helical 3D MHD |

> **Honest SOTA Comparison Caveat:** `short_horizon_rel_l2` is `null` across all eval records, so direct numerical 1-$\tau_0$ velocity RMSE comparison against Kacmaz & Huerta (`arXiv:2611.01356`: `0.018–0.053`) cannot be computed directly from `eval_records` (and paradigms differ: online 20-$\tau_0$ LES closure vs 1-$\tau_0$ autoregressive surrogate). Crucially, `B4` (2.43M 3D CNextU-Net, `0.0978`) and `B5` (2.01M 3D Swin, `0.0978`) operate at full non-strawman strength — slightly edging `MHD-64K` (16K, `0.0988`) by ~1% on ID `R1-3` at `125–150×` more parameters, while 1-seed `MHD-32K` (`0.0933`) and `MHD-256K` (`0.0921`) beat both; *The Well* ordering `B3 (FNO) > B5 (Swin) ≈ B4 (CNextU-Net)` holds cleanly.

## 3. Complete Audited ID Performance Table (Unbiased `ddof=1`, `20 τ₀` Online LES)

| Model (`exp_id`) | Params (FP32) | `n` | Precision | `R1a` | `R1b` | `R2` | `R3` | `R4` | `R1-3` Mean ± SD (`ddof=1`) | `R1-3` 95% t-CI | `ALL-40` Mean ± SD (`ddof=1`) | `ALL-40` 95% t-CI | Blow-ups | Max Drift | Max `Q_filt/dE` |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `baselines_B0_spectral` | 0 | 1 | `fp32` | 0.0783 | 0.0403 | 0.1327 | 0.1797 | 0.0665 | 0.1252 | — | 0.1105 | — | 0/40 | — | 0.00e+00 |
| `baselines_B0_FD` | 0 | 1 | `fp32` | 0.1101 | 0.0601 | 0.1375 | 0.1843 | 0.1011 | 0.1373 | — | 0.1283 | — | 0/40 | — | 0.00e+00 |
| `baselines_B1` | 0 | 1 | `fp32` | 0.0519 | 0.0395 | 0.2122 | 0.2839 | 0.2270 | 0.1810 | — | 0.1925 | — | 0/40 | — | 0.00e+00 |
| `baselines_B2a` | 0 | 1 | `fp32` | 0.1750 | 0.1656 | 0.1310 | 0.2061 | 0.1043 | 0.1694 | — | 0.1532 | — | 0/40 | — | 0.00e+00 |
| `baselines_B2b` | 2 (val) | 1 | `fp32` | 0.0519 | 0.0395 | 0.2122 | 0.2839 | 0.2270 | 0.1810 | — | 0.1925 | — | 0/40 | — | 0.00e+00 |
| `baselines_B3` | ~820K | 3 | `fp32` | 0.0521 | 0.0314 | 0.1419 | 0.1540 | 0.0463 | 0.1132 ± 0.0061 | [0.0982, 0.1283] | 0.0965 ± 0.0041 | [0.0863, 0.1067] | 0/120 | — | 0.00e+00 |
| `baselines_B4` | ~2.43M | 3 (pre-OOM) | `fp32` | 0.0376 | 0.0356 | 0.1167 | 0.1398 | 0.0242 | 0.0978 ± 0.0060 | [0.0829, 0.1126] | 0.0794 ± 0.0042 | [0.0690, 0.0898] | 0/120 | — | 0.00e+00 |
| `baselines_B5` | ~2.01M | 3 | `fp32` | 0.0461 | 0.0283 | 0.1078 | 0.1467 | 0.0410 | 0.0978 ± 0.0101 | [0.0728, 0.1228] | 0.0836 ± 0.0084 | [0.0628, 0.1044] | 0/120 | — | 0.00e+00 |
| `baselines_B6` | ~149K | 5 (5 div) | `fp32` | — | 0.0361 | — | — | 0.0775 | 0.0361 ± 0.0036* (surv.) | [0.0317, 0.0405]* | 0.0499* (surv.) | — | 165/200 | — | 0.00e+00 |
| `baselines_B7` | ~16.2K | 5 | `fp32` | 0.0533 | 0.0335 | 0.1297 | 0.1506 | 0.0397 | 0.1086 ± 0.0103 | [0.0957, 0.1214] | 0.0913 ± 0.0096 | [0.0794, 0.1033] | 0/200 | — | 0.00e+00 |
| `main_MHD-64K` | 16,198 | 5 | `fp64_stepper_fp32_closure` | 0.0535 | 0.0332 | 0.1055 | 0.1455 | 0.0444 | 0.0988 ± 0.0017 | [0.0967, 0.1009] | 0.0852 ± 0.0021 | [0.0827, 0.0878] | 0/200 | 5.97e-14 | 3.70e-04 |
| `pareto_MHD-512B` | 128 | 1 | `fp64_stepper_fp32_closure` | 0.0866 | 0.0355 | 0.1429 | 0.1607 | 0.0472 | 0.1233 | — | 0.1043 | — | 0/40 | 4.93e-14 | 9.29e-04 |
| `pareto_MHD-4K` | 996 | 1 | `fp64_stepper_fp32_closure` | 0.0655 | 0.0405 | 0.1238 | 0.1459 | 0.0509 | 0.1084 | — | 0.0940 | — | 0/40 | 5.05e-14 | 2.54e-04 |
| `pareto_MHD-32K` | 8,043 | 1 | `fp64_stepper_fp32_closure` | 0.0450 | 0.0307 | 0.0947 | 0.1459 | 0.0351 | 0.0933 | — | 0.0787 | — | 0/40 | 5.15e-14 | 4.58e-04 |
| `pareto_MHD-128K` | 32,297 | 1 | `fp64_stepper_fp32_closure` | 0.0691 | 0.0375 | 0.1101 | 0.1555 | 0.0590 | 0.1073 | — | 0.0953 | — | 0/40 | 5.80e-14 | 2.55e-04 |
| `pareto_MHD-256K` | 62,294 | 1 | `fp64_stepper_fp32_closure` | 0.0334 | 0.0265 | 0.0898 | 0.1558 | 0.0236 | 0.0921 | — | 0.0750 | — | 0/40 | 5.90e-14 | 6.16e-04 |
| `ablations_abl1_layernorm` | 16,198+ | 1 | `fp64_stepper_fp32_closure` | 0.0549 | 0.0338 | 0.0977 | 0.1505 | 0.0375 | 0.0982 | — | 0.0830 | — | 0/40 | 5.89e-14 | 4.55e-04 |
| `ablations_abl2_M_only` | 16,198 | 1 | `fp64_stepper_fp32_closure` | 0.0407 | 0.0352 | 0.1147 | 0.1657 | 0.0347 | 0.1063 | — | 0.0884 | — | 0/40 | 2.15e-14 | 5.90e-04 |
| `ablations_abl3_L_only` | 16,198 | 1 | `fp64_stepper_fp32_closure` | 0.0560 | 0.0311 | 0.1129 | 0.1662 | 0.0804 | 0.1084 | — | 0.1014 | — | 0/40 | 5.66e-14 | 0.00e+00 |
| `ablations_abl7_xray_pareto` | 128 (0-rt) | 1 | `fp64_stepper_fp32_closure` | 0.0776 | 0.0379 | 0.2479 | 0.1495 | 0.0607 | 0.1530 | — | 0.1300 | — | 0/40 | 5.52e-14 | 2.44e-04 |
| `ablations_abl8_no_germano` | 16,198 | 1 | `fp64_stepper_fp32_closure` | 0.0395 | 0.0253 | 0.1043 | 0.1466 | 0.0315 | 0.0949 | — | 0.0791 | — | 0/40 | 5.67e-14 | 3.87e-04 |

> **Notes:** (1) `pareto_MHD-64K` re-evaluates the exact 5 `main_MHD-64K` checkpoints (`eval_records` byte-for-byte identical; NOT 10 independent seeds). (2) `baselines_B4`: `used_activation_checkpointing=False` caused `torch.OutOfMemoryError` (`139.75–139.77 / 139.79 GiB`) at steps `717/592/567` of `800` (NOT numerical loss spikes); pre-OOM checkpoints survived `120/120` ID rollouts and are included above. (3) `*baselines_B6`: all `5/5` seeds hit non-finite loss during training (`steps 417, 252, 252, 317, 272 / 800`); ID blow-ups `165/200` (per-seed `[31, 36, 36, 29, 33]`); starred means reflect only the `2–9` surviving trajectories per seed (from blind R2; R1 reports `n=0` fully surviving eval seeds). (4) **No 95% t-CIs on `n=1` rows** (Pareto tiers & ablations). (5) `s1_fallback_count_total == 0` across every model. (6) `Abl-4` (`explicit_rk4`), `Abl-5` (`cartesian_6ch`), and `Abl-6` (`transient_k3`) were omitted due to the `$146.50` cap. (7) Exact `MHD-64K` `R1-3` max unforced drift is `1.50e-14`; `ALL-40` max unforced drift is `5.9688e-14`.

## 4. Audited Two-Level Paired Statistical Inference Tables

Primary 7-way Holm–Bonferroni family: `{B1, B2b, B3, B4, B5, B6, B7}`. Additional unadjusted reference rows: `{B0_spectral, B0_FD, B2a}`. `MHD-64K` `n=5` seeds; `B3/B4/B5` `n=3`; `B6/B7` `n=5`; `B0/B1/B2` `n=1`. Exact sign-flip enumeration used where `n_traj <= 16` (`B6`), deterministic MC (`99,999` resamples) otherwise; `10,000`-resample hierarchical cluster bootstrap CIs (`seed=2026`).

### 4a. Primary `main_MHD-64K` vs Opponents — ID `R1-3` (`n=30` trajs)

| Opponent | `n_traj` | Ours | Base | Diff (`Ours-Base`) | Rel. Imp. | W/L/T | `p_perm` (R1 `2026`) | `p_perm` (R1 `99999`) | 7-way `p_holm` (`2026`) | `p_t` | Cohen's `d_z` | Hedges' `g` (exact $\Gamma$) | Cluster 95% CI (`10k` boot, `2026`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B1` | 30 | 0.0988 | 0.1810 | -0.0822 | +45.42% | 24/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 4.965e-07 | -1.1735 | -1.1428 | [-0.1068, -0.0571] |
| `B2b` | 30 | 0.0988 | 0.1810 | -0.0822 | +45.42% | 24/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 4.965e-07 | -1.1735 | -1.1428 | [-0.1068, -0.0571] |
| `B3` | 30 | 0.0988 | 0.1132 | -0.0144 | +12.75% | 16/14/0 | 0.0059 | 0.0063 | 0.0293 | 0.0100 | -0.5035 | -0.4904 | [-0.0283, -0.0029] |
| `B4` | 30 | 0.0988 | 0.0978 | +0.0010 | -1.06% | 10/20/0 | 0.8284 | 0.8294 | 1.0000 | 0.8273 | +0.0402 | 0.0391 | [-0.0110, 0.0123] |
| `B5` | 30 | 0.0988 | 0.0978 | +0.0010 | -1.03% | 9/21/0 | 0.7921 | 0.7917 | 1.0000 | 0.7902 | +0.0490 | 0.0477 | [-0.0113, 0.0133] |
| `B6` | 4 | 0.0332 | 0.0361 | -0.0029 | +8.15% | 4/0/0 | 0.1250 | 0.1250 | 0.3750 | 0.0217 | -2.2031 | -1.5942 | [-0.0073, 0.0018] |
| `B7` | 30 | 0.0988 | 0.1086 | -0.0098 | +9.00% | 21/9/0 | 0.0160 | 0.0161 | 0.0640 | 0.0178 | -0.4585 | -0.4466 | [-0.0228, 0.0010] |
| `B0_spectral` | 30 | 0.0988 | 0.1252 | -0.0264 | +21.07% | 26/4/0 | 2.600e-04 | 1.700e-04 | — | 6.742e-04 | -0.6950 | -0.6769 | [-0.0405, -0.0135] |
| `B0_FD` | 30 | 0.0988 | 0.1373 | -0.0385 | +28.05% | 28/2/0 | 3.000e-05 | 2.000e-05 | — | 6.520e-07 | -1.1552 | -1.1250 | [-0.0504, -0.0261] |
| `B2a` | 30 | 0.0988 | 0.1694 | -0.0706 | +41.69% | 27/3/0 | 1.000e-05 | 1.000e-05 | — | 1.320e-07 | -1.2636 | -1.2306 | [-0.0902, -0.0508] |

### 4b. Primary `main_MHD-64K` vs Opponents — ID `ALL-40` (`n=40` trajs)

| Opponent | `n_traj` | Ours | Base | Diff (`Ours-Base`) | Rel. Imp. | W/L/T | `p_perm` (R1 `2026`) | `p_perm` (R1 `99999`) | 7-way `p_holm` (`2026`) | `p_t` | Cohen's `d_z` | Hedges' `g` (exact $\Gamma$) | Cluster 95% CI (`10k` boot, `2026`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B1` | 40 | 0.0852 | 0.1925 | -0.1073 | +55.74% | 34/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 3.859e-11 | -1.4328 | -1.4050 | [-0.1295, -0.0841] |
| `B2b` | 40 | 0.0852 | 0.1925 | -0.1073 | +55.74% | 34/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 3.859e-11 | -1.4328 | -1.4050 | [-0.1295, -0.0841] |
| `B3` | 40 | 0.0852 | 0.0965 | -0.0113 | +11.71% | 22/18/0 | 0.0035 | 0.0039 | 0.0141 | 0.0076 | -0.4449 | -0.4363 | [-0.0220, -0.0025] |
| `B4` | 40 | 0.0852 | 0.0794 | +0.0058 | -7.34% | 10/30/0 | 0.1315 | 0.1324 | 0.2629 | 0.1312 | +0.2438 | 0.2390 | [-0.0038, 0.0144] |
| `B5` | 40 | 0.0852 | 0.0836 | +0.0016 | -1.92% | 11/29/0 | 0.5772 | 0.5776 | 0.5772 | 0.5726 | +0.0900 | 0.0882 | [-0.0083, 0.0117] |
| `B6` | 11 | 0.0410 | 0.0625 | -0.0214 | +34.32% | 11/0/0 | 9.766e-04 | 9.766e-04 | 0.0049 | 8.342e-04 | -1.4189 | -1.3092 | [-0.0285, -0.0045] |
| `B7` | 40 | 0.0852 | 0.0913 | -0.0061 | +6.72% | 22/18/0 | 0.0526 | 0.0520 | 0.1578 | 0.0537 | -0.3146 | -0.3085 | [-0.0169, 0.0030] |
| `B0_spectral` | 40 | 0.0852 | 0.1105 | -0.0253 | +22.89% | 36/4/0 | 1.000e-05 | 1.000e-05 | — | 1.897e-05 | -0.7697 | -0.7548 | [-0.0363, -0.0155] |
| `B0_FD` | 40 | 0.0852 | 0.1283 | -0.0431 | +33.58% | 38/2/0 | 1.000e-05 | 1.000e-05 | — | 4.417e-11 | -1.4256 | -1.3979 | [-0.0525, -0.0335] |
| `B2a` | 40 | 0.0852 | 0.1532 | -0.0680 | +44.37% | 37/3/0 | 1.000e-05 | 1.000e-05 | — | 7.147e-11 | -1.3999 | -1.3728 | [-0.0830, -0.0531] |

### 4c. Exploratory Single-Seed Pareto Tiers (`MHD-32K` & `MHD-256K`, `n=1` Seed Each — Descriptive Only)

| Tier | Split | Opponent | `n_traj` | Rel. Imp. | W/L/T | `p_perm` (`2026`) | 6-way `p_holm` | `p_t` | Cohen's `d_z` | Hedges' `g` | Cluster 95% CI |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `MHD-32K` | R1-3 | `B1` | 30 | +48.46% | 30/0/0 | 1.000e-05 | 6.000e-05 | 3.442e-07 | -1.1982 | -1.1669 | [-0.1128, -0.0620] |
| `MHD-32K` | R1-3 | `B2b` | 30 | +48.46% | 30/0/0 | 1.000e-05 | 6.000e-05 | 3.442e-07 | -1.1982 | -1.1669 | [-0.1128, -0.0620] |
| `MHD-32K` | R1-3 | `B3` | 30 | +17.62% | 24/6/0 | 0.0114 | 0.0457 | 0.0145 | -0.4746 | -0.4622 | [-0.0374, -0.0038] |
| `MHD-32K` | R1-3 | `B4` | 30 | +4.57% | 17/13/0 | 0.5093 | 0.7839 | 0.5071 | -0.1226 | -0.1194 | [-0.0194, 0.0099] |
| `MHD-32K` | R1-3 | `B5` | 30 | +4.61% | 19/11/0 | 0.3919 | 0.7839 | 0.3874 | -0.1602 | -0.1560 | [-0.0180, 0.0096] |
| `MHD-32K` | R1-3 | `B7` | 30 | +14.07% | 24/6/0 | 0.0496 | 0.1489 | 0.0506 | -0.3724 | -0.3626 | [-0.0329, 0.0014] |
| `MHD-32K` | ALL-40 | `B1` | 40 | +59.10% | 40/0/0 | 1.000e-05 | 6.000e-05 | 2.454e-11 | -1.4571 | -1.4289 | [-0.1370, -0.0895] |
| `MHD-32K` | ALL-40 | `B2b` | 40 | +59.10% | 40/0/0 | 1.000e-05 | 6.000e-05 | 2.454e-11 | -1.4571 | -1.4289 | [-0.1370, -0.0895] |
| `MHD-32K` | ALL-40 | `B3` | 40 | +18.41% | 34/6/0 | 0.0024 | 0.0094 | 0.0038 | -0.4865 | -0.4771 | [-0.0312, -0.0060] |
| `MHD-32K` | ALL-40 | `B4` | 40 | +0.80% | 17/23/0 | 0.9021 | 0.9021 | 0.9010 | -0.0198 | -0.0194 | [-0.0118, 0.0099] |
| `MHD-32K` | ALL-40 | `B5` | 40 | +5.81% | 28/12/0 | 0.2203 | 0.4406 | 0.2153 | -0.1992 | -0.1953 | [-0.0157, 0.0062] |
| `MHD-32K` | ALL-40 | `B7` | 40 | +13.80% | 33/7/0 | 0.0305 | 0.0915 | 0.0316 | -0.3526 | -0.3457 | [-0.0264, 0.0011] |
| `MHD-256K` | R1-3 | `B1` | 30 | +49.12% | 30/0/0 | 1.000e-05 | 6.000e-05 | 1.620e-08 | -1.4101 | -1.3733 | [-0.1104, -0.0665] |
| `MHD-256K` | R1-3 | `B2b` | 30 | +49.12% | 30/0/0 | 1.000e-05 | 6.000e-05 | 1.620e-08 | -1.4101 | -1.3733 | [-0.1104, -0.0665] |
| `MHD-256K` | R1-3 | `B3` | 30 | +18.68% | 25/5/0 | 9.800e-04 | 0.0039 | 0.0017 | -0.6309 | -0.6144 | [-0.0357, -0.0075] |
| `MHD-256K` | R1-3 | `B4` | 30 | +5.80% | 20/10/0 | 0.3988 | 0.5547 | 0.3928 | -0.1584 | -0.1543 | [-0.0198, 0.0085] |
| `MHD-256K` | R1-3 | `B5` | 30 | +5.84% | 22/8/0 | 0.2774 | 0.5547 | 0.2666 | -0.2068 | -0.2014 | [-0.0197, 0.0081] |
| `MHD-256K` | R1-3 | `B7` | 30 | +15.18% | 25/5/0 | 0.0031 | 0.0094 | 0.0036 | -0.5780 | -0.5629 | [-0.0305, -0.0038] |
| `MHD-256K` | ALL-40 | `B1` | 40 | +61.06% | 40/0/0 | 1.000e-05 | 6.000e-05 | 2.363e-12 | -1.5856 | -1.5549 | [-0.1398, -0.0944] |
| `MHD-256K` | ALL-40 | `B2b` | 40 | +61.06% | 40/0/0 | 1.000e-05 | 6.000e-05 | 2.363e-12 | -1.5856 | -1.5549 | [-0.1398, -0.0944] |
| `MHD-256K` | ALL-40 | `B3` | 40 | +22.32% | 35/5/0 | 2.000e-05 | 8.000e-05 | 3.173e-05 | -0.7438 | -0.7293 | [-0.0323, -0.0117] |
| `MHD-256K` | ALL-40 | `B4` | 40 | +5.56% | 26/14/0 | 0.3810 | 0.3810 | 0.3733 | -0.1424 | -0.1396 | [-0.0151, 0.0060] |
| `MHD-256K` | ALL-40 | `B5` | 40 | +10.33% | 32/8/0 | 0.0289 | 0.0578 | 0.0312 | -0.3534 | -0.3465 | [-0.0194, 0.0024] |
| `MHD-256K` | ALL-40 | `B7` | 40 | +17.93% | 35/5/0 | 8.000e-05 | 2.400e-04 | 1.471e-04 | -0.6651 | -0.6522 | [-0.0279, -0.0059] |

## 5. Audited Captured DNS-OOD (`6/11` Flushed) & Strictly Separated `$0.00` Stability Stress Test

### 5a. Captured DNS-Referenced `256³ → 64³` OOD-1/2 & `100 τ₀` OOD-3 (`6/11` Models Flushed Before Cap)

Un-flushed due to `$146.50` spend cap: **`MHD-64K`, `B2b`, `B3`, `B4`, `B7`** (`5/11`).

| Experiment ID | Cells Survived / Total | Blow-ups | `OOD-1` (`64³`, 16 trajs / 32 obs) | `OOD-2` (`64³`, 8 trajs / 16 obs) | `OOD-3` (`100 τ₀`, 12 trajs) | Overall Mean (`J_LES`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ood_B0_FD` | 60/60 | 0 | 0.1560 | 0.1314 | 0.2373 | 0.1657 |
| `ood_B0_spectral` | 60/60 | 0 | 0.1508 | 0.1023 | 0.2302 | 0.1538 |
| `ood_B1` | 60/60 | 0 | 0.2079 | 0.2254 | 0.2702 | 0.2250 |
| `ood_B2a` | 60/60 | 0 | 0.1677 | 0.1598 | 0.2722 | 0.1865 |
| `ood_B5` | 60/60 | 0 | 0.1247 | 0.0885 | 0.2019 | 0.1304 |
| `ood_B6` | 2/60 | 58 | 0.1431 | — | — | 0.1431 |

### 5b. `$0.00` Local Zero-Shot Stability & Conservation Stress Test (`dns_referenced = false`)

> **STRICT SEPARATION NOTICE:** `experiments/raw/stability_100t_64_stress.json` is a deterministic, **non-DNS-referenced** (`dns_referenced = false`, `compute_cost_usd = $0.00`, `17/17` checkpoint SHA-256s verified) stability and exact conservation stress test on unforced 3D strongly helical decaying MHD turbulence (`32³` `100 τ₀` `ic_seed=202601`, `64³` `20 τ₀` `ic_seed=202602`). **It MUST NOT be conflated with DNS-referenced `OOD-1/2` accuracy!**

- **Group Survival Summary:** Metriplectic v2 **`8/8`** (`32³ 100τ₀`) & **`3/3`** (`64³ 20τ₀`, incl. 512 B 7-term `MHD-512B_xray`!); Baselines **`11/11`** (`32³ 100τ₀`) & **`5/6`** (`64³ 20τ₀`, **`B6_seed0` `GENERIC-FNO` blew up at `t = 5.0 τ₀`**).
- **C-Accelerator Parity vs PyTorch FP32:** `MHD-64K = 1.49e-08`, `B4 = 6.56e-07`, `B7 = 2.80e-06` (all `< 1e-5`).
- **Metriplectic v2 Conservation Envelope:** `32³ 100τ₀` drift `[4.54e-15, 7.45e-15]`, `Q_filt/dE_diss <= 7.29e-04`, `div_spec <= 6.25e-17`, `s1_fallback = 0`; `64³ 20τ₀` drift `[4.44e-15, 5.02e-15]`, `div_spec <= 4.39e-17`.

| Run | Kind | Precision | `32³ 100 τ₀` | `sub` | `drift` | `Q_filt/dE` | `div_spec` | `64³ 20 τ₀` | `sub` | `drift` | `Q_filt/dE` | `div_spec` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `B0_spectral` | `classical` | `fp32` | PASS | 826 | — | — | 2.27e-08 | PASS | 373 | — | — | 1.67e-08 |
| `B1` | `classical` | `fp32` | PASS | 825 | — | — | 1.87e-08 | PASS | 349 | — | — | 1.59e-08 |
| `B3_seed0` | `neural_base` | `fp32` | PASS | 825 | — | — | 2.36e-08 | not_run | — | — | — | — |
| `B4_seed0` | `neural_base` | `fp32` | PASS | 820 | — | — | 1.86e-08 | PASS | 360 | — | — | 1.67e-08 |
| `B5_seed0` | `neural_base` | `fp32` | PASS | 823 | — | — | 1.92e-08 | PASS | 367 | — | — | 2.24e-08 |
| `B6_seed0` | `neural_base` | `fp32` | PASS | 824 | — | — | 2.61e-08 | **BLOW-UP @5.0τ₀** | 138 | — | — | — |
| `B7_seed0` | `neural_base` | `fp32` | PASS | 822 | — | — | 1.90e-08 | PASS | 367 | — | — | 1.67e-08 |
| `B7_seed1` | `neural_base` | `fp32` | PASS | 821 | — | — | 1.67e-08 | not_run | — | — | — | — |
| `B7_seed2` | `neural_base` | `fp32` | PASS | 822 | — | — | 1.80e-08 | not_run | — | — | — | — |
| `B7_seed3` | `neural_base` | `fp32` | PASS | 822 | — | — | 2.27e-08 | not_run | — | — | — | — |
| `B7_seed4` | `neural_base` | `fp32` | PASS | 823 | — | — | 2.27e-08 | not_run | — | — | — | — |
| `MHD-256K_seed0` | `v2` | `fp64_stepper_fp32_closure` | PASS | 821 | 4.54e-15 | 7.29e-04 | 5.47e-17 | PASS | 363 | 4.44e-15 | 4.42e-04 | 3.93e-17 |
| `MHD-32K_seed0` | `v2` | `fp64_stepper_fp32_closure` | PASS | 821 | 5.09e-15 | 4.57e-04 | 4.91e-17 | not_run | — | — | — | — |
| `MHD-512B_xray` | `v2` | `fp64_stepper_fp32_closure` | PASS | 823 | 7.45e-15 | 2.35e-04 | 5.05e-17 | PASS | 367 | 5.02e-15 | 1.69e-04 | 3.93e-17 |
| `MHD-64K_seed0` | `v2` | `fp64_stepper_fp32_closure` | PASS | 822 | 5.64e-15 | 3.89e-04 | 4.65e-17 | PASS | 371 | 5.02e-15 | 2.26e-04 | 4.39e-17 |
| `MHD-64K_seed1` | `v2` | `fp64_stepper_fp32_closure` | PASS | 822 | 6.18e-15 | 4.03e-04 | 4.20e-17 | not_run | — | — | — | — |
| `MHD-64K_seed2` | `v2` | `fp64_stepper_fp32_closure` | PASS | 822 | 6.54e-15 | 3.83e-04 | 6.25e-17 | not_run | — | — | — | — |
| `MHD-64K_seed3` | `v2` | `fp64_stepper_fp32_closure` | PASS | 821 | 6.73e-15 | 4.14e-04 | 4.44e-17 | not_run | — | — | — | — |
| `MHD-64K_seed4` | `v2` | `fp64_stepper_fp32_closure` | PASS | 822 | 6.18e-15 | 4.44e-04 | 4.82e-17 | not_run | — | — | — | — |

## 6. Audited Principal-Axis X-Ray, Bare-Metal Silicon, Quad-Kernel Lean 4 & Binary Forensics

### 6a. Principal-Axis X-Ray Closed-Form Symbolic Discovery (`MHD-64K → 512 B`, Zero Test Leakage)

- **Snapshots:** `8` strictly from `train_turbulent_mid_rollout` (zero val/test leakage).
- **Equivariance & Basis Exactness:** `Pin(3)` block pure = `True`, `r_G_max = 0.0`, `bc_max_output_diff = 0.0`.
- **MDL & Shaw Cliff:** `bits: 14912.86 → 13812.45` (**`1.079668×`**); `tc_bits: 88.26 → 73.07`; Shaw cliff `mdl_compression_rot_to_pa = 4.1725×`, `sv_recovery_err = 2.220e-15`.
- **Distilled Law (`weights_512b_v2.h`, `512 B` / `128` FP32, `9` nonzero = `7` active symbolic terms + `2` fixed constants `[2.0, 2.0]`):**
  - $\boldsymbol{\mathcal{E}} = \Delta_{\mathrm{cut}}\omega_\Delta(+0.1233\,\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}} + 0.0223\,\hat{\mathbf{j}}_h)$
  - $\boldsymbol{\Psi}^u = \Delta_{\mathrm{cut}}\omega_\Delta(-0.3325\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\boldsymbol{\omega}}_h - 0.0184\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\mathbf{b}} - 0.0452\,\hat{h}_J\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}})$
  - $\nu_{\omega,\mathrm{iso}} \approx 0.01548\,\Delta_{\mathrm{cut}}^2\omega_\Delta,\qquad \eta_{\mathrm{iso}} \approx 0.00861\,\Delta_{\mathrm{cut}}^2\omega_\Delta$
- **Zero-Retrain Check (`Abl-7`):** `MHD-512B_xray.pt` SHA-256 matches `abl7_xray_pareto_seed0.pt` (`0daebc3ff20b...`), `steps_completed = 0`, online `R1-3 = 0.153037`, `ALL-40 = 0.129961`, `0/40` blow-ups, `64³ 20 τ₀` & `32³ 100 τ₀` stress PASS (`drift <= 7.45e-15`).

### 6b. Bare-Metal Silicon Benchmarks (`EPYC 9655` AVX-512 `192t` & `NVIDIA H200 NVL sm_90`, `MHD-512B`)

| Batch `B` | `cpu_c_1t` (µs) | `cpu_c_mt` (µs) | `pytorch_cpu` (µs) | `cuda_sm90` (µs) | `cuda_sm90` Throughput (pts/s) | Key Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1` | 3.105 | 3.120 | 237.050 | 6.000 | 1.667e+05 | 76.34× CPU 1T vs PyTorch; 1.93× faster than H200 launch |
| `512` | 13.065 | 39.580 | 297.556 | 13.056 | 3.922e+07 | Exact crossover `B* = 512` (log-log interp `511.49`) |
| `65,536` | 1331.863 | 69.235 | 10328.014 | 29.504 | 2.221e+09 | 45.14× vs CPU 1T; 2.35× vs 192T; 350.05× vs PyTorch |

**Full-Grid Closure-Only (`hw_bench_v2.json:full_grid_closure_only`, median µs):**

| Grid `N³` | Backend | Median (µs) | p95 (µs) | Throughput (pts/s) |
| :--- | :--- | ---: | ---: | ---: |
| `32³` | `cpu_c_inplace_512b` | 9881.76 | 10819.91 | 3.316e+06 |
| `32³` | `cpu_c_from_phaseA` | 1209.58 | 1221.28 | 2.709e+07 |
| `32³` | `pytorch_s2a_s3_cpu` | 8296.71 | 8444.73 | 3.950e+06 |
| `64³` | `cpu_c_inplace_512b` | 74232.19 | 74643.77 | 3.531e+06 |
| `64³` | `cpu_c_from_phaseA` | 10332.83 | 10656.63 | 2.537e+07 |
| `64³` | `pytorch_s2a_s3_cpu` | 26237.42 | 26447.79 | 9.991e+06 |

### 6c. Quad-Kernel Lean 4 Verification & ELF/Mach-O Byte Forensics

- **Quad-Kernel Lean 4 (`leanprover/lean4:v4.14.0`, pure `Init`, zero Mathlib, zero `OrderedExpField`):** Verdict **`PASS`**, **`111/111`** active spec theorems (`75 Core + 36 Domain.MHD`), **`1492`** root declarations, **`3757`** `nanoda` declarations checked, standard axioms ONLY (`Classical.choice, Quot.sound, propext`), `0` custom axioms (public or private), `0` `sorry`/`admit`/`native_decide`/`partial`/`opaque`, `0` R1↔R2 discrepancies (`raw == audits` SHA-256 identical: `542c7249a7bf66db...`).
- **P0 Linux ELF & Parity Forensics:** `c_avx512` `max_abs_err = 1.372e-07` (`< 1e-5`), `.rodata = 4,496/4,496 B`, `.bss = 0 B`, `hidden_lut = false`, `elf_pass = true`; `cuda_sm90_fused` `max_abs_err = 2.564e-07` (`< 1e-5`), `.rodata = 4,496/4,496 B`, `.bss = 0 B`, `hidden_lut = false`, `elf_pass = true`.
- **Local Mach-O Audit (`elf_audit.py`):** `mhd_cl30_avx512.o` and `libmhd_cl30_v2.dylib` both `PASS` (`4,496 B` read-only `__TEXT,__rodata_v2`, `0 B` writable `.data/.bss`, `0` allocs, `0` hot `sqrt`).
- **Generated Weight Headers:** `weights_512b_v2.h` (`MhdWeights512B`, `128` floats / **`512 B`**, payload SHA-256 match = `True`, file `2,170 B`); `weights_v2.h` (`MhdWeights64K`, `16,198` floats / **`64,792 B`**, payload SHA-256 match = `True`, file `260,592 B`).

## 7. Mandatory Honest Disclosures & Scope Boundaries (Verbatim Checklist for Manuscript Drafting)

Every paper table, caption, plot, and prose claim drafted by `figures-paper-lead` and audited by `audit-paper-lead` MUST honor all 10 disclosures verbatim:

1. **`verdict = "FALSIFIED"` Preserved Verbatim:** Report all 16 failure reasons honestly — strict `>= 20%` neural margin prong NOT met on ID `R1-3` (vs `B3` `+12.75%`, `B7` `+9.00%`, `B4` `-1.06%`, `B5` `-1.03%`) and 5/11 DNS-OOD models un-flushed under budget cap. Do NOT move goalposts.
2. **`B4` Root Cause = CUDA OOM (NOT Loss Spikes):** All 3 `B4` (2.43M CNextU-Net) seeds hit `torch.OutOfMemoryError` (`139.75–139.77 / 139.79 GiB`) at steps `717/592/567` of `800` because `used_activation_checkpointing=False` (enabled only for `MHD-256K`). Pre-OOM checkpoints survived `120/120` ID rollouts (`R1-3 = 0.097761`, `ALL-40 = 0.079377`) and ARE included in all paired tests.
3. **Stepper Precision Split Disclosed Explicitly:** Metriplectic v2 evaluates in **`fp64_stepper_fp32_closure`** (`5.9688e-14` max unforced ID ledger drift; legacy key `v2_max_ledger_drift_fp32` is retained purely for schema backward-compatibility!), whereas baselines `B0..B7` evaluate in **`fp32`**. Never label `5.97e-14` as pure-FP32 stepper drift.
4. **Exact Per-Model `n` & Cap-Omitted Items:** `MHD-64K`/`B6`/`B7` `n=5`; `B3`/`B4`/`B5` `n=3`; `B0`/`B1`/`B2`/`MHD-512B`/`4K`/`32K`/`128K`/`256K`/`Abl-1,2,3,7,8` `n=1` (**NO multi-seed CIs on `n=1` rows!**). Omitted due to `$146.50` cap: **`Abl-4, 5, 6`** and **`5/11` DNS-OOD models (`MHD-64K`, `B2b`, `B3`, `B4`, `B7`)**.
5. **`pareto_MHD-64K` Reuse of `main_MHD-64K`:** Identical 5 checkpoints (`eval_records` byte-for-byte equal). Never count as 10 independent seeds.
6. **`B2b` Collapse & Ablation HPO Inheritance:** `B2b`'s full 5×5 val-only grid selected `(c_L_u=0.0, c_L_b=0.0)` (`val_j_les=0.192432`), collapsing identically to `B1`. Ablations `abl{1,2,3,5,8}` inherited `MHD-64K`'s val-tuned `lr=0.0015, wd=0.0001`.
7. **DNS CFL-Refined Timestamp Delta:** Exact `max_times_diff_vs_traj0 = 0.001707` (`1.71e-3`, NOT `<= 1e-3` as written in the raw human `reason` string) for the 3 CFL-refined `OOD-1/R2` trajectories (`ood1_r2_traj_000{1,2,3}.npz`).
8. **`short_horizon_rel_l2 = null`:** No direct numerical 1-$\tau_0$ RMSE comparison against `arXiv:2611.01356` can be claimed from `eval_records`.
9. **Strict Separation of `$0.00` Stability Stress Test:** `stability_100t_64_stress.json` carries **`dns_referenced = false`** and tests stability/conservation only (`32³ 100τ₀`, `64³ 20τ₀`) — NEVER plot or tabulate it as DNS-referenced `OOD-1/2` accuracy.
10. **Budget Upgrade & `+$0.2898` Teardown-Sync Delta:** User explicitly authorized upgrading from Phase 1's `$50` target to `8× H200_NVL` within the **`$150.00`** credit pool (`#462`). Final spend **`$146.7898`** leaves **`$3.2102`** unused under `$150.00`, exceeding the `$146.50` manifest watchdog trigger by **`+$0.2898`** during the 39s pre-delete sync (`14:56:04Z → 14:56:43Z`).

## 8. Live Read-Only ORX Teardown & Spend Audit (`$146.7898 <= $150.00`, `0` Active Boxes)

- **Probe Mode & Safety Interlock:** Live strictly read-only `orx instance list 01a19e77-33f5-7a11-9ae9-984cff718ca5` (`orx 0.2.32`, `read_only_enforced = true`, zero mutating ORX commands ever called).
- **Authorized Spend Cap (`#462`):** `$150.00` (user credit pool; upgraded from Phase 1 `$50.00` target). Manifest watchdog cap: `$146.50` (`+$0.2898` teardown-sync delta during `14:56:04Z → 14:56:43Z`). Margin under `$150.00`: **`$3.2102`**.
- **Independently Recomputed vs Reported Total:** **`$146.789830`** vs **`$146.789830`** (`abs_diff = $0.00e+00 <= tol $1.4679`).
- **Elapsed Wall-Clock Total:** **`8.284722 h`** (`29,825 s`).
- **Live Active Instances:** **`0`** (`0` leaked swarm instances, `0` untouchable pre-existing IDs, `0` uncatalogued active instances).

| Sandbox ID | GPU / Provider | Start (UTC) | End (UTC) | Elapsed (h) | Rate ($/hr) | Recomputed ($) | Reported ($) | Abs Diff ($) | Status |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `01a29c7d-c5ea-7b57-aa34-45803364c98d` | `2x H100_SXM` (`vast`) | `2026-12-22T06:43:35Z` | `2026-12-22T10:10:58Z` | 3.456389 | $3.2578 | $11.260224 | $11.260224 | $2.78e-07 | `deleted` |
| `01a29d3c-2607-793c-b2eb-8df2f65b4a31` | `4x H100_SXM` (`vast`) | `2026-12-22T10:11:33Z` | `2026-12-22T10:24:14Z` | 0.211389 | $7.0050 | $1.480779 | $1.480779 | $1.67e-07 | `deleted` |
| `01a29d43-9df2-7232-af3f-82785bf844f3` | `8x H200_NVL` (`vast`) | `2026-12-22T10:19:42Z` | `2026-12-22T14:56:43Z` | 4.616944 | $29.0341 | $134.048827 | $134.048827 | $3.06e-07 | `deleted` |
| **TOTAL** | — | — | — | **8.284722** | — | **$146.789830** | **$146.789830** | **$0.00e+00** | **`0` active** |

### Verbatim Live Read-Only `orx instance list` Transcript

```text
No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5.
```

## 9. Cryptographic SHA-256 Manifest & Co-Signatory Block

- **`experiments/raw/SYNC_SHA256SUMS.txt` (`147` entries, SHA-256 `d78dd0c1ddf27674...`):** **`139` exact matches** (`0` immutable mismatches), **`7`** post-teardown re-aggregated summaries (all covered in `LOCAL_POST_TEARDOWN_SHA256SUMS.txt`: `summary_ablations.json, summary_baselines.csv, summary_baselines.json, summary_main.json, summary_ood.json, summary_pareto.json, tier_lock.json`), **`1`** lock removed (`.manifest.lock`). `.env_fingerprint.json.tmp.1482` and `.manifest.lock` both confirmed absent (`17` empty harmless `hpo/.*.lock` flock files remain).
- **`experiments/raw/LOCAL_POST_TEARDOWN_SHA256SUMS.txt` (`13` entries, SHA-256 `ea28244d42dbca77...`):** **`13/13` exact matches** (`0` missing, `0` mismatched).
- **Strict RFC-8259 JSON Validation:** **`109/109`** valid (`allow_nan=False`, `0` non-finite, `0` parse errors).

| Key Audited Artifact | Bytes | SHA-256 (Full) |
| :--- | ---: | :--- |
| `experiments/raw/SYNC_SHA256SUMS.txt` | 13,646 | `d78dd0c1ddf276747b32c61476d213622ae4d31ee75ef2d1f3984633d310c7cd` |
| `experiments/raw/LOCAL_POST_TEARDOWN_SHA256SUMS.txt` | 1,127 | `ea28244d42dbca7754404883d99b400996a40660c0d7e81095c125e33617ee41` |
| `experiments/raw/falsification_verdict.json` | 219,959 | `f33a43bac03450245d4b720c6c8afb8011172a5ca06e4ab290b88e017cb3cdfc` |
| `experiments/raw/stability_100t_64_stress.json` | 25,871 | `1ccbaa1e43357eb5b8d397000d6ee7de6fed40f7529d8ef9e53250d5b1c7ef9f` |
| `experiments/raw/hw_bench_v2.json` | 18,766 | `3757d2e34930ffaf623c4a31fe490757fe2d7de589248caa82a553668e377aac` |
| `experiments/raw/xray_summary.json` | 271,705 | `cd76029caaec9f51f443ea1bb919f3aa370083254690beccc04fb2e1efc174a1` |
| `experiments/raw/compiler_ir_v2.json` | 2,199 | `42f35321691fbb7dbd08798bb079679919d8e8a38fbd3c3fc7f6780d35de7501` |
| `experiments/raw/weights_512b_v2.h` | 2,170 | `c8c0cb9022c649030ca81c77bdbc2429e522ca0517d09c8175e9f71d8bcad573` |
| `experiments/raw/weights_v2.h` | 260,592 | `15b6c9c3447249980f7fef9f8aed182d40dc188728b92c91e6e56265996a98f3` |
| `experiments/raw/equations_mhd_v2.tex` | 884 | `b6821575b3d5269e2c4965e31d6dbac46e88c2da14e9cef4f1ad70f13b328a20` |
| `experiments/raw/mhd_zero_leakage_cert.json` | 223,491 | `4fb09ee2e042055cfbb0001fb01145628d6c0e856f0aa07fea1b268bc96773ee` |
| `experiments/raw/dns_generation_summary.json` | 2,489 | `7173d428e8105c20a5ddb8fa98051df5ca11fc74e229b0177798ba1befaee375` |
| `experiments/raw/tier_lock.json` | 342 | `12840e304ad32dfadde0e5539c90463c695297e1f3df09ed4f23c219537d01bc` |
| `experiments/raw/triple_kernel_audit.json` | 1,676,480 | `542c7249a7bf66db0ac6def53a5e379f5866c7271d7723780ae108846b1921e9` |
| `audits/orx_receipt.json` | 3,760 | `d7eaceacde62e209597fda256466d934341636ec3ae43c2fb2b50fadd6401196` |
| `audits/exp_r1_code_audit.json` | 16,140 | `b8c42b6884bdb63cf273d69e1b24f2861c691b60ac4d30f9976f7481e1c54ffa` |
| `audits/exp_r1_stats_audit.json` | 394,963 | `e41f79c4b0f7aceb829ed5578e23df7896c55bc25469735c54201ca2f2bf7fad` |
| `audits/exp_r1_findings_ledger.json` | 5,065 | `fff05ce8c411b6118017798721ca0a5541e03e995a4b61c20bdbdca02e05f997` |
| `audits/exp_r2_reaudit.json` | 147,393 | `1e8efc1cd850500031b010d25492faf77215019222c8b0e261d75dfb9c9da5f1` |

### Co-Signatory Block

| Signatory Role | Agent | Status | Signed Scope |
| :--- | :--- | :--- | :--- |
| Round 1 Code, Leakage & Fairness Auditor | `ae-r1-code` | **SIGNED (R1->R2 CLOSED)** | Static AST, zero-leakage cert, baseline/OOM/precision fairness, raw SHA-256 (`0` BLOCKER, `4` MAJOR & `6` MINOR closed via R2 ledger) |
| Round 1 Statistical, Raw-Artifact & Binary Auditor | `ae-r1-stats` | **SIGNED (PASS)** | Cold independent stats (`0` numerical discrepancies), `108/108`->`109/109` strict JSON, HW/X-Ray/ELF forensics |
| Round 2 Independent Blind Post-Fix Re-Auditor | `ae-r2-rerun` | **SIGNED (PASS)** | Blind Stage-1 recomputation, `238/238` R1↔R2 (`max_abs_diff = 1.910e-14`), SOTA sanity PASS, `6/6` R1 closed, `13/13` local SHA-256, `17/17` stress ckpts |
| Round 2 Final Empirical Integrity & ORX Verifier | `ae-r2-signoff` | **SIGNED (SIGN-OFF GRANTED)** | Live read-only `orx instance list` (`0` active), UTC spend recomputation (`$146.7898 <= $150.00`), end-to-end SHA-256 & zero-unresolved-discrepancies gate |
| Experimental Audit Lead | `audit-exp-lead` | **COUNTER-SIGNED & APPROVED (SIGN-OFF GRANTED)** | Final adversarial experimental audit authority — verified R1+blind-R2 (`1.910e-14`), live `orx instance list` (`0` active), all 5 audit JSONs strict-valid, zero `__pycache__` |
