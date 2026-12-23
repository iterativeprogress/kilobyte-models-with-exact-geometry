# Round 2 Independent Blind Post-Fix Re-Audit Report

- **Generated (UTC):** `2026-12-22T16:34:57.618736+00:00`
- **Auditor:** `ae-r2-rerun` (independent from-scratch implementation via `r2_independent_reaudit.py`)
- **Verdict:** **`PASS`**
- **Strict Two-Stage Blindness:** Stage 1 completed & saved before reading any `exp_r1_*` file.

## 1. Raw Artifact & Integrity Verification

- **Strict RFC-8259 JSON (`allow_nan=False`):** `109/109` valid, **`0` non-finite**, **`0` parse errors**.
- **`SYNC_SHA256SUMS.txt` (`147` entries):** **`135` immutable H200 files matched byte-for-byte** (`0` mismatches!), `4` summary CSVs matched, `7` post-teardown re-aggregated summaries changed (`summary_ablations.json, summary_baselines.csv, summary_baselines.json, summary_main.json, summary_ood.json, summary_pareto.json, tier_lock.json`), `1` lock file removed (`manifest.lock`).
- **Stray cleanup (`R1-MIN-01`):** `.env_fingerprint.json.tmp.1482` removed = `True`, `.manifest.lock` removed = `True` (17 empty `hpo/.*.lock` flock files remain harmlessly).
- **Late-arriving artifacts:** `stability_100t_64_stress.json` present = **`True`** (`allow_nan=False`, verified!); `LOCAL_POST_TEARDOWN_SHA256SUMS.txt` present = **`True`** (**`13/13`** SHA-256 exact matches!).
- **Zero-Leakage & Split Check:** `mhd_zero_leakage_cert.json` = `PASS`; all `8/8` X-Ray snapshots verified inside `train` split; `B2b` 25/25 val-only grid trials chose `(c_L_u=0.0, c_L_b=0.0)` (exact match to `B1`, `max_abs_diff = 0.0`); `pareto_MHD-64K` matches `main_MHD-64K` (`max_abs_diff = 0.0`).
- **Triple/Quad-Kernel Lean 4:** `triple_kernel_audit.json` = **`PASS`**, `111/111` active spec theorems matched, `4/4` kernels PASS.
- **Falsification Honesty:** `verdict = "FALSIFIED"` (`16` failure reasons preserved verbatim).

## 2. Independent Blind Recomputation Summary (ID `R1-3` & `ALL-40`)

| Model | `n` | Div | Blow-ups | Precision | `R1-3` Mean `± SD (ddof=1)` | 95% Student-t CI | `ALL-40` Mean | Max Unforced Drift | Max `Q_filt/dE` |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| `main_MHD-64K` | 5 | 0 | 0/200 | `fp64_stepper_fp32_closure` | 0.098802 ± 0.001664 | [0.09674, 0.10087] | 0.085205 | 5.97e-14 | 3.70e-04 |
| `pareto_MHD-512B` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.123265 | — | 0.104259 | 4.93e-14 | 9.29e-04 |
| `pareto_MHD-4K` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.108393 | — | 0.094027 | 5.05e-14 | 2.54e-04 |
| `pareto_MHD-32K` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.093293 | — | 0.078740 | 5.15e-14 | 4.58e-04 |
| `pareto_MHD-128K` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.107348 | — | 0.095254 | 5.80e-14 | 2.55e-04 |
| `pareto_MHD-256K` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.092090 | — | 0.074966 | 5.90e-14 | 6.16e-04 |
| `baselines_B0_spectral` | 1 | 0 | 0/40 | `fp32` | 0.125173 | — | 0.110499 | — | 0.00e+00 |
| `baselines_B0_FD` | 1 | 0 | 0/40 | `fp32` | 0.137322 | — | 0.128279 | — | 0.00e+00 |
| `baselines_B1` | 1 | 0 | 0/40 | `fp32` | 0.181011 | — | 0.192505 | — | 0.00e+00 |
| `baselines_B2a` | 1 | 0 | 0/40 | `fp32` | 0.169443 | — | 0.153162 | — | 0.00e+00 |
| `baselines_B2b` | 1 | 0 | 0/40 | `fp32` | 0.181011 | — | 0.192505 | — | 0.00e+00 |
| `baselines_B3` | 3 | 0 | 0/120 | `fp32` | 0.113242 ± 0.006053 | [0.09821, 0.12828] | 0.096509 | — | 0.00e+00 |
| `baselines_B4` | 3 | 3 | 0/120 | `fp32` | 0.097761 ± 0.005992 | [0.08288, 0.11264] | 0.079377 | — | 0.00e+00 |
| `baselines_B5` | 3 | 0 | 0/120 | `fp32` | 0.097799 ± 0.010066 | [0.07279, 0.12280] | 0.083601 | — | 0.00e+00 |
| `baselines_B6` | 5 | 5 | 165/200 | `fp32` | 0.036098 ± 0.003576 | [0.03166, 0.04054] | 0.049861 | — | 0.00e+00 |
| `baselines_B7` | 5 | 0 | 0/200 | `fp32` | 0.108567 ± 0.010333 | [0.09574, 0.12140] | 0.091341 | — | 0.00e+00 |
| `ablations_abl1_layernorm` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.098207 | — | 0.083032 | 5.89e-14 | 4.55e-04 |
| `ablations_abl2_M_only` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.106330 | — | 0.088434 | 2.15e-14 | 5.90e-04 |
| `ablations_abl3_L_only` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.108368 | — | 0.101387 | 5.66e-14 | 0.00e+00 |
| `ablations_abl7_xray_pareto` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.153037 | — | 0.129961 | 5.52e-14 | 2.44e-04 |
| `ablations_abl8_no_germano` | 1 | 0 | 0/40 | `fp64_stepper_fp32_closure` | 0.094920 | — | 0.079053 | 5.67e-14 | 3.87e-04 |

> **Note on `B4` (`n=3`):** All 3 seeds hit `torch.OutOfMemoryError` (`139.75–139.77 / 139.79 GiB`) at steps `717/592/567` of `800` (`used_activation_checkpointing=False`); pre-OOM checkpoints survived **`120/120`** ID rollouts (`0` blow-ups) and are included above.
> **Note on `B6` (`n=5`):** All 5/5 seeds hit non-finite loss divergence during training (`165/200` ID blow-ups, `58/60` OOD blow-ups); `R1-3` / `ALL-40` figures above reflect only the `2–9` surviving trajectories per seed (R1 reports `n=0` fully surviving eval seeds).

### Two-Level Paired Comparisons (`main_MHD-64K` vs Baselines, ID `R1-3`)

| Opponent | `n_traj` | Rel. Imp. | `p_perm` (R2 50k) | `p_holm7` (R2) | `p_paired_t` | Cohen's `d_z` | Cluster Boot 95% CI (R2) |
|---|---:|---:|---:|---:|---:|---:|---|
| `baselines_B1` | 30 | +45.42% | 2e-05 | 0.00014 | 4.965e-07 | -1.1735 | [-0.10660, -0.05736] |
| `baselines_B2b` | 30 | +45.42% | 2e-05 | 0.00014 | 4.965e-07 | -1.1735 | [-0.10660, -0.05736] |
| `baselines_B3` | 30 | +12.75% | 0.00556 | 0.0278 | 0.009965 | -0.5035 | [-0.02524, -0.00513] |
| `baselines_B4` | 30 | -1.06% | 0.8294 | 1 | 0.8273 | +0.0402 | [-0.00875, 0.00975] |
| `baselines_B5` | 30 | -1.03% | 0.7907 | 1 | 0.7902 | +0.0490 | [-0.00647, 0.00797] |
| `baselines_B6` | 4 | +8.15% | 0.125 | 0.375 | 0.02168 | -2.2031 | [-0.00421, -0.00205] |
| `baselines_B7` | 30 | +9.00% | 0.01738 | 0.06952 | 0.01784 | -0.4585 | [-0.01742, -0.00253] |
| `baselines_B0_spectral` | 30 | +21.07% | 0.00022 | — | 0.0006742 | -0.6950 | [-0.04044, -0.01356] |
| `baselines_B0_FD` | 30 | +28.05% | 2e-05 | — | 6.52e-07 | -1.1552 | [-0.05026, -0.02690] |
| `baselines_B2a` | 30 | +41.69% | 2e-05 | — | 1.32e-07 | -1.2636 | [-0.09027, -0.05099] |

## 3. Published SOTA Baseline Sanity Cross-Check

- **Result:** **`PASS`** (`0` underperforming, `0` unmatched, `0` errors).
- `B4` (2.43M CNextU-Net, `0.0978`) and `B5` (2.01M 3D Swin, `0.0978`) operate at full SOTA strength — slightly edging `MHD-64K` (16K params, `0.0988`) by ~1.0% on ID `R1-3` at `~125–150×` more parameters, while 1-seed `MHD-32K` (`0.0933`) and `MHD-256K` (`0.0921`) beat both.
- *The Well* `MHD_64` model ordering holds (`B3` FNO `0.1132` > `B5` Swin `0.0978` ≈ `B4` CNextU-Net `0.0978`).
- `B5` beats `B0_spectral` zero-shot on `OOD-1/2 64³` (`0.0721 < 0.0811`).
- `B1` Dyn. Smagorinsky (`0.1810`) reflects expected helical inverse-cascade over-damping (Kessar et al., *PoP* 2016); `B6` `GENERIC-FNO` (`165/200` ID blow-ups, `58/60` OOD blow-ups) reflects explicit-step $O(\Delta t^2)$ instability under stiff helical 3D MHD (Sulskis & Ravi, *TMLR* 2026).
- *Honest caveat:* `short_horizon_rel_l2` is `null` across all eval records, so direct numerical 1-$\tau_0$ velocity RMSE comparison against Kacmaz & Huerta (`arXiv:2611.01356`: `0.018–0.053`) cannot be computed directly from `eval_records` (also different paradigm: online 20-$\tau_0$ LES closure vs 1-$\tau_0$ autoregressive surrogate).

## 4. Hardware & X-Ray Independent Verification

- **X-Ray (`weights_512b_v2.h` = `512 B` / `128` f32, `weights_v2.h` = `64,792 B` / `16,198` f32):** SHA-256 exact match (`True`/`True`), `compiler_ir_v2.json` SHA-256 match (`True`), `bc_max_output_diff = 0.0`, MDL compression `14912.86 → 13812.45` bits (`1.079668×`), `7` active symbolic terms (`2 coef_E + 3 coef_Psi + 2 base_visc`), `Abl-7` zero-retrain verified (`steps_completed=0`, `R1-3 = 0.153037`).
- **HW Bench (`hw_bench_v2.json`, `62/62` CSV parity, `MHD-512B`):** `B=1` `cpu_c_1t = 3.105 µs` (`76.34×` vs `pytorch_cpu` `237.051 µs`; `cuda_sm90 = 6.000 µs`); crossover `B* = 512` (`13.056` vs `13.065 µs`); `B=65,536` `cuda_sm90 = 29.504 µs` (**`45.14×`** vs `cpu_c_1t`, **`2.35×`** vs `cpu_c_mt`, **`350.05×`** vs `pytorch_cpu`, **`2.221e9 pts/s`**).

## 5. Stage 2 — R1 ↔ R2 Reconciliation (`tol = 1e-9`)

- **Deterministic metrics compared:** **`238`**
- **Max absolute diff:** **`1.910e-14`** (at `baselines_B7.r1_3.t_crit_95`)
- **Disagreements `> 1e-9`:** **`0`**
- **Convention note (`Hedges' g`):** R1 uses exact Gamma $J(\text{df})$; using exact Gamma $J(\text{df})$, R1 and R2 match to machine epsilon (`~1e-16`), while the approximate `1 - 3/(4 df - 1)` formula differs by `~4.4e-5`.
- **MC Permutation & Bootstrap (independent seeds `2026` vs `20261222`):** Statistically consistent across all 9 non-`B6` opponents (e.g. `B1/B2b` `p_holm7 <= 1.4e-4`, `B3` `p_holm7 = 0.0293` vs `0.0278`, `B4/B5` `p_holm7 = 1.0` vs `1.0`, `B7` `p_holm7 = 0.0640` vs `0.0695`).

## 6. Round 1 Findings Closure Ledger

- **Closed:** **`6/6`**

| ID | Severity | Status | Verified Evidence |
|---|---|---|---|
| `R1-MAJ-01` | HIGH | **`RESOLVED`** | b4_honest_note cites CUDA OutOfMemoryError (139.75-139.77/139.79 GiB, steps 717/592/567, used_activation_checkpointing=False); summary_baselines.json surfaces eval_mean_j_les_r1_3=0.097761, eval_mean_j_les_all=0.079377, 0/120 blow-ups. |
| `R1-MAJ-02` | HIGH | **`RESOLVED`** | prongs.c_stability_conservation sets v2_stepper_precision='fp64_stepper_fp32_closure', baseline_stepper_precision='fp32', v2_max_ledger_drift_fp64_stepper=5.968764e-14, and explicit legacy_key_note. |
| `R1-MAJ-03` | MEDIUM | **`RESOLVED`** | verdict='FALSIFIED' preserved (16 failure_reasons); audit_disclosures records exact n per model, omitted Abl-4/5/6, 5 omitted OOD models, B2b->B1 collapse, pareto_MHD-64K reuse. |
| `R1-MAJ-04` | MEDIUM | **`RESOLVED`** | 0/135 immutable H200 files corrupted (SYNC_SHA256SUMS.txt untouched); LOCAL_POST_TEARDOWN_SHA256SUMS.txt verified 13/13 exact SHA-256 matches (0 missing, 0 mismatched); stability_100t_64_stress.json verified (allow_nan=False, 17/17 checkpoint SHAs matched); +$0.2898 sync delta disclosed in audit_disclosures. |
| `R1-MIN-01` | LOW | **`RESOLVED`** | .env_fingerprint.json.tmp.1482 and .manifest.lock removed (17 empty hpo/.*.lock flock files remain harmlessly under hpo/). |
| `R1-MIN-02` | LOW | **`RESOLVED`** | All 5 transparency notes recorded in audit_disclosures (incl. dns_cfl_refined_max_times_diff_vs_traj0=0.001707 matching raw dns_generation_summary.json=0.00170682). |

## 7. Round 2 Delta Closure — Local Checksum Manifest & `$0.00` Stability Stress Test

- **`LOCAL_POST_TEARDOWN_SHA256SUMS.txt`:** **`13/13` matched** (`0` missing, `0` mismatches; SHA-256 `ea28244d42dbca7754404883d99b400996a40660c0d7e81095c125e33617ee41`). Immutable H200 `SYNC_SHA256SUMS.txt` remains untouched (`135` non-summary/non-lock + `4` summary CSVs exact matches, `0` immutable mismatches).
- **`stability_100t_64_stress.json`:** `allow_nan=False` (`0` non-finite), `kind = "zero_shot_stability_and_conservation_stress_test"`, **`dns_referenced = false`** (strictly separated from DNS-referenced OOD-1/2 accuracy!), `compute_cost_usd = 0.0`, **`17/17` checkpoint SHA-256s verified**, exact `group_summaries` recomputation match, C-accelerator parity vs PyTorch FP32: `MHD-64K = 1.49e-08`, `B4 = 6.56e-07`, `B7 = 2.80e-06`.
- **Aggregate Survival & Conservation:** Metriplectic v2 **`8/8`** (`32³ 100 τ₀`) and **`3/3`** (`64³ 20 τ₀`, incl. 512 B 7-term symbolic `MHD-512B_xray`!), drift **`[4.54e-15, 7.45e-15]`** (`32³`) / **`[4.44e-15, 5.02e-15]`** (`64³`), `Q_filt/dE_diss` **`[2.35e-04, 7.29e-04]`** (`32³`) / **`[1.69e-04, 4.42e-04]`** (`64³`), `div_spec <= 6.25e-17`, `s1_fallback_count = 0`. Baselines: **`11/11`** (`32³ 100 τ₀`), **`5/6`** (`64³ 20 τ₀` — **`B6_seed0` (`GENERIC-FNO`) blew up at `t = 5.0 τ₀`**, `138` substeps, `non_finite_state_at_t5`).

| Run | Kind | `32³ 100 τ₀` (`sub`, `drift`, `Q_filt/dE`, `div_spec`) | `64³ 20 τ₀` (`sub`, `drift`, `Q_filt/dE`, `div_spec`) |
|---|---|---|---|
| `B0_spectral` | `classical` | PASS (`826`, `—`, `—`, `2.27e-08`) | PASS (`373`, `—`, `—`, `1.67e-08`) |
| `B1` | `classical` | PASS (`825`, `—`, `—`, `1.87e-08`) | PASS (`349`, `—`, `—`, `1.59e-08`) |
| `B3_seed0` | `neural_base` | PASS (`825`, `—`, `—`, `2.36e-08`) | not_run |
| `B4_seed0` | `neural_base` | PASS (`820`, `—`, `—`, `1.86e-08`) | PASS (`360`, `—`, `—`, `1.67e-08`) |
| `B5_seed0` | `neural_base` | PASS (`823`, `—`, `—`, `1.92e-08`) | PASS (`367`, `—`, `—`, `2.24e-08`) |
| `B6_seed0` | `neural_base` | PASS (`824`, `—`, `—`, `2.61e-08`) | **BLOW-UP @ `t=5.0 τ₀`** (`138` substeps, `non_finite_state_at_t5`) |
| `B7_seed0` | `neural_base` | PASS (`822`, `—`, `—`, `1.90e-08`) | PASS (`367`, `—`, `—`, `1.67e-08`) |
| `B7_seed1` | `neural_base` | PASS (`821`, `—`, `—`, `1.67e-08`) | not_run |
| `B7_seed2` | `neural_base` | PASS (`822`, `—`, `—`, `1.80e-08`) | not_run |
| `B7_seed3` | `neural_base` | PASS (`822`, `—`, `—`, `2.27e-08`) | not_run |
| `B7_seed4` | `neural_base` | PASS (`823`, `—`, `—`, `2.27e-08`) | not_run |
| `MHD-256K_seed0` | `v2` | PASS (`821`, `4.54e-15`, `7.29e-04`, `5.47e-17`) | PASS (`363`, `4.44e-15`, `4.42e-04`, `3.93e-17`) |
| `MHD-32K_seed0` | `v2` | PASS (`821`, `5.09e-15`, `4.57e-04`, `4.91e-17`) | not_run |
| `MHD-512B_xray` | `v2` | PASS (`823`, `7.45e-15`, `2.35e-04`, `5.05e-17`) | PASS (`367`, `5.02e-15`, `1.69e-04`, `3.93e-17`) |
| `MHD-64K_seed0` | `v2` | PASS (`822`, `5.64e-15`, `3.89e-04`, `4.65e-17`) | PASS (`371`, `5.02e-15`, `2.26e-04`, `4.39e-17`) |
| `MHD-64K_seed1` | `v2` | PASS (`822`, `6.18e-15`, `4.03e-04`, `4.20e-17`) | not_run |
| `MHD-64K_seed2` | `v2` | PASS (`822`, `6.54e-15`, `3.83e-04`, `6.25e-17`) | not_run |
| `MHD-64K_seed3` | `v2` | PASS (`821`, `6.73e-15`, `4.14e-04`, `4.44e-17`) | not_run |
| `MHD-64K_seed4` | `v2` | PASS (`822`, `6.18e-15`, `4.44e-04`, `4.82e-17`) | not_run |
