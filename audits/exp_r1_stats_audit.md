# Round 1 Cold Statistical, Raw-Artifact & Binary Audit (`exp_r1_stats_audit`)

- **Verdict:** `PASS_WITH_DISCLOSURE_FIXES` (`0` numerical discrepancies; `1 MAJOR` disclosure fix + `1 MINOR` key-name fix)
- **Timestamp (UTC):** `2026-12-22T15:33:12Z`
- **Digit-for-Digit Discrepancies (`rel_tol=1e-6, abs_tol=1e-6`):** `0`
- **Strict RFC-8259 JSON Scan:** `108 / 108` valid (`0` `NaN`/`±Inf`, error files=`0`)
- **Falsification Honesty Check:** `falsified = True` (zero goalpost-moving)

## 1. Raw Seed Inventory & `pareto_MHD-64K` vs `main_MHD-64K`
| Experiment ID | Seeds | `n` | Payload Diverged Seeds | Precision | Blow-up Cells / Total |
|---|---|---:|---|---|---:|
| `ablations_abl1_layernorm` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `ablations_abl2_M_only` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `ablations_abl3_L_only` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `ablations_abl7_xray_pareto` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `ablations_abl8_no_germano` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `baselines_B0_FD` | `0` | 1 | `[]` | `fp32` | 0 / 40 |
| `baselines_B0_spectral` | `0` | 1 | `[]` | `fp32` | 0 / 40 |
| `baselines_B1` | `0` | 1 | `[]` | `fp32` | 0 / 40 |
| `baselines_B2a` | `0` | 1 | `[]` | `fp32` | 0 / 40 |
| `baselines_B2b` | `0` | 1 | `[]` | `fp32` | 0 / 40 |
| `baselines_B3` | `0,1,2` | 3 | `[]` | `fp32` | 0 / 120 |
| `baselines_B4` | `0,1,2` | 3 | `['0', '1', '2']` | `fp32` | 0 / 120 |
| `baselines_B5` | `0,1,2` | 3 | `[]` | `fp32` | 0 / 120 |
| `baselines_B6` | `0,1,2,3,4` | 5 | `['0', '1', '2', '3', '4']` | `fp32` | 165 / 200 |
| `baselines_B7` | `0,1,2,3,4` | 5 | `[]` | `fp32` | 0 / 200 |
| `main_MHD-64K` | `0,1,2,3,4` | 5 | `[]` | `fp64_stepper_fp32_closure` | 0 / 200 |
| `ood_B0_FD` | `0` | 1 | `[]` | `fp32` | 0 / 60 |
| `ood_B0_spectral` | `0` | 1 | `[]` | `fp32` | 0 / 60 |
| `ood_B1` | `0` | 1 | `[]` | `fp32` | 0 / 60 |
| `ood_B2a` | `0` | 1 | `[]` | `fp32` | 0 / 60 |
| `ood_B5` | `0` | 1 | `[]` | `fp32` | 0 / 60 |
| `ood_B6` | `0` | 1 | `['0']` | `fp32` | 58 / 60 |
| `pareto_MHD-128K` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `pareto_MHD-256K` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `pareto_MHD-32K` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `pareto_MHD-4K` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `pareto_MHD-512B` | `0` | 1 | `[]` | `fp64_stepper_fp32_closure` | 0 / 40 |
| `pareto_MHD-64K` | `0,1,2,3,4` | 5 | `[]` | `fp64_stepper_fp32_closure` | 0 / 200 |

- **`pareto_MHD-64K` vs `main_MHD-64K` `eval_records` byte-for-byte identical (seeds 0–4):** `True`

## 2. Cold Recomputed ID Results (Per-Regime, `R1-3`, and `ALL 40`, Unbiased `ddof=1`)
| Model (`exp_id`) | `n` | R1a | R1b | R2 | R3 | R4 | `R1-3` Mean ± SD (ddof=1) | `ALL` Mean ± SD (ddof=1) | `ALL` 95% t-CI | Max Ledger Drift | Max `Q_filt/dE` | `S1` FB |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| `baselines_B0_spectral` | 1/1 | 0.0783 | 0.0403 | 0.1327 | 0.1797 | 0.0665 | 0.1252 | 0.1105 | — | — | 0.00 | 0 |
| `baselines_B0_FD` | 1/1 | 0.1101 | 0.0601 | 0.1375 | 0.1843 | 0.1011 | 0.1373 | 0.1283 | — | — | 0.00 | 0 |
| `baselines_B1` | 1/1 | 0.0519 | 0.0395 | 0.2122 | 0.2839 | 0.2270 | 0.1810 | 0.1925 | — | — | 0.00 | 0 |
| `baselines_B2a` | 1/1 | 0.1750 | 0.1656 | 0.1310 | 0.2061 | 0.1043 | 0.1694 | 0.1532 | — | — | 0.00 | 0 |
| `baselines_B2b` | 1/1 | 0.0519 | 0.0395 | 0.2122 | 0.2839 | 0.2270 | 0.1810 | 0.1925 | — | — | 0.00 | 0 |
| `baselines_B3` | 3/3 | 0.0521 | 0.0314 | 0.1419 | 0.1540 | 0.0463 | 0.1132 ± 0.0061 | 0.0965 ± 0.0041 | [0.0863, 0.1067] | — | 0.00 | 0 |
| `baselines_B4` | 3/3 | 0.0376 | 0.0356 | 0.1167 | 0.1398 | 0.0242 | 0.0978 ± 0.0060 | 0.0794 ± 0.0042 | [0.0690, 0.0898] | — | 0.00 | 0 |
| `baselines_B5` | 3/3 | 0.0461 | 0.0283 | 0.1078 | 0.1467 | 0.0410 | 0.0978 ± 0.0101 | 0.0836 ± 0.0084 | [0.0628, 0.1044] | — | 0.00 | 0 |
| `baselines_B6` | 0/5 | — | 0.0361 | — | — | 0.0775 | — | — | — | — | 0.00 | 0 |
| `baselines_B7` | 5/5 | 0.0533 | 0.0335 | 0.1297 | 0.1506 | 0.0397 | 0.1086 ± 0.0103 | 0.0913 ± 0.0096 | [0.0794, 0.1033] | — | 0.00 | 0 |
| `main_MHD-64K` | 5/5 | 0.0535 | 0.0332 | 0.1055 | 0.1455 | 0.0444 | 0.0988 ± 0.0017 | 0.0852 ± 0.0021 | [0.0827, 0.0878] | 5.969e-14 | 3.705e-04 | 0 |
| `pareto_MHD-512B` | 1/1 | 0.0866 | 0.0355 | 0.1429 | 0.1607 | 0.0472 | 0.1233 | 0.1043 | — | 4.929e-14 | 9.290e-04 | 0 |
| `pareto_MHD-4K` | 1/1 | 0.0655 | 0.0405 | 0.1238 | 0.1459 | 0.0509 | 0.1084 | 0.0940 | — | 5.053e-14 | 2.544e-04 | 0 |
| `pareto_MHD-32K` | 1/1 | 0.0450 | 0.0307 | 0.0947 | 0.1459 | 0.0351 | 0.0933 | 0.0787 | — | 5.154e-14 | 4.583e-04 | 0 |
| `pareto_MHD-128K` | 1/1 | 0.0691 | 0.0375 | 0.1101 | 0.1555 | 0.0590 | 0.1073 | 0.0953 | — | 5.796e-14 | 2.546e-04 | 0 |
| `pareto_MHD-256K` | 1/1 | 0.0334 | 0.0265 | 0.0898 | 0.1558 | 0.0236 | 0.0921 | 0.0750 | — | 5.901e-14 | 6.163e-04 | 0 |
| `ablations_abl1_layernorm` | 1/1 | 0.0549 | 0.0338 | 0.0977 | 0.1505 | 0.0375 | 0.0982 | 0.0830 | — | 5.886e-14 | 4.553e-04 | 0 |
| `ablations_abl2_M_only` | 1/1 | 0.0407 | 0.0352 | 0.1147 | 0.1657 | 0.0347 | 0.1063 | 0.0884 | — | 2.151e-14 | 5.902e-04 | 0 |
| `ablations_abl3_L_only` | 1/1 | 0.0560 | 0.0311 | 0.1129 | 0.1662 | 0.0804 | 0.1084 | 0.1014 | — | 5.661e-14 | 0.00 | 0 |
| `ablations_abl7_xray_pareto` | 1/1 | 0.0776 | 0.0379 | 0.2479 | 0.1495 | 0.0607 | 0.1530 | 0.1300 | — | 5.518e-14 | 2.444e-04 | 0 |
| `ablations_abl8_no_germano` | 1/1 | 0.0395 | 0.0253 | 0.1043 | 0.1466 | 0.0315 | 0.0949 | 0.0791 | — | 5.672e-14 | 3.870e-04 | 0 |

> **Note:** For `baselines_B4`, `payload.diverged=True` due to `CUDA OutOfMemoryError` (`139.75–139.77 / 139.79 GiB`, steps `717/592/567` of `800`, `used_activation_checkpointing=False`), NOT numerical loss spikes; all 3 saved pre-OOM checkpoints survived 40/40 online ID rollouts and are included above via `seed_summary_all_eval_ok` (conservative anti-strawman evaluation). For `baselines_B6`, all 5/5 seeds blew up on ID (exact cell counts in Section 1).

## 3. Cold Recomputed Captured OOD Results
| Experiment ID | Cells Survived / Total | Blow-ups | OOD-1 | OOD-2 | OOD-3 | Overall Mean (`J_LES`) |
|---|---:|---:|---:|---:|---:|---:|
| `ood_B0_FD` | 60 / 60 | 0 | 0.1560 | 0.1314 | 0.2373 | 0.1657 |
| `ood_B0_spectral` | 60 / 60 | 0 | 0.1508 | 0.1023 | 0.2302 | 0.1538 |
| `ood_B1` | 60 / 60 | 0 | 0.2079 | 0.2254 | 0.2702 | 0.2250 |
| `ood_B2a` | 60 / 60 | 0 | 0.1677 | 0.1598 | 0.2722 | 0.1865 |
| `ood_B5` | 60 / 60 | 0 | 0.1247 | 0.0885 | 0.2019 | 0.1304 |
| `ood_B6` | 2 / 60 | 58 | 0.1431 | — | — | 0.1431 |

## 4a. Two-Level Paired Inference: `MHD-64K` vs Opponents (`R1-3`, `n=30` trajs)
| Opponent | `MHD-64K` | Base | Rel. Imp. | W/L/T | `p_perm` (`2026`) | `p_perm` (`99999`) | `p_holm` | `p_t` | `d_z` | Cluster 95% CI (`2026`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `B1` | 0.0988 | 0.1810 | +45.42% | 24/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 4.965e-07 | -1.173 | [-0.1068, -0.0571] |
| `B2b` | 0.0988 | 0.1810 | +45.42% | 24/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 4.965e-07 | -1.173 | [-0.1068, -0.0571] |
| `B3` | 0.0988 | 0.1132 | +12.75% | 16/14/0 | 0.0059 | 0.0063 | 0.0293 | 0.0100 | -0.504 | [-0.0283, -0.0029] |
| `B4` | 0.0988 | 0.0978 | -1.06% | 10/20/0 | 0.8284 | 0.8294 | 1.0000 | 0.8273 | 0.040 | [-0.0110, 0.0123] |
| `B5` | 0.0988 | 0.0978 | -1.03% | 9/21/0 | 0.7921 | 0.7917 | 1.0000 | 0.7902 | 0.049 | [-0.0113, 0.0133] |
| `B6` | 0.0332 | 0.0361 | +8.15% | 4/0/0 | 0.1250 | 0.1250 | 0.3750 | 0.0217 | -2.203 | [-0.0073, 0.0018] |
| `B7` | 0.0988 | 0.1086 | +9.00% | 21/9/0 | 0.0160 | 0.0161 | 0.0640 | 0.0178 | -0.459 | [-0.0228, 9.688e-04] |
| `B0_spectral` | 0.0988 | 0.1252 | +21.07% | 26/4/0 | 2.600e-04 | 1.700e-04 | — | 6.742e-04 | -0.695 | [-0.0405, -0.0135] |
| `B0_FD` | 0.0988 | 0.1373 | +28.05% | 28/2/0 | 3.000e-05 | 2.000e-05 | — | 6.520e-07 | -1.155 | [-0.0504, -0.0261] |
| `B2a` | 0.0988 | 0.1694 | +41.69% | 27/3/0 | 1.000e-05 | 1.000e-05 | — | 1.320e-07 | -1.264 | [-0.0902, -0.0508] |

## 4b. Two-Level Paired Inference: `MHD-64K` vs Opponents (`ALL`, `n=40` trajs)
| Opponent | `MHD-64K` | Base | Rel. Imp. | W/L/T | `p_perm` (`2026`) | `p_perm` (`99999`) | `p_holm` | `p_t` | `d_z` | Cluster 95% CI (`2026`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `B1` | 0.0852 | 0.1925 | +55.74% | 34/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 3.859e-11 | -1.433 | [-0.1295, -0.0841] |
| `B2b` | 0.0852 | 0.1925 | +55.74% | 34/6/0 | 1.000e-05 | 1.000e-05 | 7.000e-05 | 3.859e-11 | -1.433 | [-0.1295, -0.0841] |
| `B3` | 0.0852 | 0.0965 | +11.71% | 22/18/0 | 0.0035 | 0.0039 | 0.0141 | 0.0076 | -0.445 | [-0.0220, -0.0025] |
| `B4` | 0.0852 | 0.0794 | -7.34% | 10/30/0 | 0.1315 | 0.1324 | 0.2629 | 0.1312 | 0.244 | [-0.0038, 0.0144] |
| `B5` | 0.0852 | 0.0836 | -1.92% | 11/29/0 | 0.5772 | 0.5776 | 0.5772 | 0.5726 | 0.090 | [-0.0083, 0.0117] |
| `B6` | 0.0410 | 0.0625 | +34.32% | 11/0/0 | 9.766e-04 | 9.766e-04 | 0.0049 | 8.342e-04 | -1.419 | [-0.0285, -0.0045] |
| `B7` | 0.0852 | 0.0913 | +6.72% | 22/18/0 | 0.0526 | 0.0520 | 0.1578 | 0.0537 | -0.315 | [-0.0169, 0.0030] |
| `B0_spectral` | 0.0852 | 0.1105 | +22.89% | 36/4/0 | 1.000e-05 | 1.000e-05 | — | 1.897e-05 | -0.770 | [-0.0363, -0.0155] |
| `B0_FD` | 0.0852 | 0.1283 | +33.58% | 38/2/0 | 1.000e-05 | 1.000e-05 | — | 4.417e-11 | -1.426 | [-0.0525, -0.0335] |
| `B2a` | 0.0852 | 0.1532 | +44.37% | 37/3/0 | 1.000e-05 | 1.000e-05 | — | 7.147e-11 | -1.400 | [-0.0830, -0.0531] |

## 4c. Pareto Tier Paired Inference (`MHD-32K` & `MHD-256K`, `n=1` seed each, descriptive)
| Tier | Split | Opponent | Rel. Imp. | `p_perm` (`2026`) | `p_holm` (6-way) | `p_t` | Cluster 95% CI |
|---|---|---|---:|---:|---:|---:|---|
| `MHD-32K` | R1-3 | `B1` | +48.46% | 1.000e-05 | 6.000e-05 | 3.442e-07 | [-0.1128, -0.0620] |
| `MHD-32K` | R1-3 | `B2b` | +48.46% | 1.000e-05 | 6.000e-05 | 3.442e-07 | [-0.1128, -0.0620] |
| `MHD-32K` | R1-3 | `B3` | +17.62% | 0.0114 | 0.0457 | 0.0145 | [-0.0374, -0.0038] |
| `MHD-32K` | R1-3 | `B4` | +4.57% | 0.5093 | 0.7839 | 0.5071 | [-0.0194, 0.0099] |
| `MHD-32K` | R1-3 | `B5` | +4.61% | 0.3919 | 0.7839 | 0.3874 | [-0.0180, 0.0096] |
| `MHD-32K` | R1-3 | `B7` | +14.07% | 0.0496 | 0.1489 | 0.0506 | [-0.0329, 0.0014] |
| `MHD-32K` | ALL | `B1` | +59.10% | 1.000e-05 | 6.000e-05 | 2.454e-11 | [-0.1370, -0.0895] |
| `MHD-32K` | ALL | `B2b` | +59.10% | 1.000e-05 | 6.000e-05 | 2.454e-11 | [-0.1370, -0.0895] |
| `MHD-32K` | ALL | `B3` | +18.41% | 0.0024 | 0.0094 | 0.0038 | [-0.0312, -0.0060] |
| `MHD-32K` | ALL | `B4` | +0.80% | 0.9021 | 0.9021 | 0.9010 | [-0.0118, 0.0099] |
| `MHD-32K` | ALL | `B5` | +5.81% | 0.2203 | 0.4406 | 0.2153 | [-0.0157, 0.0062] |
| `MHD-32K` | ALL | `B7` | +13.80% | 0.0305 | 0.0915 | 0.0316 | [-0.0264, 0.0011] |
| `MHD-256K` | R1-3 | `B1` | +49.12% | 1.000e-05 | 6.000e-05 | 1.620e-08 | [-0.1104, -0.0665] |
| `MHD-256K` | R1-3 | `B2b` | +49.12% | 1.000e-05 | 6.000e-05 | 1.620e-08 | [-0.1104, -0.0665] |
| `MHD-256K` | R1-3 | `B3` | +18.68% | 9.800e-04 | 0.0039 | 0.0017 | [-0.0357, -0.0075] |
| `MHD-256K` | R1-3 | `B4` | +5.80% | 0.3988 | 0.5547 | 0.3928 | [-0.0198, 0.0085] |
| `MHD-256K` | R1-3 | `B5` | +5.84% | 0.2774 | 0.5547 | 0.2666 | [-0.0197, 0.0081] |
| `MHD-256K` | R1-3 | `B7` | +15.18% | 0.0031 | 0.0094 | 0.0036 | [-0.0305, -0.0038] |
| `MHD-256K` | ALL | `B1` | +61.06% | 1.000e-05 | 6.000e-05 | 2.363e-12 | [-0.1398, -0.0944] |
| `MHD-256K` | ALL | `B2b` | +61.06% | 1.000e-05 | 6.000e-05 | 2.363e-12 | [-0.1398, -0.0944] |
| `MHD-256K` | ALL | `B3` | +22.32% | 2.000e-05 | 8.000e-05 | 3.173e-05 | [-0.0323, -0.0117] |
| `MHD-256K` | ALL | `B4` | +5.56% | 0.3810 | 0.3810 | 0.3733 | [-0.0151, 0.0060] |
| `MHD-256K` | ALL | `B5` | +10.33% | 0.0289 | 0.0578 | 0.0312 | [-0.0194, 0.0024] |
| `MHD-256K` | ALL | `B7` | +17.93% | 8.000e-05 | 2.400e-04 | 1.471e-04 | [-0.0279, -0.0059] |

## 5. `B2b` Val-Only HPO & `tier_lock.json` Verification
- **`B2b` 5×5 Val Grid:** `n_trials=25`, best=`{'c_L_b': 0.0, 'c_L_u': 0.0}` (`val_j_les=0.192432`), matches cert=`True`, all finite=`True`, collapses identically to `B1` on ID=`True`.
- **`tier_lock.json`:** `MHD-64K` `val=0.083452 ± 0.003066` (`n=5`) vs `MHD-128K` `val=0.099378` (`n=1`) -> locked `MHD-64K` (`val_promoted_128k=False`).

## 6. Hardware Benchmark, X-Ray & Binary/Header Byte Forensics
- **Platform:** `Linux-6.8.0-155-generic-x86_64-with-glibc2.39` | `AVX-512=True` | `OMP threads=192` | CSV↔JSON & throughput discrepancies=`0`
- **`B=1` (`MHD-512B`):** `cpu_c_1t = 3.105 us` vs `pytorch_cpu = 237.050 us` (**`76.34×`**), vs `cuda_sm90 = 6.000 us` (`1.93×` faster than H200 launch).
- **`B=65536` (`MHD-512B`):** `cuda_sm90 = 29.504 us` (**`2.221B pts/s`**) vs `pytorch_cpu = 10328.014 us` (**`350.05×`**), vs `cpu_c_1t` (**`45.14×`**), vs `cpu_c_mt` (**`2.35×`**).
- **Crossover `B*` (`cuda_sm90` vs `cpu_c_1t`):** reported=`512`, first discrete win=`512.0`, log-log interpolated `B*`=`511.49`.
- **X-Ray (`MHD-64K`):** `bc_max_output_diff=0.0`, `r_G_max=0.0`, `MDL: 14912.86 -> 13812.45 bits (1.079668×)`, active symbolic terms=`7` (`coef_E=2`, `coef_Psi=3`, `nu+eta=2`; reported `7`).
- **Header `weights_512b_v2.h`:** struct `MhdWeights512B`, floats=`128` (exact=`True`), bytes=`512`, nonzero=`9`, payload SHA-256 match=`True` (`0f7b871b538760d0...`).
- **Header `weights_v2.h`:** struct `MhdWeights64K`, floats=`16198` (exact=`True`), bytes=`64792`, nonzero=`16198`, payload SHA-256 match=`True` (`dc51cd9e9e748869...`).
- **P0 Linux ELF/Parity `c_avx512`:** `max_abs_err=1.372e-07` (`<1e-5`), `.rodata=4496/4496 B`, `.bss=0 B`, `hidden_lut=False`, `elf_pass=True`.
- **P0 Linux ELF/Parity `cuda_sm90_fused`:** `max_abs_err=2.564e-07` (`<1e-5`), `.rodata=4496/4496 B`, `.bss=0 B`, `hidden_lut=False`, `elf_pass=True`.
- **Local Mach-O `elf_audit.py` (`--section __TEXT,__rodata_v2 --expected-weights-bytes 4496 --max-writable-bytes 0`):** `mhd_cl30_avx512.o` and `libmhd_cl30_v2.dylib` both **`PASS`** (`4496 B` read-only, `0 B` writable `.data/.bss`, `0` allocs, `0` hot `sqrt`).
- **P0 Lyapunov Descent Check:** `passed=True`, `steps=40`, `violations=0`, `max_increase=0.000e+00`.

## 7. Reconciliation & Findings
- **Discrepancies (`rel_tol=1e-6, abs_tol=1e-6`):** `0`
  - `summary_baselines`: `0` discrepancies
  - `summary_main`: `0` discrepancies
  - `summary_pareto`: `0` discrepancies
  - `summary_ablations`: `0` discrepancies
  - `summary_ood`: `0` discrepancies
  - `falsification_verdict_and_sm_comps`: `0` discrepancies

| Severity | Code | Location | Message |
|---|---|---|---|
| **MINOR** | `MISLEADING_KEY_NAME_FP32_VS_FP64` | `falsification_verdict.json:prongs.c_stability_conservation.v2_max_ledger_drift_fp32` | Key is named `v2_max_ledger_drift_fp32` but stores drift from `fp64_stepper_fp32_closure` (5.9688e-14, machine FP64 precision). |
| **MAJOR** | `B4_ROOT_CAUSE_MISSTATED_IN_FV_NOTE` | `falsification_verdict.json:b4_honest_note` | falsification_verdict.json states B4 hit 'mid-training non-finite loss spikes', whereas raw seeds/baselines_B4/seed_{0..2}.json record `OutOfMemoryError: CUDA out of memory` (139.75-139.77 / 139.79 GiB) at steps 717, 592, 567 / 800 (used_activation_checkpointing=False). Pre-OOM checkpoints survived 40/40 ID rollouts and ARE included in paired tests. |
| **INFO** | `B6_BLOWUP_AND_PARTIAL_SURVIVAL_DETAIL` | `seeds/baselines_B6/seed_{0..4}.json & seeds/ood_B6/seed_0.json` | B6 hit non_finite_loss on 5/5 training seeds (steps 417,252,252,317,272/800); ID blow-ups=165/200 (per-seed: [31, 36, 36, 29, 33]); survived trajectories with >=1 finite seed: R1-3 n=4/30, ALL n=11/40 (exact permutation & exact Wilcoxon applied); OOD blow-ups=58/60. |
| **INFO** | `HOLM_7WAY_MULTIPLIER_VERIFIED` | `summary_main.json:id_r1_r3_comparisons.B7` | 7-way Holm confirmed across all 7 opponents: B7 R1-3 p_perm=0.015690, p_perm_holm=0.062759, multiplier=4.000. |
| **INFO** | `B4_PRESPIKE_CHECKPOINT_RECONCILIATION` | `summary_baselines.json vs falsification_verdict.json` | summary_baselines reports B4 survived_seeds=0/3 (payload.diverged=True from CUDA OutOfMemoryError at steps 717/592/567), whereas falsification_verdict includes B4's 3 valid pre-OOM checkpoints (40/40 ID rollouts survived, R1-3 mean=0.097761, ALL mean=0.079377). Anti-strawman conservative inclusion verified. |
| **INFO** | `MHD_512B_NONZERO_DECOMPOSITION` | `weights_512b_v2.h` | weights_512b_v2.h has 9 non-zero floats out of 128: 5 in sym_emf_psi (2 coef_E + 3 coef_Psi), 2 in pade (base nu/eta curve params -> 7 active symbolic terms), and 2 fixed structural constants (2.0, 2.0) in phys. |
