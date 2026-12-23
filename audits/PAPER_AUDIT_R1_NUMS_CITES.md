# Round 1 Zero-Trust Numbers, Equations, Lean & Citations Audit

- **Document:** `/Users/gavin/Desktop/deducing/audits/PAPER_AUDIT_R1_NUMS_CITES.md`
- **Auditor:** `ap-r1-nums` (reporting to `audit-paper-lead`)
- **Targets Audited (Read-Only):** `/Users/gavin/Desktop/deducing/paper/main.tex` (660 lines), `/Users/gavin/Desktop/deducing/paper/references.bib` (22 entries), `/Users/gavin/Desktop/deducing/figures/fig1_architecture.svg`, `/Users/gavin/Desktop/deducing/figures/fig2_pipeline.svg`, `/Users/gavin/Desktop/deducing/scripts/make_figures.py`, `/Users/gavin/Desktop/deducing/README.md`
- **Primary Authorities:** `audits/EXPERIMENT_AUDIT_R1_R2.md`, `audits/TRIPLE_KERNEL_AUDIT_R1_R2.md`, `audits/ORX_COMPUTE_RECEIPT.md`, `audits/orx_receipt.json`, `audits/exp_r1_stats_audit.json`, `audits/exp_r2_reaudit.json`, `audits/triple_kernel_audit.json`, `experiments/raw/**/*`, `src/{ARCHITECTURE_MATH_SPEC.md,models/mhd_cl30_closure.py,models/mhd_stepper_v2.py,data/mhd_datasets.py,data/mhd_metrics.py}`, `lean/FrontierLab/FrontierLab/**/*.lean`
- **Verdict:** **`REVISIONS-REQUIRED`** (`1 BLOCKER`, `4 MAJOR`, `6 MINOR`; **0 numerical errors in any `main.tex` table cell, 0 hallucinated papers, 21/22 citations exact, 1 wrong DOI caught live via `search_web`, plus `README.md` `#564` addendum audited**)

---

## 1. Automated Tool Results & Triage

| Tool | Command / Scope | Exit | Result | Triage |
| :--- | :--- | :---: | :--- | :--- |
| `check_tex_numbers_and_refs.py` | `paper/` vs `experiments/`, `lean/`, `audits/` | `1` | `errors=2, warnings=66 \| undef_refs=0, dup_labels=0, unref_labels=18 \| undef_cites=0, dup_bib=0, uncited_bib=0 \| tables=12, nums=847, unmatched_nums=24, math=675, placeholders=0` | Both `errors=2` (`zero_axiom_claim_mismatch` on L172, L181) are **false positives** caused by scanning adversarial files under `lean/kernels/selftest/` (`BadSorry.lean`, `BadAxiom.lean`, etc.). Independent scan strictly on `lean/FrontierLab/` returned **0 hits** for `sorry`/`admit`/`native_decide`/`partial`/`opaque`/`axiom`/`OrderedExpField`. All `24` unmatched high-priority tokens were manually cross-checked below (`{,}` comma-grouping, `--` ranges, `hw_bench_v2.csv`, `stability_100t_64_stress.json`, `p0_landmine_shield.json`), **catching one genuine unsourced claim (`91.4%` at L207 -> `R1-N02`)**. |
| `check_bib_integrity.py` | `paper/references.bib` | `0` | `entries=22, errors=0, warnings=2 \| dup_titles=0, dup_dois=0, dup_arxiv=0, near_dup=0` | `2` static warnings on `sulskis2026generic` (TMLR rolling journal lacks `volume`/`pages`). Live `search_web` caught **1 wrong DOI** (`degroote1975complexity` -> `R1-N01`). |

---

## 2. Itemized Revision Checklist (`R1-N01` .. `R1-N08`)

| ID | Severity | Location | Observed | Ground-Truth Value / Evidence | Required Surgical Fix |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`R1-N01`** | **`BLOCKER`** | `paper/references.bib:33` | `doi = {10.1016/0020-0190(75)90007-3}` for `degroote1975complexity` | Live `search_web` confirms de Groote (1975), *"On the complexity of quaternion multiplication"*, *IPL* **3**(6):177–179 has canonical Elsevier DOI **`10.1016/0020-0190(75)90036-8`**. `90007-3` belongs to a different 1975 *IPL* article. | Replace `10.1016/0020-0190(75)90007-3` with `10.1016/0020-0190(75)90036-8`. |
| **`R1-N02`** | **`MAJOR`** | `paper/main.tex:207` | `($\sim 6\text{--}9\%$ of \texttt{R1b} energy, down from $91.4\%$ at naive $0.05/0.5$)` | Neither `91.4%` nor `6–9%` appears in `experiments/raw/`, `audits/`, or `src/`. (Unrelated `0.91476` in `p0_loss_floor_diag.json` is `rel_L2_R1b`, and `-91.4465` in `p0_split_manifest.json` is `H_m_total`.) Verified constants `c_e = 0.005, c_q = 0.05` exist at `src/models/mhd_stepper_v2.py:482-483`. | Either add the reproducible diagnostic JSON backing the exact `R1b` cold-start energy fraction at `(0.05, 0.5)` vs. `(0.005, 0.05)` and cite it, OR delete `($\sim 6\text{--}9\%$ ... down from $91.4\%$ ...)` and cite only the verified calibrated constants $c_e = 0.005, c_q = 0.05$. |
| **`R1-N03`** | **`MAJOR`** | `paper/main.tex:522` | `($Re_\lambda\approx 43\text{--}67$ ID, $79\text{--}108$ \texttt{OOD-1})` | `audits/r2_sci_audit.md:28-34` shows `R3c` ($\mathrm{Pm}=4$, $\nu=1.84\times 10^{-2}$, $Re_{\mathrm{box}}=341$) has **$Re_\lambda \approx 24.6\text{--}33.6$**, and `OOD-2b` ($\mathrm{Pm}=8$, $Re_{\mathrm{box}}=436$) has **$Re_\lambda \approx 27.8\text{--}38.0$** (`43.0–67.3` covers $\mathrm{Pm}\le 1$ ID only). | Update L522 to state `$Re_\lambda\approx 43\text{--}67$ for $\mathrm{Pm}\le 1$ ID ($25\text{--}34$ for \texttt{R3c}, $\mathrm{Pm}=4$), $79\text{--}108$ for \texttt{OOD-1} ($28\text{--}38$ for \texttt{OOD-2b}, $\mathrm{Pm}=8$)`. |
| **`R1-N04`** | **`MINOR`** | `paper/main.tex:371` | `Its cross-seed SD ($0.0017$) is $3.6\text{--}6.1\times$ tighter than \texttt{B3} ($0.0061$), \texttt{B4} ($0.0060$), \texttt{B5} ($0.0101$), and \texttt{B7} ($0.0103$).` | Unrounded ratios from `exp_r1_stats_audit.json`: `MHD-64K` SD = `0.001664`; `B4` = `0.005992` (`3.60×`), `B3` = `0.006053` (`3.64×`), `B5` = `0.010066` (`6.05×`), `B7` = `0.010333` (**`6.21×`**). (`6.1×` came from dividing rounded `0.0103/0.0017 = 6.06`.) | Change `$3.6\text{--}6.1\times$` to **`$3.6\text{--}6.2\times$`** (computed from unrounded `ddof=1` SDs). |
| **`R1-N05`** | **`MINOR`** | `paper/main.tex:377` | `Monte Carlo \nolinkurl{seed=2026} (99,999 resamples)` | `exp_r1_stats_audit.json` (`perm_2026.n_perm`) and `falsification_verdict.json` (`p_perm = 9.99990000099999e-6 = 1/100,001`) both ran **`100,000`** MC resamples (plus exact enumeration for `B6`: `16` on `R1-3`, `2,048` on `ALL-40`). | Update to `(100,000 MC resamples, denominator 100,001; exact enumeration for B6: 16 on R1--R3, 2,048 on ALL-40)`. |
| **`R1-N06`** | **`MINOR`** | `paper/main.tex:223, 468-471` | Uses `I_{\mathrm{loc}}` (L223) and `\hat{h}_J` / `\hat{\mathbf{j}}_h` / `\hat{\boldsymbol{\omega}}_h` / `\hat{\mathbf{b}}` (L468–469) without inline definitions; omits positivity floor `10^{-4}` in `weights_512b_v2.h` (`0.1240144^2 + 10^{-4} = 0.01548`, `0.0922620^2 + 10^{-4} = 0.00861`). | Verified against `src/models/mhd_cl30_closure.py:267,280-294` (`\hat{h}_J = (\bar{\mathbf{j}}_h\cdot\bar{\mathbf{b}})/(U_\Delta\omega_\Delta)`, `\hat{\mathbf{j}}_h = \bar{\mathbf{j}}_h/\omega_\Delta`, `\hat{\boldsymbol{\omega}}_h = \bar{\boldsymbol{\omega}}_h/\omega_\Delta`, `\hat{\mathbf{b}} = \bar{\mathbf{b}}/U_\Delta`) and `weights_512b_v2.h` (`9` nonzero floats = `7` active + `[2.0, 2.0]`). | Define $I_{\mathrm{loc}} := \langle\bar{z}, D_\theta\bar{z}\rangle_h$ at L223, define the four normalized symbols and mention the 4 pruned `0.0000` terms (`equations_mhd_v2.tex`) + $10^{-4}$ floor below L471. |
| **`R1-N07`** | **`MINOR`** | `paper/main.tex:328`; `figures/fig1_architecture.svg`; `figures/fig2_pipeline.svg` | (a) Fig 1 shows `div_spec ≤ 1.24×10⁻¹⁶` (5-seed `main_MHD-64K` 20-$\tau_0$ ID max: `seed_4 = 1.241267e-16`), whereas `main.tex:432` reports `≤ 6.25×10⁻¹⁷` (5-seed $32^3$ $100\tau_0$ stress-test max: `seed_2 = 6.245005e-17`); both are exact in their respective scopes, but ID `1.24e-16` is omitted from prose. (b) Fig 2 Stage 3 says `147/147 files SHA-256 synced locally` while Pillar 3 says `139 H200 + 13/13 local SHA-256` (teardown vs. post-reaggregation state). (c) Fig 1 prints 4-dp `0.0155`/`0.0086` vs. `main.tex` 5-dp `0.01548`/`0.00861`. | Directly verified in `experiments/raw/seeds/main_MHD-64K/seed_4.json` (`1.241267e-16`) and `stability_100t_64_stress.json` (`6.245005e-17`). | Add `($\mathrm{div}_{\mathrm{spec}} \le 1.24\times 10^{-16}$ on ID)` at `main.tex:328`; clarify Fig 2 Stage 3 label to `147/147 H200 files synced at teardown`; optionally harmonize Fig 1 to `0.01548`/`0.00861`. |
| **`R1-N08`** | **`MINOR`** | `paper/references.bib:186`; `paper/main.tex:104, 167, 283, 339` | `sulskis2026generic` omits `volume`/`pages` (normal for rolling TMLR). Minor sig-fig/style hints in `tab:lean-kernels` (col 1 `9.29 / 55.84`), `tab:dns-regimes` (col 5), `tab:id-results` (col 8 mixes 4-dp mean & 3-dp CI), and `18` unreferenced section/equation labels (`eq:etot`, `eq:generic`, `eq:hamilton-dual`, `eq:non-blowup`, `eq:skew-rrk2`, `thm:mhd-non-blowup`, 12 section labels). | `check_tex_numbers_and_refs.py` + `check_bib_integrity.py`. All 6 figures, 12 tables, 1 algorithm, 4 appendices, 1 proposition, and 22/22 citations have exact 100% bijection (`0` undefined, `0` uncited). | Optionally add `note = {Published in TMLR}` or keep as-is if standard; add `Howell--Lafon` note/context in L104 if desired; optionally cite `eq:hamilton-dual`, `eq:non-blowup`, `thm:mhd-non-blowup`, `eq:skew-rrk2` cleanly where referenced (no change required for numerical accuracy). |

| **`R1-N09`** | **`MAJOR`** | `README.md:22` | `` `B7` (`16.2K` unconstrained $\mathrm{Cl}_{3,0}$) `` | `B7_seed0.pt`, `README.md:44`, and `main.tex:352` confirm exact **`16,438`** (`16.4K`), not `16.2K` (`16.2K` is `MHD-64K` = `16,198`). | Change `` `16.2K` `` to `` `16.4K` (`16,438`) ``. |
| **`R1-N10`** | **`MINOR`** | `README.md:41, 43, 50, 121–122` | L41 prints `~2.43M` instead of exact `2,425,774`; duplicate `†` on both `B4` (L41) and `B6` (L43) while L50 defines `†` only for `B6`; L121–122 comment promises `139 untouched H200 + 13 local`, but command runs only `LOCAL_POST_TEARDOWN_SHA256SUMS.txt` (`13` files). | `B4_seed0.pt` = `2,425,774` real `f32` params; `SYNC_SHA256SUMS.txt` holds the `147` H200 entries (`139` untouched). | Replace `~2.43M` with `2,425,774`; use distinct `†` (`B4` OOM) vs `‡` (`B6` `98,497`); add `SYNC_SHA256SUMS.txt` note/command to Step 1 (noting 7 re-agg + 1 lock removed). |
| **`R1-N11`** | **`MAJOR`** | `README.md:145–151` | Missing 3 items from `EXPERIMENT_AUDIT_R1_R2.md` §7 mandatory disclosures: §7(6b) ablations inherited `MHD-64K` HPO (`lr=0.0015, wd=0.0001`), §7(7) DNS CFL-refined `max_times_diff_vs_traj0 = 0.001707` (3 `OOD-1/R2` trajs), and §7(8) `short_horizon_rel_l2 = null` (no direct 1-$\tau_0$ RMSE comparison vs `arXiv:2611.01356`). Also L22 gives `p_holm = 0.0293/0.0640` (`seed=2026`) without noting `falsification_verdict.json` (`0.0290/0.0628`). | `audits/EXPERIMENT_AUDIT_R1_R2.md` §7 items 6–8 & §0 (`#564` addendum). | Add those 3 short bullets to `## Honest Limitations and Cloud Spend` (plus 1-line MC-seed note on L22 so `README.md` achieves **10/10** §7 disclosure parity with `main.tex`). |

*(Note: `EXPERIMENT_AUDIT_R1_R2.md:87` retains the pre-training `~149K` label for `B6`, properly footnoted in `main.tex:368` and `README.md:50`.)*

---

## 3. Complete 22/22 Live `search_web` Citation Verification Table

Every single entry in `paper/references.bib` was verified live via `search_web` on `2026-12-22`. **Zero hallucinated papers.** **21/22 exact**, **1/22 wrong DOI (`R1-N01 [BLOCKER]`)**.

| # | BibTeX Key | Year | Venue / ID Checked | Authors & Title Match | Identifier Status | Verdict |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: |
| 1 | `morrison1986paradigm` | 1986 | *Physica D* 18(1–3):410–419 | Philip J. Morrison — exact | `10.1016/0167-2789(86)90209-5` verified | **PASS** |
| 2 | `grmela1997dynamics` | 1997 | *Phys. Rev. E* 56(6):6620–6632 | M. Grmela, H. C. Öttinger — exact | `10.1103/PhysRevE.56.6620` verified | **PASS** |
| 3 | `degroote1975complexity` | 1975 | *Inf. Process. Lett.* 3(6):177–179 | Hans F. de Groote — exact | **WRONG DOI** `90007-3`; canonical is **`10.1016/0020-0190(75)90036-8`** | **`FAIL` (`R1-N01`)** |
| 4 | `pouquet1976strong` | 1976 | *J. Fluid Mech.* 77(2):321–354 | A. Pouquet, U. Frisch, **Jacques** Léorat — exact | `10.1017/S0022112076002140` verified | **PASS** |
| 5 | `brandenburg2001inverse` | 2001 | *ApJ* 550(2):824–840 | Axel Brandenburg — exact | `10.1086/319783` verified | **PASS** |
| 6 | `muller2002dynamic` | 2002 | *Phys. Plasmas* 9(3):824–834 | W.-C. Müller, D. Carati — exact | `10.1063/1.1448498` verified | **PASS** |
| 7 | `yokoi2013cross` | 2013 | *Geophys. Astrophys. Fluid Dyn.* 107(1–2):114–184 | Nobumitsu Yokoi — exact | `10.1080/03091929.2012.754022` verified | **PASS** |
| 8 | `vlaykov2016nonlinear` | 2016 | *Phys. Plasmas* 23:062316 | Vlaykov, Grete, Schmidt, Schleicher — exact (`I.` vs `Part I:`) | `arXiv:1606.02064` verified | **PASS** |
| 9 | `kessar2016effect` | 2016 | *Phys. Plasmas* 23:102305 | M. Kessar, G. Balarac, F. Plunian — exact | `10.1063/1.4954304` verified | **PASS** |
| 10 | `ketcheson2019relaxation` | 2019 | *SIAM J. Numer. Anal.* 57(6):2850–2870 | David I. Ketcheson — exact | `10.1137/19M1264254` verified | **PASS** |
| 11 | `moura2021lean4` | 2021 | *CADE 28*, LNAI 12699:625–635 | L. de Moura, S. Ullrich — exact | `10.1007/978-3-030-79876-5_37` verified | **PASS** |
| 12 | `li2021fno` | 2021 | *ICLR 2021* | Li et al. (7 authors) — exact | `arXiv:2010.08895` verified | **PASS** |
| 13 | `brandstetter2023clifford` | 2023 | *ICLR 2023* | Brandstetter, van den Berg, Welling, Gupta — exact | `arXiv:2209.04934` verified | **PASS** |
| 14 | `zhdanov2024clifford` | 2024 | *ICML 2024* | Zhdanov et al. (6 authors) — exact | `arXiv:2402.14730` verified | **PASS** |
| 15 | `ohana2024well` | 2024 | *NeurIPS 2024* D&B | Ohana et al. (27 authors) — exact | `arXiv:2412.00568` verified | **PASS** |
| 16 | `gruber2025efficiently` | 2025 | *ICLR 2025* | Gruber, Lee, Lim, Park, Trask — exact | `arXiv:2405.16305` verified | **PASS** |
| 17 | `vangastelen2025energy` | 2025 | arXiv preprint (`cs.LG`) | van Gastelen, Edeling, Sanderse — exact | `arXiv:2504.05868` verified | **PASS** |
| 18 | `mccabe2025walrus` | 2025 | arXiv preprint | McCabe et al. (25 authors) — exact | `arXiv:2511.15684` verified | **PASS** |
| 19 | `sulskis2026generic` | 2026 | *TMLR* (accepted) | Jason Sulskis, Sathya Ravi — exact | `arXiv:2606.08343` verified (note `R1-N08`) | **PASS** |
| 20 | `cook2026subgrid` | 2026 | arXiv preprint | William G. Cook, Sebastiano Bernuzzi — exact | `arXiv:2606.21659` verified | **PASS** |
| 21 | `chekroun2026symplectic` | 2026 | arXiv preprint | Mickaël D. Chekroun, James C. McWilliams — exact | `arXiv:2608.06606` verified | **PASS** |
| 22 | `kacmaz2026learned` | 2026 | arXiv preprint | Semih Kacmaz, E. A. Huerta — exact | `arXiv:2611.01356` verified | **PASS** |

*(Claim alignment check: Kacmaz & Huerta `0.018–0.053` 1-$\tau_0$ velocity error confirmed exact; Cook & Bernuzzi $4\times$ res / $44\times$ speedup confirmed; Gruber et al. $O(N^2)$ scaling confirmed; Sulskis & Ravi $\sim 10^{-13}$ degeneracy + $O(\Delta t^2)$ drift confirmed; Chekroun & McWilliams 2D/$\beta$-plane hidden stochastic reservoir confirmed; van Gastelen et al. energy-conserving skew-symmetric LES confirmed.)*

---

## 4. Complete 12-Table & Key Prose Numerical Verification Matrix

| # | Table / Label | Lines | Ground-Truth Source | Result |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `tab:cl30-ops` | 96–109 | Python bitmask $\Cl_{3,0}$ check + `src/ARCHITECTURE_MATH_SPEC.md` + `src/math_symmetry_v2.md` | **EXACT** (all 6 blade/contraction/helicity/parity signs + `8m`, `21m`, `18m+1d`, `30m+1d` verified!) |
| 2 | `tab:lean-kernels` | 167–178 | `audits/TRIPLE_KERNEL_AUDIT_R1_R2.md` §3 | **EXACT** (`35.23, 11.85, 1.74, 1.82, 9.29, 55.84, 19.19, 102.31 s`; `3,367` consts; `1,167` `thmInfo`; `1,492` roots; `36.60 MB`; `3,757` decls) |
| 3 | `tab:pareto-tiers` | 254–264 | `.pt` checkpoints + `weights*_v2.h` + `EXPERIMENT_AUDIT_R1_R2.md` | **EXACT** (`128→512 B`, `996→3,984 B`, `8,043→32,172 B`, `16,198→64,792 B`, `32,297→129,188 B`, `62,294→249,176 B`; trainable + scalar buffers verified via `torch.load`) |
| 4 | `tab:dns-regimes` | 283–295 | `src/data/mhd_datasets.py` + `dns_generation_summary.json` + `mhd_zero_leakage_cert.json` + `r2_sci_audit.md` | **EXACT** (all 276 trajs, `20.88 GB` = `20,875,787,328 B`, `nu/eta`, `Re_box`, `k_max*eta_min`, `max_times_diff = 0.001707`, 37 splits, 666/666 disjoint!) *(See `R1-N03` for prose L522 $Re_\lambda$.)* |
| 5 | `tab:id-results` | 339–366 | `audits/exp_r1_stats_audit.json` + `.pt` checkpoints | **EXACT** (all 21 rows × all regime/pooled/SD/CI/blow-up cells verified digit-for-digit; `B3=822,186`, `B4=2,425,774`, `B5=2,008,502`, `B6=98,497` [`393,988 B`], `B7=16,438`, `Abl-1=16,346` [`16,367-21`] verified directly via `torch.load`!) |
| 6 | `tab:paired-r1-3` | 381–396 | `audits/exp_r1_stats_audit.json` + `falsification_verdict.json` | **EXACT cells** (all 10 rows: `n_traj, Diff, Rel. Imp., W/L/T, p_perm, p_holm, d_z/g, CI` match verbatim; `B0_FD g = -1.125021 → -1.13` exact!). *(Caption `99,999` → `R1-N05`.)* |
| 7 | `tab:ood-captured` | 418–428 | `audits/exp_r1_stats_audit.json` (`models_ood`) | **EXACT** (all 6 flushed models, `60/60`, `B6 2/60`, `58` blow-ups, `OOD-1/2/3/Overall` exact!) |
| 8 | `tab:stress-test` | 440–450 | `experiments/raw/stability_100t_64_stress.json` | **EXACT** (all survival, drift `4.44–7.45e-15`, `div_spec`, `B6_seed0` `FAIL @5τ₀`, `dns_referenced=false`, `17/17` SHA-256!) |
| 9 | `tab:hw-bench` | 492–499 | `experiments/raw/hw_bench_v2.{json,csv}` | **EXACT** (`B=1, 512, 65536` latencies, `1.67e5`, `3.92e7`, `2.22e9`, `76.34×`, `1.93×`, `45.14×`, `2.35×`, `350.05×`, `B*=512`, log-log `511.49`, full-grid CPU values exact!) |
| 10 | `tab:lean-modules` | 555–572 | `audits/TRIPLE_KERNEL_AUDIT_R1_R2.md` §4 | **EXACT** (all 11 row self-sums & column sums `3367, 1167, 2043, 60, 25, 47, 25` exact!) |
| 11 | `tab:paired-all40` | 615–625 | `audits/exp_r1_stats_audit.json` (`comparisons_MHD64K_all40`) | **EXACT** (all 6 rows exact!) |
| 12 | `tab:orx-receipt` | 635–644 | `audits/orx_receipt.json` + `ORX_COMPUTE_RECEIPT.md` | **EXACT** (`3.4564`, `0.2114`, `4.6169` → `8.2847 h`; `$11.2602 + $1.4808 + $134.0488 = $146.7898`; `$3.2102` margin; `+$0.2898` past `$146.50`; `0` active!) |

**Additional Prose & List Checks:**
- **`16` failure items (`L648–656`):** `1 + 1 + 3 + 3 + 3 + 5 = 16`, exact 1-to-1 match to `falsification_verdict.json["failure_reasons"]`.
- **`B4` OOM (`L23, L329, L368, L520`):** Verified directly in `seeds/baselines_B4/seed_{0..2}.json`: `steps 717, 592, 567`, `139.75–139.77 / 139.79 GiB`, `used_activation_checkpointing=False`, `0/120` eval blow-ups.
- **`B6` divergence (`L23, L351, L594`):** Verified directly in `seeds/baselines_B6/seed_{0..4}.json`: `non_finite_loss_step_{417, 252, 252, 317, 272}`, `165/200` ID blow-ups, `58/60` OOD blow-ups.
- **`B2b` HPO (`L311, L594`):** Verified directly in `hpo/B2b_tuning_cert.json`: 25 trials over `{0.0, 0.1, 0.25, 0.5, 1.0}^2`, best `(0.0, 0.0)`, `val_j_les = 0.192432`.
- **X-Ray & `weights_512b_v2.h` (`L466–472`):** Verified directly in `xray_summary.json` & `equations_mhd_v2.tex` (`r_G_max = 0.0`, `bc_max_output_diff = 0.0`, MDL `14,912.86 → 13,812.45` = `1.0797×`, TC `88.26 → 73.07`, Shaw cliff `4.1725×`, `sv_recovery_err = 2.220e-15`, `7` active coefficients, `Pm_t = 0.0154796/0.0086123 = 1.7974 ≈ 1.80`).
- **Parameter & Ablation ratios:** `B5/MHD-64K = 124.00×`, `B4/MHD-64K = 149.76×` (`124–150×` exact!); `Abl-2 +7.62%`, `Abl-3 +9.68%` (`R1-3`) / `+18.99%` (`ALL-40`), `Abl-7 +15.45%` vs `B1`, `MHD-32K/256K` vs `B4/B5` `+4.57%` to `+5.84%` — all **EXACT**.
- **Train-only floors (`L581`) & `tier_lock` (`L246`):** All 8 floors match `mhd_split_manifest.json` verbatim; `MHD-64K 0.0835 < MHD-128K 0.0994` matches `tier_lock.json` verbatim.
- **Training flags (`L594`):** `bf16=True, bs=2, curriculum=[[1,0.3],[2,0.35],[4,0.35]], B7 stage0=64` verified in `seeds/baselines_B{3..7}/seed_0.json` and `run_mhd_campaign.py:1055-1924`.

---

## 5. Equation & Lean 4 Verification Matrix

| Item | Location | Verification Check | Status |
| :--- | :--- | :--- | :---: |
| `eq:hamilton-dual` + reversion/parity | L81–86 | Python exact $\Cl_{3,0}$ check: `B1=-e23`, `B2=+e13`, `B3=-e12`, `B1 B2=B3`, `I^2=-1`, `<x x̃>_0 = Σ x_i^2` | **PASS** |
| `eq:generic` & `eq:etot` | L116–127 | Signs, degeneracy $L\nabla S=0, M\nabla E=0$, $\Etot = \frac{1}{2}\|Z\|_h^2$ exact | **PASS** |
| `prop:skew-rrk2` / `eq:skew-rrk2` | L129–144 | Numerical check ($\tau=0.01, 0.5, 2.0$): $\|\|Z'\|\|^2 - \|\|Z\|\|^2 \le 3.55\times 10^{-15}$ | **PASS** |
| `eq:non-blowup` | L186–190 | Exact match to `Domain.MHD` `mhd_les_global_non_blowup_composed` | **PASS** |
| `omega_Delta`, `U_Delta` | L205 | Exact character-for-character match to `src/models/mhd_cl30_closure.py:191-192` | **PASS** |
| `(S3)` `Lambda_max`, `tau_eff`, `dE_diss` | L223 | Direct vs. cancellation-free check `2.78e-16`; matches `Domain.MHD` (`4/h_grid^2`) *(define `I_loc` inline: `R1-N06`)* | **PASS** (`R1-N06`) |
| `eq:jles` + App. B components & `k_p(t)` | L303–307, 583–591 | Exact character-for-character match to `src/data/mhd_metrics.py:31-32,280-325` | **PASS** |
| `eq:xray-emf`, `eq:xray-psi`, `eq:xray-diss` | L467–471 | Exact match to `equations_mhd_v2.tex` & `xray_summary.json` *(define `\hat{h}_J` etc.: `R1-N06`)* | **PASS** (`R1-N06`) |
| Lean declarations cited in `main.tex` | L194, 547, 576 | Verbatim hits inside `lean/FrontierLab/FrontierLab/`: `mhd_les_forced_energy_budget` (2), `mhd_full_4stage_valid` (5), `mhd_les_global_non_blowup_composed` (2), `mhd_les_global_non_blowup` (3), `V_fd` (56), `divSpec` (40), `divOp` (42), `validMhdStep_witness_ratQ` (1), `mhd_backscatter_witness_ratQ` (2), `orthProj_energy_nonincreasing` (2), `mhd_s3_curlCurl_bound` (6), `curl_h_normSq_le` (3). Spec sum `14+11+34+16 = 75`, `13+3+12+6+2 = 36`, total **`111/111`**. Non-comment hygiene hits inside `FrontierLab/`: **`[]` (0)**. | **PASS** |

---

## 6. `README.md` Cross-Check (`#564` Addendum)

- **Numbers Verified Exact:** All 12 table rows (`B0_spectral..MHD-256K`), `B6 = 98,497` (`393,988 B`), `MHD-64K = 16,198` (`64,792 B`), `+45.42%`, `+12.75%`, `+9.00%`, `124–150×`, `0/200`, `5.97e-14`, `165/200`, `58/60`, all 7 symbolic coefficients & $\mathrm{Pm}_t \approx 1.80$, all 4 Lean 4 kernel timings & counts (`111/111, 75+36, 3,367, 1,167, 3,757`), all bare-metal silicon metrics (`3.105 µs, 76.34×, 29.504 µs, 2.221B pts/s, 350.05×, B*=512, 4,496 B, 0 B, <=2.56e-7`), and ORX spend (`$146.7898 / $150.00, 8.2847 h, $3.2102 margin, +$0.2898 sync delta, 0 active`) match `main.tex` & `EXPERIMENT_AUDIT_R1_R2.md`.
- **§7 Mandatory Disclosures Matrix in `README.md`:** **7/10 full + 1 partial + 2 omitted** → see **`R1-N11`** (`§7(6b)`, `§7(7)`, `§7(8)`), **`R1-N09`** (`B7` `16.2K` → `16.4K`), and **`R1-N10`** (`B4` `2,425,774`, duplicate `†`, Step 1 `SYNC_SHA256SUMS.txt`).
