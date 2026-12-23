# Round 2 Independent Final Post-Revision Paper & Visual Audit

- **Document:** `/Users/gavin/Desktop/deducing/audits/PAPER_AUDIT_R2_FINAL.md`
- **Auditor:** `ap-r2-paper` (Independent Round 2 Final Post-Revision Paper & Visual Auditor; remained untouched throughout Round 1)
- **Reporting To:** `audit-paper-lead`
- **Date (UTC):** `2026-12-22`
- **Targets Audited (Read-Only):**
  - `/Users/gavin/Desktop/deducing/paper/main.pdf` (`21 pages`, US Letter `612 × 792 pts`, PDF `1.5`, `1,968,873 bytes`)
  - `/Users/gavin/Desktop/deducing/paper/main.tex` (`84,045 bytes`)
  - `/Users/gavin/Desktop/deducing/paper/arxiv_style.sty` (`8,606 bytes`)
  - `/Users/gavin/Desktop/deducing/paper/references.bib` (`22` entries, `8,680 bytes`)
  - `/Users/gavin/Desktop/deducing/figures/fig{1..6}_*.{pdf,png,svg}` (`6` vector PDF figures, `0` stray `templates/` or `smoke/` dirs)
  - `/Users/gavin/Desktop/deducing/README.md` (`14,586 bytes`)
- **Final Verdict:** **`CERTIFIED PASS (0 MISTAKES, 0 BROKEN REFS, 0 VISUAL FLAWS)`**

> **Isolation & Hygiene Note:** Zero edits were made to `paper/`, `figures/`, `src/`, `experiments/`, `lean/`, or `README.md`. All commands used `python3 -B` (zero `__pycache__` generated). All scratch build/render/JSON files under `/tmp/ap_r2_*` were deleted upon completion.

---

## 1. Stage 1 — Independent Fresh Build & Automated Tooling Verification

### 1.1 Fresh Clean `tectonic` Rebuild (Isolated `/tmp/ap_r2_tectonic_root/`)
Copied `paper/{arxiv_style.sty,main.tex,references.bib}` and symlinked `figures/` into an isolated directory, then executed `tectonic --keep-logs --print main.tex`:

| Metric | Fresh Rebuild (`/tmp/.../main.pdf`) | Delivered (`paper/main.pdf`) | Status |
| :--- | :---: | :---: | :---: |
| Exit code | `0` | — | **PASS** |
| Page count | `21` | `21` | **PASS** |
| Page size / PDF version | `612 × 792 pts (letter)`, v`1.5` | `612 × 792 pts (letter)`, v`1.5` | **PASS** |
| File size | `1,968,873 bytes` | `1,968,873 bytes` | **PASS** |
| `pdftotext` UTF-8 stream | `68,685 bytes` | `68,685 bytes` (**byte-for-byte identical**) | **PASS** |
| LaTeX errors / undef CS | `0` / `0` | — | **PASS** |
| Undefined refs / cites / mult-labels | `0` / `0` / `0` | — | **PASS** |
| Missing characters / float-too-large | `0` / `0` | — | **PASS** |
| Overfull `\hbox` (total / `> 2.0 pt`) | `0` / `0` | — | **PASS** |
| Underfull `\hbox` (cosmetic only) | `3` (badness `1152–1189`) | — | **INFO** |

*(Raw PDF SHA-256 differs only due to normal PDF timestamp/ID metadata headers; exact byte length and extracted UTF-8 text stream match 100%.)*

### 1.2 Independent PDF, Font, BibTeX, Cross-Ref & Style Audits

| Tool | Result | Adjudicated Notes |
| :--- | :---: | :--- |
| `qpdf --check paper/main.pdf` | **PASS** (`rc=0`) | Zero syntax, xref, or stream errors. |
| `pdffonts paper/main.pdf` | **PASS** | **59/59** fonts embedded & subsetted (`emb=yes, sub=yes`), **0** unembedded, **0** Type 3 bitmap fonts. *(Automated columnar slice in `render_and_inspect_pdf.py` showed `58/59` because `UTACNV+LMRomanCaps10-Regular-Identity-H` overflowed the 36-char dashed column width by 3 chars; right-anchored verification confirmed `yes yes yes` on all 59/59 rows.)* |
| `render_and_inspect_pdf.py` (200 DPI, `--strict`) | **PASS** (after math-glyph triage) | Rendered `21/21` PNGs cleanly; `visual_flags = []` (`0` blank, `0` near-blank, `0` dark, `0` margin clipping; min ink margins `185–200 px` L/R, `94–99 px` T/B @ 200 DPI = generous `~0.93–1.0 in` L/R and `~0.47–0.50 in` T/B margins including running header/footer). `0` hits for `[?]`, `??`, `TODO`, `TBD`, `FIXME`, `XXX`, `NaN`, `undefined`, raw LaTeX leaks, or `Noinstancesinorg`. `No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5` renders cleanly with spaces. The 10 `garbled_control_char` hits (`U+0001`, `U+0010`, `U+0011`, `U+0017`) are standard `lmodern` Type 1C math-extension/symbol glyphs (`\succeq`, `\big(`, `\big)`, `\langle`, `\rangle`, `\cdot`) from the 7 math fonts without `ToUnicode` CMap (`uni=no`) — visually verified razor-sharp on pp. 4, 5, 8, 13, 19. |
| `check_bib_integrity.py` | **PASS** (`rc=0`) | `entries=22, errors=0, warnings=2 \| dup_titles=0, dup_dois=0, dup_arxiv=0, near_dup=0`. Only 2 static warnings on `sulskis2026generic` (rolling TMLR journal lacks `volume`/`pages`, normal). Canonical `degroote1975complexity` DOI `10.1016/0020-0190(75)90036-8` verified exact (`90007-3` absent). |
| `check_latex_log_and_style.py` | **PASS** (`rc=0`) | `errors=0, undef_cs=0, undef_ref=0, undef_cite=0, mult_lbl=0, missing_char=0, pkg_font_warn=0, float_large=0, overfull_hbox=0 (>2.0pt: 0)`. `figs=6, tabs=13, missing_cap=0, missing_lbl=0, unref=0, broken_img=0, undef_ref_static=0, dup_lbl=0, placeholders=0`. `sentences=301, avg_words=18.98`, `overclaim_flags=0 (needs_review=0)`. Single `long(>50w)` hit at `main.tex:440` is a splitter false positive spanning 7 short sentences (`<= 19` words each) joined across decimals/math; the 4 `jargon_walls` (`L58, L493, L495, L541`) are brand/tier tags (`AMD`, `EPYC`, `NVIDIA`, `NVL`, `MHD-64K`, `MHD-512B`, `MHD-32K`, `MHD-256K`). |
| `r2_diff_and_patch_verifier.py` (`--strict`) | **PASS** (`rc=0`) | `high_regressions=0, warn_regressions=0`. `54` unique labels (`0` dups), `65` refs (`0` undef), `38` cites / `22` bib entries (`0` undef, `0` dup, `0` unused), `6/6` `\includegraphics` resolved to vector PDFs (`PASS`). |
| `README.md` link & directory hygiene check | **PASS** | `9/9` local relative links exist on disk (`missing=[]`). `paper/` contains strictly `{.gitkeep, arxiv_style.sty, main.pdf, main.tex, references.bib}` (zero stray `.aux`/`.log`/`.blg`). `figures/` contains strictly `{.gitkeep, fig1..fig6*.{pdf,png,svg}}` (zero `smoke/` or `templates/`). `audits/paper_audit_tools/` has zero `__pycache__/`. |

---

## 2. Full 21/21-Page Visual Inspection & Updated Figures QA

Every single page of `paper/main.pdf` (`page_01.png` .. `page_21.png`, 200 DPI) plus full-resolution `figures/fig1_architecture.png`, `fig2_pipeline.png`, `fig4_stability_conservation.png`, and `fig5_ablations_xray.png` were inspected directly via `read_file`:

| Page | Verdict | Visual QA Observations |
| :-: | :---: | :--- |
| **p. 1** | **PASS** | Balanced **3-line title** (zero orphan word), clean `ABSTRACT` card completely on Page 1, crisp opening of `1 Introduction`. |
| **p. 2** | **PASS** | Clear motivation, balanced spacing, `1.1 Positioning Relative to 2023--2026 Prior Art`. |
| **p. 3** | **PASS** | `1.2 Contributions`, crisp amber `Pre-Registered Hypothesis Outcome: FALSIFIED` box, `2 Mathematical Foundations` + mirror-reflection intuition (`2.1`). |
| **p. 4** | **PASS** | **Figure 1** (`fig2_pipeline.pdf`): no redundant `Figure 1 |` internal banner, Stage 3 **`147/147 H200 files synced at teardown`**, Pillar 3 **`139 H200 + 13/13 local SHA-256 · 109/109 JSON`**, **`SIGN-OFF GRANTED · FALSIFIED logged`**. Eq. (1)–(2) razor-sharp. |
| **p. 5** | **PASS** | **Table 1** crisp with complete shorthand gloss (`m/d`, `Howell--Lafon`, `M_2(C)`, `Var. C`, `---`), "local energy battery" analogy for `r`, Eq. (3), **Prop. 2.1** (ordered field `F`, instantiated over `Q` in Lean 4; explicit `‖v_1‖_h^2 = 0` branch in Eq. (4) & Proof), `2.3` opens cleanly. |
| **p. 6** | **PASS** | **Table 2** quad-kernel cold replay (`3,367` consts, `1,492` roots, `3,757` decls, `4/4 PASS`), **Theorem 2.2** Eq. (5) + Proof scope and fidelity note cleanly laid out. |
| **p. 7** | **PASS** | **`Core Breakthrough in Plain Terms`** callout box immediately opens §3 (outstanding readability!), `3.1` separates `h_grid` vs `Δ_cut`, defines `s_{Re}, s_{Rm}, s_{Pm}`, `c_e=0.005, c_q=0.05` (no unsourced `6–9%/91.4%`), `3.2` begins cleanly. |
| **p. 8** | **PASS** | **Figure 2** (`fig1_architecture.pdf`): razor-sharp vector schematic, **`Π ≷ 0 active`** (bidirectional confirmed in `make_schematics.py:148`), **`div_spec ≤ 1.24×10⁻¹⁶`**, **`ZERO LAYERNORM`**, exact 5-dp **`0.01548` / `0.00861`** in Panel (d), exact silicon numbers in Panel (e). Inline `I_loc` defined cleanly in `(S3)`. |
| **p. 9** | **PASS** | **Algorithm 1** spotless (`▷ (S4) 1 FFT` single line), **Table 3** Pareto ladder (`128..62,294` f32, `512 B..249,176 B`), `4.1` DNS benchmark (`0.001707` CFL diff), `4.2` starts cleanly. |
| **p. 10** | **PASS** | **Table 4** DNS regimes (`R3c Pm=4`, `OOD-2b Pm=8` Batchelor note), `B2b -> (0.0, 0.0)`, `B6 = 98,497` real `f32`, `#462` `$146.7898 / $150.00` ORX summary, `5` heading opens cleanly. |
| **p. 11** | **PASS** | **Table 5** (21 rows × 11 cols, zero clipping, `B2b` `2` params `n=1`, `B4` `2.43M` pre-OOM, `B6` `98,497`, `Abl-1` `+148`), `5.1` 3 disclosures, **`3.6–6.2×`** (`6.21×` unrounded) SD ratio. |
| **p. 12** | **PASS** | **Table 6** (`100,000` MC resamples, `100,001` denom, exact `16`/`2,048` for `B6`, `seed=2026`), **Table 7** DNS-OOD (`6/11` flushed), `5.2` clearly separates `dns_referenced=false` stress test. |
| **p. 13** | **PASS** | **Figure 3** (`fig3_pareto_id.pdf`): clear `4K` label, forest plot crisp, caption reconciles `falsification_verdict.json` (`0.0290/0.0628`) vs Table 6 (`0.0293/0.0640`), raw unadjusted `p` on `B0/B2a`, `B6 n_traj=4`. `5.3` + **Eqs. (7)–(9)** crisp. |
| **p. 14** | **PASS** | **Table 8** (`fp64_st./fp32_cl.` glossed + all `6` remaining `32³`-only runs listed = `19/19` accounted!). **Figure 4** (`fig4_stability_conservation.pdf`): Panel (b) has exact **`y=0` `×` marker** (ZERO stub bar!) + clean `0% (t=5)` pill + vertical **`B5 only`** label on yellow DNS-OOD bar! All 4 normalized symbols, 4 pruned `0.0000` terms, and `10^{-4}` floor defined cleanly below! |
| **p. 15** | **PASS** | **Figure 5** (`fig5_ablations_xray.pdf`): Panel (a) **`0.0988`** clears right whisker cap cleanly, `+54.9%` white pill over `B1`; Panel (b) **`ℰ: ĵ_h (current)`** exact! **Table 9** stays cleanly inside `5.4` (`192T` OpenMP fork-join note at `B=256`). |
| **p. 16** | **PASS** | **Figure 6** (`fig6_silicon_hardware.pdf`): flawless hardware inversion, stays cleanly in `5.4` (**does NOT split References!**). `6 Honest Limitations` (`Re_λ` includes `R3c 25–34` and `OOD-2b 28–38`, `IEEE-754 floating-point`) + `7 Scientific Impact and Conclusion`. |
| **p. 17** | **PASS** | Clean closing paragraph, `Reproducibility Statement` (`139/147 SYNC_SHA256SUMS.txt ... 7 post-teardown ... 1 .manifest.lock`), **References `[1]`–`[10]`** uninterrupted. |
| **p. 18** | **PASS** | **References `[11]`–`[22]`** uninterrupted; `[20] de Groote` prints exact **`doi: 10.1016/0020-0190(75)90036-8`**. |
| **p. 19** | **PASS** | **Appendix A** + **Table 10** cleanly inside App. A (`3,367, 1,167, 2,043, 60, 25, 47, 25` exact); **Appendix B** formulas (`k_0=2`, `J_LES` components) crisp and unclipped. |
| **p. 20** | **PASS** | Hyperparameters, `physics_aligned_multiscale` loss, `21` `gamma2_chirality` buffers, `Abl-1` `+148`, **Table 11** (14-row Notation Summary Table, spotless!), **Appendix C** bare-metal ELF/Mach-O/stress parity. |
| **p. 21** | **PASS** | **Appendix D** + **Table 12** (`ALL-40` paired) + **Table 13** (ORX receipt, properly spaced `No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5.`) + `16` failure items (`6` categories) + Reproducibility checklist (`139/147`, `13/13`, `109/109`, `238/238`). **Balanced ~85%-full final page!** |

**Standalone Updated Figures Confirmed (`figures/*.png`):**
- `fig1_architecture.png`: Crisp vector schematic, exact `0.01548`/`0.00861`, `Π ≷ 0 active`, `div_spec ≤ 1.24×10⁻¹⁶`, zero overlaps.
- `fig2_pipeline.png`: Crisp vector flowchart, Stage 3 `147/147 H200 files synced at teardown` reconciled with Pillar 3 `139 H200 + 13/13 local SHA-256 · 109/109 JSON` and `SIGN-OFF GRANTED · FALSIFIED logged`.
- `fig4_stability_conservation.png`: Exact `0`-height `×` marker at `y=0` with `0% (t=5)` pill; explicit `B5 only` label inside yellow DNS-OOD bar; crisp precision-split & `dns_referenced=false` footnote.
- `fig5_ablations_xray.png`: `0.0988` clears CI whisker cap; `ℰ: ĵ_h (current)` accurate; `+54.9%` pill clears dashed `B1` line. *(Bar chart displays rounded 4-dp `+0.0155`/`+0.0086` consistently across all 7 bars while `fig1` and Eq. (9) print exact 5-dp `0.01548`/`0.00861`; `Pm_t = 1.80` matches both.)*

---

## 3. Stage 2 — Complete Round 1 Issue Closure Matrix (`30/30 CLOSED`, Zero Regressions)

### 3.1 `PAPER_AUDIT_R1_NUMS_CITES.md` (`11/11 CLOSED`: `1 BLOCKER`, `4 MAJOR`, `6 MINOR`)

| ID | Sev | Verification Evidence | Status |
| :--- | :---: | :--- | :---: |
| `R1-N01` | `BLOCKER` | `paper/references.bib:33` and `main.pdf` p. 18 `[20]` carry canonical `10.1016/0020-0190(75)90036-8`; wrong `90007-3` absent. | **CLOSED** |
| `R1-N02` | `MAJOR` | `main.tex:215` removes unsourced `6–9%` and `91.4%`; cites only verified `c_e=0.005, c_q=0.05` (`mhd_stepper_v2.py:482-483`). | **CLOSED** |
| `R1-N03` | `MAJOR` | `main.tex` §6 (p. 16) reports `Re_λ ≈ 43–67` (`Pm ≤ 1` ID), `25–34` (`R3c, Pm=4`), `79–108` (`OOD-1`), `28–38` (`OOD-2b, Pm=8`). | **CLOSED** |
| `R1-N04` | `MINOR` | `main.tex` §5.1 (p. 11) reports `$3.6\text{--}6.2\times$` with explicit unrounded `0.010333/0.001664 = 6.21×`. | **CLOSED** |
| `R1-N05` | `MINOR` | `main.tex` Table 6 caption (p. 12) states `100,000` MC resamples, denominator `100,001`, exact enumeration `16` (`R1–R3`) / `2,048` (`ALL-40`). | **CLOSED** |
| `R1-N06` | `MINOR` | `I_loc := ⟨z̄, D_θ z̄⟩_h` defined at `(S3)` (p. 8); `ĵ_h, ω̂_h, b̂, ĥ_J, ĥ_k`, 4 pruned `0.0000` terms, and `10^{-4}` floor defined below Eq. (9) (p. 14). | **CLOSED** |
| `R1-N07` | `MINOR` | `div_spec ≤ 1.24×10⁻¹⁶` stated on ID (§5.1, p. 11) vs `6.25×10⁻¹⁷` (`100 τ₀`, p. 12); `fig2` Stage 3 harmonized to `147/147 H200 files synced at teardown`; `fig1` prints `0.01548`/`0.00861`. | **CLOSED** |
| `R1-N08` | `MINOR` | Rolling TMLR `sulskis2026generic` missing `volume`/`pages` is standard; `Howell--Lafon` glossed in Table 1; all 6 figures, 13 tables, 22/22 bib entries have `0` undefined / `0` unreferenced / `0` uncited. | **CLOSED** *(TMLR note)* |
| `R1-N09` | `MAJOR` | `README.md:24` fixes `B7` from `16.2K` to exact **`16,438`** (`16,438` also in Table L46). | **CLOSED** |
| `R1-N10` | `MINOR` | `README.md:43,45,52,127–129` uses exact `B4 = 2,425,774` (`~2.43M` gone), distinct `†` (`B4` OOM) vs `‡` (`B6` `98,497`), and documents `139/147` `SYNC_SHA256SUMS.txt` + `7` re-hashed + `1` `.manifest.lock` removed in Step 1. | **CLOSED** |
| `R1-N11` | `MAJOR` | `README.md:24,155–159` adds all 3 missing §7 disclosures (`inherited` ablation HPO, `0.001707` CFL diff, `short_horizon_rel_l2 = null`) + `falsification_verdict.json` (`0.0290/0.0628`) vs `seed=2026` (`0.0293/0.0640`) vs blind R2 (`0.0278/0.0695`) note (**10/10 §7 parity**). | **CLOSED** |

### 3.2 `PAPER_AUDIT_R1_REFEREE.md` (`19/19 CLOSED`: `0 BLOCKER`, `8 MAJOR`, `11 MINOR`)

| ID | Sev | Verification Evidence | Status |
| :--- | :---: | :--- | :---: |
| `R1-R01` | `MAJOR` | `fig2_pipeline.{svg,pdf,png}` Stage 3 updated to `147/147 H200 files synced at teardown`, harmonized with Pillar 3. | **CLOSED** |
| `R1-R02` | `MAJOR` | `fig4_stability_conservation.{pdf,png}` Panel (b) uses exact `y=0` `×` marker + `0% (t=5)` pill + explicit `B5 only` vertical label. | **CLOSED** |
| `R1-R03` | `MAJOR` | Plain-English mirror-reflection intuition (`2.1`, p. 3), "local energy battery" analogy (`2.2`, p. 4–5), and full Table 1 shorthand gloss (p. 5). | **CLOSED** |
| `R1-R04` | `MAJOR` | `Core Breakthrough in Plain Terms` callout opens §3 immediately before §3.1 (p. 7). | **CLOSED** |
| `R1-R05` | `MAJOR` | Fig. 3 caption (p. 13) explicitly reconciles `falsification_verdict.json` (`0.0290/0.0628`) vs Table 6 (`0.0293/0.0640`), raw `p` on `B0/B2a`, and `B6 n_traj=4`. | **CLOSED** |
| `R1-R06` | `MAJOR` | `main.tex:130` writes `"any ordered field F (instantiated concretely over Q in Lean 4)"`; `main.tex:145` proves the `‖v_1‖_h^2 = 0` (`γ_rev = 0 ⇒ Z' = Z`) branch explicitly. | **CLOSED** |
| `R1-R07` | `MAJOR` | `s_{Re}, s_{Rm}, s_{Pm}` + `Π_{Re}, Π_{Rm}` (`main.tex:215`), `I_loc` (p. 8), and `ĥ_J` / `ĵ_h` / `ω̂_h` / `b̂` / `ĥ_k` (p. 14) all explicitly defined. | **CLOSED** |
| `R1-R08` | `MINOR` | `placeins` loaded in `arxiv_style.sty`, `≥ 5` `\FloatBarrier` guards keep Table 9 & Fig. 6 in §5.4, References unbroken (pp. 17–18), Tables 10–13 in their own appendices, final p. 21 ~85% full. | **CLOSED** |
| `R1-R09` | `MINOR` | Balanced 3-line title on Page 1; zero single-word orphan; Abstract remains cleanly on Page 1. | **CLOSED** |
| `R1-R10` | `MINOR` | All 6 real `>50w` sentences and `JADE/SVD/TC/MDL` cluster split (`avg_words=18.98`); `IEEE-754 floating-point` and `electromotive force (EMF)` glossed. | **CLOSED** |
| `R1-R11` | `MINOR` | `0.0988` label in `fig5a` cleanly clears error-bar cap; all 6 figures legible at 200 DPI US Letter print width. | **CLOSED** |
| `R1-R12` | `MINOR` | Table 8 glosses `fp64_st./fp32_cl.` and explicitly lists the remaining 6 `32³`-only passing runs (`MHD-32K_seed0`, `B3_seed0`, `B7_seed1..4`; `13+6=19`). | **CLOSED** |
| `R1-R13` | `MINOR` | `ϵ_Δ = 10^{-6}`, `ω_rms`, `physics_aligned_multiscale` loss, `21` `gamma2_chirality` buffers, `Abl-1` `+148` affine params, and `192T` OpenMP fork-join note at `B=256` all present. | **CLOSED** |
| `R1-R14` | `MINOR` | `main.tex` Reproducibility Statement (p. 17) & App. D checklist (i) (p. 21) report exact `139/147 SYNC_SHA256SUMS.txt` (`0` immutable mismatches, `7` re-hashed in `LOCAL_POST_TEARDOWN_SHA256SUMS.txt`, `1` `.manifest.lock` removed). | **CLOSED** |
| `R1-R15` | `MINOR` | Compact 14-row Notation Summary Table (`tab:notation`, Table 11, p. 20) added; Abstract fits cleanly on Page 1. | **CLOSED** |
| `R1-R16` | `MINOR` | Intentional placeholder `\author{Deducing Research Swarm}` retained for internal audited preprint (reminder noted below for public arXiv upload). | **CLOSED** *(pre-upload note)* |
| `R1-R17` | `MAJOR` | `README.md:83,157` adds explicit **Formal-to-Runtime Scope Boundary** (ordered-field algebra only, not IEEE-754 / continuous PDE / bit-exact CUDA; `hS1, hS2b, hS4`; `V_fd.divOp` vs `divSpec`; finite-horizon linear `O(T_n)` `B8b`). | **CLOSED** |
| `R1-R18` | `MINOR` | `README.md` fixes `B7 = 16,438`, `B4 = 2,425,774`, distinct `†`/`‡`, `139/147 + 7 + 1`, `0.001707`, `short_horizon_rel_l2 = null`, and inherited ablation HPO. | **CLOSED** |
| `R1-R19` | `MINOR` | `README.md` adds plain-English opening hook, 2-line symbol legend under the 7-term law, and `.venv_paper/bin/python` + `scripts/build_and_qa_paper.py` in Repro Steps 5–6. | **CLOSED** |

### 3.3 Non-Blocking Pre-arXiv Upload Reminders (Informational Only)
1. Replace placeholder `\author{Deducing Research Swarm}` (`paper/main.tex:12`) with real author/affiliation metadata prior to public arXiv upload (`R1-R16`).
2. Optional BibTeX polish: the current bibliography style does not print `eprint`/`archivePrefix` fields visibly for preprint entries `[8], [9], [15], [16], [19]` (all verified real in `references.bib`); enabling `arXiv:` rendering is optional if submitting via arXiv's BibTeX pipeline.

---

## 4. Final Verified SHA-256 Artifact Manifest

| Artifact | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `paper/arxiv_style.sty` | `8,606` | `4a702ed250b953b016d09ebe7a25d143e39b1742270bd2ee7be675fe107328b8` |
| `paper/main.tex` | `84,045` | `344ba7e3c826b254ffd9e2752cf75313280ca9c98a87d4f8f67c58ebece105b5` |
| `paper/references.bib` | `8,680` | `09f1870aa653ac5132a1a4bd6a0d19d768c1eb084617702991663bb7085108dd` |
| `paper/main.pdf` | `1,968,873` | `930e93a04f4a5fdb866d388375b5f6826472732e93b0817854f2142f4bb7940d` |
| `README.md` | `14,586` | `7828f89e506b008202eb8bef73f49d0839c070a8bd129696b136c2d6c7f7bacb` |
| `figures/fig1_architecture.pdf` | `696,503` | `be9ab9b550146df7b2870e0d07581ddaa9a2ef46c35e5f456679daf85e939bcc` |
| `figures/fig1_architecture.png` | `1,022,169` | `39ad1005360e2468d7211e60eacb979c46a2616600282d677b19ab717e57ba19` |
| `figures/fig1_architecture.svg` | `65,086` | `2b4585222e4f459728dd051ec26b6064873621bbf43b8c6b7fec558d00f24bd3` |
| `figures/fig2_pipeline.pdf` | `803,306` | `22398711dc88e36837f2a02209fb8cc9e1ee58ef4bb0e71bd5d1ac1a74c89592` |
| `figures/fig2_pipeline.png` | `922,811` | `4ef3776a7e8af6883be675b46f90b9eb96ba741bda1d623326b353d6d30ee480` |
| `figures/fig2_pipeline.svg` | `36,054` | `e65ed74fa1cab7eb186cde17682c80ad89d6dd5641c746f0b4b747376f7f6fd0` |
| `figures/fig3_pareto_id.pdf` | `63,922` | `0b0fd1792aa8e918e22cab4df3a38091781a2cae2e729c4e0bf38402d2b681fb` |
| `figures/fig3_pareto_id.png` | `480,461` | `34ada44bd093b841e31356d8c5adc9b94459e727e7390ece96ee3b4831a32082` |
| `figures/fig4_stability_conservation.pdf` | `41,664` | `7820b231eb02c224adda30c9315333fe37490e00bbf3938318e59d810486319e` |
| `figures/fig4_stability_conservation.png` | `261,327` | `0c4e1c91ca05980fc8f5064b2490745b9958fbf3a07786de464a7a1c650531dc` |
| `figures/fig5_ablations_xray.pdf` | `55,306` | `697846250cc631411dd69ec323b9779ddb0ad24de5e7d3c2cf6207bda1aef868` |
| `figures/fig5_ablations_xray.png` | `228,839` | `ac558e8aa5027eff491b8e3c1a67b79ba0e2f86685ff813aa710c535d65a5258` |
| `figures/fig6_silicon_hardware.pdf` | `36,091` | `16486a10a5060da1bd910298882fa5ac270ea67da128bff8faeb06bcc64c134e` |
| `figures/fig6_silicon_hardware.png` | `243,195` | `aecabc562c5c9fc7a0f11a49089c7cc0ff490246742f156925343d58f40ad290` |

---

## 5. Final Independent Sign-Off

**Verdict:** **`CERTIFIED PASS (0 MISTAKES, 0 BROKEN REFS, 0 VISUAL FLAWS)`**

- **0** compilation errors, **0** undefined refs/cites/labels, **0** unused BibTeX entries, **0** duplicate entries, **0** wrong DOIs, **0** placeholders.
- **59/59** embedded subsetted fonts, **0** Type 3 bitmap fonts, **0** overfull `\hbox`, `qpdf --check` OK.
- **21/21** PDF pages and **4/4** revised standalone figures visually verified clean with zero overlaps, zero clipping, zero orphaned headings, uninterrupted References, and balanced final page.
- **30/30** Round 1 audit items closed (**1/1 `BLOCKER`, 12/12 `MAJOR`, 17/17 `MINOR`**), **10/10** §7 honest disclosures present in both `paper/main.tex` and `README.md`, **0** regressions.

**Signed:** `ap-r2-paper` — Round 2 Independent Final Post-Revision Paper & Visual Auditor
