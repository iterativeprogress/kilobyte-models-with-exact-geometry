# Final Publication & Integrity Audit Certificate

> ## **FINAL CERTIFICATE VERDICT: `SIGN-OFF GRANTED (0 BLOCKER, 0 MAJOR, 0 VISUAL FLAWS, 0 NUMERICAL MISMATCHES, 0 ACTIVE PROJECT GPUs)`**
> All five independent two-round audit tracks (**Pre-Compute Design**, **Quad-Kernel Lean 4 Formal Verification**, **In-Distribution Experiments**, **Full `256³` OOD-1/2 & `100 τ₀` OOD-3 Experiments**, and **NeurIPS-Style Manuscript, Editorial Color Figures, Lean Proofs Guide, arXiv AutoTeX Bundle & Strictly Isolated Blind Round 2 Certification**) completed Round 1 plus strictly isolated Blind Round 2 verification with **0 open `BLOCKER`, `MAJOR`, or `MINOR` defects**. All 6 project ORX cloud instances across Wave 1 and Wave 2 are verified deleted (`0/6` active).

---

## Certificate Header

| Field | Value |
| --- | --- |
| **Locked Paper Title** | *Kilobyte Models with Exact Geometry* |
| **Locked Author & Affiliation** | Gavin Thomas — *Cumming School of Medicine, University of Calgary* |
| **Repository Root** | `/Users/gavin/Desktop/deducing` |
| **Certificate Path** | `/Users/gavin/Desktop/deducing/audits/FINAL_AUDIT_CERTIFICATE.md` |
| **Certificate Timestamp (UTC)** | `2026-12-23T03:07:57Z` |
| **Final Audit Verdict** | **`SIGN-OFF GRANTED (BLIND R2 CERTIFIED PASS)`** |
| **Final PDF Specification** | `paper/main.pdf` — **`13` pages** (`10` pp. main body, flush-top `p.11` References, `2` pp. Appendix `A–D`), US Letter (`612 × 792 pt`), PDF `1.5`, `698,677` bytes |
| **arXiv AutoTeX Bundle** | `paper/arxiv_submission.tar.gz` — `572,071` bytes, `10/10` flat-root files, literal `\pdfoutput=1` line 1, `0` non-ASCII bytes |
| **Compile & Font Integrity** | `tectonic 0.17.0`: `0` errors, **literal `0` stderr warnings**, `0` `.log` warnings, `0` overfull/underfull, `35/35` embedded fonts (`0` Type 3), `0` raster images, `qpdf --check: OK` (`main.pdf` + `6/6` figure PDFs) |
| **Typography & Color Mode** | Pure B&W *Attention Is All You Need* (`arXiv:1706.03762`) layout (`8/8` non-figure pages strictly `max_chroma == 0`, `5/5` figure pages `0` chroma outside figure bands, `hidelinks`) + `6/6` editorial color vector figures |
| **AI Assistance Disclosure** | Explicitly present in both `paper/main.tex` (`p.10`) and `README.md` (`L173–175`), naming **Gemini 4 Neon (XHigh)** and **Gemini Helium (XHigh)** |
| **Open Paper Blockers / Majors / Visual Flaws** | **`0 / 0 / 0`** (R1 + R2 color review + Blind R2 hotfix all verified closed) |
| **Open Lean 4 Errors / Custom Axioms / `sorry`** | **`0 / 0 / 0`** (`111/111` active spec theorems, `4/4` kernels, `0/16` live source hash mismatches, `lean/FrontierLab/README.md` `139/139` links & `112/112` theorem rows verified) |
| **Open Experiment Discrepancies (`R1 ↔ R2`)** | **`0`** (`238/238` ID metrics `max_abs_diff = 1.910e-14`; `4,468/4,468` OOD metrics `max_abs_diff = 1.399e-14`) |
| **Live Active Project ORX Instances** | **`0 / 6`** (`0` of `6` receipt IDs in `audits/orx_receipt.json` active; 1 unrelated user instance `01a2a07e-c48a-7b32-a06f-dae186141221` untouched) |
| **Verified Cumulative ORX Spend** | **`$245.522407`** (`11.929627 h`, `6` deleted instances: Wave 1 `$146.789830` / `8.284722 h` + Wave 2 `$98.732577` / `3.644905 h`) |

---

## Executive Summary of All Five Independent Two-Round Audit Tracks

| Track | Primary Certificate | R1 Findings | R2 / Blind Independent Check | Final Verdict |
| --- | --- | --- | --- | :---: |
| **1. Pre-Compute Design (R1 + R2)** | [`audits/DESIGN_AUDIT_R1_R2.md`](DESIGN_AUDIT_R1_R2.md) | `11 BLOCKER / 9 MAJOR / 6 MINOR` — all closed pre-compute | `ad-r2-sci`: `GO` (`9/9` `N1–N9` `CLEAR`); `ad-r2-eng`: `GO` (`35/35` hard blockers, `3/3` conditional) | **`[DESIGN-GO]`** |
| **2. Quad-Kernel Lean 4 (R1 + R2 + Guide)** | [`audits/TRIPLE_KERNEL_AUDIT_R1_R2.md`](TRIPLE_KERNEL_AUDIT_R1_R2.md) + [`lean/FrontierLab/README.md`](../lean/FrontierLab/README.md) | `0 BLOCKER / 0 MAJOR / 3 MINOR` (non-blocking) | Cold zero-cache replay: `4/4` kernels `EXIT=0`, `Δ=0` across `3,367` consts / `1,492` roots / `3,757` `nanoda` decls; Blind R2 confirmed `0/16` live `.lean` SHA mismatches, `0` forbidden tokens, `139/139` README links & `112/112` theorem rows | **`PASS (4/4)`** |
| **3. ID Experiments & Wave-1 ORX (R1 + R2)** | [`audits/EXPERIMENT_AUDIT_R1_R2.md`](EXPERIMENT_AUDIT_R1_R2.md) | `0 BLOCKER / 4 MAJOR / 2 MINOR` — `6/6 RESOLVED` | Blind from-scratch engine: `238/238` metrics `max_abs_diff = 1.910e-14`, `6/6` SOTA sanity `PASS`, Wave-1 spend `$146.789830` exact | **`SIGN-OFF GRANTED`** |
| **4. Full `256³` OOD-1/2 & `100 τ₀` OOD-3 (R1 + R2)** | [`audits/OOD256_AUDIT_R1_R2.md`](OOD256_AUDIT_R1_R2.md) | `12/12` Hard Gates `PASS`, `0` CRITICAL/HIGH | 100% blind `oa-r2-blind` reconciled **`4,468/4,468`** deterministic metrics (`max_abs_diff = 1.399e-14`, `0` Holm flips across `4` RNG streams), `43/43` `OOD256_WAVE2_SHA256SUMS.txt` OK, `0/660` Metriplectic OOD blow-ups, Wave-2 spend `$98.732577` exact | **`SIGN-OFF GRANTED (12/12)`** |
| **5. Final Manuscript, Figures, Tarball & Repo (R1 + R2 + Blind R2)** | This Certificate (superseding Wave-1 [`PAPER_AUDIT_R2_FINAL.md`](PAPER_AUDIT_R2_FINAL.md)) | R1 (`#685`/`#686`/`#687`): `2 BLOCKER / 13 MAJOR / 21 MINOR` closed; Color R2 (`#708`/`#709`/`#710`): `0 BLOCKER / 5 MAJOR / 8 MINOR` closed | Strictly isolated **`pc-r2-blind`** (`#732`/`#739`) + **`pc-r2-bw`** (`#731`/`#740`): caught & re-verified closure of `fig6` overlap, Table 12 `B5 (ALL)` `+0.23/+0.22`, `fig3(a)` `*`, `fig1(b)` S3 spacing, root `.pytest_cache` -> **`0` open defects** | **`CERTIFIED PASS`** |

---

## Gate 1 — Multi-Round Editorial, Numerical & Visual Closure Summary (`paper-critic-lead`)

### 1.1 Prior Wave-1 Manuscript Lineage
Wave-1 21-page audit records remain preserved for traceability in [`PAPER_AUDIT_R1_NUMS_CITES.md`](PAPER_AUDIT_R1_NUMS_CITES.md) (`11/11` closed, including `degroote1975complexity` DOI fix `10.1016/0020-0190(75)90036-8`), [`PAPER_AUDIT_R1_REFEREE.md`](PAPER_AUDIT_R1_REFEREE.md) (`19/19` closed), and [`PAPER_AUDIT_R2_FINAL.md`](PAPER_AUDIT_R2_FINAL.md).

### 1.2 NeurIPS-Style Rewrite Audit — Round 1 (`pc-r1-nums` `#686` + `pc-r1-slop` `#685` -> `#687`)
- **Closed (`2 BLOCKER`, `13 MAJOR`, `21 MINOR`):**
  - Removed internal version/shorthand leaks (`v2`, `bc diff`, `B0_s`, `trajs`, `0-rt`, `ddof=1`, `Wave-1/2`, `666/666`) across Figures 3–6, prose, and `README.md`.
  - Resolved Appendix A baseline-ID collision (`B1–B9` theorem tags replaced with descriptive Lean groups).
  - Fixed statistical wording (`"seed variance"` -> `"cross-seed SD"`), rounding (`B0_spectral 64³` `d_z = +0.36`, `B0_FD` `g = -1.12`, `B=1` PyTorch `237.051`, `Abl-7` `27.49% below B1`), inequalities (`≤ 2.57×10^{-7}` / `2.564×10^{-7}` vs. raw `2.56415e-7`), qualifiers (`within 1.1% on R1–R3`, `44–46% on ID R1–R3 and OOD-1/2`, `0/440` ID & `0/660` OOD, `B6` per-seed SD, nominal analytical `k_max η_min` vs. realized `1.0154`), and stray prime `\nabla_h \times \bar{\mathbf{u}}'` in Table 9.
  - Replaced `algorithm.sty` (eliminating upstream TeXLive Latin-1 UTF-8 stderr warning -> literal `0` stderr warnings), cut `\texttt{}` clutter (`430 → ~80`), trimmed Abstract (`314 → 174` words), printed `arXiv:` IDs across all 7 arXiv preprints (`22/22` citations), and upgraded Figures 1–6 to restrained editorial color with white halos on `fig3(a)` (`4K`/`32K`/`128K`) and vermilion `B6: 290/300` callout on `fig4(a)`.

### 1.3 Architecture-First Reframe & Color-Figure Review — Round 2 (`pc-r1-nums` `#708` + `pc-r1-slop` `#709` -> `#710`/`#711`)
- **Closed (`0 BLOCKER`, `5 MAJOR`, `8 MINOR`):**
  - Locked final title (*Kilobyte Models with Exact Geometry*), author (`Gavin Thomas`), affiliation (*Cumming School of Medicine, University of Calgary*), and explicit AI Assistance & Verification Disclosure (`Gemini 4 Neon (XHigh)` & `Gemini Helium (XHigh)`).
  - Fixed Table 4 split counts introduced during reframe (`R3a/b (27/7/6)` and `R3c (13/3/4)`, matching `mhd_split_manifest.json`).
  - Trimmed `fig5`/`fig6` height (`-14%`/`-16%`) and widened them on `p.10` with `floatsep=7pt`, harmonized `+0.01548`/`+0.00861` and `1.372e-07`/`2.564e-07`, kept `Theorem 4.1` unbroken on `p.6`, bumped Appendix B to `9pt` (`\footnotesize`), relabeled `fig4(b)` `MHD-512B X-Ray stress`, fixed `fig2` `"111 theorems"`, expanded `Table 6` caption, split dense paragraphs, fixed `$Re_\lambda$` in `README.md`, built `lean/FrontierLab/README.md`, and assembled pure-ASCII `paper/arxiv_submission.tar.gz`.

### 1.4 Strictly Isolated Blind Round 2 + Final Hotfix Verification (`pc-r2-blind` `#732`/`#739` + `pc-r2-bw` `#731`/`#740`)
`pc-r2-blind` and `pc-r2-bw` remained strictly isolated from Rounds 1–2 and audited the locked final build cold from ground truth. They caught and then independently re-verified closure of every remaining item:
1. **`fig6_silicon_hardware.pdf` (`MAJOR` visual overlap — CLOSED & RE-VERIFIED):** Panel `(a)` moved `"B=1: 3.105 µs (76.3× vs PyTorch)"` into open lower-left space (`xytext=(7.5, 0.92)`) with curved amber arrow cleanly meeting `B=1` (`0` arrow-text crossing, `0` marker touch); Panel `(b)` lowered `"B* = 512"` to `y=3.0e8` well below `"Peak: 2.22B pts/s"` (`0` box clipping). Verified directly on 200-DPI rasterized PDF and `p.10`.
2. **`paper/main.tex:626` Table 12 `B5 (ALL)` (`MINOR` rounding — CLOSED & RE-VERIFIED):** Fixed `+0.23 / +0.23` -> **`+0.23 / +0.22`** (`hedges_g_paired = 0.224651` in `ood256_full_stats.json`); programmatic check across Tables 10–12 confirmed **`0` numerical mismatches**.
3. **`fig3_pareto_id.pdf` & `fig1_architecture.pdf` (`MINOR` visual polish — CLOSED & RE-VERIFIED):** Stripped all 3 orphaned `*` from `fig3(a)` (`MHD-64K:`, `64K`, `n = 5 primary`); separated `b̄)` and `· ν_ω, η ≽ 0` cleanly in `fig1(b) S3`.
4. **Repository root `.pytest_cache` (`MINOR` hygiene — CLOSED & RE-VERIFIED):** Removed `/Users/gavin/Desktop/deducing/.pytest_cache`; `0` `.pytest_cache`/`__pycache__`/`.DS_Store` across root and all active directories (`src/`, `experiments/`, `scripts/`, `tests/`, `paper/`, `figures/`).

---

## Gate 2 — Independent Pixel-Level Pure-B&W Text / Editorial-Color Figures & Visual Audit (`pc-r2-bw`)

- **Commands Verified (`exit 0`):**
  - `.venv_paper/bin/python -B scripts/qa_neurips_bw.py --mode paper-bw-figs-color --tex paper/main.tex --check-arxiv-tarball paper/arxiv_submission.tar.gz --dpi 150` -> **`OVERALL: PASS`**
  - `.venv_paper/bin/python -B scripts/qa_neurips_bw.py --mode paper-bw-figs-color --no-compile --tex paper/main.tex --pdf paper/main.pdf --dpi 150` -> **`OVERALL: PASS`**
  - Independent clean-room `tectonic 0.17.0` compile in isolated scratch dir: `RC=0`, **`0` stderr bytes**, `0` `.log` warnings/errors/overfull/underfull/undefined/missing/stray (`??`/`[?]`), `max |pixel diff| = 0` vs. committed `paper/main.pdf` across all `13/13` pages at 200 DPI.
- **PDF & Font Checks:** `13` pages, `612 × 792 pts` (US Letter), PDF `1.5`, `698,677 B`, `qpdf --check: OK` (`main.pdf` + `6/6` figure PDFs), `35/35` embedded non-Type-3 fonts (`0` Type 3, `0` unembedded), `0` raster images (`pdfimages -list` confirms 100% vector), `84` `/Link` annotations all `/Border [0, 0, 0]` (`hidelinks`, zero colored boxes).
- **Exact 200-DPI Pixel Chroma Audit (`max_chroma = max(|R-G|, |G-B|, |R-B|)`):**

| Page | Role / Embedded Figures | `max_chroma` | Chroma `y`-band (pt) | Outside-Band `max_chroma` | Text/Captions/Headings/Page# Chroma | Verdict |
| --- | --- | ---: | --- | ---: | ---: | :---: |
| `p01` | Title (`4pt`/`1pt`), Author, Abstract, §1 | `0` | — | `0` | `0` | **PURE B&W** |
| `p02` | `Figure 1` (`fig2_pipeline.pdf`), §1–§2.2 | `122` | `76.0–176.8` | `0` | `0` | **B&W text + color fig** |
| `p03` | §2.2–§3.1, Prop. 2.1 (flush `□`) | `0` | — | `0` | `0` | **PURE B&W** |
| `p04` | `Table 1`, `Figure 2` (`fig1_architecture.pdf`), §3.1–§3.2 | `151` | `197.3–452.5` | `0` | `0` | **B&W text + color fig** |
| `p05` | `Algorithm 1`, `Table 2`, §3.2–§4 | `0` | — | `0` | `0` | **PURE B&W** |
| `p06` | `Table 3`, `Table 4` (`R3a/b 27/7/6`, `R3c 13/3/4`), unbroken `Theorem 4.1`, §5 | `0` | — | `0` | `0` | **PURE B&W** |
| `p07` | `Table 5`, §5–§6.1 | `0` | — | `0` | `0` | **PURE B&W** |
| `p08` | `Figure 3` (`fig3_pareto_id.pdf`), §6.2–§6.3 | `170` | `74.5–317.9` | `0` | `0` | **B&W text + color fig** |
| `p09` | `Table 6`, `Figure 4` (`fig4_ood256_stability.pdf`), §6.3 Eqs. (8)–(10) | `170` | `259.2–425.2` | `0` | `0` | **B&W text + color fig** |
| `p10` | `Figure 5` (`fig5`), `Table 7`, `Figure 6` (`fig6`), §6.4, §7, AI Disclosure | `170` | `74.2–197.6`, `298.1–415.4` | `0` | `0` | **B&W text + color fig** |
| `p11` | Flush-top single-page `References` (`[1]`–`[22]`, `0` lines above) | `0` | — | `0` | `0` | **PURE B&W** |
| `p12` | `Appendix A` (`Table 8`), `9pt` `Appendix B` (`Table 9`) | `0` | — | `0` | `0` | **PURE B&W** |
| `p13` | `Appendix C` (`Tables 10–12`), `Appendix D` | `0` | — | `0` | `0` | **PURE B&W** |

- **Page-by-Page Visual Inspection:** All `13/13` pages and all `6/6` rasterized vector figure PDFs visually inspected via `read_file` by `pc-r2-bw` (and post-hotfix re-inspected on `p04`, `p08`, `p10`, `p13`, `fig1`, `fig3`, `fig6` by both `pc-r2-bw` and `paper-critic-lead`): **`0` overlaps, `0` clipping, `0` orphaned symbols, `0` broken page wraps**.

---

## Gate 3 — Zero-Hallucination Numbers, Lean 4 Proofs Guide, Pure-ASCII arXiv Tarball & Repo Hygiene (`pc-r2-blind`)

- **Numerical & Citation Parity:** Every table (`Tables 1–12`), inline metric, split count (`37` splits, `276` trajectories, `666/666` disjoint pairs, `R3a/b 27/7/6`, `R3c 13/3/4`), canonical parameter count (`MHD-64K 16,198`, `B3 822,186`, `B4 2,425,774`, `B5 2,008,502`, `B6 98,497`, `B7 16,438`, `MHD-512B_xray 128`), ID & full `256³` OOD + `100 τ₀` statistics, `0/440` ID & `0/660` OOD Metriplectic blow-ups vs. `165/200` & `290/300` `B6`, 7-term `512 B` X-Ray law (`Pm_t = 1.7974 ≈ 1.80`, `r_G = 0.0`, zero gauge drift), and AVX-512/`sm_90` hardware metrics (`3.105 µs`, `29.504 µs` / `2.221B pts/s`, `B* = 512`, `1.372e-7`, `2.564e-7`, `≤ 2.57e-7`) verified exact against raw JSONs in `experiments/raw/`. Bibliography: **`22/22` exact bijection** (`0` undefined, `0` uncited, `7/7` arXiv IDs & `10/10` DOIs printed).
- **Lean 4 Proofs Guide (`lean/FrontierLab/README.md`) & Source Integrity:** `139/139` local links valid (`0` broken), `112/112` theorem rows (`1..111` active spec theorems + `validMhdStep_witness_ratQ`) verified verbatim against live `.lean` line numbers (`0` mismatches, `0` hallucinations), `11/11` module counts match `triple_kernel_audit.json` (`3,367` total, `1,167` theorems, `2,043` defs, `60` unreferenced IR axioms), **`0/16` live `.lean`/Lake SHA-256 mismatches**, and **`0` forbidden tokens** (`sorry`/`admit`/`axiom`/`unsafe`/`native_decide`/`partial`/`opaque`) outside comments across all 13 live `.lean` files.
- **Pure-ASCII & arXiv AutoTeX Tarball (`paper/arxiv_submission.tar.gz`):**
  - **`0` non-ASCII bytes** in repo `paper/{main.tex,neurips_arxiv.sty,references.bib}` and in tarball `{main.tex,neurips_arxiv.sty,references.bib,main.bbl}`.
  - Exact `10/10` flat-root regular files (`main.tex`, `main.bbl`, `neurips_arxiv.sty`, `references.bib`, `figures/fig1..fig6*.pdf`), literal `\pdfoutput=1` on line 1, `0` `../` paths, `0` `.DS_Store`/`._*`, byte-identical `.sty`/`.bib`/`fig1..fig6.pdf` vs. repo.
  - Unpacked clean test-compile (using XeTeX line-1 guard locally since `pdflatex` is not installed on macOS; raw `\pdfoutput=1` targets arXiv `pdflatex` AutoTeX): `rc=0`, `0` stderr/`.log` warnings/errors, `13` US-Letter pages, `698,677 B`, `qpdf --check: OK`, `0` Type 3 fonts, byte-identical `pdftotext` (`52,451` chars) vs. `paper/main.pdf`.
- **AI Assistance & Verification Disclosure:** Verified accurate and complete in both `paper/main.tex` (`p.10`) and `README.md` (`L173–175`).
- **`README.md` & Active Repository Hygiene:** `19/19` local file links + `5/5` anchor links valid (`0` broken, including `lean/FrontierLab/README.md` and `256³`). **`0` stray `__pycache__`, `.pytest_cache`, `.DS_Store`, `._*`, or LaTeX build artifacts** across repository root and all active directories (`src/`, `experiments/`, `scripts/`, `tests/`, `paper/`, `figures/`). `OOD256_WAVE2_SHA256SUMS.txt` verified `43/43 OK`; `archive_phase1/` preserved 100% SHA-256 intact (`ARCHIVE_MANIFEST.txt`).

---

## Gate 4 — Live Read-Only ORX Project-Instance Zero-Active & Cumulative Compute Spend Audit

- **Organization ID:** `01a19e77-33f5-7a11-9ae9-984cff718ca5`
- **Live Read-Only Verification Timestamp (UTC):** **`2026-12-23T03:07:57Z`**

```text
$ orx --no-telemetry instance list 01a19e77-33f5-7a11-9ae9-984cff718ca5
01a2a07e-c48a-7b32-a06f-dae186141221  online        H100_SXM x1  $1.79/hr  root@ssh5.vast.ai:19186
(exit code: 0)
```

- **Active Project Instances (`audits/orx_receipt.json`, `6` receipt IDs):** **`0 / 6` active** (all 6 Wave-1 and Wave-2 sandboxes verified deleted).
- **Unrelated User-Owned Instance Present:** `01a2a07e-c48a-7b32-a06f-dae186141221` (`H100_SXM x1`, `$1.79/hr`) is NOT in `audits/orx_receipt.json` and was strictly left untouched.

### Reconciled Cumulative Compute Ledger (`audits/orx_receipt.json`, Wave 1 + Wave 2)

| Wave | Sandbox ID | GPU / Provider | Created (UTC) | Deleted (UTC) | Elapsed (h) | Rate ($/hr) | Cost (USD) | Status |
| :---: | --- | --- | --- | --- | ---: | ---: | ---: | :---: |
| 1 | `01a29c7d-c5ea-7b57-aa34-45803364c98d` | `2× H100_SXM` (`vast`) | `2026-12-22T06:43:35Z` | `2026-12-22T10:10:58Z` | `3.456389` | `$3.2578` | `$11.260224` | Deleted |
| 1 | `01a29d3c-2607-793c-b2eb-8df2f65b4a31` | `4× H100_SXM` (`vast`) | `2026-12-22T10:11:33Z` | `2026-12-22T10:24:14Z` | `0.211389` | `$7.0050` | `$1.480779` | Deleted |
| 1 | `01a29d43-9df2-7232-af3f-82785bf844f3` | `8× H200_NVL` (`vast`) | `2026-12-22T10:19:42Z` | `2026-12-22T14:56:43Z` | `4.616944` | `$29.0341` | `$134.048827` | Deleted |
| 2 | `01a29fc0-6d44-7e7c-bed1-8920c718b10b` | `4× H100_SXM` (`vast`) | `2026-12-22T21:55:10Z` | `2026-12-22T22:31:28Z` | `0.605000` | `$7.0400` | `$4.259200` | Deleted |
| 2 | `01a29fdf-9631-7546-bc9e-5c013d2fcaab` | `8× H200_NVL` (`vast`) | `2026-12-22T22:29:18Z` | `2026-12-23T00:15:46Z` | `1.774458` | `$28.9434` | `$51.358842` | Deleted |
| 2 | `01a29fdf-efba-7397-bfc4-074d04e005fd` | `8× H200_NVL` (`vast`) | `2026-12-22T22:29:41Z` | `2026-12-22T23:45:37Z` | `1.265447` | `$34.0706` | `$43.114535` | Deleted |
| **Total** | **`6` disjoint sessions** | **Wave 1 + Wave 2** | — | — | **`11.929627`** | — | **`$245.522407`** | **`0/6` Active** |

- **Wave-1 Subtotal:** `$146.789830` (`8.284722 h`, `$3.210170` margin under `$150.00` cap)
- **Wave-2 Subtotal:** `$98.732577` (`3.644905 h`, `$101.267423` margin under `$200.00` cap)
- **Cumulative Total:** **`$245.522407`** (`11.929627 h`, reconciled across `ORX_COMPUTE_RECEIPT.md`, `orx_receipt.json`, and `OOD256_AUDIT_R1_R2.md`)

---

## Gate 5 — Final SHA-256 Artifact Manifest & Co-Signature Sign-Off

### SHA-256 Artifact Manifest (Computed Fresh `2026-12-23T03:07:57Z`)

| Category | Relative Path | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Paper PDF | `paper/main.pdf` | 698,677 | `5c65dcce186130b7ed43081471706be73cc4d26fab55a76a254a2eaade1fb7c8` |
| Paper Source | `paper/main.tex` | 66,250 | `cc77aaaa1870fea1c9397ab657dea9bee7ddf7118aca7e29137d577a6b5dc1ce` |
| Paper Style | `paper/neurips_arxiv.sty` | 9,296 | `69c45c386a757f221725584031d211e3573cfc8274aa33029167258bfbd86fce` |
| Bibliography | `paper/references.bib` | 8,939 | `008f969dd62a9833b5485a8f8fc678724a2cb50fbae02dab8fcbe903d9c157c6` |
| arXiv Tarball | `paper/arxiv_submission.tar.gz` | 572,071 | `045798620f6643a16e93d8c3a30cfa688f2496f6b7a783334d041db65e72f00c` |
| Figure 1 (PDF) | `figures/fig1_architecture.pdf` | 248,142 | `8d060bdf236a24c8be3bb46d75662b8edb855c83763d8fbe6c11a99df9a6efa6` |
| Figure 2 (PDF) | `figures/fig2_pipeline.pdf` | 145,697 | `3e19f4c52f7c02cdeafb2fc2b61f69750920adc46e6d5be4868aae0324ded266` |
| Figure 3 (PDF) | `figures/fig3_pareto_id.pdf` | 45,554 | `34646a182d5fdbe55e628552ec5979df1d1872b817e7eb167e9ac5ad932778f2` |
| Figure 4 (PDF) | `figures/fig4_ood256_stability.pdf` | 36,757 | `c3ead38173cb9bfc925d1b2f6427572ea1a09e871cbac41557dc7d05a160b751` |
| Figure 5 (PDF) | `figures/fig5_ablations_xray.pdf` | 48,879 | `aa86e999676f98ea9b45d1bb173a76f6d721373231a2853248a90a759779e828` |
| Figure 6 (PDF) | `figures/fig6_silicon_hardware.pdf` | 36,721 | `994be0723745f3e7e1424c2b10965df06a4ce333c3e37e5e2bde7a6fb0bac492` |
| Repository README | `README.md` | 15,414 | `5ac898b543a58f5a5b63dd5224e1f5e9ab434b1814f427b77ebb5a9e731c0716` |
| Lean Proofs Guide | `lean/FrontierLab/README.md` | 30,654 | `284cce7de67965fcd83fa90a409171149d28f2fb9e80927ded729bb0c24e988b` |
| Paper QA Verifier | `scripts/qa_neurips_bw.py` | 89,450 | `da65b8aaf1342855957b1c304f19545010eb7b8e6dc52cfc149fe0c6ade45868` |
| Ignore Rules | `.gitignore` | 1,215 | `28982b0785e766c2b55982a20b8a6970083ae7ed9d1b8c043d0466b517ea4039` |
| Audit: Design R1+R2 | `audits/DESIGN_AUDIT_R1_R2.md` | 17,486 | `c683165fc818be9a04fce1b15cc72f2e075fe31f69cc29e39e9f331301d49458` |
| Audit: Lean Quad-Kernel | `audits/TRIPLE_KERNEL_AUDIT_R1_R2.md` | 19,676 | `d8a73a86dbb57132971ca2bdda11e7f0ddde0ed7d64b5ecc160875a5a1ca4074` |
| Audit: ID Experiments R1+R2 | `audits/EXPERIMENT_AUDIT_R1_R2.md` | 44,188 | `8cdb7f2fba00f9b29b2fdd41295e6a2cfa0bbd5ef66bcd500dee042ccd611d18` |
| Audit: Full `256³` OOD R1+R2 | `audits/OOD256_AUDIT_R1_R2.md` | 62,232 | `acce98c54e3505d7fe04f8dd1e1e7bfbc9a720581893a58f9a9e042157694844` |
| Audit: ORX Receipt MD | `audits/ORX_COMPUTE_RECEIPT.md` | 5,949 | `a858f54c7096f1a8fb560081ea2b109b1fd964cb0769aeb502e793dc71d22611` |
| Audit: ORX Receipt JSON | `audits/orx_receipt.json` | 10,982 | `a91911f199362358047b4f5d1818726ec711a43ed80ae7255dedb0e6cbf94762` |
| Audit: Wave-1 Paper R1 Nums | `audits/PAPER_AUDIT_R1_NUMS_CITES.md` | 22,609 | `de12ca54d1824920f2e70ae02722aa750498a585ff83ac64d191dd39c0760474` |
| Audit: Wave-1 Paper R1 Ref. | `audits/PAPER_AUDIT_R1_REFEREE.md` | 31,774 | `d6db172791b6f8fbddf389f2402fe1e8ba03dfacef5d92c9b8355bf1d0df70be` |
| Audit: Wave-1 Paper R2 Final | `audits/PAPER_AUDIT_R2_FINAL.md` | 22,347 | `dbbfac37687af143625b58b11900291a2d8c8c3d7945cfa13861f9f9cc262e38` |
| Manifest: Wave-1 Sync | `experiments/raw/SYNC_SHA256SUMS.txt` | 13,646 | `d78dd0c1ddf276747b32c61476d213622ae4d31ee75ef2d1f3984633d310c7cd` |
| Manifest: Wave-1 Local | `experiments/raw/LOCAL_POST_TEARDOWN_SHA256SUMS.txt` | 1,127 | `ea28244d42dbca7754404883d99b400996a40660c0d7e81095c125e33617ee41` |
| Manifest: Wave-2 `256³` OOD | `experiments/raw/OOD256_WAVE2_SHA256SUMS.txt` | 3,965 | `135240cd71904d24466287261933c2a0b248d7e4fe33a70f7c023774e81272ea` |
| Data: Full `256³` OOD Stats | `experiments/raw/ood256_full_stats.json` | 1,882,884 | `ffe22acaac03de8ac4f62caf5337cb44364ef7e510ba4e167bf685c34d1d2407` |
| Data: Falsification Verdict | `experiments/raw/falsification_verdict.json` | 219,959 | `f33a43bac03450245d4b720c6c8afb8011172a5ca06e4ab290b88e017cb3cdfc` |
| Data: Quad-Kernel Audit JSON | `audits/triple_kernel_audit.json` | 1,676,480 | `542c7249a7bf66db0ac6def53a5e379f5866c7271d7723780ae108846b1921e9` |
| Data: Raw Quad-Kernel JSON | `experiments/raw/triple_kernel_audit.json` | 1,676,480 | `542c7249a7bf66db0ac6def53a5e379f5866c7271d7723780ae108846b1921e9` |
| Data: Stability Stress JSON | `experiments/raw/stability_100t_64_stress.json` | 25,871 | `1ccbaa1e43357eb5b8d397000d6ee7de6fed40f7529d8ef9e53250d5b1c7ef9f` |
| Data: X-Ray Summary JSON | `experiments/raw/xray_summary.json` | 271,705 | `cd76029caaec9f51f443ea1bb919f3aa370083254690beccc04fb2e1efc174a1` |
| Data: HW Bench JSON | `experiments/raw/hw_bench_v2.json` | 18,766 | `3757d2e34930ffaf623c4a31fe490757fe2d7de589248caa82a553668e377aac` |
| Lean Root Module | `lean/FrontierLab/FrontierLab.lean` | 3,272 | `970361627cdf6a5e8a202d82a7d6776e35ba7abae5d94955fd25b36f0b329eee` |
| Lean Leaf Verifier | `lean/FrontierLab/FrontierLabVerify.lean` | 19 | `60f186432b2cc045a65fe6fbdd67d9c88a4fce77555b69e70b3efe4473649b8` |
| Lean MHD Proofs | `lean/FrontierLab/FrontierLab/Domain/MHD.lean` | 157,757 | `e6808f2a5139a93e711c26226f256630d2fd978af6a359f730736f73263dfaf0` |

### Co-Signature Sign-Off Table

| Role / Agent | Scope Certified | Verdict | Timestamp (UTC) |
| --- | --- | --- | --- |
| `audit-design-lead` | Track 1: Pre-compute design (`DESIGN_AUDIT_R1_R2.md`) | **`[DESIGN-GO]`** | `2026-12-22T06:21Z` |
| `triple-lean-lead` | Track 2: Quad-kernel Lean 4 (`TRIPLE_KERNEL_AUDIT_R1_R2.md`, `111/111` theorems) | **`PASS (4/4)`** | `2026-12-22T07:05Z` |
| `audit-exp-lead` | Track 3: ID experiments & Wave-1 ORX (`EXPERIMENT_AUDIT_R1_R2.md`) | **`SIGN-OFF GRANTED`** | `2026-12-22T16:38Z` |
| `ood256-audit-lead` | Track 4: Full `256³` OOD-1/2 + `100 τ₀` OOD-3 (`OOD256_AUDIT_R1_R2.md`, `4,468/4,468` metrics) | **`SIGN-OFF GRANTED (12/12)`** | `2026-12-23T00:43Z` |
| `pc-r1-nums` | Track 5 R1 + R2 color numerical, Lean & `22/22` citation audits (`#686`, `#708`) | **`PASS`** | `2026-12-23T02:29Z` |
| `pc-r1-slop` | Track 5 R1 + R2 editorial, anti-AI-slop, *Attention Is All You Need* & visual QA (`#685`, `#709`) | **`PASS`** | `2026-12-23T02:30Z` |
| `pc-r2-blind` | Track 5 Strictly Isolated Blind R2 zero-hallucination numbers, `lean/FrontierLab/README.md`, pure-ASCII `arxiv_submission.tar.gz`, live ORX (`0/6`) & SHA-256 parity (`#732`, `#739`) | **`CERTIFIED PASS`** | `2026-12-23T03:06Z` |
| `pc-r2-bw` | Track 5 Strictly Isolated Blind R2 clean-room compile (`0` stderr/`.log` warnings), 200-DPI pixel chroma (`8/8` pure B&W + `5/5` zero outside-figure chroma), `13/13`-page visual QA & hygiene (`#731`, `#740`) | **`CERTIFIED PASS`** | `2026-12-23T03:07Z` |
| `paper-critic-lead` | Final Lead Co-Signature & Publication Certification (`Kilobyte Models with Exact Geometry`, `0` BLOCKER / `0` MAJOR / `0` visual flaws / `0` active project GPUs) | **`COUNTER-SIGNED & APPROVED (SIGN-OFF GRANTED)`** | `2026-12-23T03:07:57Z` |

### Final Certification Statement

> I certify that the artifacts identified by the SHA-256 digests above — including the 13-page manuscript [`paper/main.pdf`](../paper/main.pdf) (*Kilobyte Models with Exact Geometry*, Gavin Thomas, Cumming School of Medicine, University of Calgary), the pure-ASCII arXiv AutoTeX submission bundle [`paper/arxiv_submission.tar.gz`](../paper/arxiv_submission.tar.gz), all 6 editorial color vector figures, the verified Lean 4 proofs guide [`lean/FrontierLab/README.md`](../lean/FrontierLab/README.md), and the root [`README.md`](../README.md) — have passed independent multi-round editorial, numerical, formal-proof, visual, pixel-chroma, pure-ASCII, and strictly isolated Blind Round 2 verification. Open `BLOCKER` = `0`, `MAJOR` = `0`, visual flaws = `0`, numerical mismatches = `0`, compiler stderr/`.log` warnings = `0`, active project ORX instances = `0 / 6`, active repo `.pytest_cache`/`__pycache__` = `0`.

---

## Addendum — Final Readability & Hero-README Revision Sign-Off (`final-verify-lead`)

> **ADDENDUM VERDICT (`2026-12-23T14:50:33Z`): `FINAL-VERIFY-PASS (0 BLOCKER, 0 MAJOR, 0 VISUAL FLAWS, 0 BROKEN LINKS, 0 NUMERICAL REGRESSIONS)`**
> Strictly independent cold verification by `final-verify-lead` (`gemini-4-neon-xhigh`) of the final readability, figure-polish, solo-author disclosure, and GitHub Hero-README revision (`#752`).

### Cold Verification Checklist (`PASS` Across All Gates)

- **QA, arXiv Tarball, Pure-ASCII & Pixel-Chroma Gate:**
  - `.venv_paper/bin/python -B scripts/qa_neurips_bw.py --mode paper-bw-figs-color --tex paper/main.tex --check-arxiv-tarball paper/arxiv_submission.tar.gz --dpi 150` -> **`OVERALL: PASS` (`rc=0`)**.
  - `.venv_paper/bin/python -B scripts/qa_neurips_bw.py --mode paper-bw-figs-color --tex paper/main.tex --no-compile --pdf paper/main.pdf --dpi 150` -> **`OVERALL: PASS` (`rc=0`)**.
  - Confirmed `13` US-Letter pages (`612 × 792 pt`, PDF `1.5`, `716,263 B`; `10` pp. main body, flush-top `p.11` References, `2` pp. Appendix `A–D`), literal `0` errors/warnings/stderr warnings/overfull/underfull/stray markers (`52,981` extracted text chars), **`0` non-ASCII bytes** across `paper/main.tex`, `paper/neurips_arxiv.sty`, `paper/references.bib`, and tarball `{main.tex, neurips_arxiv.sty, references.bib, main.bbl}`, **`8/8` non-figure pages pure B&W (`max_diff == 0`)**, `35/35` embedded non-Type-3 fonts (`0` Type 3, `0` raster images via `pdfimages -list`), and `qpdf --check: OK` (`main.pdf` + `6/6` figure PDFs).
  - Tarball `paper/arxiv_submission.tar.gz` (`588,015 B`): `10` flat-root regular files, literal `\pdfoutput=1` on line 1, `0` `../figures/` paths, exact byte-parity vs. repo for `.sty`, `.bib`, and `6/6` figure PDFs; `tarball/main.tex` differs from `paper/main.tex` solely on line 1 (`\pdfoutput=1`) and the 6 `../figures/` -> `figures/` paths.
- **Independent 200-DPI Visual Inspection (`13/13` Pages & `6/6` Standalone Figures):**
  - `fig1_architecture.pdf` (`p.4`): `Rational Rodrigues–Cayley Rotor` FIRST -> `Pin(3)-Linear + Bilinear Grade Products` SECOND; vertical arrow clears `ZERO-LAYERNORM CORE` pill cleanly with crisp arrowhead; S3, S4, and centered bottom strip crisp.
  - `fig2_pipeline.pdf` (`p.2`): uniform card typography, `lean · nanoda_bin`, `4/4 proof kernels`, `CPU↔GPU B*=512` (superscript `*`).
  - `fig3_pareto_id.pdf` (`p.8`): `Trainable FP32 Parameters (log scale)`, neutral slate `multi-seed baseline`, `B6 GENERIC-FNO (4/200 surv.)`, `n_traj = 30; B6: 4`.
  - `fig4_ood256_stability.pdf` (`p.9`): `div_spec(ū, b̄)`, `Rel. ΔE_tot ledger drift`, `tol. (10^-12)`, `OOD B0_spec, B1–B5, B7` (excl. diverged `B6`).
  - `fig5_ablations_xray.pdf` (`p.10`): `MDL: 14,913→13,812 bits (1.08×)` and `Shaw TC: 88.3→73.1 bits (1.21×)` (re-verified exact against `experiments/raw/xray_summary.json`: `1.0797×` and `88.262→73.070 = 1.2079×`), zero clipping or overlap.
  - `fig6_silicon_hardware.pdf` (`p.10`): `B*=512` callout & arrow sit cleanly below PyTorch curve; `Peak` and `Static Binary & Parity` (`.rodata: 4,496 B (512B+4K)`) boxes crisp with zero overlap.
  - Manuscript layout: `p.1` crisp title/Abstract/§1, `p.6` unbroken `Theorem 4.1`, `p.10` solo-author AI disclosure cleanly ends p.10, `p.11` flush-top References, `p.12` crisp Appendix A–B (`k_ref = 2`, updated Table 9), `p.13` Table 11 spacing fixed (`@{\hspace{5.5pt}}`, zero touching numbers).
- **READMEs, Diff Audit, Live Checksums & Repo Hygiene:**
  - `README.md`: `20/20` relative file/`<img>` links tracked in `git ls-files`, `11/11` `#anchor` links resolve to exact ASCII `<a id="...">` targets (`0` broken, `0` non-ASCII), centered hero & solo-author AI disclosure clean.
  - `lean/FrontierLab/README.md`: `139/139` local links tracked in `git ls-files` (`0` broken) and `112/112` theorem rows verified verbatim against live `.lean` lines (`0` mismatches).
  - Executed exact `README.md` checksum commands: Wave-1 (`grep -v 'summary_ood\.' LOCAL_POST_TEARDOWN_SHA256SUMS.txt | shasum -a 256 -c -`) -> **`11/11 OK` (`rc=0`)**; Wave-2 (`shasum -a 256 -c OOD256_WAVE2_SHA256SUMS.txt`) -> **`43/43 OK` (`rc=0`)**.
  - Reviewed full `git diff paper/main.tex` (`374` diff lines): `0` introduced numerical errors, `0` unintended edits, broad-scientist readability glosses & solo-author framing clean.
  - Stray check across repo root and `src/`, `experiments/`, `scripts/`, `tests/`, `paper/`, `figures/`: **`0`** `__pycache__`, `.pytest_cache`, `.DS_Store`, or `._*`.

### Final Revision SHA-256 Digest Table (Computed Fresh `2026-12-23T14:50:33Z`, Superseding Gate 5 Rows for Revised Artifacts)

| Category | Relative Path | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Paper PDF | `paper/main.pdf` | 716,263 | `f1aee6c0e89b49bddc2e95225530d1fec1fbbabf9bc6d3de68594b9cdd64c07e` |
| Paper Source | `paper/main.tex` | 67,088 | `d5dd3eeeda2fbd0c6a888b0bd16c1976a2249b0077cdef34194b1437ecd06334` |
| Paper Style (unchanged) | `paper/neurips_arxiv.sty` | 9,296 | `69c45c386a757f221725584031d211e3573cfc8274aa33029167258bfbd86fce` |
| Bibliography (unchanged) | `paper/references.bib` | 8,939 | `008f969dd62a9833b5485a8f8fc678724a2cb50fbae02dab8fcbe903d9c157c6` |
| arXiv Tarball | `paper/arxiv_submission.tar.gz` | 588,015 | `7fe77a99000b75179b7da7d956fbebc1ce0af3ff4478c6c3e875e472f8d5e742` |
| Repository README | `README.md` | 19,903 | `5250a2b6ef8394f688093beca35a84e114e91da919c9563eb7351594eaf2c8f4` |
| Lean Proofs Guide | `lean/FrontierLab/README.md` | 30,683 | `a96653a20092864f57ec866d4d816defec7be25ca20386287af46295bb3e5164` |
| Figure 1 (PDF) | `figures/fig1_architecture.pdf` | 259,585 | `626ad6b206b0d3843eee07115a865ec87966b1188055ebeb0b7ce0e645aa2e46` |
| Figure 2 (PDF) | `figures/fig2_pipeline.pdf` | 150,546 | `8de5ff8cce96240fdcc41232235fcfbfb10ec389f6385eec48930d2d866d3e93` |
| Figure 3 (PDF) | `figures/fig3_pareto_id.pdf` | 46,081 | `9ffd36b68b6adb57013771bb99024a2d531729d783ad2ebd517c017591b78f0b` |
| Figure 4 (PDF) | `figures/fig4_ood256_stability.pdf` | 36,655 | `792a321b32a2c53b24422950a9aa131a4ae4b18b251e0b9c9d17c8d6dd662e96` |
| Figure 5 (PDF) | `figures/fig5_ablations_xray.pdf` | 49,010 | `becce139cbf196e506d78e5bf9fe749d59997830d8f0489d31fcca36273d595b` |
| Figure 6 (PDF) | `figures/fig6_silicon_hardware.pdf` | 36,898 | `e33fd178dd71f9eefa82c7992dc0dcb4b270f55f2f19e807b42cd23c326cec55` |

### Addendum Co-Signature

| Role / Agent | Scope Certified | Verdict | Timestamp (UTC) |
| --- | --- | --- | --- |
| `final-verify-lead` (`gemini-4-neon-xhigh`) | Independent Cold Verification of Final Readability, Figure Polish, Solo-Author & GitHub Hero-README Revision (`#752`): QA + tarball + pure-ASCII + `8/8` B&W pixel gate, 200-DPI visual audit (`13/13` pp. & `6/6` figs), `README.md` + `lean/FrontierLab/README.md` links/anchors/checksums, `main.tex` diff, and SHA-256 manifest | **`FINAL-VERIFY-PASS (0 BLOCKER / 0 MAJOR)`** | `2026-12-23T14:50:33Z` |
