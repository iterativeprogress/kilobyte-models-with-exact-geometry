# Kilobyte Models with Exact Geometry

**Author:** Gavin Thomas (Cumming School of Medicine, University of Calgary)

[![Quad-Kernel Lean 4](https://img.shields.io/badge/Quad--Kernel%20Lean%204-111%2F111%20PASS-1D3557)](#quad-kernel-lean-4-formal-verification)
[![Kernels](https://img.shields.io/badge/Kernels-lean%20%C2%B7%20nanoda%20%C2%B7%20lean4checker%20%C2%B7%20lean4lean-2A9D8F)](#quad-kernel-lean-4-formal-verification)
[![Sorry / Axioms](https://img.shields.io/badge/Sorry%20%2F%20Custom%20Axioms-0-1D3557)](#quad-kernel-lean-4-formal-verification)
[![OOD Blow-ups](https://img.shields.io/badge/Metriplectic%20OOD%20Blow--ups-0%2F660-2A9D8F)](#out-of-distribution-benchmark-256³-ood-12--100-τ₀-ood-3)
[![Cloud GPUs](https://img.shields.io/badge/Active%20GPUs-0%20%C2%B7%20%24245.52%20Total-5C6B73)](#verification-reports-and-compute-summary)

A domain-general, $\mathrm{Pin}(3)$-equivariant, zero-`LayerNorm` **Metriplectic $\mathrm{Cl}_{3,0}$ operator** architecture combining a rational Rodrigues–Cayley rotor, a skew-reversible / positive semidefinite (PSD) dissipative splitting linked through a non-negative local reservoir $e_{\mathrm{sgs}} = \frac{1}{2}r^2$, a Principal-Axis X-Ray symbolic compiler, and **75 domain-general Lean 4 theorems** verified across four independent kernels. As its flagship worked example, we instantiate the framework on **3D incompressible resistive and strongly helical magnetohydrodynamics (MHD)** (**36 domain theorems**, **111/111** total), distilling a 7-term, 512-byte law compiled to bare-metal AVX-512 and Hopper `sm_90` CUDA kernels.

- **Preprint PDF (NeurIPS 2017 arXiv Style, Editorial Color Figures):** [`paper/main.pdf`](paper/main.pdf)
- **LaTeX Source & Style:** [`paper/main.tex`](paper/main.tex), [`paper/neurips_arxiv.sty`](paper/neurips_arxiv.sty), [`paper/references.bib`](paper/references.bib)
- **Pipeline & Architecture:** [`figures/fig2_pipeline.png`](figures/fig2_pipeline.png), [`figures/fig1_architecture.png`](figures/fig1_architecture.png)

![Metriplectic Cl(3,0) Architecture](figures/fig1_architecture.png)

---

## Highlights

- **Domain-General Geometric Architecture:** Grade-pure $\mathrm{Cl}_{3,0}$ multivectors enforce exact $\mathrm{Pin}(3)$ rotation and mirror-parity equivariance without `LayerNorm`, pairing a rational Cayley–Rodrigues rotor with a skew-symmetric reversible bracket (Skew-RRK2) and a PSD curl-curl dissipation bracket linked by $e_{\mathrm{sgs}} = \frac{1}{2}r^2 \ge 0$.
- **Quad-Kernel Lean 4 Proofs:** **111/111** active specification theorems (**75 core** + **36 MHD**, pure `Init`, without Mathlib or `sorry`) replayed from an empty cache across `lean v4.14.0`, `nanoda_bin v0.4.33` (`3,757` declarations), `lean4checker`, and `lean4lean`.
- **Zero Blow-Ups Across ID and Full 256³ OOD:** All seven Metriplectic models (`11` seeds) complete **440/440** ID rollouts (**200/200** for `MHD-64K`, drift `≤ 5.97e-14`) and **660/660** OOD rollouts (drift `7.47e-14–8.01e-14`, `max div_spec ≤ 1.67e-16`), while `GENERIC-FNO` (`B6`) diverges on **165/200** ID and **290/300** OOD rollouts.
- **Symbolic Plasma Law (`MHD-512B_xray`):** Principal-Axis X-Ray distillation extracts a **7-term, 512-byte** closed-form law ($\mathrm{Pm}_t \approx 1.80$, `r_G = 0.0`, zero gauge output drift) requiring zero retraining.
- **Bare-Metal Silicon Execution:** Zero-heap C11 AVX-512 reaches **`3.105 µs`** at `B=1` (**`76.34×`** PyTorch CPU); Hopper `sm_90` CUDA reaches **`29.504 µs` / `2.221B pts/s`** at `B=65,536` (**`350.05×`** PyTorch CPU), crossover `B* = 512`, read-only `.rodata` `4,496 B`, `.bss = 0 B`, parity `≤ 2.57e-7`.

---

## In-Distribution Benchmark (20 τ₀, J_LES Lower Is Better)

| Model | Params (f32) | `n` | Stepper Precision | R1–R3 Mean ± Sample SD | ALL-40 | Blow-ups |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `B0_spectral` (no model) | 0 | 1 | fp32 | 0.1252 | 0.1105 | 0/40 |
| `B0_FD` (no model, FD) | 0 | 1 | fp32 | 0.1373 | 0.1283 | 0/40 |
| `B1` / `B2b` (Dyn. Smag. / Mixed→`B1`) | 0 / 0 (2 val) | 1 | fp32 | 0.1810 | 0.1925 | 0/40 |
| `B2a` (unclipped structural) | 0 | 1 | fp32 | 0.1694 | 0.1532 | 0/40 |
| `B3` (3D FNO) | 822,186 | 3 | fp32 | 0.1132 ± 0.0061 | 0.0965 | 0/120 |
| `B4` (3D CNextU-Net, pre-OOM†) | 2,425,774 | 3 | fp32 | 0.0978 ± 0.0060 | 0.0794 | 0/120 |
| `B5` (3D Swin) | 2,008,502 | 3 | fp32 | 0.0978 ± 0.0101 | 0.0836 | 0/120 |
| `B6` (`GENERIC-FNO`, surv.‡) | 98,497 | 5 | fp32 | 0.0361 ± 0.0036* | 0.0625* | 165/200 |
| `B7` (Unconstrained Cl(3,0)) | 16,438 | 5 | fp32 | 0.1086 ± 0.0103 | 0.0913 | 0/200 |
| **`MHD-64K` (primary)** | **16,198** | **5** | fp64 step / fp32 weights | **0.0988 ± 0.0017** | **0.0852** | **0/200** |
| `MHD-512B` (symbolic) | 128 | 1 | fp64 step / fp32 weights | 0.1233 | 0.1043 | 0/40 |
| `MHD-4K` | 996 | 1 | fp64 step / fp32 weights | 0.1084 | 0.0940 | 0/40 |
| `MHD-32K` | 8,043 | 1 | fp64 step / fp32 weights | 0.0933 | 0.0787 | 0/40 |
| `MHD-128K` | 32,297 | 1 | fp64 step / fp32 weights | 0.1073 | 0.0953 | 0/40 |
| `MHD-256K` | 62,294 | 1 | fp64 step / fp32 weights | 0.0921 | 0.0750 | 0/40 |

On R1–R3, `MHD-64K` reduces error by **45.42%** vs. `B1`/`B2b` (`p_holm = 7.00e-5`), **12.75%** vs. 3D FNO (`B3`, `p_holm = 0.0290`), and **9.00%** vs. unconstrained `Cl(3,0)` (`B7`, `p_holm = 0.0628`), while matching 124–150× larger `B5` (3D Swin) and `B4` (CNextU-Net) within 1.1% on R1–R3 with 3.6–6.2× tighter cross-seed SD.

---

## Out-of-Distribution Benchmark (256³ OOD-1/2 & 100 τ₀ OOD-3)

Evaluated zero-shot across 60 OOD trajectories per seed (`OOD-ALL = 24 × 64³ + 24 × 32³ + 12 × 100 τ₀`; full statistics in [`experiments/raw/ood256_full_stats.json`](experiments/raw/ood256_full_stats.json) and [`audits/OOD256_AUDIT_R1_R2.md`](audits/OOD256_AUDIT_R1_R2.md)):

| Model | Params (f32) | `n` | OOD-1/2 64³ | OOD-1/2 32³ | OOD-3 100 τ₀ | OOD-ALL | Blow-ups | Max Drift | Max `div_spec` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_spectral` | 0 | 1 | 0.0811 | 0.1882 | 0.2302 | 0.1538 | 0/60 | — | 5.42e-8 |
| `B0_FD` | 0 | 1 | 0.1134 | 0.1822 | 0.2373 | 0.1657 | 0/60 | — | 1.24e-16 |
| `B1` / `B2b` | 0 / 0 (2 val) | 1 | 0.1695 | 0.2580 | 0.2702 | 0.2250 | 0/60 | — | 6.01e-8 |
| `B2a` | 0 | 1 | 0.1390 | 0.1911 | 0.2722 | 0.1865 | 0/60 | — | 5.97e-8 |
| `B3` (3D FNO) | 822,186 | 3 | 0.1156 ± 0.0074 | 0.1541 ± 0.0060 | 0.2409 ± 0.0200 | 0.1561 ± 0.0033 | 0/180 | — | 6.00e-8 |
| `B4` (3D CNextU-Net†) | 2,425,774 | 3 | 0.0951 ± 0.0068 | 0.1207 ± 0.0023 | 0.2181 ± 0.0066 | 0.1299 ± 0.0026 | 0/180 | — | 6.01e-8 |
| `B5` (3D Swin) | 2,008,502 | 3 | 0.0753 ± 0.0028 | 0.1526 ± 0.0068 | 0.2067 ± 0.0042 | 0.1325 ± 0.0032 | 0/180 | — | 6.33e-8 |
| `B6` (`GENERIC-FNO`‡) | 98,497 | 5 | — | 0.1374* | — | 0.1374* | 290/300 | — | 2.24e-8 |
| `B7` (Unconst. Cl(3,0)) | 16,438 | 5 | 0.1170 ± 0.0270 | 0.1587 ± 0.0243 | 0.2715 ± 0.0588 | 0.1646 ± 0.0295 | 0/300 | — | 6.01e-8 |
| **`MHD-64K` (primary)** | **16,198** | **5** | **0.0945 ± 0.0083** | **0.1397 ± 0.0043** | **0.2551 ± 0.0241** | **0.1447 ± 0.0061** | **0/300** | 7.95e-14 | 1.45e-16 |
| `MHD-512B` | 128 | 1 | 0.1078 | 0.1625 | 0.5777 | 0.2236 | 0/60 | 7.64e-14 | 1.67e-16 |
| `MHD-512B_xray` | 128 | 1 | 0.1229 | 0.2220 | 0.7358 | 0.2851 | 0/60 | 7.64e-14 | 1.12e-16 |
| `MHD-4K` | 996 | 1 | 0.0953 | 0.1640 | 0.3664 | 0.1770 | 0/60 | 7.79e-14 | 1.67e-16 |
| `MHD-32K` | 8,043 | 1 | 0.0791 | 0.1212 | 0.2247 | 0.1251 | 0/60 | 7.88e-14 | 1.39e-16 |
| `MHD-128K` | 32,297 | 1 | 0.1020 | 0.1607 | 0.3007 | 0.1652 | 0/60 | 8.01e-14 | 1.32e-16 |
| `MHD-256K` | 62,294 | 1 | 0.0796 | 0.1201 | 0.2486 | 0.1296 | 0/60 | 7.47e-14 | 1.39e-16 |

On OOD-1/2 64³, `MHD-64K` beats `B1`/`B2b` by **44.26%** (`p_holm = 7.00e-5`), beats `B3` by **18.29%** (`p_holm = 0.0310`), matches 150×-larger `B4` (`+0.68%`, `p_holm = 1.0000`), improves over `B7` by **19.26%** (`p_holm = 0.3066`, 3.2× tighter SD), and trails 124×-larger `B5` (`-25.42%`, `p_holm = 0.0300`) while edging `B5` on 32³ (`+8.44%`). Single-seed `MHD-32K` (`0.1251`) and `MHD-256K` (`0.1296`) rank #1 and #2 overall on OOD-ALL.

*Notes:* †`B4` stopped early on H200 VRAM exhaustion (`139.75–139.77 / 139.79 GiB`, activation checkpointing disabled) at steps 717/592/567 of 800; valid pre-OOM checkpoints survived 120/120 ID and 180/180 OOD rollouts. ‡`B6` diverged on 5/5 training seeds (steps 417/252/252/317/272); starred means average surviving trajectories only (ID ALL-40: 11 trajectories, per-seed surviving mean `0.0499 ± 0.0130`; ID R1–R3 SD reports per-seed SD; OOD: only 2/16 secondary `OOD1_R1b` trajectories survived, survival-conditioned). Neural Metriplectic checkpoints also store fixed non-trainable chirality buffers (`MHD-64K`: `+21` floats). `B2b` selected `(0, 0)` on a 5×5 validation grid, reducing identically to `B1`.

![OOD Generalization and Conservation](figures/fig4_ood256_stability.png)

---

## Discovered 7-Term Closed-Form Helical MHD Law (`MHD-512B_xray`, 512 B)

Extracted strictly from 8 training-split turbulent mid-rollout snapshots ([`experiments/raw/equations_mhd_v2.tex`](experiments/raw/equations_mhd_v2.tex), [`experiments/raw/weights_512b_v2.h`](experiments/raw/weights_512b_v2.h)):

$$\boldsymbol{\mathcal{E}} = \Delta_{\mathrm{cut}}\omega_\Delta\Big(+0.1233\,\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}} + 0.0223\,\hat{\mathbf{j}}_h\Big)$$

$$\boldsymbol{\Psi}^u = \Delta_{\mathrm{cut}}\omega_\Delta\Big(-0.3325\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\boldsymbol{\omega}}_h - 0.0184\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\mathbf{b}} - 0.0452\,\hat{h}_J\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}}\Big)$$

$$\nu_{\omega,\mathrm{iso}} \approx 0.01548\,\Delta_{\mathrm{cut}}^2\omega_\Delta, \qquad \eta_{\mathrm{iso}} \approx 0.00861\,\Delta_{\mathrm{cut}}^2\omega_\Delta \qquad (\mathrm{Pm}_t \approx 1.80)$$

Evaluated zero-retrain (`Abl-7`), it achieves `0.1530` on ID R1–R3 (**15.45%** below `B1`), `0.1300` on ALL-40, and `0.1229` on OOD-1/2 64³ (**27.49%** below `B1`), with zero blow-ups across all 100 ID/OOD rollouts and both unforced decaying stress tests (32³ 100 τ₀ and 64³ 20 τ₀).

---

## Quad-Kernel Lean 4 Formal Verification

- **Complete Proof & Theorem Guide:** [`lean/FrontierLab/README.md`](lean/FrontierLab/README.md) (module map, theorem-by-theorem reference for all 111/111 active theorems, and replay commands).

All **111/111** active specification theorems (**75 core** + **36 MHD**) pass fresh-environment replay in `leanprover/lean4:v4.14.0` (pure `Init`, without Mathlib or `sorry`, transitive axioms `⊆ {propext, Classical.choice, Quot.sound}`):

| Kernel | Role | Exit | Clean Time | Verified Output |
| :--- | :--- | ---: | ---: | :--- |
| `lean v4.14.0` (C++) | Official compiler (`lake build`) | 0 | 35.23 s | 3,367 constants, 1,167 theorems, 0 `sorry` |
| `nanoda_bin v0.4.33` | Independent Rust kernel (`lean4export` 3.1.0) | 0 | 1.74 + 1.82 s | 3,757 declarations, 0 type-checking errors |
| `lean4checker v4.14.0` | `.olean` replayer (`FrontierLab` / `--fresh`) | 0 | 9.29 / 55.84 s | 12 modules / empty environment |
| `lean4lean v4.14.0-compat` | Lean-in-Lean kernel (`FrontierLab` / `--fresh`) | 0 | 19.19 / 102.31 s | 12 modules / empty environment |

Lean 4 certifies exact ordered-field algebra (instantiated over $\mathbb{Q}$), separating discrete FD divergence on zero-FFT increments from boundary spectral divergence via orthogonal projection, and proving a finite-horizon $O(T_n)$ energy bound for forced regimes. It does not formalize IEEE-754 rounding, continuous 3D MHD smoothness, or compiled GPU kernel semantics.

---

## Repository Structure

```text
kilobyte-models-with-exact-geometry/
├── src/              # models/, baselines/, kernels/ (AVX-512 & sm_90 CUDA), data/, math specs
├── lean/             # FrontierLab/ (11 pure-Init Lean 4 submodules), kernels/, audit_tools/
├── experiments/      # raw/ (ID + 256³ OOD JSONs, checksums, headers), run_plans/, runner & stats
├── figures/          # Editorial color vector PDFs & PNGs (fig1–fig6)
├── paper/            # neurips_arxiv.sty, references.bib, main.tex, main.pdf
├── audits/           # Verification reports (design, Lean, ID, full 256³ OOD, compute receipt, paper)
├── scripts/          # plot_style.py, make_schematics.py, make_figures.py, qa_neurips_bw.py
└── tests/            # Pytest unit & parity suites
```

---

## Reproducibility

```bash
# 1. Verify dataset and experimental SHA-256 manifests
(cd experiments/raw && shasum -a 256 -c LOCAL_POST_TEARDOWN_SHA256SUMS.txt)
(cd experiments/raw && shasum -a 256 -c OOD256_WAVE2_SHA256SUMS.txt)

# 2. Run Python unit & kernel parity tests
.venv/bin/pytest -q

# 3. Replay all 4 Lean 4.14.0 kernels from scratch
MACOSX_DEPLOYMENT_TARGET=14.0 lean/kernels/run_triple_kernel.sh \
  lean/FrontierLab FrontierLab --fresh-leaf FrontierLabVerify

# 4. Build local bare-metal C kernel & run Mach-O/ELF check
make -C src/kernels mhd_cpu_shared mhd_cpu_obj mhd_elf_check

# 5. Regenerate editorial color schematics & figures
python3 -B scripts/make_schematics.py
.venv_paper/bin/python -B scripts/make_figures.py --figures all

# 6. Build and run paper-BW / color-figures / lint / page-budget QA on paper/main.pdf
.venv_paper/bin/python -B scripts/qa_neurips_bw.py --mode paper-bw-figs-color --tex paper/main.tex
```

---

## Verification Reports and Compute Summary

- Design verification: [`audits/DESIGN_AUDIT_R1_R2.md`](audits/DESIGN_AUDIT_R1_R2.md)
- Quad-kernel Lean 4 verification: [`audits/TRIPLE_KERNEL_AUDIT_R1_R2.md`](audits/TRIPLE_KERNEL_AUDIT_R1_R2.md)
- In-distribution experimental verification: [`audits/EXPERIMENT_AUDIT_R1_R2.md`](audits/EXPERIMENT_AUDIT_R1_R2.md)
- Full 256³ OOD-1/2 & 100 τ₀ OOD-3 verification: [`audits/OOD256_AUDIT_R1_R2.md`](audits/OOD256_AUDIT_R1_R2.md)
- Compute receipt (cumulative 11.93 node-hours, $245.52, 0 active cloud instances): [`audits/ORX_COMPUTE_RECEIPT.md`](audits/ORX_COMPUTE_RECEIPT.md)
- Manuscript & repository sign-off: [`audits/FINAL_AUDIT_CERTIFICATE.md`](audits/FINAL_AUDIT_CERTIFICATE.md)

**Scope notes:** DNS covers periodic, zero-mean-field, incompressible resistive MHD ($Re_\lambda \approx 43\text{--}67$ ID for $\mathrm{Pm} \le 1$, $25\text{--}34$ for R3c, $79\text{--}108$ for OOD-1, $28\text{--}38$ for OOD-2b). Metriplectic models run fp64 stepping with fp32 closure weights while baselines run fp32. All 3 OOD-1/R2 trajectories that required 2.5× CFL substep refinement match trajectory 0 snapshot times within `1.71e-3`.

---

## AI Assistance & Verification Disclosure

AI systems — specifically **Gemini 4 Neon (XHigh)** (planning, formalization, synthesis, and verification) and **Gemini Helium (XHigh)** (parallel implementation and auditing) — were extensively used for mathematical formalization, Lean 4 proof drafting, code generation, experimental automation, and manuscript preparation. Every active formal theorem (**111/111**) was machine-checked across four independent Lean 4 kernels (`lean v4.14.0`, Rust `nanoda_bin v0.4.33`, `lean4checker`, and `lean4lean`) without `sorry` or custom axioms, and every empirical number was generated by executed DNS, PyTorch, C, and CUDA runs cross-audited against raw SHA-256-indexed JSON artifacts.
