<div align="center">

<h1>Kilobyte Models with Exact Geometry</h1>

<p><strong>Tiny, physically exact neural operators with quad-kernel Lean 4 proofs, symbolic law distillation, and microsecond bare-metal CPU &amp; GPU kernels.</strong></p>

<p><strong>Gavin Thomas</strong> &middot; Cumming School of Medicine, University of Calgary</p>

<p>
  <a href="#quad-kernel-lean-4-formal-verification"><img src="https://img.shields.io/badge/Quad--Kernel%20Lean%204-111%2F111%20PASS-1D3557" alt="Quad-Kernel Lean 4: 111/111 PASS"></a>
  <a href="#quad-kernel-lean-4-formal-verification"><img src="https://img.shields.io/badge/Proof%20Kernels-lean%20%C2%B7%20nanoda__bin%20%C2%B7%20lean4checker%20%C2%B7%20lean4lean-2A9D8F" alt="Proof Kernels"></a>
  <a href="#quad-kernel-lean-4-formal-verification"><img src="https://img.shields.io/badge/Sorry%20%2F%20Custom%20Axioms-0-1D3557" alt="Zero Sorry or Custom Axioms"></a>
  <a href="#ood-benchmark"><img src="https://img.shields.io/badge/Metriplectic%20OOD%20Blow--ups-0%2F660-2A9D8F" alt="Metriplectic OOD Blow-ups: 0/660"></a>
  <a href="#verification-reports-and-compute-summary"><img src="https://img.shields.io/badge/Active%20GPUs-0%20%C2%B7%20%24245.52%20Total-5C6B73" alt="0 Active GPUs, $245.52 Total"></a>
</p>

<p>
  <a href="#what-this-project-does">Overview</a> &middot;
  <a href="#id-benchmark">Key Results</a> &middot;
  <a href="#ood-benchmark">256&sup3; OOD</a> &middot;
  <a href="#discovered-512-b-law">512 B Symbolic Law</a> &middot;
  <a href="#quad-kernel-lean-4-formal-verification">Lean 4 Proofs</a> &middot;
  <a href="#reproducibility">Reproduce</a> &middot;
  <a href="paper/main.pdf">Preprint PDF</a>
</p>

<br>

<img src="figures/fig2_pipeline.png" alt="End-to-End Metriplectic Cl(3,0) Architecture-to-Silicon Pipeline" width="96%">
<br>
<em>End-to-end pipeline: domain-general Metriplectic Cl<sub>3,0</sub> architecture, 4-kernel Lean 4 proof suite (111/111 theorems), 3D helical plasma stress test, Principal-Axis X-Ray symbolic distillation (512 B), and bare-metal AVX-512 / Hopper GPU kernels.</em>

</div>

---

<a id="what-this-project-does"></a>
## What This Project Does

Simulating 3D physical systems—such as turbulent fluids, magnetized plasmas, or complex flows—at full microscopic resolution is prohibitively expensive, so scientists approximate unresolved small-scale physics with learned *subgrid closure* models. Standard deep neural networks struggle here for four structural reasons: they grow to millions of parameters, mix physical quantities that behave differently in a mirror (such as polar velocity vs. axial magnetic field), violate energy conservation so long simulations eventually blow up, and leave behind black-box weights that cannot be formally verified or compiled into ultra-fast edge code.

This work introduces **Metriplectic $\mathrm{Cl}_{3,0}$ operators**, a domain-general architecture that builds exact 3D geometry (rotations and mirror reflections) and exact energy accounting directly into a kilobyte-scale network with **zero `LayerNorm`**. Instead of throwing away small-scale energy or letting errors compound uncontrollably, every step splits unresolved dynamics into an energy-conserving reversible exchange and a strictly dissipative update linked through a non-negative local energy reservoir ($e_{\mathrm{sgs}} = \frac{1}{2}r^2 \ge 0$). Every core geometric and stability guarantee is machine-checked in Lean 4 across **four independent proof checkers**, and trained operators can be distilled via a **Principal-Axis X-Ray compiler** into compact closed-form physics laws that compile directly to bare-metal CPU and GPU silicon.

As its flagship stress test, this work instantiates the framework on **3D incompressible resistive and strongly helical magnetohydrodynamics (MHD)**—a chaotic plasma turbulence regime where small-scale field twisting feeds energy upscale (*inverse cascade*) and routinely breaks both classical eddy-viscosity closures and unconstrained neural networks.

### At a Glance

- **Exact 3D Geometry in 64 KB:** A `16,198`-parameter (`64,792 B`) operator (`MHD-64K`) rivals `124–150×` larger neural baselines (`2.0–2.4M` parameters) in-distribution with `3.6–6.2×` tighter cross-seed spread, while beating 3D FNO (`822K` params) by **12.75%** ID and **18.29%** on zero-shot $256^3 \to 64^3$ OOD transfer.
- **Zero Blow-Ups Across 1,100 Rollouts:** Across all seven Metriplectic tiers (6 ladder tiers + distilled `MHD-512B_xray`, `11` seeds), every single rollout completes without blow-up: **440/440** ID (`200/200` for `MHD-64K`, relative unforced energy drift $\le 5.97\times 10^{-14}$) and **660/660** OOD ($7.47\times 10^{-14}$–$8.01\times 10^{-14}$ drift, spectral divergence $\mathrm{div}_{\mathrm{spec}} \le 1.67\times 10^{-16}$), whereas `GENERIC-FNO` (`B6`) blows up on **165/200** ID and **290/300** OOD rollouts.
- **Quad-Kernel Machine-Checked Proofs:** **111/111** active specification theorems (**75** domain-general core + **36** 3D MHD, across `10` pure-`Init` proof submodules + `1` elaboration-only tactic submodule, zero Mathlib, zero `sorry`) replayed from an empty cache across `lean v4.14.0`, Rust `nanoda_bin v0.4.33` (`3,757` declarations), `lean4checker`, and `lean4lean`.
- **512-Byte Symbolic Law & Microsecond Silicon:** Principal-Axis X-Ray distills a zero-retrain **7-term, 512-byte** helical MHD law (turbulent magnetic Prandtl number $\mathrm{Pm}_t \approx 1.80$, cross-grade Schur leakage $r_G = 0.0$, zero gauge drift). Compiled bare-metal kernels reach **`3.105 µs`** on EPYC 9655 AVX-512 at `B=1` (**`76.34×`** PyTorch CPU) and **`29.504 µs` / `2.221B pts/s`** on Hopper `sm_90` at `B=65,536` (**`350.05×`** PyTorch CPU), crossover `B* = 512`, read-only `.rodata` `4,496 B` (`MHD-512B` `512 B` + `MHD-4K` `3,984 B`), `.bss = 0 B`, parity `≤ 2.564e-7`.

<p align="center">
  <img src="figures/fig1_architecture.png" alt="Metriplectic Cl(3,0) Closure Architecture and Four-Stage Operator-Split Stepper" width="90%"><br>
  <em><b>Manuscript &amp; Source:</b> <a href="paper/main.pdf"><code>paper/main.pdf</code></a> &middot; <a href="paper/main.tex"><code>paper/main.tex</code></a> &middot; <a href="paper/neurips_arxiv.sty"><code>paper/neurips_arxiv.sty</code></a> &middot; <a href="paper/references.bib"><code>paper/references.bib</code></a> &middot; <a href="lean/FrontierLab/README.md"><code>lean/FrontierLab/README.md</code></a></em>
</p>

---

<a id="id-benchmark"></a>
## In-Distribution Benchmark (20 τ₀, `J_LES` Lower Is Better)

Online 20 eddy-turnover ($\tau_0$) rollouts on $128^3 \to 32^3$ turbulent trajectories. `J_LES` is a composite statistical error (lower is better) combining kinetic/magnetic energy spectra, magnetic/cross helicity, and current-density tails across helical regimes **`R1–R3`** (`30` test trajectories) and **`ALL-40`** (`R1–R3` plus `10` non-helical `R4` control trajectories).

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

On R1–R3, `MHD-64K` reduces error by **45.42%** vs. `B1`/`B2b` (`p_holm = 7.00e-5`), **12.75%** vs. 3D FNO (`B3`, `p_holm = 0.0290`), and **9.00%** vs. unconstrained `Cl(3,0)` (`B7`, `p_holm = 0.0628`), while matching 124–150× larger `B5` (3D Swin) and `B4` (CNextU-Net) point means within 1.1% (`p_holm = 1.0000`) with 3.6–6.2× tighter cross-seed SD. Including zero-retrain distilled `MHD-512B_xray` (`Abl-7`, `40` rollouts, `0/40` blow-ups; see below), all seven Metriplectic models complete **440/440** ID rollouts without blow-up.

---

<a id="ood-benchmark"></a>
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

*Notes:* †`B4` stopped early on H200 VRAM exhaustion (`139.75–139.77 / 139.79 GiB`, activation checkpointing disabled) at steps 717/592/567 of 800; valid pre-OOM checkpoints survived 120/120 ID and 180/180 OOD rollouts. ‡`B6` diverged on 5/5 training seeds (at steps 417/252/252/317/272); starred means average surviving trajectories only (ID R1–R3: `4/30` R1b survivors only, per-seed SD; ID ALL-40: `11` unique trajectories pooled, per-seed surviving mean `0.0499 ± 0.0130`; OOD: only 2/16 OOD-1 secondary `32³` trajectories per seed survived, both in `OOD1_R1b` — `10/300` total, survival-conditioned). Neural Metriplectic checkpoints also store fixed non-trainable $\pm 1$ chirality constants (`MHD-64K`: `+21` floats). `B2b` selected `(0, 0)` on a 5×5 validation grid, reducing identically to `B1`.

<p align="center">
  <img src="figures/fig4_ood256_stability.png" alt="OOD Generalization and Conservation Fidelity" width="90%">
</p>

---

<a id="discovered-512-b-law"></a>
## Discovered 7-Term Closed-Form Helical MHD Law (`MHD-512B_xray`, 512 B)

Extracted strictly from 8 training-split turbulent mid-rollout snapshots ([`experiments/raw/equations_mhd_v2.tex`](experiments/raw/equations_mhd_v2.tex), [`experiments/raw/weights_512b_v2.h`](experiments/raw/weights_512b_v2.h)), yielding reversible electromotive force ($\boldsymbol{\mathcal{E}}$), velocity curl potential ($\boldsymbol{\Psi}^u$), and isotropic turbulent viscosity/resistivity ($\nu_{\omega,\mathrm{iso}}, \eta_{\mathrm{iso}}$) with emergent turbulent magnetic Prandtl number $\mathrm{Pm}_t = \nu_{\omega,\mathrm{iso}}/\eta_{\mathrm{iso}} \approx 1.80$:

$$\boldsymbol{\mathcal{E}} = \Delta_{\mathrm{cut}}\omega_\Delta\Big(+0.1233\,\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}} + 0.0223\,\hat{\mathbf{j}}_h\Big)$$

$$\boldsymbol{\Psi}^u = \Delta_{\mathrm{cut}}\omega_\Delta\Big(-0.3325\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\boldsymbol{\omega}}_h - 0.0184\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\mathbf{b}} - 0.0452\,\hat{h}_J\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}}\Big)$$

$$\nu_{\omega,\mathrm{iso}} \approx 0.01548\,\Delta_{\mathrm{cut}}^2\omega_\Delta, \qquad \eta_{\mathrm{iso}} \approx 0.00861\,\Delta_{\mathrm{cut}}^2\omega_\Delta \qquad (\mathrm{Pm}_t \approx 1.80)$$

Evaluated zero-retrain (`Abl-7`), it achieves `0.1530` on ID R1–R3 (**15.45%** below `B1`), `0.1300` on ALL-40, and `0.1229` on OOD-1/2 64³ (**27.49%** below `B1`), with zero blow-ups across all 100 ID/OOD rollouts and both unforced decaying stress tests (32³ 100 τ₀ and 64³ 20 τ₀).

---

<a id="quad-kernel-lean-4-formal-verification"></a>
## Quad-Kernel Lean 4 Formal Verification

- **Complete Proof & Theorem Guide:** [`lean/FrontierLab/README.md`](lean/FrontierLab/README.md) (module map, theorem-by-theorem reference for all 111/111 active theorems + concrete `RatQ` witness, and replay commands).

All **111/111** active specification theorems (**75 core** + **36 MHD**) pass fresh-environment replay in `leanprover/lean4:v4.14.0` (`10` pure-`Init` proof submodules + `1` elaboration-only tactic submodule, without Mathlib or `sorry`, transitive axioms `⊆ {propext, Classical.choice, Quot.sound}`):

| Proof Kernel | Role | Exit | Clean Time | Verified Output |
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
├── lean/             # FrontierLab/ (10 pure-Init + 1 tactic Lean 4 submodules), kernels/, audit_tools/
├── experiments/      # raw/ (ID + 256³ OOD JSONs, checksums, headers), run_plans/, runner & stats
├── figures/          # Editorial color vector PDFs & PNGs (fig1–fig6)
├── paper/            # neurips_arxiv.sty, references.bib, main.tex, main.pdf
├── audits/           # Verification reports (design, Lean, ID, full 256³ OOD, compute receipt, paper)
├── scripts/          # plot_style.py, make_schematics.py, make_figures.py, qa_neurips_bw.py
└── tests/            # Pytest unit & parity suites
```

---

<a id="reproducibility"></a>
## Reproducibility

```bash
# 1. Verify experimental SHA-256 manifests
#    Wave-1 ID/ablation/Pareto summaries (excluding the 2 OOD summary files updated in Wave-2 below):
(cd experiments/raw && grep -v 'summary_ood\.' LOCAL_POST_TEARDOWN_SHA256SUMS.txt | shasum -a 256 -c -)
#    Full Wave-2 256³ OOD-1/2 & 100 τ₀ OOD-3 manifest (43/43 files):
(cd experiments/raw && shasum -a 256 -c OOD256_WAVE2_SHA256SUMS.txt)

# 2. Run Python unit & kernel parity tests
.venv/bin/pytest -q

# 3. Replay all 4 Lean 4.14.0 proof kernels from scratch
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

<a id="verification-reports-and-compute-summary"></a>
## Verification Reports and Compute Summary

- Design verification: [`audits/DESIGN_AUDIT_R1_R2.md`](audits/DESIGN_AUDIT_R1_R2.md)
- Quad-kernel Lean 4 verification: [`audits/TRIPLE_KERNEL_AUDIT_R1_R2.md`](audits/TRIPLE_KERNEL_AUDIT_R1_R2.md)
- In-distribution experimental verification: [`audits/EXPERIMENT_AUDIT_R1_R2.md`](audits/EXPERIMENT_AUDIT_R1_R2.md)
- Full 256³ OOD-1/2 & 100 τ₀ OOD-3 verification: [`audits/OOD256_AUDIT_R1_R2.md`](audits/OOD256_AUDIT_R1_R2.md)
- Compute receipt (cumulative 11.93 node-hours, $245.52, 0 active cloud instances): [`audits/ORX_COMPUTE_RECEIPT.md`](audits/ORX_COMPUTE_RECEIPT.md)
- Manuscript & repository sign-off: [`audits/FINAL_AUDIT_CERTIFICATE.md`](audits/FINAL_AUDIT_CERTIFICATE.md)

**Scope notes:** DNS covers periodic, zero-mean-field, incompressible resistive MHD (Taylor-scale Reynolds number $\mathrm{Re}_\lambda \approx 43\text{--}67$ ID for $\mathrm{Pm} \le 1$, $25\text{--}34$ for R3c, $79\text{--}108$ for OOD-1, $28\text{--}38$ for OOD-2b). Metriplectic models run fp64 stepping with fp32 closure weights while baselines run fp32. All 3 OOD-1/R2 trajectories that required 2.5× CFL substep refinement match trajectory 0 snapshot times within `1.71e-3`.

---

## AI Assistance & Verification Disclosure

The author conceived and directed this work with extensive assistance from AI systems — specifically **Gemini 4 Neon (XHigh)** (planning, formalization, synthesis, and verification) and **Gemini Helium (XHigh)** (parallel implementation and auditing) — across Lean 4 proof drafting, code generation, experimental automation, and manuscript preparation. Every active formal theorem (**111/111**) was machine-checked across four independent Lean 4 proof-checking kernels (`lean v4.14.0`, Rust `nanoda_bin v0.4.33`, `lean4checker`, and `lean4lean`) without `sorry` or custom axioms, and every empirical number was generated by executed DNS, PyTorch, C, and CUDA runs cross-audited against raw SHA-256-indexed JSON artifacts.
