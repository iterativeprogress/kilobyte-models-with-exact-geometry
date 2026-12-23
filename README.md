<div align="center">

<h1>Kilobyte Models with Exact Geometry</h1>

<p><strong>What happens when you replace millions of black-box parameters with exact 3D geometry, provable energy conservation, and 111 machine-checked Lean 4 proofs?</strong></p>

<p><strong>Gavin Thomas</strong> &middot; Cumming School of Medicine, University of Calgary</p>

<p>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF%20(13%20pp.)-1D3557" alt="Paper PDF"></a>
  <a href="#quad-kernel-lean-4-formal-verification"><img src="https://img.shields.io/badge/Lean%204%20Proofs-111%2F111%20%C2%B7%204%20Kernels-2A9D8F" alt="Lean 4 Proofs: 111/111 across 4 kernels"></a>
  <a href="#ood-benchmark"><img src="https://img.shields.io/badge/Blow--ups-0%2F1%2C100%20Rollouts-2A9D8F" alt="0/1,100 Rollout Blow-ups"></a>
  <a href="#symbolic-law-and-silicon"><img src="https://img.shields.io/badge/Distilled%20Law-512%20B%20%C2%B7%203.1%20%C2%B5s%20CPU-C84B31" alt="512 B Law, 3.1 us CPU"></a>
  <a href="#verification-reports-and-compute-summary"><img src="https://img.shields.io/badge/Total%20Compute-%24245.52%20%C2%B7%2011.93%20node--h-5C6B73" alt="Total Compute: $245.52"></a>
</p>

<p>
  <a href="#why-exact-geometry">Why This Matters</a> &middot;
  <a href="#how-the-architecture-works">Architecture</a> &middot;
  <a href="#id-benchmark">Benchmarks</a> &middot;
  <a href="#ood-benchmark">256&sup3; OOD</a> &middot;
  <a href="#symbolic-law-and-silicon">512 B Law &amp; Silicon</a> &middot;
  <a href="#quad-kernel-lean-4-formal-verification">Lean 4 Proofs</a> &middot;
  <a href="#reproducibility">Reproduce</a>
</p>

<br>

<img src="figures/fig2_pipeline.png" alt="End-to-End Metriplectic Cl(3,0) Architecture-to-Silicon Pipeline" width="96%">
<br>
<em>End-to-end stack: domain-general Metriplectic Cl<sub>3,0</sub> architecture, 4-kernel Lean 4 formal proofs (111/111 theorems), 3D helical plasma turbulence benchmark, Principal-Axis X-Ray symbolic distillation (512 B), and bare-metal AVX-512 / Hopper GPU kernels.</em>

</div>

---

<a id="why-exact-geometry"></a>
## Why Exact Geometry Beats Brute-Force Scale

Most neural PDE surrogates (3D FNO, ConvNeXt U-Nets, 3D Swin Transformers) treat physical fields as flat stacks of undifferentiated channels, rely on `LayerNorm` to stabilize activations, and output unconstrained residual updates. That forces the network to spend **millions of parameters** re-learning basic 3D rotations and mirror symmetries from data—while still risking catastrophic energy blow-ups on long rollouts and leaving behind opaque weights that cannot be formally verified.

**Metriplectic $\mathrm{Cl}_{3,0}$ operators** take the opposite approach: build exact 3D symmetry, mirror parity, and thermodynamic energy accounting directly into the math of the layer so the model can be **tiny, provably stable, interpretable, and fast**:

- **64 KB rivals 150× larger models:** A `16,198`-parameter (`64,792 B`) operator (`MHD-64K`) matches `124–150×` larger 3D Swin (`2.0M`) and CNextU-Net (`2.4M`) point means within **1.1%** in-distribution with **3.6–6.2× tighter cross-seed spread**, while beating 3D FNO (`822K`) by **12.75%** ID and **18.29%** on zero-shot $256^3 \to 64^3$ OOD transfer.
- **0 / 1,100 rollout blow-ups:** Across all seven Metriplectic tiers (`11` seeds), every single simulation completes cleanly (**440/440** ID, unforced energy drift $\le 5.97\times 10^{-14}$; **660/660** OOD, drift $\le 8.01\times 10^{-14}$, spectral divergence $\mathrm{div}_{\mathrm{spec}} \le 1.67\times 10^{-16}$), while `GENERIC-FNO` (`B6`) blows up on **165/200** ID and **290/300** OOD rollouts.
- **111 machine-checked Lean 4 proofs:** **75** domain-general architectural theorems + **36** 3D MHD theorems (`0` Mathlib, `0` `sorry`, `0` custom axioms) independently replayed from an empty environment across **four separate proof checkers** (`lean`, Rust `nanoda_bin`, `lean4checker`, `lean4lean`).
- **512-byte distilled physics & microsecond kernels:** Post-training symbolic distillation recovers a readable **7-term, 512-byte** helical MHD law ($\mathrm{Pm}_t \approx 1.80$) that compiles to zero-heap C11 AVX-512 (**`3.105 µs`** at `B=1`, `76.34×` PyTorch CPU) and Hopper `sm_90` CUDA (**`29.504 µs` / `2.221B pts/s`** at `B=65,536`, `350.05×` PyTorch CPU, max parity error `2.564e-7`).

---

<a id="how-the-architecture-works"></a>
## How the Architecture Works

Rather than designing a physics-specific black box, the core operator is a **domain-general geometric neural layer** for any 3D physical system with polar vectors, axial pseudovectors, and conserved energy. Here is how a single step works from input state to provably stable update:

<p align="center">
  <img src="figures/fig1_architecture.png" alt="Metriplectic Cl(3,0) Closure Architecture and Four-Stage Operator-Split Stepper" width="94%"><br>
  <em><b>Figure:</b> Left — the zero-LayerNorm, Pin(3)-equivariant Cl<sub>3,0</sub> closure core. Right — the four-stage operator-split time stepper coupling reversible Skew-RRK2 dynamics, positive semidefinite dissipation, and the non-negative subgrid energy reservoir.</em>
</p>

### The Five Core Design Pieces

1. **Grade-Pure Clifford Algebra ($\mathrm{Cl}_{3,0}$) Representation**
   Physical quantities behave differently under mirror reflection: a polar vector (like velocity $\mathbf{u}$) flips sign, while an axial pseudovector (like magnetic field $\mathbf{b}$ or vorticity $\boldsymbol{\omega}$) does not. Instead of concatenating channels arbitrarily, the input lift maps local stencil features into the four strictly separated grades of $\mathrm{Cl}_{3,0}$ (**19** scalars $\Lambda^0$, **8** polar vectors $\Lambda^1$, **4** axial bivectors $\Lambda^2$, **4** pseudoscalars $\Lambda^3$). Every layer preserves grade purity, guaranteeing exact $\mathrm{Pin}(3)$ rotation *and* mirror-reflection equivariance by construction.

2. **Zero-`LayerNorm`, Root-Free Cayley–Rodrigues Rotor**
   Standard normalization (`LayerNorm` / `BatchNorm`) breaks exact physical scaling and introduces `sqrt` operations that obstruct formal algebraic proofs. Instead, the equilibrium core applies a **rational Cayley–Rodrigues rotor** $R = (1 + B)(1 - B)^{-1}$ built from learned bivectors $B \in \Lambda^2$: it acts as an exact orthogonal rotation with **zero `sqrt` calls**, preserving feature norms algebraically and keeping the core verifiable over any ordered field ($\mathbb{Q}$ in Lean 4).

3. **Grade-Pure Linear & Equivariant Bilinear Mixing**
   After the rotor, channels mix only *within* each symmetry grade (block-diagonal linear maps) and across grades strictly via $\mathrm{Cl}_{3,0}$ geometric products ($\Lambda^1\Lambda^2 \to \Lambda^{1,3}$, $\Lambda^2\Lambda^3 \to \Lambda^1$, $\Lambda^1\Lambda^3 \to \Lambda^2$). Because symmetry eliminates redundant degrees of freedom, the entire flagship model (`MHD-64K`) fits in **`16,198` FP32 parameters (`64 KB`)**.

4. **Metriplectic Reversible / Dissipative Split + Quadratic Energy Reservoir**
   A single learned residual cannot tell energy-conserving transport apart from unphysical energy blow-up. The output heads split unresolved subgrid physics into two mathematically distinct brackets coupled to a non-negative local energy reservoir $e_{\mathrm{sgs}} = \frac{1}{2}r^2 \ge 0$:
   - **Reversible Skew Bracket ($L_\theta$, Stage S2a):** A skew-symmetric operator integrated with **Skew-RRK2** (two-stage relaxation Runge–Kutta) that transfers energy *up or down scale* (capturing helical backscatter / inverse cascade) with exact discrete energy conservation.
   - **Positive Semidefinite Metric Bracket ($M_\theta$, Stage S3):** A strictly dissipative curl-curl operator ($\nu_{\omega,\theta}, \eta_\theta \succeq 0$) whose dissipated energy $\Delta E_{\mathrm{diss}} \ge 0$ charges the reservoir $e_{\mathrm{sgs}} = \frac{1}{2}r^2$ ($r \ge 0$) rather than vanishing untracked.
   - **Four-Stage Coupled Stepper (S1 → S2a → S3 → S4):** Combines exact skew-symmetric advection (S1), reversible closure (S2a), PSD dissipation + reservoir update (S3), and a fused single-FFT Leray projection + molecular diffusion step (S4). In exact arithmetic, unforced total energy $E_{\mathrm{tot}} + Q_{\mathrm{mol}} + Q_{\mathrm{filt}}$ is conserved and blow-up is **formally impossible** (`Theorem 4.1`).

5. **Principal-Axis X-Ray Symbolic Distillation**
   Because the latent space is grade-pure and unnormalized, post-training **JADE joint diagonalization** aligns the internal symmetry basis (`cross-grade Schur leakage r_G = 0.0`, zero output drift), and **STLSQ + MDL** strips redundant paths down to a **7-term, 512-byte** closed-form PDE law ready for bare-metal C11/CUDA code generation.

<p align="center">
  <em><b>Read the full math &amp; proofs:</b> <a href="paper/main.pdf"><code>paper/main.pdf</code></a> (13 pp.) &middot; <a href="paper/main.tex"><code>paper/main.tex</code></a> &middot; <a href="lean/FrontierLab/README.md"><code>lean/FrontierLab/README.md</code></a> (111/111 theorems)</em>
</p>

---

<a id="id-benchmark"></a>
## Flagship Worked Example: 3D Helical Plasma Turbulence (ID)

To stress-test the architecture where both classical physics closures and large neural nets break, we instantiate it on **3D incompressible resistive and strongly helical magnetohydrodynamics (MHD)**—turbulent magnetized plasma where small-scale field twisting feeds energy upscale (*inverse cascade*) and polar velocity $\mathbf{u}$ vs. axial magnetic field $\mathbf{b}$ makes exact mirror parity directly consequential.

<p align="center">
  <img src="figures/fig3_pareto_id.png" alt="Parameter-Accuracy Pareto Frontier and In-Distribution Benchmark on 3D Helical MHD" width="92%"><br>
  <em><b>In-Distribution Pareto Frontier (128&sup3; &rarr; 32&sup3;, 20 &tau;<sub>0</sub>):</b> Kilobyte-scale Metriplectic Cl<sub>3,0</sub> operators sit orders of magnitude to the left of 3D FNO (822K), 3D Swin (2.0M), and CNextU-Net (2.4M) at matched accuracy and 3.6–6.2&times; tighter cross-seed spread.</em>
</p>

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

On R1–R3, `MHD-64K` cuts error by **45.42%** vs. Dynamic Smagorinsky (`B1`/`B2b`, `p_holm = 7.00e-5`), **12.75%** vs. 3D FNO (`B3`, `p_holm = 0.0290`), and **9.00%** vs. unconstrained `Cl(3,0)` (`B7`, `p_holm = 0.0628`), while matching 124–150× larger `B5` (3D Swin) and `B4` (CNextU-Net) point means within **1.1%** (`p_holm = 1.0000`) with **3.6–6.2× tighter cross-seed SD**. Including zero-retrain distilled `MHD-512B_xray` (`Abl-7`, `40` rollouts, `0/40` blow-ups), all seven Metriplectic models finish **440/440** ID rollouts cleanly.

---

<a id="ood-benchmark"></a>
## Zero-Shot Out-of-Distribution Transfer (256³ OOD-1/2 & 100 τ₀ OOD-3)

Every model trained strictly on $128^3 \to 32^3$ is tested **zero-shot** across **60 harder OOD trajectories per seed**: higher Reynolds number ($256^3$ OOD-1), extreme magnetic Prandtl numbers ($\mathrm{Pm} \in \{0.125, 8.0\}$ OOD-2 on both $64^3$ and $32^3$ LES grids), and $5\times$-longer forced `100 τ₀` horizons (OOD-3). Full statistics: [`experiments/raw/ood256_full_stats.json`](experiments/raw/ood256_full_stats.json) · [`audits/OOD256_AUDIT_R1_R2.md`](audits/OOD256_AUDIT_R1_R2.md).

<p align="center">
  <img src="figures/fig4_ood256_stability.png" alt="Zero-Shot 256^3 OOD Generalization and Conservation Fidelity" width="92%">
</p>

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

On OOD-1/2 64³, `MHD-64K` beats `B1`/`B2b` by **44.26%** (`p_holm = 7.00e-5`), beats `B3` by **18.29%** (`p_holm = 0.0310`), matches 150×-larger `B4` (`+0.68%`, `p_holm = 1.0000`), improves over unconstrained `B7` by **19.26%** (`p_holm = 0.3066`, **3.2× tighter SD**), and trails 124×-larger `B5` (`-25.42%`, `p_holm = 0.0300`) while edging `B5` on 32³ (`+8.44%`). Exploratory single-seed `MHD-32K` (`0.1251`) and `MHD-256K` (`0.1296`) rank **#1 and #2 overall** on `OOD-ALL`.

<details>
<summary><strong>Experimental &amp; failure footnotes (B4 VRAM OOM, B6 divergence, chirality buffers)</strong></summary>

- †`B4` stopped early on H200 VRAM exhaustion (`139.75–139.77 / 139.79 GiB`, activation checkpointing disabled) at steps 717/592/567 of 800; valid pre-OOM checkpoints survived 120/120 ID and 180/180 OOD rollouts.
- ‡`B6` diverged on 5/5 training seeds (at steps 417/252/252/317/272); starred means average surviving trajectories only (ID R1–R3: `4/30` R1b survivors only, per-seed SD; ID ALL-40: `11` unique trajectories pooled, per-seed surviving mean `0.0499 ± 0.0130`; OOD: only 2/16 OOD-1 secondary `32³` trajectories per seed survived, both in `OOD1_R1b` — `10/300` total, survival-conditioned).
- Neural Metriplectic checkpoints also store fixed non-trainable $\pm 1$ chirality constants (`MHD-64K`: `+21` floats). `B2b` selected `(0, 0)` on a 5×5 validation grid, reducing identically to `B1`.

</details>

---

<a id="symbolic-law-and-silicon"></a>
<a id="discovered-512-b-law"></a>
## Distilled 512-Byte Symbolic Law & Microsecond Silicon

Running Principal-Axis X-Ray on just **8 training-split mid-rollout snapshots** ([`experiments/raw/equations_mhd_v2.tex`](experiments/raw/equations_mhd_v2.tex), [`experiments/raw/weights_512b_v2.h`](experiments/raw/weights_512b_v2.h)) distills the trained neural operator—**with zero retraining**—into an explicit **7-term, 512-byte** helical MHD law with emergent turbulent magnetic Prandtl number $\mathrm{Pm}_t = \nu_{\omega,\mathrm{iso}}/\eta_{\mathrm{iso}} \approx 1.80$:

$$\boldsymbol{\mathcal{E}} = \Delta_{\mathrm{cut}}\omega_\Delta\Big(+0.1233\,\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}} + 0.0223\,\hat{\mathbf{j}}_h\Big)$$

$$\boldsymbol{\Psi}^u = \Delta_{\mathrm{cut}}\omega_\Delta\Big(-0.3325\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\boldsymbol{\omega}}_h - 0.0184\,\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\hat{\mathbf{b}} - 0.0452\,\hat{h}_J\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}}\Big)$$

$$\nu_{\omega,\mathrm{iso}} \approx 0.01548\,\Delta_{\mathrm{cut}}^2\omega_\Delta, \qquad \eta_{\mathrm{iso}} \approx 0.00861\,\Delta_{\mathrm{cut}}^2\omega_\Delta \qquad (\mathrm{Pm}_t \approx 1.80)$$

Evaluated zero-retrain (`Abl-7` / `MHD-512B_xray`), this 512-byte equation achieves **`0.1530`** on ID R1–R3 (**15.45%** below `B1`), **`0.1300`** on ALL-40, and **`0.1229`** on zero-shot $256^3 \to 64^3$ OOD (**27.49%** below `B1`), with **0/100** ID/OOD blow-ups and survival across both unforced decaying stress tests (`32³ 100 τ₀` and `64³ 20 τ₀`).

Because weights are tiny and the core is root-free, the distilled operator compiles straight into zero-heap C11 AVX-512 and Hopper `sm_90` CUDA binaries (`.rodata = 4,496 B` for `512 B` + `4K` tables, `.bss = 0 B`, max parity error `1.372e-7` on AVX-512 and `2.564e-7` on `sm_90` vs. PyTorch):

<p align="center">
  <img src="figures/fig6_silicon_hardware.png" alt="Bare-Metal AVX-512 CPU vs Hopper sm_90 CUDA Latency and Throughput" width="90%"><br>
  <em><b>Bare-Metal Silicon:</b> Single-threaded AVX-512 wins below batch size B* = 512 (3.105 &micro;s at B=1, 76.34&times; faster than PyTorch CPU); Hopper sm_90 reaches 2.221 billion points/s (29.504 &micro;s at B=65,536, 350.05&times; PyTorch CPU).</em>
</p>

---

<a id="quad-kernel-lean-4-formal-verification"></a>
## Quad-Kernel Lean 4 Formal Verification

- **Complete Proof & Theorem Guide:** [`lean/FrontierLab/README.md`](lean/FrontierLab/README.md) — module map, clickable line-by-line index of all **111/111** active theorems + concrete `RatQ` witness, and replay commands.

Every architectural guarantee (**75 domain-general core** theorems + **36 MHD** theorems) passes fresh-environment replay in `leanprover/lean4:v4.14.0` (`10` pure-`Init` proof submodules + `1` elaboration-only tactic submodule, zero Mathlib, zero `sorry`, transitive axioms `⊆ {propext, Classical.choice, Quot.sound}`):

| Proof Kernel | Role | Exit | Clean Time | Verified Output |
| :--- | :--- | ---: | ---: | :--- |
| `lean v4.14.0` (C++) | Official compiler (`lake build`) | 0 | 35.23 s | 3,367 constants, 1,167 theorems, 0 `sorry` |
| `nanoda_bin v0.4.33` | Independent Rust kernel (`lean4export` 3.1.0) | 0 | 1.74 + 1.82 s | 3,757 declarations, 0 type-checking errors |
| `lean4checker v4.14.0` | `.olean` replayer (`FrontierLab` / `--fresh`) | 0 | 9.29 / 55.84 s | 12 modules / empty environment |
| `lean4lean v4.14.0-compat` | Lean-in-Lean kernel (`FrontierLab` / `--fresh`) | 0 | 19.19 / 102.31 s | 12 modules / empty environment |

*Scope of formal proofs:* Lean 4 certifies exact ordered-field algebra (instantiated over $\mathbb{Q}$), separating discrete FD divergence on zero-FFT increments from boundary spectral divergence via orthogonal projection, and proving a finite-horizon $O(T_n)$ energy bound for forced regimes. It does not formalize IEEE-754 rounding, continuous 3D MHD smoothness, or compiled GPU kernel semantics.

---

## Repository Structure

```text
kilobyte-models-with-exact-geometry/
├── src/              # models/, baselines/, kernels/ (AVX-512 & sm_90 CUDA), data/, math specs
├── lean/             # FrontierLab/ (10 pure-Init + 1 tactic Lean 4 submodules), kernels/, audit_tools/
├── experiments/      # raw/ (ID + 256³ OOD JSONs, checksums, headers), run_plans/, runner & stats
├── figures/          # Editorial color vector PDFs & PNGs (fig1–fig6)
├── paper/            # main.tex, references.bib, main.pdf (LaTeX source & compiled PDF)
├── audits/           # Verification reports (design, Lean, ID, full 256³ OOD, compute receipt, paper)
├── scripts/          # plot_style.py, make_schematics.py, make_figures.py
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

# 6. Rebuild paper/main.pdf from LaTeX source
(cd paper && tectonic main.tex)
```

---

<a id="verification-reports-and-compute-summary"></a>
## Verification Reports and Compute Summary

- Design verification: [`audits/DESIGN_AUDIT_R1_R2.md`](audits/DESIGN_AUDIT_R1_R2.md)
- Quad-kernel Lean 4 verification: [`audits/TRIPLE_KERNEL_AUDIT_R1_R2.md`](audits/TRIPLE_KERNEL_AUDIT_R1_R2.md)
- In-distribution experimental verification: [`audits/EXPERIMENT_AUDIT_R1_R2.md`](audits/EXPERIMENT_AUDIT_R1_R2.md)
- Full 256³ OOD-1/2 & 100 τ₀ OOD-3 verification: [`audits/OOD256_AUDIT_R1_R2.md`](audits/OOD256_AUDIT_R1_R2.md)
- Compute receipt (cumulative 11.93 node-hours, $245.52 total): [`audits/ORX_COMPUTE_RECEIPT.md`](audits/ORX_COMPUTE_RECEIPT.md)
- Manuscript & repository sign-off: [`audits/FINAL_AUDIT_CERTIFICATE.md`](audits/FINAL_AUDIT_CERTIFICATE.md)

**Scope notes:** DNS covers periodic, zero-mean-field, incompressible resistive MHD (Taylor-scale Reynolds number $\mathrm{Re}_\lambda \approx 43\text{--}67$ ID for $\mathrm{Pm} \le 1$, $25\text{--}34$ for R3c, $79\text{--}108$ for OOD-1, $28\text{--}38$ for OOD-2b). Metriplectic models run fp64 stepping with fp32 closure weights while baselines run fp32. All 3 OOD-1/R2 trajectories that required 2.5× CFL substep refinement match trajectory 0 snapshot times within `1.71e-3`.

---

## AI Assistance & Verification Disclosure

The author conceived and directed this work with extensive assistance from AI systems — specifically **Gemini 4 Neon (XHigh)** (planning, formalization, synthesis, and verification) and **Gemini Helium (XHigh)** (parallel implementation and auditing) — across Lean 4 proof drafting, code generation, experimental automation, and manuscript preparation. Every active formal theorem (**111/111**) was machine-checked across four independent Lean 4 proof-checking kernels (`lean v4.14.0`, Rust `nanoda_bin v0.4.33`, `lean4checker`, and `lean4lean`) without `sorry` or custom axioms, and every empirical number was generated by executed DNS, PyTorch, C, and CUDA runs cross-audited against raw SHA-256-indexed JSON artifacts.
