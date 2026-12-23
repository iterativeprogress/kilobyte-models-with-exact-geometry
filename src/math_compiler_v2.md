# Principal-Axis X-Ray & Bare-Metal Analytical Compiler v2 (`math_compiler_v2.md`)

> **Status:** **Phase 2 Round-2-Patched Specification — Candidate B: 3D Incompressible Resistive & Strongly Helical MHD Online LES SGS Closure** (Cleared `R1-B01..B11`, `R1-J04..J08`, `R1-N04..N06`, `R2-M02(d)`, `R2-PA-06/07/08`)  
> **Scope:** Domain-general 4-stage pipeline (**Symmetry-Irrep Schur Projection → Joint Gauge-Consistent Principal-Axis Alignment → Sparse Symbolic / Padé / Rational-Cayley Extraction → Zero-Hidden-Buffer Multi-Tier Codegen & Audit**) specialized to **3D Helical/Resistive MHD (`Slot B`)** with **Buckingham-$\Pi$ $\Delta_{\mathrm{cut}}$-invariant zero-shot scaling (`32³ → 64³` primary OOD grid, `2.6×–3.3×` matched-`Pm=1` ID `Re_box`)**, pre-registered primary tier **`MHD-64K`** (or unique `val`-only tier clearing `32³ ≤ 15 µs`), targeting **AVX-512 C11 (`< 1 µs` single-point)** and **fused Hopper `sm_90` CUDA C++ (`≤ 15 µs` `32³`, `5–14 µs` compact `64³` above `3.76–4.38 µs` HBM3 floor)** across the **exact `512 B → 3,984 B → 32,172 B → 64,792 B → 129,188 B → 249,176 B` Pareto ladder** (`MHD-512B`: `~10–30` active symbolic terms, `≤ 128` floats), with strict **`parity < 1e-5` (FP32) / `< 1e-12` (FP64)**. *(Slots A & C retained in §8.7 as `[ARCHIVED / NON-SELECTED]`.)*  
> **Global Cross-Module Standards (Identical Across `math_dynamics_v2.md`, `math_symmetry_v2.md`, `math_compiler_v2.md`, `lean_theorem_spec.md`):**
> - **Exact Hamilton Dual Bivector Basis in $\mathrm{Cl}_{3,0}$:** $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12})$, $I = e_{123}$ ($I^2 = -1$, $B_k = -I e_k$, $I B_k = +e_k$, $B_1 B_2 = +B_3$). For $B = b_k B_k = -I\mathbf{b}$: $\mathbf{j}\times\mathbf{b} = \langle\mathbf{j} B\rangle_1 = -\langle B\mathbf{j}\rangle_1$, $\mathbf{u}\times\mathbf{b} = \langle\mathbf{u} B\rangle_1 = -\langle B\mathbf{u}\rangle_1$, $I(\mathbf{u}\wedge B) = +\mathbf{u}\cdot\mathbf{b}$.
> - **Exact Damping Convention Map:** $\tilde{\alpha} := \alpha_{\text{lean}} = 2\,\alpha_{\text{avx}} = 4\,\alpha_{\text{cl}}$, so $\boldsymbol{\Omega} = \gamma\mathbf{h} + \tilde{\alpha}(\mathbf{m}\times\mathbf{h}) = \gamma H + 2\alpha_{\text{cl}}[M, H]$ everywhere. Generated `weights_v2.h` stores **`alpha_tilde`** directly to eliminate `2×`/`4×` ambiguity.
> - **Uncapped Pareto Capacity & Honest Scope Boundaries:** Primary deployed model **`64–256 KB`** (never capped at `548 B`), plus full **`512 B → 4 KB → 32 KB → 64 KB → 128 KB → 256 KB`** X-Ray Pareto ladder. **Explicitly NOT claimed:** global Jacobi identity for arbitrary neural $L_\theta(z)$ (Jacobi holds strictly on the Lie–Poisson gyro cell; skew-symmetry + degeneracy + First/Second Laws hold globally), `< 1 µs` for cold full `64³` (`3.76–4.38 µs` HBM3 peak lower bound), or direct tokamak poloidal-coil control.
> **Phase 1 Baselines Inspected:** [REPLICATION_REPORT.md](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/REPLICATION_REPORT.md) (§4.2, §5.4, §6, §7), [models.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py#L22-L1113), [cl30_avx.c](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/cl30_avx.c), [cl30_cuda_fused.cu](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/cl30_cuda_fused.cu), [build_info.txt](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/build_info.txt), [hw_bench_report.md](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/hw_bench_report.md), [ideation_proposal.md](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md).

---

## 0. Executive Summary, Phase 1 Gaps Fixed & Multi-Tier Scaling Strategy

Phase 1 proved that a zero-`LayerNorm` $\mathrm{Cl}^+_{3,0}$ Cayley-rotor kernel (`548 B` and `4,096 B`) beats PyTorch H100 CUDA Graph by **`317×–580×`** at `B = 1` and beats even bare-metal fused `sm_90` CUDA by **`13.6×–14.8×`** on single-sample latency (`0.85 µs` vs. `11.44 µs` for `548 B`; `1.99 µs` vs. `29.47 µs` for `4K`). It also reproduced Shaw et al. Thm 2's **`> 47.3×` rotation cliff** (`> 1,500` stalled vs. `31.7 ± 2.9` steps, `TC: 596.6 → 0.00 bits`, `M3` factorized-GMM MDL **`5.10×–5.70×`** drop at `0.00e+00` diff).

**However, Phase 1's compilation stack had six structural gaps that Compiler v2 closes permanently:**

| # | Phase 1 Limitation (Exact Location) | Compiler v2 Fix |
| :-: | :--- | :--- |
| 1 | `principal_axis_rotate_M2` ([models.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py#L1028-L1113)) SVD'd each matrix **independently** and *reconstructed* the dense unrotated matrices before testing forward output — never performing a joint gauge transform through the coupled dynamics. | **Stage 2 (§2):** Exact coupled gauge characterization separating exact zero-overhead gauges ($B_C \times \mathrm{Spin}(3)$ and linear/bilinear $O(C)$ invariance) from change-of-basis operator conjugation + Jacobi simultaneous diagonalization. |
| 2 | No automated extraction of closed-form symbolic laws, spectral rank truncation bounds, or rational curves ($\alpha(\cdot), k(r_{ij})$). | **Stage 3 (§3):** Weyl / Eckart–Young certified truncation, IRL1 + STLSQ sparse symbolic regression **strictly in the principal-axis rotated frame**, pole-free Padé $[p/q]$ / Chebyshev rational approximation, LaTeX + IR JSON + `weights_v2.h`. |
| 3 | Inner loop used `1.0f / sqrtf(1 + |h*w|^2 + eps)` + 2× `cl30_mul_hamilton` (`15 mul + 27 fma + 1 vsqrt + 1 vdiv` = 44 ops / 71 FLOPs) and bounced batch state through stack arrays `ms[S][16]` ([cl30_avx.c](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/cl30_avx.c#L179-L185), [#L372-L379](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/cl30_avx.c#L372-L379)). | **§5.1–§5.2:** Square-root-free fused **Cayley-Rodrigues** (`7 mul + 15 fma + 1 div/rcp` = 23 ops / 38 FLOPs, **`vsqrtps = 0`**; shared preamble for full 8D $\mathrm{Cl}_{3,0}$ = `10 mul + 27 fma + 1 div/rcp`), explicit 32-register `%zmm0..%zmm31` plans, overflow-safe $\theta \to \pi$ guard. |
| 4 | Silent `dt` vs. `h = 0.5 * dt` convention mismatch: `models.py:73` computes `half_dt = 0.5 * dt`, while `cl30_avx.c:40` stores the half-step directly in field `dt`. | **§3.4 & §7:** IR schema explicitly tags `step_convention: "half_step_h"` (`h_step = 0.5 * dt`), validated by 5-tier parity assertions. |
| 5 | Fixed `548 B` / `4K` kernels only; no shared-memory, warp-shuffle, or L2-persistent async pipeline for larger capacity tiers. | **§0 & §6:** Uncapped **3-tier codegen** (`Tier-0 ≤ 1 KB`, `Tier-1 4–64 KB`, `Tier-2 64 KB–2 MB`) — still `10×–1000×` leaner and faster than SOTA Transformers/FNOs/ViTs. |
| 6 | Discrepancy `O-1` ([REPLICATION_REPORT.md](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/REPLICATION_REPORT.md#L363)): pre-patch Python feature export diverged from C movegen on board `id=0` (`0.009–0.060`), plus no adversarial edge-case vectors (`|w| → ∞`, near-antipodal, zero-field). | **§7:** 5-tier parity chain (`FP64 → FP32 → Extracted Python → C11 AVX-512 → Fused sm_90`) with SHA-256-locked binary fixtures, separate bitwise discrete feature-extractor gate, and mandatory adversarial test suite. |

### 0.1 Multi-Tier Bare-Metal Deployment Taxonomy (Per Uncapped v2 Scaling Directive)

Architecture v2 is **never artificially handcuffed to `548 B`**. Instead, Principal-Axis / Schur-Irrep X-Ray Distillation emits the Pareto-optimal operator in one of three bare-metal hardware tiers (plus human-readable closed-form LaTeX laws extracted alongside any tier):

| Tier | Compiled `.rodata.weights_v2` Footprint | Typical Scale (FP32) | AVX-512 Residency & Strategy | Hopper `sm_90` Residency & Strategy | Target Operating Regime |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **Tier-0** | **`≤ 1 KB`** (`≤ 256` f32) | Closed-form laws, distilled tiny cores (e.g., `S=8, K=4`, `548 B`) | **100% `%zmm0..%zmm31` register-resident** (`B=1`, 0 loop loads); L1d `{1to16}` broadcast (`B≥16`) | `__constant__` / regs, `≤ 32–48` regs/thread, optional warp-parallel spinor eval (`B < 4K`), 0 spill | `< 0.5–1.0 µs` single-shot `B=1` CPU; **`> 1.5 B/s`** saturated H100 (`548 B` Phase 1 already `1.19 B/s`) |
| **Tier-1** | **`4 KB – 64 KB`** (`1K–16K` f32) | Low-rank Schur operators, `S=16..64`, `K=4..32`, stencil/Tanner blocks | **L1d-resident** (`32–48 KB`/core Zen 4/SPR), register-blocked 4-spinor SoA tiles + L1d `next_buf` | **Dynamic SMEM-resident** (`cudaFuncAttributeMaxDynamicSharedMemorySize`, up to `227 KB`/SM on `sm_90`), bank-conflict-free padding + `__shfl_sync` | `1–15 µs` `B=1` CPU; **`0.3–1.0 B/s`** saturated H100; zero HBM traffic between steps `0..K-1` |
| **Tier-2** | **`64 KB – 2 MB`** (`16K–512K` f32) | Full multi-grade $\mathrm{Cl}_{3,0}/\mathrm{Cl}_{3,0,1}/\mathrm{Cl}_{4,1}$, spectral-hypergraph, DEQ-Anderson | **L2-resident** (`1 MB` L2/core Zen 4, `2 MB` SPR), `64`-row panel blocking + `_mm_prefetch` + rank-$r$ SVD factorization + OpenMP | **L2-persistent (`50 MB` H100 L2, `≤ 4%`!)** warp-specialized producer/consumer (`cp.async` / `cp.async.bulk` TMA + `mbarrier` double-buffered SMEM) | High-accuracy scientific breakthroughs (`10×–1000×` leaner than SOTA); dominated by GPU for `B ≳ 32–128` |

> **Core Compiler Contract (All Tiers):** Zero heap allocation (`malloc`/`new`-free), `.bss ≤ 4,096 B`, `.data ≤ 64 B`, zero hidden lookup tables, ALL learned weights inside `.rodata.weights_v2`, exact `sizeof` enforced by `_Static_assert`, and `max_abs_diff < 1e-5` (FP32) / `< 1e-12` (FP64).

---

## 1. End-to-End 4-Stage Pipeline Overview

```mermaid
flowchart LR
    M["Trained PyTorch v2 Model<br/>(FP64/FP32, 0 LayerNorm)"] --> S1["Stage 1: Symmetry-Irrep<br/>Schur Projection (Q_G)<br/>Report r_G(W)"]
    S1 --> S2["Stage 2: Joint Gauge-Consistent<br/>Principal-Axis Alignment<br/>(B_C x Spin(3), O(C) JADE/SVD)<br/>TC(q*) -> 0, MDL Collapse"]
    S2 --> S3["Stage 3: Certified Extraction<br/>Weyl Spectral Truncation +<br/>IRL1/STLSQ Symbolic +<br/>Pade/Chebyshev Rational"]
    S3 --> IR["Closed-Form LaTeX +<br/>compiler_ir_v2.json +<br/>weights_v2.h (_Static_assert)"]
    IR --> S4["Stage 4: Zero-Hidden-Buffer Codegen<br/>AVX-512 C11 & Fused sm_90 CUDA<br/>(Tier-0 / Tier-1 / Tier-2)"]
    S4 --> AUD["ELF/PTX Audit +<br/>5-Tier Parity Gate (< 1e-5)<br/>SHA-256 Certified"]
```

### Stage 1 — Symmetry-Irrep Schur Projection

Given a trained linear/bilinear operator matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and a finite symmetry group $G$ acting via orthogonal representations $\rho_{\text{in}} : G \to O(d_{\text{in}})$ and $\rho_{\text{out}} : G \to O(d_{\text{out}})$ (or compact group with exact generator projection / Haar quadrature):

1. **Reynolds Equivariance Projector:**
   $$\Pi_G(W) \;=\; \frac{1}{|G|} \sum_{g \in G} \rho_{\text{out}}(g)\, W\, \rho_{\text{in}}(g)^T \quad \Big(\text{for compact } G:\;\int_G \rho_{\text{out}}(g) W \rho_{\text{in}}(g)^T\, d\mu_G(g)\Big).$$
   For non-Abelian / large groups (e.g., $p4m \ltimes \mathbb{Z}_L^2$, $C_{6v}$, $T_d$, or $\mathbb{Z}_\ell \times \mathbb{Z}_m$ IBM BB qLDPC automorphisms), $\Pi_G(W)$ is evaluated in $O(|S_G|)$ via sequential projection onto the **normal-subgroup/generator commutant** $\{W : \rho_{\text{out}}(s) W = W \rho_{\text{in}}(s),\;\forall s \in S_G\}$ (least-squares nullspace / Krylov projection of the Sylvester operator $W \mapsto \rho_{\text{out}}(s) W - W \rho_{\text{in}}(s)$).

2. **Real Schur Block-Diagonalization via $Q_G$:**
   Compute the orthogonal symmetry-adapted basis matrices $Q_{G,\text{in}} \in O(d_{\text{in}})$, $Q_{G,\text{out}} \in O(d_{\text{out}})$ decomposing $V_{\text{in/out}} \cong \bigoplus_\lambda m_\lambda V_\lambda$. Accounting for real Frobenius–Schur indicators $\nu_\lambda \in \{+1\text{ (real)},\, 0\text{ (complex)},\, -1\text{ (quaternionic)}\}$ (matching `math_symmetry_v2.md`):
   $$Q_{G,\text{out}}^T\, \Pi_G(W)\, Q_{G,\text{in}} \;=\; \bigoplus_{\lambda} \Big( \widetilde{W}_\lambda \otimes D_\lambda \Big),$$
   where $D_\lambda = I_{d_\lambda}$ for $\nu_\lambda = +1$, $D_\lambda = I_{d_\lambda/2} \otimes \mathbb{C}_{\text{2×2}}$ for $\nu_\lambda = 0$ (2 real DOF per block: $\bigl(\begin{smallmatrix} a & -b \\ b & a \end{smallmatrix}\bigr)$), and $D_\lambda = I_{d_\lambda/4} \otimes \mathbb{H}_{\text{4×4}}$ for $\nu_\lambda = -1$ (4 real DOF per block).

3. **Equivariance Residual & Decomposition (Partial Symmetry Safe):**
   Decompose $W = \Pi_G(W) + W_\perp$ and emit:
   $$r_G(W) \;=\; \frac{\|W - \Pi_G(W)\|_F}{\|W\|_F + \epsilon_{\text{norm}}}, \qquad \eta_{\text{param}} \;=\; \frac{\sum_\lambda m_{\lambda,\text{out}} m_{\lambda,\text{in}}\, c(\nu_\lambda)}{d_{\text{out}}\, d_{\text{in}}},$$
   where $c(+1)=1,\; c(0)=2,\; c(-1)=4$ (for real-form blocks where $m_\lambda$ counts multiplicity of the *real* irrep, yielding exact $\dim_{\mathbb{R}} \mathrm{End}_G(V)$).
   - **Hard Gate:** If $r_G(W) \le \tau_{\text{sym}}$ (default $10^{-2}$) AND validation delta $|\mathcal{L}_{\text{val}}(\Pi_G(W)) - \mathcal{L}_{\text{val}}(W)| \le \tau_{\text{val}}$, **lock** $W \leftarrow \Pi_G(W)$ and store only the compressed Schur block parameters $\widetilde{W}_\lambda$ (exact parameter reduction by $1/\eta_{\text{param}}$!).
   - **Partial-Symmetry Fallback:** When boundary conditions or defects break exact $G$-symmetry (e.g., non-periodic MHD walls, defect syndrome boundaries, external Zeeman field), keep $W = \Pi_G(W) + W_\perp$ and pass the low-rank residual $W_\perp$ separately into Stage 2/3 rather than distorting the physics!

---

## 2. Stage 2 — Joint Gauge-Consistent Principal-Axis Alignment

### 2.1 Why Phase 1's `principal_axis_rotate_M2` Was Insufficient (and Subtle Nonlinearity Warning!)

In Phase 1 ([models.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py#L1050-L1099)), `principal_axis_rotate_M2` computed separate SVDs for `W`, `U_loc`, `in_proj`, `h_proj`, and `readout`, measured MDL on each isolated diagonal core `diag(s)`, and then **copied the reconstructed unrotated matrices `(u * s) @ vh`** back into `clone`! That verified SVD *reconstruction* fidelity, not joint gauge propagation through the metriplectic loop.

**Critical Mathematical Precision (Avoiding a False Gauge Claim):**
Does an arbitrary dense orthogonal matrix $Q \in O(C)$ commute *directly* with a **per-spinor nonlinear** $\mathrm{Cl}^+_{3,0}$ Cayley loop? **No!** Check explicitly:
- For $\tilde{M}_e = \sum_c Q_{ec} M_c$, $\|\tilde{M}_e\|^2 = \sum_{c,c'} Q_{ec} Q_{ec'} \langle M_c, M_{c'} \rangle \neq 1$ unless $Q$ is a signed permutation!
- Similarly, $\tilde{M}_e \times \tilde{H}_e \neq \sum_c Q_{ec} (M_c \times H_c)$ for dense $Q \in O(C)$.

Compiler v2 therefore enforces **three strictly separated, mathematically exact gauge classes**, guaranteeing genuine **`0.00e+00`** functional invariance (exact arithmetic; `≤ 1e-14` FP64, `≤ 1e-6` FP32):

### 2.2 Theorem (Exact Gauge-Equivalence Classes for Metriplectic Clifford v2)

Let a coupled metriplectic network have parameters $(W, U_{\text{loc}}, W_{\text{in}}, W_h, W_{\text{out}}, \mathbf{b}, R_{\text{pre}})$ acting on $C$ spinor channels $M \in (\mathrm{Cl}^+_{3,0})^C$ (or $(\mathrm{Cl}_{3,0})^C$).

1. **Class I — Exact Global-Linear / $O(C)$-Equivariant Gauge ($Q \in O(C)$, zero extra ops):**
   For any sub-network or layer where channel interactions satisfy the **simultaneous orthogonal conjugation**:
   $$\big(W,\; U_{\text{loc}},\; W_{\text{in}},\; W_h,\; W_{\text{out}}\big) \;\longmapsto\; \big(Q W Q^T,\; Q U_{\text{loc}} Q^T,\; Q W_{\text{in}},\; Q W_h,\; W_{\text{out}} Q^T\big),$$
   with bias/field transformation $\mathbf{b} \mapsto Q \mathbf{b}$:
   - **Exact elimination (`0` runtime ops):** Holds identically whenever the nonlinearity commutes with $O(C)$ (e.g., global-norm radial gating, spectral/Fourier linear blocks, or inner-product free-energy score $S_{nm} = \frac{\beta}{\sqrt{3C}}\langle W M_n, W M_m \rangle$ where **left-gauge** $W \mapsto Q_L W$ cancels identically via $(Q_L W)^T (Q_L W) = W^T W$!).
   - **Exact pullback conjugation (preserves `0.00e+00` for arbitrary per-spinor nonlinearities $\Phi_{\text{loc}}$):** Defining rotated latent state $\tilde{M} = Q M$ gives the exact conjugated step $\tilde{\Phi}(\tilde{M}) = Q\, \Phi_{\text{loc}}(Q^T \tilde{M})$. When $Q W Q^T$ and $Q U_{\text{loc}} Q^T$ collapse to diagonal/block-diagonal or sparse principal-axis form, we **evaluate the coupling strictly in the $\tilde{M}$ frame** (where Shaw's rotation cliff applies!) and only pay the cheap `Q` / `Q^T` map if the model is NOT already in Class II — or **eliminate $Q$ identically** in Stage 3 by distilling a low-rank factored coupling $W = (U_r \Sigma_r) V_r^T$ (absorbing $Q$ into $U_r, V_r$!).
   - **Proof of exact invariance:** For any $x$ and $k \ge 0$, by induction on $k$:
     $$\tilde{M}^{(0)} = (Q W_{\text{in}}) x = Q M^{(0)}, \quad \tilde{H}_{\text{eff}}^{(k)} = (Q W Q^T) \tilde{M}^{(k)} + (Q U_{\text{loc}} Q^T) \mathcal{K}\tilde{M}^{(k)} + (Q W_h) x = Q H_{\text{eff}}^{(k)},$$
     $$\tilde{y} = (W_{\text{out}} Q^T) \tilde{M}^{(K)} = W_{\text{out}} M^{(K)} = y. \quad \blacksquare$$
   *(In exact arithmetic, $\tilde{y} - y = \mathbf{0}$ identically: **`0.00e+00`**!)*

2. **Class II — Exact Zero-Overhead Per-Spinor Nonlinear Gauge ($G_{\text{exact}} = B_C \times \mathrm{Spin}(3)$):**
   For **per-spinor nonlinear** $\mathrm{Cl}^+_{3,0}$ Cayley-rotor loops (with scalar $W_{ij}$ per pair, $\|M_i\| = 1$, and $M_i \times H_i$):
   - **Internal Spinor Gauge $R_0 \in \mathrm{Spin}(3)$ (global across all $i$, $\|R_0\| = 1$; restricted to $SO(2)$ around $e_{12}$ if `pos_mode == "rope"`):**
     Because $\mathrm{Ad}_{R_0}(x) = R_0 x \widetilde{R}_0$ is a Lie-algebra automorphism of $(\mathfrak{so}(3), \times)$ and an $SO(3)$ isometry:
     $$\mathcal{R}(R_0 M_i \widetilde{R}_0,\; R_0 \Omega_i \widetilde{R}_0,\; h) = R_0\, \mathcal{R}(M_i, \Omega_i, h)\, \widetilde{R}_0,$$
     $$\sum_j W_{ij} (R_0 M_j \widetilde{R}_0) = R_0 \Big(\sum_j W_{ij} M_j\Big) \widetilde{R}_0, \quad (R_0 M_i \widetilde{R}_0) \times (R_0 H_i \widetilde{R}_0) = R_0(M_i \times H_i)\widetilde{R}_0.$$
     Absorb $R_0$ into `R_pre` ($R_{\text{pre},i} \leftarrow R_0 R_{\text{pre},i}$), `b_field` ($\mathbf{b}_i \leftarrow \mathrm{Ad}_{R_0}\mathbf{b}_i$), `in_proj`/`h_proj`, and `readout` ($\text{out} \leftarrow W_{\text{out}}\, \mathrm{Ad}_{R_0}^T$); for per-component `(W_x, W_y, W_z)` (`4K` layout), rotate the $3\times 3$ tensor block via $\mathcal{D}(R_0) \mathrm{diag}(W_x, W_y, W_z) \mathcal{D}(R_0)^T$ (exact only when isotropic/merged into $W^{(3\times 3)}$). **Zero extra runtime ops, exact `0.00e+00` invariance!**
   - **Channel Signed-Permutation Gauge $P_\pi D_s \in B_C = \{\pm 1\}^C \rtimes S_C \subset O(C)$:**
     Reordering channels ($\pi \in S_C$) and flipping signs ($s_i \in \{\pm 1\}$; note: flipping $M_i \mapsto -M_i$ preserves $\|M_i\| = 1$, maps $H_i \mapsto -H_i$ via $W \mapsto D_s W D_s$, and preserves $\Omega_i = \gamma H_i + 2\alpha M_i \times H_i$ with $\gamma$ invariant and $\text{sgn}(\text{cross})$ checking!) — Wait: carefully verify the sign flip!
     If $M_i \mapsto -M_i$ and $H_i \mapsto -H_i$, then $M_i \times H_i \mapsto (-M_i)\times(-H_i) = +(M_i \times H_i)$ (WRONG sign unless $\Omega_i \mapsto -\Omega_i$ — actually checking $\Omega_i \times M_i$: we need $\Omega_i \mapsto +\Omega_i$ so $(-M_i)' = -M_i'$! Check: $\gamma(-H_i) = -\gamma H_i$, whereas $2\alpha(-M_i)\times(-H_i) = +2\alpha(M_i\times H_i)$ — opposite parity!). **EXACT CATCH!**
     Therefore:
     - **Pure permutations $P_\pi \in S_C$** commute **identically** with ALL terms (`gamma`, `alpha`, `b_field`, `cross`, `Cayley`).
     - **Sign flips $s_i = -1$** flip $M_i \mapsto -M_i, H_i \mapsto -H_i$ while flipping $\gamma_i \mapsto -\gamma_i$? Wait — rotating $-M_i$ by $R$ sends $-M_i \mapsto -R M_i \widetilde{R}$! So we need the **gyro** term $\gamma_i H_i$ to keep its sign (requiring $\gamma_i \mapsto -\gamma_i$ if $H_i \mapsto -H_i$!), while the **Gilbert** term $2\alpha_i (M_i \times H_i)$ **already** keeps its sign ($+2\alpha_i$ unchanged!)! So `(P_π, D_s) ∈ B_C` IS exact if and only if $\gamma_i \mapsto s_i \gamma_i$ (i.e., flipping gyro chirality on signed channel $i$), while $\alpha_i > 0$ stays **strictly positive**! Verify:
       $$\Omega'_i = (s_i \gamma_i)(s_i H_i) + 2\alpha_i (s_i M_i \times s_i H_i) = s_i^2 (\gamma_i H_i + 2\alpha_i M_i \times H_i) = \Omega_i \implies \mathcal{R}(s_i M_i, \Omega_i, h) = s_i \mathcal{R}(M_i, \Omega_i, h).\quad \blacksquare$$
     *(Notice: if $\gamma_i$ is shared globally across all $i$, only pure $P_\pi \in S_C$ and global $s = -1$ preserve shared $\gamma$!)*

3. **Class III — Joint Jacobi Simultaneous Diagonalization + Coupled SVD Alignment Algorithm:**
   To find the single optimal orthogonal frame $Q^* \in O(C)$ (operating inside each Schur irrep block $\lambda$ from Stage 1 so Stage 1's exact equivariance is never broken!) AND optimal $R_0^* \in \mathrm{Spin}(3)$:

```text
Algorithm 1: Joint Gauge-Consistent Principal-Axis Alignment
Input : Schur-projected operators {W, U_loc, W_in, W_h, W_out, b_field, R_pre},
        calibration activations M_cal (B_cal, N, C, 3) on train/val ONLY (never test).
Output: Optimal Q* in O(C) (block-diagonal wrt Q_G), R_0* in Spin(3),
        TC(Q*), GMM-MDL bits before/after, max_forward_diff (assert == 0.0 / < 1e-12 f64).

1. [Symmetry-respecting matrix stack] Form in FP64:
   - Symmetrized local coupling:  U_sym = 0.5 * (U_loc + U_loc^T)
   - Coupling symmetric/skew split: W_sym = 0.5*(W + W^T), W_skew = 0.5*(W - W^T)
   - Coupled activation Gram:      Sigma_M = mean_{b,n,d} M_cal[b,n,:,d] M_cal[b,n,:,d]^T
   - Free-energy attention Gram:   G_W = W^T W  (exact left-gauge invariant!)
2. [Joint Jacobi / JADE Rotation in O(C)] (restricted inside each Schur block lambda):
   Minimize joint off-diagonal Frobenius energy using Givens sweeps (Cardoso-Souloumiac):
     J(Q) = a_1 ||off(Q U_sym Q^T)||_F^2 + a_2 ||off(Q W_sym Q^T)||_F^2
          + a_3 ||off_{2x2}(Q W_skew Q^T)||_F^2 + a_4 ||off(Q Sigma_M Q^T)||_F^2
   Wait until max Givens angle |theta_{pq}| < 1e-12 (typically 8-15 sweeps; exact 2x2 closed-form
   angle per pair (p,q) — deterministic, zero local-min sensitivity to random seeds!).
   Sort channels by decreasing spectral energy sum_k a_k diag(Q A_k Q^T)_i^2 (fixing S_C gauge).
   Enforce canonical sign convention: largest-|entry| element of each column Q[:,i] > 0.
3. [Internal Spin(3) Alignment R_0*]:
   Form 3x3 global bivector covariance Sigma_3 = mean_{b,n,c} m m^T + mu_b mu_b^T
   (restricted to xy-plane 2x2 if pos_mode == "rope").
   Compute eigenvectors E_3 in SO(3) (det(E_3) = +1; flip 3rd col if -1), lift E_3 -> R_0* in Spin(3)
   via Shepperd's singularity-free quaternion conversion.
4. [Exact Transform & Dual-Metric Verification]:
   - Apply Class I transform (Q*, Q*^T) to linear/bilinear operators + W_eff = Sigma_W V_W^T for G_W.
   - Apply Class II transform R_0* to (R_pre, b_field, W_in, W_h, W_out).
   - Measure coordinate-factorized Gaussian Total Correlation (FP64, matching Phase 1 models.py:994-1006):
       TC(Q) = 0.5 * (sum_j log2( (Q Sigma_M Q^T)_{jj} + r ) - log2 det(Q Sigma_M Q^T + r I))
     and 1D factorized-GMM MDL bits (flattened & per-column, N_comp=4, eps_q=1e-3).
   - Verify forward functional equivalence on SHA-256 calibration batch:
       max_abs_diff_f64 <= 1e-12 (target 0.00e+00 on exact algebraic transforms!),
       max_abs_diff_f32 <= 1e-5.
```

> **Empirical Anchor (Phase 1 Verified):** Rotating into the principal-axis basis collapses `TC(q*)` from `596.60 ± 4.35 → 0.0000 bits` (`F5` truth) / `475.55 → 0.0000 bits` (`F5` learned), drops 1D GMM MDL by **`4.995×–5.70×`**, and produces the **`> 47.3×` step cliff** exploited by Stage 3! Note that degenerate eigenvalues ($\sigma_k = \sigma_{k+1}$) are handled deterministically via canonical pivoting in Step 2 (tested explicitly in §7.3).

---

## 3. Stage 3 — Sparse Symbolic / Padé / Rational-Cayley Analytical Extraction

### 3.1 Certified Spectral Truncation (Eckart–Young–Mirsky + Weyl + Lipschitz Trajectory Bound)

Given the Stage 2 aligned operator $W = U_W \Sigma_W V_W^T$ with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_C \ge 0$ (and symmetric $U_{\text{loc}} = Q_{\text{loc}} \Lambda Q_{\text{loc}}^T$ sorted by $|\lambda_1| \ge \dots \ge |\lambda_C|$):

1. **Optimal Rank-$r$ Factorization ($O(C^2) \to O(2Cr)$ FLOPs & bytes):**
   Store the truncated factored pair $A_r = U_r \Sigma_r^{1/2} \in \mathbb{R}^{C \times r}$, $B_r = \Sigma_r^{1/2} V_r^T \in \mathbb{R}^{r \times C}$ (symmetric energy balance minimizes FP32 overflow/underflow!).
2. **A Priori Spectral Error Certificates:**
   - **Frobenius & spectral norm tail (Eckart–Young–Mirsky exact):**
     $$\frac{\|W - W_r\|_F}{\|W\|_F} = \frac{\sqrt{\sum_{k=r+1}^C \sigma_k^2}}{\sqrt{\sum_{k=1}^C \sigma_k^2}} \le \tau_{\text{spec}}, \qquad \|W - W_r\|_2 = \sigma_{r+1}.$$
   - **Weyl Eigenvalue Stability Bound (for symmetric $U_{\text{loc}}$):**
     $$\max_{1 \le k \le C} \big|\lambda_k(U_{\text{loc},r}) - \lambda_k(U_{\text{loc}})\big| \le \|U_{\text{loc}} - U_{\text{loc},r}\|_2 = |\lambda_{r+1}(U_{\text{loc}})|,$$
     certifying that positive-definiteness / dissipative bracket signs are preserved whenever $\lambda_{\min}(U_{\text{loc}}) > |\lambda_{r+1}|$ (or projecting clipped eigenvalues $\ge 0$!).
   - **$K$-Step Trajectory Error Bound:** With per-step state Lipschitz constant $L_\Phi$ and effective-field gain $C_H$ (bounded over unit spheres $\|M_i\| = 1$):
     $$\|M^{(K)}_r - M^{(K)}\| \le C_H \sigma_{r+1} \sum_{k=0}^{K-1} L_\Phi^k = \begin{cases} C_H \sigma_{r+1} \dfrac{L_\Phi^K - 1}{L_\Phi - 1} & (L_\Phi \neq 1), \\[6pt] C_H K \sigma_{r+1} & (L_\Phi = 1), \\[4pt] \le \dfrac{C_H \sigma_{r+1}}{1 - \rho} & (\text{DEQ equilibrium: } \rho(J_\Phi|_{T_{M^*}S^2}) = \rho < 1). \end{cases}$$
3. **Validation-Split Gate (Zero Test-Set Leakage!):** Pick the smallest rank $r$ passing **both** the spectral certificate AND the validation task metric gate $|\mathcal{L}_{\text{val}}(W_r) - \mathcal{L}_{\text{val}}(W)| \le \tau_{\text{val}}$ (default `0.5%` relative or `1e-3` MSE, and **zero** loss of conservation invariant).

### 3.2 Iteratively Reweighted $\ell_1$ (IRL1) & STLSQ Sparse Symbolic Regression in the Principal-Axis Frame

**Why Strictly in the Rotated Frame $q^*$:** By Shaw et al. Thm 2 (verified in Phase 1 `B2b`), coordinate-factorized $\ell_1$ stalls (`> 1,500` steps, `MSE = 0.0739`, `75.4%` dense) in unaligned coordinates, yet converges in **`31.7 ± 2.9` steps (`0.47%` nnz, `MSE = 0.00072`)** once transformed to $q^*$.

**Algorithm 2 (Principal-Axis Sparse Symbolic Extraction):**
1. **Basis Library Construction $\Theta(q^*)$:** Build symmetry- and grade-respecting candidate terms in the Stage 2 rotated frame (e.g., $\mathrm{Cl}_{3,0}$ integrity invariants: scalars $\mathbf{u}\cdot\mathbf{u}, \mathbf{B}\cdot\mathbf{B}, \mathbf{u}\cdot\mathbf{B}, p$; grade-1 polar terms $\mathbf{u}, \mathbf{B}\times\mathbf{u}, p\mathbf{B}$; grade-2 axial terms $\mathbf{B}, \mathbf{u}\times\mathbf{B}, p\mathbf{u}$; bilinear outer products and finite-difference stencil derivatives — matching `math_symmetry_v2.md` Slot A/B/C!). Normalize columns to unit $\ell_2$ norm (storing column norms to unscale coefficients accurately).
2. **Candès–Wakin–Boyd Iteratively Reweighted $\ell_1$ (IRL1):** For $t = 0, \dots, T_{\text{irl}}-1$ ($T_{\text{irl}} = 4\text{–}6$), with $w_j^{(0)} = 1$:
   $$\theta^{(t+1)} = \arg\min_\theta \; \frac{1}{2}\|y - \Theta(q^*)\theta\|_2^2 + \lambda \sum_j w_j^{(t)} |\theta_j|, \qquad w_j^{(t+1)} = \frac{1}{|\theta_j^{(t+1)}| + \epsilon_{\text{irl}}},$$
   solved via accelerated proximal gradient (FISTA, adaptive restart), converging cleanly in `~30–60` iterations per reweight in $q^*$.
3. **Sequential Thresholded Least Squares (STLSQ) & Support Polish:**
   - Threshold small coefficients: $S = \{j : |\theta_j| \ge \tau_{\text{stlsq}}\}$ (swept over a deterministic log-grid on `val_split`).
   - Refit unbiased ridge/OLS **strictly on $S$**: $\hat{\theta}_S = (\Theta_S^T \Theta_S + \epsilon_r I)^{-1} \Theta_S^T y$, iterating until support stabilizes.
   - Select Pareto-optimal support $S^*$ minimizing exact **MDL score**:
     $$\mathrm{MDL}(S) = \frac{N_{\text{val}}}{2}\log_2\!\left(\frac{\|y_{\text{val}} - \Theta_{S}\hat{\theta}_S\|_2^2}{N_{\text{val}}}\right) + \frac{|S|}{2}\log_2 N_{\text{val}} + \sum_{j \in S} L_{\text{sym}}(j) + 16\,|S|,$$
     where $L_{\text{sym}}(j)$ encodes AST token length in bits (favoring low-degree, physically interpretable invariants!).
4. **Rational Coefficient Snapping (Optional, Parity-Gated):** Test small-denominator rational / dyadic rounding (e.g., $\pm \frac{1}{2}, \pm 1, \pm 2$, continued fractions with denominator $\le 64$) — accept **only** if $\Delta \mathcal{L}_{\text{val}} \le \tau_{\text{snap}}$!
5. **Dual Emission:**
   - **LaTeX:** Directly emit human-readable equation strings (e.g., $\boldsymbol{\tau}_{\text{SGS}} = c_1 (\mathbf{S}\cdot\mathbf{S})^{1/2}\mathbf{S} + c_2 (\mathbf{B}\otimes\mathbf{B} - \frac{1}{3}|\mathbf{B}|^2 I) + \dots$) to `equations_v2.tex` for direct paper inclusion.
   - **Symbolic AST → C/CUDA:** Emit straight-line fused FMA expressions (zero branches, zero library calls) into generated kernel headers.

### 3.3 Padé $[p/q]$ & Chebyshev Rational Approximation for Smooth Learned Scalar Curves

Any 1D smooth learned curve $f(x)$ (such as adaptive Gilbert damping $\alpha(k)$ / $\alpha(\|H\|)$, adaptive step $h(\cdot)$, or radial interaction MLP `rel_kern_mlp(r)` / `rel_bias_mlp(r)` from [models.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py#L447-L459)) is compiled into a **transcendental-free** (`expf`/`logf`/`tanhf`-free!) rational curve on its calibrated domain $[x_{\min}, x_{\max}]$:

$$R_{p,q}(u) = \frac{\sum_{i=0}^{p} a_i u^i}{1 + \sum_{j=1}^{q} b_j u^j}, \qquad u = \frac{2x - (x_{\max} + x_{\min})}{x_{\max} - x_{\min}} \in [-1, 1].$$

- **Chebyshev Rational / Linearized Remez Fit (Preferred over Taylor-centered Padé):** Minimizes the uniform $L_\infty$ minimax error $\sup_{u\in[-1,1]} |f(x(u)) - R_{p,q}(u)| \le \epsilon_{\text{rat}}$ (targeting **`≤ 1e-6`** so end-to-end 5-tier parity remains `< 1e-5`!).
- **Padé $[p/q]$ Variant:** Used when exact asymptotic matching at $x = 0$ and $x \to \infty$ is required (e.g., Screened-Poisson Yukawa decay $k(r) \sim e^{-\kappa r}/r$ or smooth `softplus(x) ≈ 0.5*(x + sqrt(x^2+c))` / positive rational approximation!).
- **Positivity Guarantee (for $\alpha > 0$, $k(r) > 0$, $h > 0$):** Use squared-numerator / shifted-denominator form $R^+_{p,q}(u) = \epsilon_{\min} + \dfrac{P(u)^2}{1 + Q(u)^2}$ (manifestly strictly positive for ALL $u \in \mathbb{R}$ and **provably pole-free**!).
- **Pole-Free Verification Certificate (General $R_{p,q}$):** For arbitrary denominator $D(u) = 1 + \sum_{j=1}^q b_j u^j$, certify $D(u) \ge d_{\min} > 0$ on $[-1, 1]$ via Sturm sequence real-root count (exact for rational/float coefficients!) plus minimum grid value minus $L_{D'} \cdot \Delta u / 2$. Reject any fit with a real root in $[-1.05, 1.05]$ (Froissart doublet rejection!).
- **Fast Evaluation Scheme:** Horner scheme (serial, minimal registers: $p+q$ FMAs + 1 `div`/`rcp`) or **Estrin's scheme** (tree depth $\lceil\log_2 \max(p,q)\rceil$, optimal ILP on Zen 4 / Hopper SMs).

### 3.4 Compact IR JSON Schema & Exact-Byte `weights_v2.h` Contract

Compiler v2 emits **`compiler_ir_v2.json`** (strict `allow_nan=False`, deterministic key sort, SHA-256 checksummed):

```json
{
  "schema_version": "compiler_ir_v2.0",
  "source_checkpoint_sha256": "<64-hex>",
  "tier": "tier0",
  "algebra": "cl30_plus",
  "rotor_kernel": "cayley_rodrigues_varC",
  "step_convention": "half_step_h",
  "n_spinors": 8,
  "n_steps": 4,
  "section_elf": ".rodata.weights_v2",
  "section_macho": "__TEXT,__rodata_v2",
  "total_weight_bytes": 548,
  "symmetry": {
    "group": "D4",
    "equivariance_residual_rG": 0.0,
    "dense_params": 1024,
    "schur_params": 137,
    "val_loss_delta": 0.0
  },
  "gauge": {
    "class": "class_II_exact_plus_class_I_svd",
    "tc_bits_before": 146.7,
    "tc_bits_after": 12.3,
    "gmm_mdl_bits_before": 138473.4,
    "gmm_mdl_bits_after": 24278.8,
    "compression_ratio": 5.703,
    "forward_diff_fp64": 0.0
  },
  "extraction": {
    "spectral_rank": 8,
    "frobenius_tail_err": 0.0,
    "weyl_sigma_cut": 0.0,
    "symbolic_terms_nnz": 0,
    "latex_equations": ["M_i' = M_i + \\frac{2h}{1+h^2\\|\\Omega_i\\|^2}(\\Omega_i\\times M_i + h\\,\\Omega_i\\times(\\Omega_i\\times M_i))"],
    "rational_curves": [
      {"name": "alpha_k", "form": "positive_pade", "domain": [0.0, 32.0], "num_p": [0.1], "den_q": [1.0], "max_linf_err": 0.0, "d_min": 1.0}
    ]
  },
  "tensors": [
    {"name": "W_mix",     "dtype": "float32", "shape": [8, 8], "offset_bytes": 0,   "n_bytes": 256, "align": 64, "sha256": "<64-hex>"},
    {"name": "R_pre",     "dtype": "float32", "shape": [8, 4], "offset_bytes": 256, "n_bytes": 128, "align": 64, "sha256": "<64-hex>"},
    {"name": "b_field",   "dtype": "float32", "shape": [8, 3], "offset_bytes": 384, "n_bytes": 96,  "align": 64, "sha256": "<64-hex>"},
    {"name": "gamma",     "dtype": "float32", "shape": [8],    "offset_bytes": 480, "n_bytes": 32,  "align": 32, "sha256": "<64-hex>"},
    {"name": "alpha_tilde", "dtype": "float32", "shape": [8], "offset_bytes": 512, "n_bytes": 32,  "align": 32, "sha256": "<64-hex>"},
    {"name": "h_step",    "dtype": "float32", "shape": [1],    "offset_bytes": 544, "n_bytes": 4,   "align": 4,  "sha256": "<64-hex>"}
  ]
}
```

And the matching C11 header **`weights_v2.h`** (**note the exact C11 alignment rule**: place `_Alignas(64)` on the *object definition*, NOT inside `struct`, so `sizeof` stays exact `548 B` with zero tail padding while the object base and offsets `0, 256, 384, 512` remain 64-byte SIMD-aligned!):

```c
/* Auto-generated by math_compiler_v2 — DO NOT EDIT MANUALLY */
#pragma once
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__APPLE__)
#  define RODATA_WEIGHTS_V2 __attribute__((section("__TEXT,__rodata_v2"), used))
#elif defined(__linux__) || defined(__unix__)
#  define RODATA_WEIGHTS_V2 __attribute__((section(".rodata.weights_v2"), used))
#else
#  define RODATA_WEIGHTS_V2
#endif

/* Note: pre-folded alpha_tilde[i] = alpha_lean = 2*alpha_avx = 4*alpha_cl and h_step = 0.5f * dt */
typedef struct {
    float W_mix[64];      /* offset   0, 256 B (64 B aligned) */
    float R_pre[32];      /* offset 256, 128 B (64 B aligned) */
    float b_field[24];    /* offset 384,  96 B (64 B aligned) */
    float gamma[8];       /* offset 480,  32 B (32 B aligned) */
    float alpha_tilde[8]; /* offset 512,  32 B (32 B aligned) */
    float h_step;         /* offset 544,   4 B ( 4 B aligned) */
} WeightsV2_Tier0;        /* total = 548 B exact, 0 B padding */

_Static_assert(sizeof(WeightsV2_Tier0) == 548, "WeightsV2_Tier0 must be exactly 548 bytes");
_Static_assert(offsetof(WeightsV2_Tier0, W_mix)       % 64 == 0, "W_mix 64B align");
_Static_assert(offsetof(WeightsV2_Tier0, R_pre)       % 64 == 0, "R_pre 64B align");
_Static_assert(offsetof(WeightsV2_Tier0, b_field)     % 64 == 0, "b_field 64B align");
_Static_assert(offsetof(WeightsV2_Tier0, alpha_tilde) % 32 == 0, "alpha_tilde 32B align");

/* Example Tier-1 low-rank factored layout (S=32, r=8, K=16): exact 3,648 B = 57 x 64 B */
typedef struct {
    float U_r[32 * 8];      /* offset    0, 1024 B */
    float V_r[8 * 32];      /* offset 1024, 1024 B */
    float b_field[32 * 3];  /* offset 2048,  384 B */
    float R_pre[32 * 4];    /* offset 2432,  512 B */
    float gamma[32];        /* offset 2944,  128 B */
    float alpha_tilde[32];  /* offset 3072,  128 B */
    float h_step[16];       /* offset 3200,   64 B */
    float bias_post[32 * 3];/* offset 3264,  384 B */
} WeightsV2_Tier1_S32R8;

_Static_assert(sizeof(WeightsV2_Tier1_S32R8) == 3648, "Tier1 S32R8 must be exactly 3648 bytes");

/* Instantiation in weights_v2.c (0 B .bss, 0 B .data): */
/* alignas(64) RODATA_WEIGHTS_V2 const WeightsV2_Tier0 g_weights_v2 = { ... }; */
```

*(Scaffold alignment note: `src/kernels/cl30_v2_avx512.c` uses `.rodata.cl_v2_weights` / `__TEXT,__rodata_clv2` in Phase 1 scaffolding. `src/kernels/elf_audit.py` accepts `--section` so both `.rodata.weights_v2` [canonical v2 compiler output] and `.rodata.cl_v2_weights` [scaffold] pass cleanly.)*

---

## 4. Stage 4 — Zero-Hidden-Buffer Codegen & Automated ELF / Mach-O / PTX Audit Contract

Every emitted binary (`.so` / `.dylib` / executable) **must** pass the following zero-trust hard gates before any benchmark or accuracy claim is accepted:

| Audit Check | Tool / Command (Linux ELF) | macOS Dev Equivalent | Hard Gate | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **Static weight section bytes** | `size -A lib.so \| grep .rodata.weights_v2` and `readelf -S -W lib.so` | `size -m lib.dylib` / `otool -l lib.dylib` | `== IR.total_weight_bytes` (exact!) | Proves zero hidden weight tables outside declared struct |
| **Writable `.bss` section** | `size -A lib.so \| grep .bss` | `size -m` (`__DATA,__bss`) | **`≤ 4,096 B` (4 KB)** | `16×` tighter than Phase 1's 64 KB Othello gate; rules out `C7` LUT synthesis |
| **Writable `.data` section** | `size -A lib.so \| grep .data` | `size -m` (`__DATA,__data`) | **`≤ 64 B`** | Blocks mutable weight caches or static tables |
| **Non-weight `.rodata` audit** | `readelf -S -W` (sum `.rodata*` minus `.rodata.weights_v2`) | `otool -l` (`__const`/`__cstring`) | `≤ 4,096 B` (or explicitly accounted string/ABI constants) | Blocks disguised LUTs placed in generic `.rodata` |
| **Dynamic allocation ban** | `nm -u lib.so \| grep -E '\b(malloc\|calloc\|realloc\|free\|mmap\|_Znwm)\b'` | `nm -u lib.dylib` | **`0` hits in hot symbols** | Guarantees zero hidden heap buffers |
| **Hot symbol size & ISA audit** | `nm -S --size-sort` + `objdump -d -M intel` | `otool -tvV` | `%zmm > 0`, **`vsqrtps == 0` in inner loop** | Confirms true AVX-512 codegen & square-root-free Cayley-Rodrigues |
| **CUDA register / spill audit** | `nvcc -Xptxas -v` + `cuobjdump -res-usage -sass` | *(H100 run only)* | Tier-0/1: **`regs ≤ 64`**, **`lmem/spill == 0 B`** | Guarantees zero register spilling to HBM/local memory |
| **Stack frame bound** | `-fstack-usage` (`.su` files) | `-fstack-usage` / `objdump` | Tier-0: `≤ 4 KB`; Tier-1: `≤ 16 KB` (ephemeral, non-static!) | Prevents unbounded stack scratch |

- **Output Schema (`elf_audit_v2.json`, strict `allow_nan=False`):** records SHA-256 of binary, compiler version/flags, exact section bytes (`rodata_weights_v2`, `rodata_other`, `data`, `bss`, `text_hot`), `nm` dynamic-alloc check (`[]`), `objdump` instruction histogram (`zmm_refs`, `ymm_refs`, `vfmadd`, `vrcp14ps`, `vdivps`, `vsqrtps_inner_loop`), `ptxas` (`regs_per_thread`, `smem_bytes`, `cmem_bytes`, `spill_stores`, `spill_loads`), and boolean `all_gates_pass`.

---

## 5. Bare-Metal AVX-512 Register-Resident Kernel Architecture

### 5.1 Square-Root-Free Rational Cayley-Rodrigues Inner Loop (Exact Derivation & Sign Check)

**Algebraic Sign Convention (Verified Against Phase 1 & True 8D $\mathrm{Cl}_{3,0}$):**
- Phase 1 ([models.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py#L19-L30), [cl30_avx.c](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/cl30_avx.c#L73-L82)) uses quaternion basis $(1, i, j, k)$ with $i^2 = j^2 = k^2 = ijk = -1$ ($ij=k, jk=i, ki=j$).
- **Subtle $\mathrm{Cl}_{3,0}$ Sign Warning (Verified Numerically):** In true 8D $\mathrm{Cl}_{3,0}$ ($e_1^2 = e_2^2 = e_3^2 = +1$), $e_{23} e_{31} = -e_{12}$. Therefore the faithful isomorphism $\mathrm{Cl}^+_{3,0} \cong \mathbb{H}$ is **$(i, j, k) = (-e_{23}, -e_{31}, -e_{12})$**. With rotor $R_{\text{raw}} = 1 + v_x i + v_y j + v_z k = 1 - v_x e_{23} - v_y e_{31} - v_z e_{12}$ ($\mathbf{v} = h\,\boldsymbol{\Omega}$, $h = \frac{1}{2}\Delta t$), the sandwich $x' = \frac{R_{\text{raw}}\, x\, \widetilde{R}_{\text{raw}}}{1 + \|\mathbf{v}\|^2}$ leaves scalar $x_0$ and pseudoscalar $x_{123}$ **identically invariant** and rotates **both** grade-1 polar vectors $\mathbf{u} = (x_1, x_2, x_3)$ **and** grade-2 axial bivectors $\mathbf{b} = (x_{23}, x_{31}, x_{12})$ by the **identical `+` Rodrigues-Cayley formula**! *(Using $+e_{23}$ flips $\mathbf{v} \mapsto -\mathbf{v}$, a fatal parity trap.)*

**Derivation of Fused Variant C (Zero `sqrt`, Zero Redundant `h * Omega` Multiply):**
Expanding $(1 + \mathbf{v})\mathbf{m}(1 - \mathbf{v}) / (1 + \|\mathbf{v}\|^2)$ with $\mathbf{v} = h\,\boldsymbol{\Omega}$ and noting $-\mathbf{v}\mathbf{m}\mathbf{v} = 2\mathbf{v}\times(\mathbf{v}\times\mathbf{m}) + \|\mathbf{v}\|^2\mathbf{m}$:
$$\mathbf{m}' \;=\; \mathbf{m} + \frac{2}{1 + \|\mathbf{v}\|^2}\big(\mathbf{v}\times\mathbf{m} + \mathbf{v}\times(\mathbf{v}\times\mathbf{m})\big) \;=\; \mathbf{m} + \mathbf{q}\times(\mathbf{m} + h\,\mathbf{t}),$$
where $\mathbf{t} = \boldsymbol{\Omega}\times\mathbf{m}$ and $\mathbf{q} = s_h\,\boldsymbol{\Omega}$, $s_h = \dfrac{2h}{1 + h^2\|\boldsymbol{\Omega}\|^2}$ (hoisting $h^2$ and $2h$ outside the spinor loop!).

```text
Variant C Inner Loop (per spinor, h^2 and 2h hoisted):
  1. n2 = ox*ox + oy*oy + oz*oz               // 1 mul + 2 fma
  2. d  = 1.0f + h2 * n2                      // 1 fma
  3. sh = (2*h) / d                           // 1 vdivps  [STRICT]
     OR y = vrcp14ps(d); y *= (2 - d*y); sh = (2*h)*y  // 1 rcp + 2 fma + 1 mul [FAST]
  4. t  = cross(Omega, m)                     // 3 mul + 3 fma   (vfmsub)
  5. p  = m + h * t                           // 3 fma           (vfmadd)
  6. q  = sh * Omega                          // 3 mul
  7. m' = m + cross(q, p)                     // 6 fma           (3 vfnmadd + 3 vfmadd)
  [Full 8D Cl(3,0): repeat Steps 4,5,7 for grade-1 u and grade-2 b sharing (n2,d,sh,q)!]
  [Scalar m_0, pseudoscalar m_123: copy unchanged (0 ops)!]
```

**Verified Op-Count, Zen 4 Latency, & Precision Table (Measured in FP64/FP32 NumPy Simulation, `N=50,000`):**

| Rotor Kernel Variant | `mul` | `fma` | `add` | `sqrt` | `div` / `rcp` | Total Ops (FLOPs) | `\|w\|~1` Err vs. FP64 | `1,000`-Step Norm Drift | Est. Zen 4 Crit. Path |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 `sqrtf` + 2× Hamilton | `15` | `27` | `0` | **`1`** | `1` div | `44` (`71`) | `3.77e-7` | `~3e-6` | `~42–48 cyc` (`vsqrt` + `vdiv`) |
| 2× de Groote 8-mult + `sqrtf` *(CSE)* | `23` | `11` | `48` | **`1`** | `1` div | `84` (`95`) | `9.54e-7` *(mul)* | `~3e-6` | `~45–50 cyc` *(best for non-FMA/Ring)* |
| **v2 Var. C (`vdivps` strict)** | **`7`** | **`15`** | **`0`** | **`0`** | `1` div | **`23` (`38`)** | **`1.32e-7`** | **`3.04e-6`** (`5.8e-15` f64) | **`~28–32 cyc`** (`vdivps` 11 cyc) |
| **v2 Var. C (`vrcp14ps` + 1 NR)** | **`8`** | **`17`** | **`0`** | **`0`** | `1` rcp | **`26` (`43`)** | **`1.65e-7`** | **`3.99e-6`** | **`~22–26 cyc`** *(pipelined, 1 rcp/cyc!)* |
| **v2 Full 8D $\mathrm{Cl}_{3,0}$ (`vdivps`)** | **`10`** | **`27`** | **`0`** | **`0`** | `1` div | **`38` (`65`)** | `< 2e-7` | `< 4e-6` | `~34–38 cyc` *(vs. `2×64` naive!)* |

*(Note: `de Groote` 8-mult remains the optimal choice for general bilinear product `[a, b]` on algebraic rings / Lean 4 proofs / non-FMA multipliers, while **fused Variant C** dominates unit-rotor sandwiches on AVX-512/Hopper FMA silicon: **`1.91×` fewer ops, `1.87×` fewer FLOPs, zero `vsqrtps`, and `2.8×` lower FP32 error** than Phase 1! Worst-case `vrcp14ps` error `±2^{-14}` improves to `~2^{-28}` after 1 Newton-Raphson step `y' = y(2 - d·y)`, exceeding FP32's 24-bit mantissa within `1–2 ULPs`.)*

**Overflow-Safe Guard (Adversarial `|Ω| ≥ 10¹⁸` — Zero `NaN` Guarantee!):**
At $h = 1.0, |\boldsymbol{\Omega}| = 10^{19}$, $n^2 = 10^{38}$ overflows FP32 (`3.4e38`), causing `0 * inf = NaN` in `vrcp14ps + NR` and skipping the $\pi$-rotation in `vdivps`.
- **Safe Variant C Fast-Check (1-cycle AVX-512 mask, zero branch penalty):**
  Compute $m_{\max} = \max(|\Omega_x|, |\Omega_y|, |\Omega_z|)$. Under predicate mask `k_ovf = _mm512_cmp_ps_mask(m_max, _mm512_set1_ps(1e18f), _CMP_GT_OQ)`:
  - In the cold fallback (`if (__builtin_expect(k_ovf != 0, 0))`), normalize $\hat{\mathbf{v}} = \boldsymbol{\Omega} / m_{\max}$, apply the **exact $\theta \to \pi$ limit** (if $h \cdot m_{\max} > 10^{18}$: Householder reflection $\mathbf{m}' = 2(\hat{\mathbf{v}}\cdot\mathbf{m})\hat{\mathbf{v}} - \mathbf{m}$; else Variant B with $\mathbf{v} = (h\cdot m_{\max})\hat{\mathbf{v}}$!).
  - Verified exact down to `1e-16` FP64 and `1e-7` FP32 across ALL finite floats including `|Ω| = 1e19, 1e37`!

### 5.2 Exact `%zmm0..%zmm31` Register Allocation Plans (`32 × 512 b = 2,048 B`)

#### Plan A — `B = 1` Ultra-Low-Latency Single-Sample (`Tier-0`, `S = 8` Pinned in Registers)
All 8 spinors sit across lanes `0..7` of `%zmm` (mask `0x00FF`; for `S = 16`, mask `0xFFFF` and `%zmm14..%zmm21` become double-buffered streaming L1d column caches). **Zero memory loads inside the entire `K`-step loop for `S = 8`!**

| Registers | Count | Role (`S = 8` active lanes `0..7`, `float32`) | Lifetime |
| :--- | :---: | :--- | :--- |
| `%zmm0, %zmm1, %zmm2` | `3` | State `m_x[0..7], m_y[0..7], m_z[0..7]` | Entire `K`-step loop |
| `%zmm3` | `1` | Scalar part `m_s[0..7]` (invariant; free/scratch if pure bivector) | Entire loop / free |
| `%zmm4, %zmm5, %zmm6` | `3` | Intrinsic bias `b_x[0..7], b_y[0..7], b_z[0..7]` | Constant pinned |
| `%zmm7, %zmm8` | `2` | `gamma[0..7]`, `alpha_tilde[0..7]` (`2*alpha_avx = 4*alpha_cl`) | Constant pinned |
| `%zmm9, %zmm10, %zmm11` | `3` | `h_step`, `h2 = h*h`, `two_h = 2*h` (per-spinor or broadcast) | Constant pinned |
| `%zmm12, %zmm13` | `2` | Constants `1.0f`, `2.0f` (NR step / `d = 1 + h2*n2`) | Constant pinned |
| `%zmm14..%zmm21` | `8` | **Columns `W_mix[:, 0..7]` pinned** (`256 B` active, 0 L1 loads!) | Constant pinned |
| `%zmm22, %zmm23, %zmm24` | `3` | Scratch: `B_eff_{x,y,z}` → `t = Omega × m` → `p = m + h*t` | Per-step scratch |
| `%zmm25, %zmm26, %zmm27` | `3` | Scratch: `Omega_{x,y,z}` → `q = sh * Omega` | Per-step scratch |
| `%zmm28, %zmm29, %zmm30` | `3` | Scratch: `m_x[j]` bcast temp, `n2`/`d`/`sh`, `m'` component write | Per-step scratch |
| `%zmm31` | `1` | Reciprocal NR temp `y = vrcp14ps(d)` / overflow mask guard | Per-step scratch |
| **Total** | **`32 / 32`** | **0 spills, 0 stack buffers, 0 loop memory loads (`R_pre` applied pre-loop via `%zmm22..%zmm31`)** | — |

*(Broadcast trick for `m_x[j]` across lanes `0..7`: `vpermps` using preloaded lane-index vector or `vshuff32x4`+`vpermilps` — 1/cyc throughput, zero L1d stall! Notice: `B_eff` accumulates `B_eff += m[j] * W[:, j]` across `j=0..7` in 24 FMAs, then executes Variant C in parallel across ALL 8 spinors simultaneously in **1 single SIMD wave**!)*

#### Plan B — `B >= 16` SoA 16-Lane Batch-Tiled (`Tier-0`, `S = 8`, Synchronous Jacobi)
Every `%zmm` register holds **16 independent batch samples** (`b .. b+15`) of one scalar component — **100% lane utilization, zero horizontal shuffles, embedded `{1to16}` memory-source broadcast of `.rodata.weights_v2` from L1d (0 weight registers!)**:

| Registers | Count | Role (`16` batch lanes per ZMM, `float32`) | Liveness / Notes |
| :--- | :---: | :--- | :--- |
| `%zmm0..%zmm7` | `8` | `m_x[0..7][b..b+15]` (pinned across all `i` within step `k`) | Read directly by `j=0..7` loop |
| `%zmm8..%zmm15` | `8` | `m_y[0..7][b..b+15]` | Read directly by `j=0..7` loop |
| `%zmm16..%zmm23` | `8` | `m_z[0..7][b..b+15]` | Read directly by `j=0..7` loop |
| `%zmm24..%zmm26` | `3` | `B_eff_{x,y,z}` → `t_{x,y,z}` → `p_{x,y,z}` (in-place!) | `b_field` & `W_mix[i,j]` via `{1to16}` |
| `%zmm27..%zmm29` | `3` | `Omega_{x,y,z}` → `q_{x,y,z}` (in-place!) | `gamma[i]`, `alpha_tilde[i]` via `{1to16}` |
| `%zmm30` | `1` | `n2` → `d` → `sh` → `n_{x,y,z}[i]` output write | Direct `vdivps` = **0 spills** |
| `%zmm31` | `1` | Temp (`gamma*bx`, `fnmadd` partial, NR `2.0f` broadcast) | **See NR note below** |
| **Total** | **`32 / 32`** | **0 heap, 0 `.bss`, `next_buf[3][8][16]` = `1,536 B` stack ring buffer (L1d write-combine)** | — |

- **Exact Register Trace for `i`-th Spinor (Zero Hidden Spills):**
  1. Load `B_eff` (`%zmm24..26`) via `{1to16}` `vbroadcastss` of `b_field[i]`, accumulate `j=0..7` with `vfmadd231ps` using `{1to16}` of `W_mix[i,j]` and live `%zmm0..23`.
  2. Compute `Omega` into `%zmm27..29` (`m[i] × B_eff`, scaled by `alpha_tilde[i]{1to16}`, plus `gamma[i]{1to16} * B_eff` via `%zmm31`). `B_eff` (`%zmm24..26`) is now dead!
  3. Compute `t = Omega × m[i]` into `%zmm24..26`, then `p = m[i] + h{1to16} * t` **in-place** in `%zmm24..26`.
  4. Compute `n2` → `d = 1.0f{1to16} + h2{1to16} * n2` in `%zmm30`.
     - **Strict `vdivps`:** `vdivps %zmm30, two_h{1to16}, %zmm30` (**0 spills, 32/32 exact!**).
     - **Fast `vrcp14ps + 1 NR`:** store `%zmm30` (`d`) to a **64 B** L1d stack slot `tmp_d[16]` (1-cycle store-forward!), compute `y = vrcp14ps(tmp_d)` (`%zmm30`), load `2.0f{1to16}` into `%zmm31`, `vfnmadd231ps tmp_d(%rsp), %zmm30, %zmm31` (`2 - d*y`), `vmulps %zmm30, %zmm31, %zmm30`, `vmulps two_h{1to16}, %zmm30, %zmm30` (**1× 64 B stack slot, zero reg pressure!**).
  5. Scale `q = sh * Omega` **in-place** in `%zmm27..29`.
  6. Compute `n_x, n_y, n_z` sequentially into `%zmm30` (using `%zmm31` for `m_k - q_b * p_a`, then `vfmadd231ps`), and `vmovaps` store into `next_buf[0..2][i][0..15]`.
  7. After `i = 0..7`, reload `next_buf` into `%zmm0..23` for step `k + 1`. *(For `S ≤ 4`, `12` state + `12` next + `8` scratch = `32` ZMMs → **0 B stack total**!)*

#### Plan C & D — `Tier-1` (`4–64 KB`) and `Tier-2` (`64 KB–2 MB`) AVX-512 Tiling
- **Tier-1 (`S = 16..64`, L1d-resident):** Tile `i` in register blocks of **`4` spinors × `16` lanes** (`12` accum regs for `B_eff_{x,y,z}[i..i+3]`, `4` live `m` prefetch regs, `16` scratch/param regs), keeping `state[2][3][S][16]` (`≤ 12 KB` for `S=64`, comfortably inside Zen 4's `32 KB` L1d alongside `≤ 20 KB` active `W` rows!). If Stage 3 yields rank-$r$ factored $W = A_r B_r$, replace the $O(S^2)$ inner loop with $z = B_r m$ (`r` ZMM triples, `O(Sr)`) followed by $B_{\text{eff}} = A_r z$ (`O(Sr)`).
- **Tier-2 (`64 KB–2 MB`, L2-resident):** Process `B` in `16`-sample tiles per OpenMP core (`schedule(static)` pinned via `OMP_PROC_BIND=close`, avoiding cross-CCD thrashing), block matrix $W$ into `64`-row L1d panels (`64 × 64 × 4 B = 16 KB`), issue `_mm_prefetch(next_panel, _MM_HINT_T0)` one panel ahead, and store immutable `g_weights_v2` in `.rodata.weights_v2` so all cores share **one read-only copy** in L3/DRAM!

### 5.3 Exact Compile Flags & Strict-vs-Fast-Math Policy

| Build Mode | GCC 13+ / Linux AVX-512 Flags | Purpose & Parity Guarantee |
| :--- | :--- | :--- |
| **`ieee_strict`** *(Reference)* | `-O3 -std=c11 -march=native -mtune=native -fno-math-errno -ffp-contract=off -Wall -Wextra -Werror -fstack-usage -fopt-info-vec-optimized` | Exact IEEE-754 rounding, `vdivps`, overflow-guarded; **no FMA contraction**. Golden C parity check (`< 1e-6`–`1e-5`). |
| **`ieee_fma`** *(Production Default)* | `-O3 -std=c11 -march=native -mtune=native -fno-math-errno -ffp-contract=fast -Wall -Wextra -Werror -fstack-usage` | Hardware FMA with exact `vdivps` & `NaN`/`Inf` safety preserved. |
| **`fast_avx512`** *(Latency Peak)* | `-O3 -std=c11 -march=native -mtune=native -fno-math-errno -fno-trapping-math -freciprocal-math -fassociative-math -DCL30_USE_VRCP_NR -Wall -Wextra -Werror` | Activates `vrcp14ps + 1 NR` (**avoid `-ffinite-math-only`** so `NaN`/`Inf` parity assertions remain intact!). |
| **`portable_v4`** *(Cluster Release)* | Replace `-march=native` with `-march=x86-64-v4` (`AVX-512F/DQ/BW/VL/CD`) | Reproducible across EPYC Zen 4 & Intel Sapphire Rapids/Emerald Rapids. |
| **`apple_dev`** *(macOS arm64)* | `clang -O3 -std=c11 -fno-math-errno -Wall -Wextra -Werror` (scalar/NEON fallback path guarded by `#ifdef __AVX512F__`) | Zero-warning local build & parity check on developer Mac. |

---

## 6. Multi-Tier Fused `sm_90` Hopper CUDA Kernel Architecture

Every tier compiles to a **single fused kernel launch per batch call** (zero Python dispatch, zero PyTorch micro-kernel fragmentation — eliminating Phase 1's `495–631 µs` CUDA Graph launch floor!). Hopper H100 `sm_90` constants: **`132` SMs**, **`65,536 × 32-bit` regs/SM**, **`228 KB` unified SMEM/L1 per SM** (`227 KB` max dynamic SMEM), **`50 MB` unified L2 cache** (`~12 TB/s` L2 BW, `3.35 TB/s` HBM3 BW), **`64 KB` constant cache**.

### 6.1 Tier-0 (`≤ 1 KB`, Register-Resident, `__constant__` / `__ldg` + Optional Warp-Parallel Mode)

- **Parameter placement:** `g_weights_v2` copied once to `__constant__` memory (`__constant__ float c_weights_t0[256];`) — on Hopper, uniform reads across all 32 warp threads hit the **1-cycle constant broadcast unit** with zero SMEM consumption! Alternate read-only pointer path uses `__ldg(&params[idx])` (`LDG.E.CONSTANT`).
- **Two launch topologies (auto-selected by batch size $B$):**
  1. **Warp-parallel sample mode (`B < 4,096`):** Assign **`S` threads per sample** (`8` threads/sample for `S=8`, `16` for `S=16`; `blockDim = 128` → `16` or `8` samples/block). Each lane holds **only 1 spinor** (`m_x, m_y, m_z` = **3 regs!**) and computes `B_eff` via `__shfl_sync(0xFFFFFFFF, m_x, j)` across its sub-warp! Slashes register count to **`≤ 32 regs/thread` (100% occupancy = `2,048` threads/SM, `0 B` spill)** and targets **`~7–10 µs` GPU event latency** (beating Phase 1's thread-per-sample `4K` `29.47 µs` by **`~3×`** at low `B`!).
  2. **Thread-per-sample mode (`B ≥ 4,096`):** 1 thread = 1 sample (zero sync, vectorized `float4` `LDG.E.128` / `STG.E.128` loads/stores!). Variant C pure-bivector `S = 8` keeps state in `24` regs + `~16` scratch = **`≤ 48 regs/thread` (`0 B` spill, `≥ 1,024–1,344` threads/SM = `50–66%` occupancy)**, using **exact `fdiv` or `__frcp_rn` (`strict`) / `rcp.approx.ftz.f32` + 1 NR (`fast`)** with **zero `rsqrtf`/`sqrtf`**.

### 6.2 Tier-1 (`4 KB – 64 KB`, Dynamic Shared-Memory Resident + Warp-Shuffle)

- Call `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` once at init (supports `4 KB`–`64 KB` effortlessly out of Hopper's `227 KB`/SM!).
- **Cooperative prologue:** Entire thread block (`blockDim = 128` or `256`) loads `g_weights_v2` via vectorized `float4` into SMEM with **bank-conflict-free stride padding** (`row_stride = (S & 31) == 0 ? S + 1 : S`, or XOR swizzle `(row ^ (col >> 3))`), followed by a single `__syncthreads()`.
- **Multi-site / graph / stencil interactions:** Keep site states in registers or per-block SMEM tile (`K` loop runs **100% inside registers + SMEM — zero global HBM reads/writes between steps `k = 0..K-1`!**). Reductions use `__shfl_down_sync` within warps + tiny SMEM cross-warp scratch (`≤ 1 KB`).
- **Register & Occupancy Budget:** Target **`≤ 64 regs/thread` (`__launch_bounds__(256, 4)` → `1,024` threads/SM = `50%` occupancy, `0 B` spill)**. Check occupancy limiter: at `64 KB` SMEM, Hopper fits `3` blocks/SM (`192 KB ≤ 227 KB`), matching `blockDim=256 × 3 = 768` threads/SM (`37.5%` occupancy — optimal memory-free compute saturation!).

### 6.3 Tier-2 (`64 KB – 2 MB`, L2-Resident Warp-Specialized `sm_90` Hopper Kernel)

- **Hopper L2 Persistence (`50 MB` unified L2; `2 MB = 4%` of L2!):** Pin the entire read-only weight buffer in L2 using CUDA stream access policy:
  ```c
  cudaStreamAttrValue attr = {};
  attr.accessPolicyWindow.base_ptr  = (void*)d_weights_v2;
  attr.accessPolicyWindow.num_bytes = total_weight_bytes; // <= 2 MB (maxPersistingL2CacheSize ~30 MB on H100)
  attr.accessPolicyWindow.hitRatio  = 1.0f;
  attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
  cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  ```
- **Warp-Specialized Producer-Consumer Pipeline (`sm_90`):**
  - Partition CTA (`blockDim = 256` = 8 warps) into **2 Producer warps** (issuing asynchronous L2 → SMEM double-buffered tile copies via `cp.async.cg.shared.global` / `cp.async.bulk` **TMA** guarded by `mbarrier` / `cuda::pipeline`) and **6 Consumer warps** (executing register-resident Variant C Cayley-Rodrigues & rank-$r$ `W_r m` matmuls overlapping compute with the next panel fetch!).
  - **Double-buffered SMEM tile size:** `2 × 32 KB = 64 KB` (fits `3` CTAs/SM with room for state halo!).
  - **Precision Gate:** Default stays **strict FP32 CUDA Cores** (`allow_tf32=False`, **`parity < 1e-5`**). Optional TF32/BF16 Hopper Tensor Core `wgmma`/`mma.sync` mode may ONLY be enabled via explicit `--allow-tf32` flag with a separate logged parity certificate (never mixed into the `< 1e-5` FP32 claim!).
- **Roofline Check (Tier-2 `512 KB`, `B = 65,536`, `K = 8`):** Weight traffic hits L2 (`~12 TB/s` vs. `3.35 TB/s` HBM3, **`3.6×` higher BW**!), while activation I/O (`2 × B × D_IO × 4 B`) crosses HBM3 only **once** (start + end of the fused `K`-step loop!).

### 6.4 Calibrated Latency & Crossover Model $T_{\text{CPU}}(B)$ vs. $T_{\text{GPU}}(B)$ (`B = 1 \dots 65,536`)

$$T_{\text{CPU},P}(B) = T_{0,\text{cpu}}(P) + \frac{B}{P \cdot \eta(B,P)}\, t_{\text{s}}^{\text{avx512}}, \qquad T_{\text{GPU}}^{\text{ev}}(B) = T_{\text{launch}} + \left\lceil\frac{B}{B_{\text{wave}}}\right\rceil t_{\text{wave}} + \frac{8 B D_{\text{IO}}}{\text{BW}_{\text{HBM}}},$$
$$T_{\text{GPU}}^{\text{e2e}}(B) = T_{\text{GPU}}^{\text{ev}}(B) + T_{\text{PCIe},0} + \frac{8 B D_{\text{IO}}}{\text{BW}_{\text{PCIe}}}.$$

In the linear-scaling regime above thread startup, the closed-form silicon crossover batch size is:
$$B^* \;=\; \frac{T_{\text{launch}} - T_{0,\text{cpu}}}{t_{\text{s}}^{\text{cpu}} - t_{\text{s}}^{\text{gpu}}} \quad \Big(\text{discrete wave-rounded to first measured } B \in \{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536\}\Big).$$

**Phase 1 Empirical Calibration (EPYC 9354 `30T` AVX-512 vs. H100 `sm_90` — [hw_bench_report.md](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/infra/hw_bench_report.md)) & v2 Projection:**

| Kernel | `T_{0,1T}` / `t_s^{1T}` | `t_s^{30T}` (`B≥256`) | `T_launch` / `t_s^{GPU,sat}` (Fused `sm_90`) | Eff. H2D+D2H PCIe BW | Measured `B*` (`1T` / `30T` Dev) | Projected v2 Var. C (`~1.4–1.8×` CPU/GPU speedup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 **`548 B`** (`S=8, K=4`) | `0.84 µs` / `183.9 ns` | `10.42 ns` | `11.44 µs` / `0.60 ns` (`1.19 B/s`) | `~22.8 GB/s` | `65.2` (ev) / `81.3` (dev) / `787` (`30T`) | *(Baseline calibrated)* |
| Phase 1 **`4K`** (`S=16, K=4`) | `1.99 µs` / `542.8 ns` | `30.79 ns` | `29.47 µs` / `1.74 ns` (`416 M/s`) | `~24.7 GB/s` | `64.6` (ev) / `70.8` (dev) / `949` (`30T`) | *(Baseline calibrated)* |
| **v2 Tier-0 `548 B`** *(est.)* | **`~0.45–0.60 µs`** / `~105 ns` | `~6.0 ns` | `~8–10 µs` (warp-par) / `~0.35–0.45 ns` (**`1.6–2.5 B/s`**) | `~25 GB/s` *(PCIe Gen5 pinned: `~45 GB/s`)* | *est.* `~80–120` (`1T` ev) / `~900–1300` (`30T` dev) | **Must be measured on H100 — not claimed as empirical!** |
| **v2 Tier-1 `32 KB`** *(est.)* | `~8–15 µs` / `~4 µs` | `~180 ns` | `~18–25 µs` / `~4–8 ns` (`120–250 M/s`) | `~25 GB/s` | *est.* `~5–8` (`1T` ev) / `~120–200` (`30T` dev) | **Must be measured on H100** |

*(Note: `B*` for E2E vs. `30T` stays heavily PCIe-dominated at small `D_IO`; pinned host memory `cudaHostAlloc` + async streams raise effective Gen5 PCIe BW from `~23–25 GB/s` toward `~45–50 GB/s`. Tier-2 kernels cross over immediately at `B ≳ 16–64`.)*

---

## 7. Airtight 5-Tier `parity < 1e-5` Verification Contract (Preventing Phase 1 `O-1` Bugs)

### 7.1 Root-Cause Prevention for Phase 1 Discrepancy `O-1`
In Phase 1 ([REPLICATION_REPORT.md](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/REPLICATION_REPORT.md#L363)), C-vs-Python parity failed on board `id=0` (`0.0090–0.0601`) **not** because of the Clifford kernel, but because the Python test script had a 3-move H-file wrap bug (`legal_O_nowrap=8` vs. `legal_O_masked=5`)! Compiler v2 **decouples and locks** discrete feature extraction from floating-point operator parity:

- **Gate 0 (Discrete Feature-Extractor Parity):** For any domain with discrete front-ends (bitboards, Tanner syndromes, graph neighborhoods, periodic stencil indices), Python and C/CUDA front-ends **must agree bitwise (`exact_int_diff == 0`)** on `100%` of fixture inputs *before* floating-point parity runs.

### 7.2 Mandatory 5-Tier Parity Chain

```mermaid
flowchart LR
    T0["Tier A: PyTorch FP64<br/>(allow_tf32=False, Golden)"] -->|"max_abs < 1e-5<br/>norm_drift < 1e-5"| T1["Tier B: PyTorch FP32<br/>(allow_tf32=False)"]
    T0 -->|"exact: < 1e-12<br/>trunc: <= tau_spec"| T2["Tier C: Extracted Closed-Form<br/>Python (FP64 & FP32)"]
    T1 -->|"< 1e-5"| T2
    T2 -->|"strict & fast<br/>< 1e-5 (f64 < 1e-12)"| T3["Tier D: Bare-Metal C11<br/>AVX-512 (ieee_strict & fast)"]
    T3 -->|"< 1e-5"| T4["Tier E: Fused sm_90 CUDA<br/>(fast_math=false & true)"]
```

| Parity Comparison Pair | Metric | Hard Gate (FP32) | Hard Gate (FP64 Ref) | Failure Action |
| :--- | :--- | :---: | :---: | :--- |
| **Gate 0:** Discrete front-end (C vs. Py) | Bitwise integer diff | **`0` exact** | **`0` exact** | **BLOCK** (catches `O-1`) |
| **A → B:** PyTorch FP64 vs. FP32 | `max_abs_diff` / `norm_drift` | **`< 1e-5`** / `< 1e-5` | — | Check conditioning / overflow |
| **A → C:** PyTorch FP64 vs. Gauge-Rotated Python | `max_abs_diff` | **`< 1e-5`** | **`< 1e-12`** (`0.00e+00` exact target) | Gauge sign / `h_step` bug |
| **A → C (Trunc/Symb/Padé):** Extracted vs. Full | Certified bound + `val_delta` | `≤ τ_spec` & `≤ τ_val` | `≤ τ_spec` | Increase rank $r$ or Padé $[p/q]$ |
| **C → D:** Extracted Python vs. C11 (`ieee_strict` & `fast_avx512`) | `max_abs_diff` / `max_rel_diff` | **`< 1e-5`** / `< 1e-5` | **`< 1e-12`** *(f64 ref build)* | Check NR/overflow guard / struct offsets |
| **C/D → E:** C11/Python vs. Fused `sm_90` (`fast_math=false` & `true`) | `max_abs_diff` / `norm_drift` | **`< 1e-5`** / `< 1e-5` | — | Check `__shfl`, SMEM padding, `rcp` |
| **All Tiers:** Multi-step rollout `K ∈ {1,4,16,64,256,1000}` | `max |‖M_k‖ − ‖M_0‖|` | **`< 1e-5`** (`K≤64`), `< 1e-4` (`K=1000`) | **`< 1e-12`** | Check Cayley-Rodrigues drift |

*(Note: If fast mode `--use_fast_math` on CUDA or `vrcp14ps + 1 NR` exceeds `1e-5` on extreme adversarial inputs, it fails the fast certification and the deployment **must** fall back to `ieee_fma` / `--use_fast_math=false` — zero silent tolerance relaxation!)*

### 7.3 Deterministic SHA-256 Fixture Bundle & Mandatory Adversarial Vectors

Every compiled operator ships with `parity_fixtures_v2.bin` (little-endian IEEE-754 contiguous arrays, zero JSON float-rounding drift!) whose SHA-256 is recorded inside `parity_cert_v2.json`. **Mandatory vector classes** (`N ≥ 1,024` samples total):

1. **Standard i.i.d. Unit Spinors (`N = 512`):** Haar-uniform on $S^2$, plus `B ∈ {1, 4, 15, 16, 17, 64, 256}` (testing unaligned tail loops `b + 16 > b1`!).
2. **Near-Antipodal & Large-Angle Spinors:** Pairs $\mathbf{m}_1 \approx -\mathbf{m}_2$ ($\mathbf{m}_1 \cdot \mathbf{m}_2 = -1 + 10^{-7}$), and rotations with $h\|\boldsymbol{\Omega}\| \in \{10^1, 10^2, 10^3, 10^5, 10^{19}\}$ ($\theta \to \pi$, validating Variant C's overflow-safe Householder fallback!).
3. **Zero & Collinear Fixed-Point Vectors:** $\boldsymbol{\Omega} = \mathbf{0}$, $\mathbf{b} = \mathbf{0}$, $\mathbf{h}_{\text{ext}} = \mathbf{0}$, and $\mathbf{m} \parallel H_{\text{eff}}$ ($[M, H_{\text{eff}}] = \mathbf{0}$, verifying zero spurious drift!).
4. **Extreme Scales & Subnormals:** Input magnitudes $10^{-12}, 10^{-6}, 1.0, 10^{6}, 10^{12}$, plus synthetic degenerate singular values ($\sigma_k = \sigma_{k+1}$) testing Stage 2 canonical pivoting!
5. **Boundary / Wrap Indices (Anti-`O-1`):** Corner, edge, H-file / A-file / periodic-torus-seam, and max-weight syndrome patterns explicitly checking bitmask wrapping and stencil halos.
6. **Zero-`NaN` / Zero-`Inf` Assertion:** Strict `allow_nan=False` serialization of `parity_cert_v2.json` containing `{fixture_sha256, binary_sha256, max_abs_diff, max_rel_diff, norm_drift_max, worst_vector_id, all_pass}`.

---

## 8. Specialized Compilation Architecture — Slot B: 3D Incompressible Resistive & Strongly Helical MHD (`TARGET LOCKED — R1 PATCHED`)

Slot B specializes Stages 1–4 of Compiler v2 directly to **Candidate B** ([ideation_proposal.md](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md)) — the **zero-`LayerNorm`, $\mathrm{Pin}(3)/\mathrm{Spin}(3)$-equivariant Metriplectic $\mathrm{Cl}_{3,0}$ online LES SGS closure** paired with the **hybrid spectral/curl-potential 4-stage operator-split time-stepper (`S1–S4`)**, **1-voxel SMEM Germano–Leonard scale-similarity lift**, and explicit canonical non-negative reservoir amplitude $r(\mathbf{x}) = +\sqrt{2 e_{\mathrm{sgs}}(\mathbf{x})} \ge 0$ ($E_{\mathrm{tot}} = \frac{1}{2}(\|\bar{\mathbf{u}}\|_h^2 + \|\bar{\mathbf{b}}\|_h^2 + \|r\|_h^2)$).

### 8.1 Buckingham-$\Pi$ Scale-Invariant & Germano–Leonard Compilation Contract (`R1-B01`, `R1-B02`, `R1-B11`, `R1-J05`, `R1-J08`)

Every feature lift, rational Padé curve, Chebyshev spectral shell, and physical output compiled into `weights_v2.h` is **strictly dimensionless and resolution-invariant** so a model trained on strictly resolved **`128³ → 32³`** DNS (`k_max = 42`, `k_c = 10`, calibrated `Re_box = 341–1,366` / `min(ν, η) ≥ 4.6e-3` at peak `ε_tot = 0.30` so **`k_max min(η_K, η_ohmic) ≥ 1.00`**; exact 1D-component $Re_\lambda = (u_{\mathrm{rms}}^2/3)\sqrt{15/(\nu\varepsilon_{\mathrm{kin}})} \approx 25\text{–}67$) deploys **zero-shot** to **`256³ → 64³` (primary OOD grid; `32³` secondary)** (`k_max = 85`, `k_c = 21`, matched-`Pm=1` calibrated `Re_box = 3,491`, **`2.6×–3.3×` matched-`Pm=1` ID `Re_box`**, `Re_λ ≈ 65–108`, `min(ν, η) ≥ 1.8e-3`) and extreme $\mathrm{Pm} \in \{0.125, 8.0\}$ (`R3c`/`OOD-2b`: high-$Rm$/low-$Re$ Batchelor regimes) with **zero retuning and zero out-of-range extrapolation**:

1. **Explicit Two-Scale Separation (`h_grid` vs. `Δ_cut` — Fixing `R1-B11` `1.60×` Conflict):**
   - **Lattice spacing** `h_grid := 2π/N` (`0.1963` on `32³`, `0.0982` on `64³`): used strictly for finite differences $D_a$, $\nabla_h\times$, the discrete local test filter $\mathcal{G}$, and the spectral bound `4 / h_grid²`.
   - **Sharp-spectral DNS→LES filter scale** `Δ_cut := π/k_c` (`0.3142` at `k_c = 10` on `32³`, `0.1496` at `k_c = 21` on `64³`): **ONE explicit locked DNS→LES filter** (`2/3`-dealiased sharp spectral cutoff), used strictly in Buckingham-$\Pi$ dimensionless groups ($\Pi_{Re}, \Pi_{Rm}$) and physical prefactors.
   - **Discrete 1-Voxel SMEM Germano–Leonard Local Test Filter** $\mathcal{G} = (\frac{1}{4}, \frac{1}{2}, \frac{1}{4})^{\otimes 3}$ (rational weights in $\mathbb{Z}[\frac{1}{2}]$, `1D` variance $\sigma_{\mathcal{G}}^2 = \frac{1}{2} h_{\mathrm{grid}}^2$, top-hat equivalent width $\sqrt{6}\, h_{\mathrm{grid}}$, Clark leading coeff $\frac{1}{2} h_{\mathrm{grid}}^2$): a fixed dimensionless grid-index stencil identical on `32³` and `64³` (**explicitly distinct** from the sharp-spectral DNS→LES filter $k_c$; never labeled $\hat{\Delta}/\Delta_{\mathrm{cut}} = \sqrt{2}$!). Computes `L^u_Germ = dev(G(u⊗u - b⊗b) - (Gu⊗Gu - Gb⊗Gb))`, `L^E_Germ = G(u×b) - Gu×Gb`, and **`q_Germ² = Σ_δ w_δ (|u_δ - Gu|² + |b_δ - Gb|²) ≥ 0`** (explicit **non-negative weighted sum-of-squares variance form** — eliminating FP32 catastrophic cancellation under large constant `U_0` boosts! `R2-PA-08`) in **separable 3-pass `180` FLOPs/cell (`~0.09 µs` on `32³`, `0` extra FFTs, `0` extra HBM)**.
2. **Nyquist-Safe Local Scales, `train`-Only Floors & `19/8/4/4` Grade-Pure Lift (Outside Inner Rotor Loop):**
   $$\omega_\Delta(\mathbf{x}) = \sqrt{2\|\bar{\mathbf{S}}_h\|_F^2 + \|\bar{\boldsymbol{\omega}}_h\|^2 + \|\bar{\mathbf{j}}_h\|^2 + \frac{q_{\mathrm{Germ}}^2(\mathbf{x})}{h_{\mathrm{grid}}^2} + \epsilon_\Delta^2}, \qquad U_\Delta(\mathbf{x}) = \sqrt{e_{\mathrm{sgs}}(\mathbf{x}) + \Delta_{\mathrm{cut}}^2\omega_\Delta(\mathbf{x})^2},$$
   with Alfvén velocity units $[\mathbf{b}] = [\mathbf{u}]$, $\langle\bar{\mathbf{b}}\rangle_{\mathbb{T}^3} = \mathbf{0}$ (so Coulomb $\hat{\mathbf{A}}_{\mathbf{k}}$ & $\hat{h}_m$ are gauge-invariant; note that **only** Germano–Leonard features & gradient terms $(\bar{\mathbf{S}}_h, \bar{\boldsymbol{\omega}}_h, \bar{\mathbf{j}}_h)$ are $\mathbf{B}_0$-shift invariant, while raw $\bar{\mathbf{b}}$ intentionally carries Alfvén waves!), and **universal Cauchy–Schwarz bounds** $\|\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\|_F \le 1$ (tight empirical `0.7071`), $\|\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}}\|_2 \le \frac{1}{2}$ (tight `0.5000`) when normalized by $h_{\mathrm{grid}}^2\omega_\Delta^2$. All floors ($\epsilon_\Delta, \epsilon_\nu, \epsilon_\eta, \epsilon_r = 10^{-6} U_{\mathrm{rms}}^{\mathrm{train}}$) are pinned to fixed constants or **`train`-split-only** scalars logged in the split manifest (`R1-J05`). *(Grade-pure lift channels: `s_in = 19`, `v_in = 8`, `b_in = 4`, `p_in = 4`, plus sym-traceless `4+1` including $\hat{\mathbf{M}}_b = \operatorname{dev}(\bar{\mathbf{b}}\otimes\bar{\mathbf{b}})/U_\Delta^2$ and $\hat{\mathbf{S}}_B = \operatorname{dev}(\operatorname{sym}(\nabla_h\bar{\mathbf{b}}))/\omega_\Delta$!)*
   - **Cold-Start Local Reservoir Init (`0` DNS Leakage):** $e_{\mathrm{sgs},0}(\mathbf{x}) = c_e\,\Delta_{\mathrm{cut}}^2\omega_\Delta^2 + \frac{1}{2} c_q\,q_{\mathrm{Germ}}^2 \ge 0$ ($c_e = 0.05,\; c_q = 0.5$), $r_0(\mathbf{x}) = +\sqrt{2 e_{\mathrm{sgs},0}(\mathbf{x})} \ge 0$.
3. **Bounded Saturating Dimensionless Numbers (Purely Rational — Zero `logf`/`expf`!):**
   $$\Pi_{Re} = \frac{\Delta_{\mathrm{cut}}^2\omega_\Delta}{\nu + \epsilon_\nu}, \quad \Pi_{Rm} = \frac{\Delta_{\mathrm{cut}}^2\omega_\Delta}{\eta + \epsilon_\eta}, \quad s_{Re} = \frac{\Pi_{Re}}{1 + \Pi_{Re}} \in [0, 1), \quad s_{Rm} = \frac{\Pi_{Rm}}{1 + \Pi_{Rm}} \in [0, 1), \quad s_{\mathrm{Pm}} = \frac{\mathrm{Pm}}{1 + \mathrm{Pm}} \in (0, 1).$$
4. **Resolution-Invariant Continuous Radial Spectral Shells ($\xi = |\mathbf{k}|/k_c \in [0, 1]$):**
   All radial spectral filters $g_m(\xi) = \sum_{d=0}^{D} c_{md}\, T_d(2\xi - 1)$ (or pole-free positive Padé $R^+_{p,q}(\xi)$) are evaluated on **normalized wavenumber $\xi = |\mathbf{k}|/k_c \in [0, 1]$** (NEVER integer-indexed $|\mathbf{k}|$ LUTs!), fusing directly into `(S1)/(S4)`'s existing `k`-space stage (**`0` extra FFTs!**).
5. **Exact Physical Scaling Prefactors (Dimensionally Verified):**
   $$\boldsymbol{\nu}_{\omega,\theta} = \Delta_{\mathrm{cut}}^2\omega_\Delta\,\tilde{\boldsymbol{\nu}}_{\omega,\theta},\quad \boldsymbol{\eta}_\theta = \Delta_{\mathrm{cut}}^2\omega_\Delta\,\tilde{\boldsymbol{\eta}}_\theta,\quad \hat{\boldsymbol{\Psi}}_\theta^{\mathrm{rev}} = \Delta_{\mathrm{cut}}\omega_\Delta\,\tilde{\boldsymbol{\Psi}}_\theta^{\mathrm{rev}},\quad \hat{\boldsymbol{\mathcal{E}}}_\theta^{\mathrm{rev}} = \Delta_{\mathrm{cut}}\omega_\Delta\,\tilde{\boldsymbol{\mathcal{E}}}_\theta^{\mathrm{rev}},$$
   giving physical reversible potentials $\boldsymbol{\Psi}_\theta^{\mathrm{rev}} = r\hat{\boldsymbol{\Psi}}_\theta^{\mathrm{rev}}$ and $\boldsymbol{\mathcal{E}}_\theta^{\mathrm{rev}} = r\hat{\boldsymbol{\mathcal{E}}}_\theta^{\mathrm{rev}}$ in $[L^2/T^2]$!

### 8.2 Exact Hybrid 4-Stage Stepper (`S1–S4`) & Principal-Axis X-Ray Closed-Form MHD Laws (`R1-B02`, `R1-B03`, `R1-B04`, `R1-J06`)

The compiled kernel executes `(S2a)` + `(S3)` with **zero FFTs** in $\mathrm{Cl}_{3,0}$ Hamilton dual basis $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12})$, paired seamlessly with the DNS driver's exact spectral `(S1)` and fused `(S2b)+(S4)` FFT pair:

- **`(S1)` Resolved Ideal MHD (Exact Spectral `i k` — Zero Dispersion Error!):** Uses exact spectral derivative `i k` on the `2/3`-dealiased ball (`0` dispersion error, exact match to spectral DNS & all `B0–B7`; $\hat{\bar{\mathbf{A}}}_{\mathbf{k}} = i\mathbf{k}\times\hat{\bar{\mathbf{b}}}_{\mathbf{k}}/\|\mathbf{k}\|^2$ strictly on `0 < |k| < N/3`, exact `0.0` at Nyquist!). Guarded **Relaxation-RK4** ($\gamma_n \in [0.5, 1.5]$) with zero-norm guarded (`if ‖z‖² == 0: return 0, τ`) Rank-2 Cayley fallback (`s1_fallback_count == 0` hard-asserted on headline `R1–R4`, since fallback distorts `H_c ~43% / H_m ~18%`!). *(In any `i k_tilde` helper, explicitly zero integer indices `(k_a == 0) || (abs(k_a) == N/2)` + `kt2 > 1e-6` [FP32] / `1e-12` [FP64] to block IEEE-754 `sin(π)` `1.6e15` blow-up!)*
- **`(S2a)` Zero-FFT Full-$32^3$ Curl-Potential Local-Reservoir Skew Relaxation-RK2 $L_\theta$:**
  On $Z = (\bar{\mathbf{u}}, \bar{\mathbf{b}}, r)$ ($e_{\mathrm{sgs}}(\mathbf{x}) = \frac{1}{2}r(\mathbf{x})^2 \ge 0$, $E_{\mathrm{tot}} = \frac{1}{2}\|Z\|_h^2$), form the exact block-skew operator using the **zero-FFT discrete central-FD curl $\nabla_h\times$** (matching Lean `B3/B7/B8` identically — **no spectral $\mathbb{P}_h$ inside `(S2a)`!**):
  $$\mathcal{A}_\theta = \begin{pmatrix} 0 & 0 & \mathcal{B}_u \\ 0 & 0 & \mathcal{B}_b \\ -\mathcal{B}_u^\top & -\mathcal{B}_b^\top & 0 \end{pmatrix}, \qquad \mathcal{B}_u r := \nabla_h\times(r\,\hat{\boldsymbol{\Psi}}_\theta^{\mathrm{rev}}), \qquad \mathcal{B}_b r := \nabla_h\times(r\,\hat{\boldsymbol{\mathcal{E}}}_\theta^{\mathrm{rev}}),$$
  with strictly local discrete adjoint $(-\mathcal{B}_u^\top\bar{\mathbf{u}} - \mathcal{B}_b^\top\bar{\mathbf{b}})(\mathbf{x}) = -\bar{\boldsymbol{\omega}}_h\cdot\hat{\boldsymbol{\Psi}}_\theta^{\mathrm{rev}} - \bar{\mathbf{j}}_h\cdot\hat{\boldsymbol{\mathcal{E}}}_\theta^{\mathrm{rev}}$ (`r(x)=0` gives exact **`0.0` $O(\tau)$ flux**, with safe conservative $O(\tau^2)$ forward transfer from resolved fields into $r$!). Step via **2-matvec Skew Relaxation-RK2** (`v1 = A_θ Z`, `v2 = A_θ v1`, `ΔZ = τ v1 + ½ τ² v2`, `γ_rev = (n1 == 0.0) ? 0.0 : n1 / (n1 + 0.25*τ²*n2) ∈ [0, 1]`, `Z' = Z + γ_rev ΔZ`, verified `err ≤ 6.1e-16`!). Pair with **`(S2b)`** spectral Craya–Herring rational Cayley rotation in `(S4)`'s `k`-space (pole-free `k ∥ ẑ`: `e_1 = sgn(k_z) x̂, e_2 = ŷ`, `0` extra FFTs; **disclosed explicitly:** energy-conserving & chiral-dispersive, NOT `H_m`/`H_c`-conserving individually; exact Jacobi strictly for state-independent `a_s(ξ)`!).
- **`(S3)` Zero-FFT Curl-Curl PSD Metric Damping $M_\theta$, Canonical $r \ge 0$ Gauge & `SafeSqrt`:**
  Apply $D_{u,\theta}\bar{\mathbf{u}} = \nabla_h\times(\boldsymbol{\nu}_{\omega,\theta}\nabla_h\times\bar{\mathbf{u}})$, $D_{b,\theta}\bar{\mathbf{b}} = \nabla_h\times(\boldsymbol{\eta}_\theta\nabla_h\times\bar{\mathbf{b}})$ with **Lean-identical `N`-independent bound** `Λ_max = (4 / h_grid²) max_x max(tr ν_ω, tr η)` and **ONE shared** `τ_eff = τ / (1 + τ Λ_max)` across both `u` and `b` (`R1-B04`!). Compute **`ΔE_diss = τ_eff I_loc - 0.5 τ_eff² ‖D_θ z‖²`** in **FP64 (`double[6]`)** (cancellation-free: **`3.40e-10`** rel err at `ν = 1e-5` vs **`21.9%`** naive FP32!), `ρ_diss = ΔE_diss / I_loc ∈ [½ τ_eff, τ_eff]` (`0` if `I_loc == 0`), and deposit locally under **canonical non-negative gauge** $r^{(3)}(\mathbf{x}) = +\sqrt{2 e_{\mathrm{sgs}}^{(3)}(\mathbf{x})} \ge 0$ (any `fp32` `√` round-down residual $e_{\mathrm{rem}} = e_{\mathrm{sgs}} - \frac{1}{2}r^2 \ge 0$ is re-absorbed at step start, never accumulating!). During PyTorch training, `SafeSqrt` returns exact $\sqrt{\max(2e, 0)}$ forward and smooth `dr/de = 1/√(2e + ε_r²)` backward (`ε_r = 1e-6 U_rms^train`, **`rel_err ≈ ε_r²/(4e)`** — `< 1e-11` for `e ≥ 2.5e-2`, zero `NaN` at `e = 0`!). *(Honest `R1-J06` disclosure: variable-`ν(x)` curl-curl matches strain-rate `-P∇·(2νS)` globally for constant `ν` [`2.47e-16`], but differs locally by `25.3%` for 90%-modulated `ν(x)` [`750%` pointwise `|ω|²` vs `2|S|²`], concentrating `δe_sgs(x)` in vortex cores rather than irrotational strain stagnation points!)*
- **`(S4)` Fused 1-FFT-Pair Projection `P_clean = P_{2/3} P_spec` + Spectral Crank–Nicolson (`0` Extra FFTs!):**
  Apply exact spectral orthogonal projection `P_clean = P_{2/3} P_spec` (logging exact $\Delta E_{\mathrm{proj}} = \frac{1}{2}\|(I - P_{\mathrm{clean}})\bar{z}\|_h^2 \ge 0$ into monotone `Q_filt ≥ 0`, guaranteeing `0.00%` `[N/3, N/2]` pile-up & `‖∇_spec·b‖ < 1e-12` at every step boundary; P0 gate `Q_filt / ΔE_diss < 1%`!) followed by exact rational Crank–Nicolson $c_{u,b}(\mathbf{k}) = \frac{1 - \frac{\tau}{2}(\nu,\eta)\|\mathbf{k}\|^2}{1 + \frac{\tau}{2}(\nu,\eta)\|\mathbf{k}\|^2}$ (`Q_mol ≥ 0`, $E_{\mathrm{tot}} + Q_{\mathrm{mol}} + Q_{\mathrm{filt}} = E_{\mathrm{tot}}(0)$ identically!).

**Stage 3 Principal-Axis X-Ray Closed-Form MHD Discovery (`equations_mhd_v2.tex` — `MHD-512B`):**
Rotating trained `MHD-64K..256K` weights into the Stage 1–2 Schur/principal-axis basis $q^*$ and running Algorithm 2 (IRL1 + STLSQ + positive Padé/Chebyshev) emits **explicit human-readable, $\mathrm{Pin}(3)$-parity-exact, Galilean-invariant** plasma equations:
1. **Turbulent Helical EMF $\boldsymbol{\mathcal{E}}$ (Grade-1 Polar `−`, Units $[L^2/T^2]$):**
   $$\boldsymbol{\mathcal{E}} = \frac{r}{\Delta_{\mathrm{cut}}\omega_\Delta}c_{\mathrm{Germ}}^{\mathcal{E}}(\mathbf{s})\,\boldsymbol{\mathcal{L}}^{\mathcal{E}}_{\mathrm{Germ}} + \alpha_{\mathrm{emf}}(\mathbf{s}, \hat{h}^{\mathrm{rel}}_k, \hat{h}_J, \hat{h}_m)\,\Delta_{\mathrm{cut}}\omega_\Delta\,\bar{\mathbf{b}} - \beta_\theta(\mathbf{s}, \xi)\,\Delta_{\mathrm{cut}}^2\omega_\Delta\,\bar{\mathbf{j}}_h + \gamma_{\mathrm{emf}}(\mathbf{s}, \hat{h}^{\mathrm{rel}}_c, \hat{h}_J)\,\Delta_{\mathrm{cut}}^2\omega_\Delta\,\bar{\boldsymbol{\omega}}_h + \delta_\theta(\mathbf{s})\,\Delta_{\mathrm{cut}}^2(\bar{\boldsymbol{\omega}}_h\times\bar{\mathbf{j}}_h) + \zeta_\theta(\mathbf{s})\,\Delta_{\mathrm{cut}}^2(\bar{\mathbf{S}}_h\cdot\bar{\mathbf{j}}_h) + \boldsymbol{\mathcal{E}}^{\mathrm{rev}}_{\mathrm{res}},$$
   with $\alpha_{\mathrm{emf}}, \gamma_{\mathrm{emf}}$ strictly odd in Galilean-invariant dimensionless pseudoscalar helicities ($\hat{h}_J = (\bar{\mathbf{j}}_h\cdot\bar{\mathbf{b}})/(U_\Delta\omega_\Delta)$, test-filtered $\hat{h}^{\mathrm{rel}}_k, \hat{h}^{\mathrm{rel}}_c$, Coulomb $\hat{h}_m = (\bar{\mathbf{A}}_h\cdot\bar{\mathbf{b}})/(\Delta_{\mathrm{cut}} U_\Delta^2)$) and $\beta_\theta \ge 0$ pole-free positive rational.
2. **Deployed Curl-Potential Velocity Closure $\boldsymbol{\Psi}^u$ (Grade-2 Axial `+`) & Diagnostic Stress $\boldsymbol{\tau}^{u,\mathrm{dev}}_{\mathrm{eff}}$ (True Tensor `+`, Units $[L^2/T^2]$):**
   $$\boldsymbol{\Psi}^u = \frac{r}{\Delta_{\mathrm{cut}}\omega_\Delta}\!\Big(c_{\Psi,\omega}(\mathbf{s})\,\mathbf{L}^u_{\mathrm{Germ}}\tfrac{\bar{\boldsymbol{\omega}}_h}{\omega_\Delta} + c_{\Psi,b}(\mathbf{s})\,\mathbf{L}^u_{\mathrm{Germ}}\tfrac{\bar{\mathbf{b}}}{U_\Delta} + c_{\Psi,h}(\mathbf{s})\,\hat{h}_J\boldsymbol{\mathcal{L}}^{\mathcal{E}}_{\mathrm{Germ}}\Big) - \nu_{\omega,\theta}(\mathbf{s}, \xi)\,\Delta_{\mathrm{cut}}^2\omega_\Delta\,\bar{\boldsymbol{\omega}}_h + \boldsymbol{\Psi}^{u,\mathrm{rev}}_{\mathrm{res}},$$
   $$\boldsymbol{\tau}^{u,\mathrm{dev}}_{\mathrm{eff}} = -2\nu_\theta(\mathbf{s}, \xi)\,\Delta_{\mathrm{cut}}^2\omega_\Delta\,\bar{\mathbf{S}}_h + c_{\mathrm{Germ}}^u\mathbf{L}^u_{\mathrm{Germ}} + \Delta_{\mathrm{cut}}^2\omega_\Delta^2\!\left[c_b(\mathbf{s})\,\hat{\mathbf{M}}_b + c_s(\mathbf{s})\,\operatorname{dev}\!\left(\frac{\bar{\mathbf{S}}_h^2}{\omega_\Delta^2}\right) + c_\omega(\mathbf{s})\,\operatorname{dev}\!\left(\frac{\bar{\mathbf{W}}_h^2}{\omega_\Delta^2}\right) + c_{sb}(\mathbf{s})\,\operatorname{symdev}\!\left(\frac{\bar{\mathbf{S}}_h}{\omega_\Delta}\hat{\mathbf{M}}_b\right)\right],$$
   where $\hat{\mathbf{M}}_b = \operatorname{dev}(\bar{\mathbf{b}}\otimes\bar{\mathbf{b}})/U_\Delta^2$ (`R1-J08` unified with `ARCH_SPEC:231`!) and $\nu_\theta = \epsilon_{\min} + P_\nu^2/(1 + Q_\nu^2) > 0$.

### 8.3 Exact `.rodata.weights_v2` Pareto Ladder (0-Float Match to `ARCH_SPEC` Table 3.3 & `ma-sym` §4.2.E!)

Closed-form $\mathrm{Pin}(3)$-equivariant FP32 parameter count formula (verified `diff = 0` across all 5 neural tiers + exact `128 f32` closed-form `MHD-512B`, `C_tot = C_0 + C_1 + C_2 + C_3`):
- `p_lift = 19 C_0 + 8 C_1 + 4 C_2 + 4 C_3` (`19/8/4/4` Germano–Leonard lift)
- `p_W    = C_0² + C_1² + C_2² + C_3²` (shared looped grade-pure channel mixer)
- `p_gate = (C_tot + 4)H + H + H(C_tot + 2 n_s) + (C_tot + 2 n_s)` ($G$-invariant gate MLP)
- `p_Wloc = Σ_{g=0}^3 C_g(C_g + 1)/2` (strictly symmetric $\operatorname{Sym}^2_G$)
- `p_spec = n_s ((r_L + r_M)(C_1 + C_2) + 4)` (normalized-$\xi$ shell skew $L_s = Q_s J Q_s^\top$ & PSD $M_s = U_s U_s^\top$)
- `p_gp   = 2 C_1 C_2 + C_2 C_3 + C_1 C_3` ($\mathrm{Pin}(3)$-legal bilinear grade products)
- `p_out  = 16 C_0 + 4 C_3 + 4 C_1 + 4 C_2 + 6` (curl-potential $(\hat{\boldsymbol{\Psi}}^{\mathrm{rev}}, \hat{\boldsymbol{\mathcal{E}}}^{\mathrm{rev}}, \tilde{\boldsymbol{\nu}}_\omega, \tilde{\boldsymbol{\eta}})$ head)

| Tier ID | $(C_0, C_1, C_2, C_3,\; H,\; n_s,\; r_L, r_M)$ | Exact Per-Block `f32` (`lift / W / gate / Wloc / spec / gp / out`) | Exact Active `f32` / Bytes (`_Static_assert`) | Cap (`Util %`) | AVX-512 / `sm_90` Residency |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`MHD-512B`** | *Closed-form symbolic (`~10–30` active terms)* | `sym_emf+Psi(16)+sym_tau(24)+pade(32)+shell(16)+phys(16)+proj(24)` | **`128`** / **`512 B`** | `512 B` (`100.0%`) | `8` `%zmm` regs / `__constant__` |
| **`MHD-4K`** | `(4, 4, 4, 3,\; 10,\; 4,\; 2, 2)` | `136 / 57 / 453 / 36 / 144 / 56 / 114` | **`996`** / **`3,984 B`** | `4 KB` (`97.3%`) | L1d (`12.5%`) / `3.89 KiB` Dyn. SMEM |
| **`MHD-32K`** | `(15, 15, 15, 8,\; 26,\; 8,\; 4, 4)` | `497 / 739 / 3371 / 396 / 1952 / 690 / 398` | **`8,043`** / **`32,172 B`** | `32 KB` (`98.2%`) | L1d/L2 / `31.42 KiB` Dyn. SMEM |
| **`MHD-64K`** *(Primary)* | `(21, 21, 21, 11,\; 36,\; 10,\; 6, 6)` | `695 / 1444 / 6322 / 759 / 5080 / 1344 / 554` | **`16,198`** / **`64,792 B`** | `64 KB` (`98.9%`) | L2 (`6.3%`) / `63.27 KiB` Dyn. SMEM |
| **`MHD-128K`** *(Primary)* | `(30, 30, 30, 16,\; 48,\; 12,\; 8, 8)` | `994 / 2956 / 11698 / 1531 / 11568 / 2760 / 790` | **`32,297`** / **`129,188 B`** | `128 KB` (`98.6%`) | L2 (`12.6%`) / L2-persist + `cp.async` |
| **`MHD-256K`** *(Full Cap.)* | `(40, 40, 40, 24,\; 64,\; 16,\; 10, 10)` | `1336 / 5376 / 20976 / 2760 / 25664 / 5120 / 1062` | **`62,294`** / **`249,176 B`** | `256 KB` (`95.1%`) | L2 (`24.3%`) / L2-persist (`0.5%` L2) |

*(Every struct enforces `_Alignas(64)` on object definition and `_Static_assert(sizeof == ACTIVE_BYTES)`; `alpha_tilde` pre-folded to `2*alpha_avx = 4*alpha_cl`!)*

### 8.4 Exact Fused `sm_90` CUDA Kernel (`R1-B10` Verified SMEM/RF/L2/FP64 Reductions) & Zero-Copy DNS ABI

**Exact Zero-Copy GPU DNS Coupling ABI (Explicit Caller-Owned Scratch + `double[6]` FP64 Reduction Buffer — `0 B` Static `.bss`!):**
```c
typedef struct {
    float  nu, eta, dt, h_grid, delta_cut, k_c;
    float  eps_delta, eps_nu, eps_eta, eps_r; /* pinned constants or train-only scalars */
    int    Nx, Ny, Nz;            /* 32 or 64 (periodic T^3, stride-1 along x) */
    int    tier_id;               /* 0=512B, 1=4K, 2=32K, 3=64K, 4=128K, 5=256K */
    int    fast_math;             /* 0=IEEE strict (--use_fast_math=false), 1=rcp+NR */
} MhdClosureConfig;

/* SoA layout: ux..r contiguous (N^3 floats each, 256-B aligned for LDG.E.128).
 * Caller supplies ping-pong state buffers + Phase A L2 scratch (18..24 f32/cell) + double[6] red! */
int mhd_cl30_sm90_step_inplace(
    const MhdClosureConfig *cfg,
    float *d_z_in,               /* [7 * N^3]: u, b, r (ping-pong A) */
    float *d_z_out,              /* [7 * N^3]: u', b', r' (ping-pong B; never aliases d_z_in!) */
    float *d_v1_v2_scratch,      /* [14 * N^3] for (S2a) v1, v2 ping-pong across grid.sync() */
    float *d_phaseA_scratch,     /* [18..24 * N^3]: Psi_rev[3], E_rev[3], nu_w[6/9], eta[6/9] */
    double *d_red6,              /* [6] FP64 reduction: {n1, n2, I_loc, Dz_sq, max_tr, diss} */
    const float *d_weights_v2,   /* L2-pinned .rodata upload (512 B .. 249,176 B) */
    void *cuda_stream);
```

- **Exact Hopper `sm_90` SMEM + RF Occupancy Table (`227 KiB` Max Dyn. SMEM, `65,536` regs/SM, `blockDim = 512`, `__launch_bounds__(512, 2)` → `64 regs/th` = `32,768 regs/CTA`):**
  Halo tile `(TX+2+1)×(TY+2)×(TZ+2) = 11×10×10 = 1,100` cells (`+1` X-stride bank-conflict pad!): `7` base ch = **`30.08 KiB`** (`30,800 B`), plus `1–3` ch separable 3-pass Germano–Leonard scratch (`4,400–13,200 B` = **`4.30–12.89 KiB`**) = **`34.38–42.97 KiB`** halo total.

  | Tier | Weight SMEM (`KiB`) | Total SMEM/CTA (`KiB`) | SMEM Cap (CTAs/SM) | RF Cap @ `64` regs/th | **Actual Max CTAs/SM** | `32³` (`64` CTAs) Resident? |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`MHD-512B`** | `0.00` (`__constant__`) | `34.38` | `6` | **`2`** | **`2`** | **YES** (`1` wave) |
  | **`MHD-4K`** | `3.89` | `38.27` | `5` | **`2`** | **`2`** | **YES** (`1` wave) |
  | **`MHD-32K`** | `31.42` | `74.39` | `3` | **`2`** | **`2`** | **YES** (`1` wave) |
  | **`MHD-64K`** | `63.27` | **`106.24`** (`2 CTAs = 212.48 ≤ 227`) | **`2`** | **`2`** | **`2`** | **YES** (`1` wave) |
  | **`MHD-128K`** | `32.00` *(16×2 `cp.async`)* | `74.97` | `3` | **`2`** | **`2`** | **YES** (`1` wave) |
  | **`MHD-256K`** | `32.00` *(16×2 `cp.async`)* | `74.97` | `3` | **`2`** | **`2`** | **YES** (`1` wave) |

  *(Runtime guard: query `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, kernel, 512, smem_bytes)` before `cudaLaunchCooperativeKernel` so non-SXM H100 SM counts are handled safely!)*
- **Exact L2 Scratch Footprint & Zero-Race Ping-Pong Discipline (`R1-B10`):**
  - **`32³` (`64` CTAs `≤ 132` SMs):** Phase A outputs (`Psi_rev[3], E_rev[3], ν_ω[6/9], η[6/9]` = `18–24` f32/cell) = **`2.36–3.15 MB`** + Phase B ping-pong (`z1, z2, v1, v2` = `28` f32/cell) = **`3.67 MB`** → **`6.03–6.82 MB` total** (`12–14%` of H100's `50 MB` L2!). Explicit **non-aliasing ping-pong buffers (`d_z_in → d_v1 → d_v2 → d_z_out`)** separated by L2-hot `grid.sync()` (`~0.4–0.8 µs`) eliminate **100%** of cross-CTA halo races!
  - **`64³` (`512` CTAs):** Phase A outputs alone = **`18.9–25.2 MB`** (`38–50%` of `50 MB` L2) + base `64³` `7`-ch state `7.34 MB`; execute via lightweight stream-pipelined kernels (`0` host sync!).
- **Mandatory FP64 (`double[6]`) Cancellation-Free Global Reductions (`R1-B10`):**
  All 6 cooperative global scalars (`n1, n2, I_loc, Dz_sq, max_tr, diss`) accumulate strictly in **`double[6]`** (`native 33.5 TFLOP/s FP64` on H100 SXM, `48 B` caller buffer `d_red6`, `0 B` `.bss`!) and compute $\Delta E_{\mathrm{diss}}$ via **`τ_eff * I_loc - 0.5 * τ_eff² * Dz_sq`** (guarding `max(0.0, ...)` only for `1e-15` rounding). **Python-verified on `32³` FP32 state:** naive FP32 `E2 - E3` yields **`3.01e-3`** rel err (`active ν=1e-4`) and **`21.9%`** (`quiet ν=1e-5`!), whereas **`double[6]` cancellation-free yields `3.40e-10` rel err in BOTH regimes (`> 10⁶×` tighter!)**.
- **Training VRAM Budget on H100 `80 GB` (`R1-N06`):** At `B = 4, 32³, C = 40, K_unroll = 16`: **DEQ + activation checkpointing `≈ 2.6 GB`** (naive unrolled BPTT `≈ 8–16 GB` — comfortably `< 20%` of `80 GB` HBM3!).

**Verified H100 SXM `sm_90` Roofline Table (`66.9 TFLOP/s` FP32, `3.35 TB/s` HBM3, `~12 TB/s` L2, `7-RW = u,b,r`) & Tier-Matched `(G1, G3)` Policy (`R1-J04`):**

| Grid | State I/O (`7-RW`) | HBM3 / L2 Floor | `MHD-512B` (`~250` F/cell) | `MHD-4K` (`~1.2K` F/cell) | `MHD-32K` (`~4.0K` F/cell) | `MHD-64K` (`~7.5K` F/cell) | `MHD-128K` / `256K` *(factored / dense)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32³`** (`32,768` cells) | `1.84 MB` *(+`6.0–6.8 MB` L2 scratch)* | `0.55 µs` HBM3 / **`0.15 µs` L2** | `t_c = 0.12 µs` → *proj.* **`3–6 µs`** | `t_c = 0.59 µs` → *proj.* **`4–8 µs`** | `t_c = 1.96 µs` → *proj.* **`6–10 µs`** | `t_c = 3.67 µs` → *proj.* **`8–14 µs`** (**`≤ 15 µs`**) | Factored `r≤16`: *proj.* **`8–15 µs`** · Dense FP32: `t_c = 6.9–11.8 µs` → *proj.* `16–32 µs` |
| **`64³`** (`262,144` cells) | `14.68 MB` *(`6-RW`: `12.58 MB`)* | **`4.38 µs`** HBM3 *(`6-RW`: **`3.76 µs`**)* / `1.22 µs` L2 | `t_c = 0.98 µs` → *proj.* **`5–9 µs`** | `t_c = 4.70 µs` → *proj.* **`7–14 µs`** | `t_c = 15.7 µs` → *proj.* `22–32 µs` | `t_c = 29.4 µs` → *proj.* `40–55 µs` | Factored `r≤16`: *proj.* `~35–60 µs` · Dense FP32: `t_c = 54.9–94.0 µs` |

> **Honest Hardware & Tier-Matching Rules (`#256`, `R1-J04`, `R2-PA-06/07`):** (1) Cold HBM3 `64³` (`6–7` FP32 fields R+W) has a hard lower bound of **`3.76–4.38 µs`** — we never claim `< 1 µs` for a full `64³` volume. (2) **Pre-registered primary `(G1, G3)` tier is `MHD-64K`** (or the unique `val`-only tier clearing `32³ ≤ 15 µs` locked before touching `test`; never pair `MHD-256K` accuracy with `MHD-64K` latency — emit `(J_LES, closure_µs, end2end_LES_µs)` Pareto per tier!). (3) Report **closure-only speedup** (vs. PyTorch UNet/FNO/Swin closure) **separately** from **end-to-end LES-step-vs-DNS speedup**. (4) Distinguish **`MHD-512B`** (closed-form symbolic LaTeX law targeting `~10–30` active terms, `≤ 128` floats max) from **`MHD-4K`** (ultra-compact neural tier) cleanly in `G4`. All latencies marked `*proj.*` must be empirically measured on H100 `sm_90` in Phase P4.

### 8.5 Single-Point AVX-512 C11 Kernel (`< 1 µs` at `B = 1`) & `B = 1..65,536` Hardware Inversion Plan

- **Single-Point Query (`B = 1`):** `MHD-512B` pins all `128` FP32 parameters in **8 `%zmm` registers** (`~250` FLOPs, **`0` `vsqrtps` in rotor core**, `0` heap, `0` `.bss`) → *proj.* **`0.15–0.45 µs < 1 µs`** on 1 AVX-512 core! `MHD-4K` (`3,984 B`, L1d-hot) targets *proj.* `0.5–0.9 µs`.
- **Batched `B = 1..65,536` Hardware Inversion Sweep (`bench_sweep.py`):** Sweep single-point (`B = 1..65,536` queries) AND full-grid (`32³`, `64³` SoA volumes) across `cpu_c_1t`, `cpu_c_mt` (pinned `OMP_PROC_BIND=close`), `cpu_torch`, `gpu_torch_e2e`, `gpu_cuda_graph`, `gpu_sm90_event`, `gpu_sm90_dev`, and `gpu_sm90_e2e` — logging warmup-excluded `p50/p95/p99`, mean ± `ddof=1` std, and crossover `B*`.

### 8.6 MHD Gate 0 & 5-Tier `< 1e-5` Parity Contract (`R1-B03`, Extending §7)

In addition to §7's universal 5-tier chain (`FP64 → FP32 → Extracted Py → C11 AVX-512 → Fused sm_90 CUDA`), Slot B enforces **four mandatory MHD-specific compiled-binary checks**:
1. **MHD Gate 0 (Periodic Wrap, Nyquist & Shell Index Equality):** Halo gather indices `(i ± 1) mod N`, separable $\mathcal{G}$, central-FD `curl_h`, and $\xi = |\mathbf{k}|/k_c$ agree **bitwise (`0` diff)** between Python and C/CUDA across `N = 32, 64` (prevents `O-1`-style wrap bugs!). **Mandatory Nyquist/zero fixtures (`R1-B03`):** checkerboard `(N/2, 0, 0)` and `(N/2, N/2, N/2)` produce **exact `0.0`** in $\hat{\bar{\mathbf{A}}}_{\mathbf{k}}$ (`0` `NaN`/`Inf`!), and **`z = 0`** triggers zero-norm guard (`0` `NaN` in `(S1)`, `gamma_rev`, `rho_diss`).
2. **Compiled-Binary Solenoidal & `P_clean` Checks:** On `N = 32, 64`, assert **`‖∇_h·u‖_∞ < 1e-6` AND `‖∇_h·b‖_∞ < 1e-6` (FP32) / `< 1e-12` (FP64)**, **`‖∇_spec·b‖_∞ < 1e-12`** post-`(S4)`, `Q_filt / ΔE_diss < 1%`, and `s1_fallback_count == 0` on headline `R1–R4`!
3. **Compiled-Binary Reservoir First, Local Second & Quiet-Region Laws:** Over `100` unforced steps: $|E_{\mathrm{tot}}^{n} + Q_{\mathrm{mol}}^n + Q_{\mathrm{filt}}^n - E_{\mathrm{tot}}^{0}| / E_{\mathrm{tot}}^{0} < 10^{-6}$ (FP32) / `< 10^{-12}$ (FP64), pointwise $\delta e_{\mathrm{sgs}}(\mathbf{x}) \ge -10^{-7}$ (`100%` local + global monotonicity!), and `r(x) == 0 ⇒ (S2a)` injects exact `0.0` **$O(\tau)$** flux at `x`.
4. **Compiled-Binary $\mathrm{Pin}(3)$ & $\Delta_{\mathrm{cut}}$-Scaling Check:** Verify parity inversion ($(\mathbf{u}, \mathbf{b}) \mapsto (-\mathbf{u}, +\mathbf{b}) \implies (\boldsymbol{\Psi}^u, \boldsymbol{\mathcal{E}}) \mapsto (+\boldsymbol{\Psi}^u, -\boldsymbol{\mathcal{E}})$) and zero-shot `32³ → 64³` $\Delta_{\mathrm{cut}}$-scaling covariance **`< 1e-5`** (FP32), plus adversarial vectors (`ω_Δ = 0` uniform flow, Beltrami ABC field, current-sheet discontinuity, extreme `Re = 10^8` saturating $s_{Re} \to 1$, near-antipodal Cayley pair, quiet `ν = 1e-5` checking `double[6]` `ΔE_diss` rel err `< 1e-5`!).

### 8.7 Archived / Non-Selected Compilation Slots (Preserved Read-Only for Reference)

| Slot | Status | Archived Key Design Notes |
| :--- | :---: | :--- |
| **Slot A — QEC (Surface & IBM BB qLDPC)** | **`[ARCHIVED / NON-SELECTED]`** | Rejected in [ideation_proposal.md](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md) §2 (`5.5/10`): bit-packed `uint64_t` syndromes + L1d Tanner CSR would miss `< 1 µs` CPU on `[[144,12,12]]` 12-round DEM by `500×–3,800×` and hit the Phase 1 `B2c` $\mathbb{F}_2$ parity wall. |
| **Slot C — Frustrated Spin-NQS** | **`[ARCHIVED / NON-SELECTED]`** | Rejected in [ideation_proposal.md](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md) §2 (`3.0/10`): `> 1 B/s` `sm_90` VMC + `O(C)` incremental Metropolis delta update noted, but `10×10` $J_1\text{–}J_2$ exceeds `$50` budget and does not enforce global $S=0$ singlet. |

---

## 9. Direct Implementation Map (`src/` & `tests/`)

| Pipeline Component | Target Module (`impl-exp-lead` Owned) | Key API / Symbols |
| :--- | :--- | :--- |
| Stage 1 (Schur projection & $r_G(W)$) | `src/models/principal_axis.py` | `schur_block_decompose(W, Q_G, fs_indicators)`, `equivariance_residual(W, proj_fn)` |
| Stage 2 (Joint gauge & JADE/SVD + TC/MDL) | `src/models/principal_axis.py` | `joint_gauge_align_v2(model, M_cal)`, `spin3_align_shepperd(...)`, `compute_factorized_gmm_mdl_bits(...)` |
| Stage 3 (Weyl, IRL1/STLSQ, Padé, IR/Header) | `src/models/principal_axis.py` | `certified_spectral_truncate(...)`, `extract_sparse_symbolic_irl1_stlsq(...)`, `fit_positive_rational_curve(...)`, `export_rodata_header(...)` |
| Stage 4 (AVX-512 C11 Variant C, `MHD-512B..256K`) | `src/kernels/mhd_cl30_avx512.c` (scaffold: `cl30_v2_avx512.c`) + `Makefile` | `cl30_v2_cayley_rodrigues_varC`, `mhd_cl30_forward_{512b..256k}_{1t,mt}`, `RODATA_WEIGHTS_V2` |
| Stage 4 (Fused `sm_90` CUDA, `double[6]` + ping-pong) | `src/kernels/mhd_cl30_cuda_sm90.cu` (scaffold: `cl30_v2_cuda_sm90.cu`) | `mhd_cl30_sm90_step_inplace`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `grid.sync()` |
| Stage 4 (Automated ELF/Mach-O/PTX Audit) | `src/kernels/elf_audit.py` | `--section .rodata.weights_v2` (alias `.rodata.cl_v2_weights`), `--max-bss 4096`, JSON gate |
| §7 + §8.6 (5-Tier + MHD Gate 0 Parity) | `src/kernels/parity_harness.py` | `generate_adversarial_fixtures(...)` (incl. Nyquist & `z=0`), `verify_5tier_parity(...)`, `parity_cert_v2.json` |
| §6.4 + §8.5 (Crossover Sweep `B = 1..65,536`) | `src/kernels/bench_sweep.py` | Tier-matched `(J_LES, closure_µs, end2end_LES_µs)`, `p50/p95/p99`, mean ± `ddof=1` std, $B^*$ |
| Verification Tests | `tests/test_metriplectic_v2.py`, `tests/test_kernels_scaffold.py` | `0.00e+00` gauge, Variant C `|w|=1e19`, `double[6]` `ν=1e-5`, Nyquist `A_hat=0`, `< 1e-5` parity, ELF |

*Ready for isolated Round 2 audit (`ad-r2-sci`, `ad-r2-eng`) and Phase P0–P4 execution upon `[DESIGN-GO]`.*
