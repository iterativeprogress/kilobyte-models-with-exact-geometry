# Metriplectic Clifford Architecture v2 — Exact Symmetry Equivariance, Extended Clifford Algebras & Schur / Bilinear-Rank Specification

**Document ID:** `src/math_symmetry_v2.md`  
**Owner:** `ma-sym` (`gemini-helium-xhigh`), reporting to `@math-arch-lead`  
**Status:** **Phase 2 Specialized — Target Locked: Candidate B (`3D Incompressible Resistive & Strongly Helical MHD Online LES SGS Closure`, [`ideation_proposal.md`](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md))**  
**Consumers:** `impl-exp-lead` (PyTorch / C / CUDA kernels), `triple-lean-lead` (Lean 4 `v4.14.0` quad-kernel formalization), `audit-design-lead` (hostile Round 1/2 design audit)  
**Phase 1 Baseline Anchors:** [`REPLICATION_REPORT.md`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/REPLICATION_REPORT.md) · [`AlgebraAndSymmetry.lean`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/FrontierProofs/AlgebraAndSymmetry.lean) · [`Cl30Def.lean`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/FrontierProofs/Cl30Def.lean) · [`CliffordMetriplectic.lean`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/FrontierProofs/CliffordMetriplectic.lean) · [`models.py`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py)

> [!IMPORTANT]
> **Cross-Module Locked Standards (`#197`, `#255`, `#256`, `#257`):**
> 1. **Hamilton Dual Bivector Basis in $\mathrm{Cl}_{3,0}$:** $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12})$ with $I = e_{123}$ ($I^2=-1$, $B_k = -I e_k$, $I B_k = +e_k$, $B_1 B_2 = +B_3$).
> 2. **Global Damping Convention Map:** $\tilde{\alpha} := \alpha_{\mathrm{lean}} = 2\alpha_{\mathrm{avx}} = 4\alpha_{\mathrm{cl}}$ so $\boldsymbol{\Omega} = \gamma\mathbf{h} + \tilde{\alpha}(\mathbf{m}\times\mathbf{h}) = \gamma H + 2\alpha_{\mathrm{cl}}[M,H]$ identically across Lean, PyTorch, AVX-512, and CUDA. *(EMF dynamo coefficient is denoted $\alpha_{\mathrm{emf}}$ / $\hat{\alpha}_{\mathrm{dyn}}$ to prevent symbol collision with $\tilde{\alpha}$.)*
> 3. **Uncapped Pareto Capacity Ladder:** Primary deployed model **`64–256 KB`** (no `548 B` cap), plus exact Principal-Axis X-Ray Pareto ladder **`512 B → 4 KB → 32 KB → 64 KB → 128 KB → 256 KB`** (`95.1%–100.0%` tight FP32 packing, `0`-float diff vs `ARCHITECTURE_MATH_SPEC.md` Table 3.3 & `math_compiler_v2.md` §8.3, zero hidden buffers).
> 4. **Buckingham-$\Pi$ $\Delta$-Invariance & Distinct Length Scales (`#257`, `R1-B11`):** Explicitly separate lattice spacing **`h_grid := 2π/N`** (for central-FD `D_a`, `curl_h`, and binomial test filter $\mathcal{G}=(\frac{1}{4},\frac{1}{2},\frac{1}{4})^{\otimes 3}$) from sharp-spectral DNS→LES filter scale **`Δ_cut := π/k_c`** (`k_c = 10` on `32³`, `21` on `64³`). Every feature, spectral shell ($\xi = |\mathbf{k}|/k_c \in [0,1]$), and output scaling prefactor is dimensionless for zero-shot **`32³ → 64³`** and **`2×–3.3× Re`** OOD deployment without re-tuning.
> 5. **Honest Scope Boundaries:** No claim of global Jacobi identity for arbitrary spatially coupled neural $L_\theta(z)$ (exact Jacobi holds strictly on the Lie–Poisson gyro cell; global skew-symmetry, degeneracy, and First/Second Laws hold everywhere); no claim of `< 1 µs` latency for a full `64³` grid (HBM3 lower bound `3.8 µs`); no claim of direct tokamak poloidal-coil control.

### Executive Summary of Verified Algebraic & Schur Results

| Subsystem | Key Exact Result | Verified Parity / Check |
| :--- | :--- | :--- |
| **Phase 1 Orientation Catch** | `Cl30Even.mul` ($xy=+z, yz=+x, zx=+y$) embeds into $\mathrm{Cl}_{3,0}$ via Hamilton dual bivectors $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12})$, **not** $(e_{23}, e_{31}, e_{12})$ (since $e_{23}e_{31} = -e_{12}$). | Exact (`0` error; fixes `Cl30Def.lean` docstring ambiguity) |
| **Extended Clifford Catalog** | Full basis, Cayley rules, involutions, Spin/Pin, Lie brackets for $\mathrm{Cl}^+_{3,0}$ (4D), $\mathrm{Cl}_{3,0}$ (8D), $\mathrm{Cl}_{3,0,1}$ (16D PGA), $\mathrm{Cl}_{4,1}$ (32D CGA), $\mathrm{Cl}_{1,3}$ (16D STA), and $(\mathbb{F}_2^{2n}, \omega)$ Pauli–Clifford. | Associativity, Study, null-basis & rank checks `≤ 1.96e-14` |
| **Bilinear-Rank Hierarchy** | $\mathrm{Cl}^+_{3,0}$: `16 → 8` (de Groote, $\mathbb{R}$-optimal); $\mathrm{Cl}_{3,0}$: `64 → 21` (Strassen×Gauss, dominates `24`); $\mathrm{Cl}^+_{3,0,1}$: `64 → 24`; $\mathrm{Cl}_{3,0,1}$: `256 → 63`; $\mathrm{Cl}_{1,3}$: `256 → 56`; $\mathrm{Cl}_{4,1}$: `1024 → 147` (`6.97×`). | `de Groote` `1.78e-15`; `Cl(3,0) 21m` `4.44e-15`; `Cl(4,1) 147m` `1.96e-14` |
| **Fused Rotor Sandwich** | Pure bivector unit rotor: **`15m + 12a, 0d`** (`0 sqrt`); rational Cayley $(1,\mathbf{r})$: **`18m + 1d + 15a, 0 sqrt`**; shared rotor on $K$ 3-vectors: `12m + 1d + 9K m` (beats $K \ge 2$, e.g. full $\mathrm{Cl}_{3,0}$ at `30m + 1d` vs `36m + 1d`). | Rodrigues `7.11e-15`; Cayley `1.78e-15`; $SO(3)$ `1.11e-15` |
| **General Real Schur Formula** | Using complex multiplicities $m_\mu$ & Frobenius–Schur indicators $\nu_\mu \in \{+1,0,-1\}$: $\dim\operatorname{End}_G = \sum m_\mu^2$, $\dim\operatorname{Sym}^2_G = \frac{1}{2}\sum(m_\mu^2 + \nu_\mu m_\mu)$, $\dim\Lambda^2_G = \frac{1}{2}\sum(m_\mu^2 - \nu_\mu m_\mu)$. | Verified on $D_4$ (`528/288/240`), $\mathbb{Z}_4$ ($\nu=0$), $Q_8$ ($\nu=-1$) |
| **Slot B — SELECTED (3D Helical MHD LES)** | Sign-verified $\mathrm{Cl}_{3,0}$ contractions in $(B_1,B_2,B_3)=(e_{32},e_{13},e_{21})$ + map to $B_+=I\mathbf{b}$; `19/8/4/4` Germano–Leonard + Buckingham-$\Pi$ lift (`h_grid` vs `Δ_cut`); pole-free Craya–Herring gauge; exact FP32 ladder `512 B → 256 KB` (`95.1%–100.0%`, `0`-diff vs Table 3.3). | Contractions `≤4.4e-16`; GL `0.7071`/`0.5000`; CH `342` modes `4.97e-16` |
| **Slots A & C** | `[ARCHIVED / NON-SELECTED]` — QEC IBM BB (`6` edge orbits, CSS=0) & Spin lattices ($J_1\text{–}J_2$, Honeycomb chiral skew pair, $\text{Fe}_4\text{S}_4$) retained read-only for completeness. | Exact GF(2) / group enum. |

---

## 1. Unified Clifford / Geometric Algebra Catalog & Exact Multiplication Tables

### 1.0 Common Conventions, Grade Operators & Phase 1 Orientation Catch

For any quadratic vector space $(V, Q)$ over a commutative ring $R$ (with $2$ invertible whenever grade projectors $\langle \cdot \rangle_k$ or $\frac{1}{2}$ appear), the Clifford algebra $\mathrm{Cl}_{p,q,r}(R)$ is generated by mutually anticommuting orthogonal basis vectors $e_1, \dots, e_n$ ($n = p+q+r$) satisfying:
$$e_a e_b + e_b e_a = 2 \eta_{ab}, \qquad \eta = \operatorname{diag}(\underbrace{+1,\dots,+1}_{p},\;\underbrace{-1,\dots,-1}_{q},\;\underbrace{0,\dots,0}_{r}).$$

For any ordered blade $e_A = e_{a_1}\cdots e_{a_k}$ ($a_1 < \dots < a_k$) of grade $k = |A|$:

| Operation | Symbol | Action on Grade-$k$ Blade $e_A$ | Algebraic Property |
| :--- | :---: | :---: | :--- |
| **Grade Projection** | $\langle x \rangle_k$ | $e_A$ if $|A| = k$, else $0$ | Linear projector; $x = \sum_{k=0}^n \langle x \rangle_k$ |
| **Grade Involution** | $\hat{x}$ | $(-1)^k e_A$ | Algebra **automorphism**: $\widehat{xy} = \hat{x}\hat{y}$ |
| **Reversion** | $\tilde{x}$ | $(-1)^{k(k-1)/2} e_A$ | Algebra **anti-automorphism**: $\widetilde{xy} = \tilde{y}\tilde{x}$ |
| **Clifford Conjugation** | $\bar{x}$ | $(-1)^{k(k+1)/2} e_A = \widehat{\tilde{x}} = \widetilde{\hat{x}}$ | Algebra **anti-automorphism**: $\overline{xy} = \bar{y}\bar{x}$ |
| **Scalar Inner Product** | $\langle x, y \rangle_{\mathrm{Cl}}$ | $\langle x \tilde{y} \rangle_0$ | Symmetric bilinear; positive-definite iff $q = r = 0$ |
| **Squared Norm** | $\|x\|^2$ | $\langle x \tilde{x} \rangle_0$ | Multiplicative on versors (Euler 4-square on $\mathrm{Cl}^+_{3,0}$) |
| **Commutator / Lie Bracket** | $[x, y]$ | $xy - yx$ | Closure on grade-2 bivectors $\mathfrak{spin}(p,q,r)$ |
| **Lipschitz / Clifford Group** | $\Gamma_{p,q,r}$ | $\{g \in \mathrm{Cl}_{p,q,r}^\times : g V \hat{g}^{-1} = V\}$ | Twisted adjoint $\rho_g(x) = g \hat{x} g^{-1}$ preserves grades |
| **$\mathrm{Pin}$ & $\mathrm{Spin}$ Groups** | $\mathrm{Pin}$, $\mathrm{Spin}$ | $\mathrm{Pin} = \{g \in \Gamma : g\tilde{g} = \pm 1\}$; $\mathrm{Spin} = \mathrm{Pin} \cap \mathrm{Cl}^+$ | Double covers $O(p,q)$ and $SO(p,q)$ (for $r=0$) |

> [!WARNING]
> **Critical Orientation Sign Catch (Phase 1 `Cl30Def.lean` Docstring vs. Code):**  
> In $\mathrm{Cl}_{3,0}$ with $e_1^2 = e_2^2 = e_3^2 = +1$, direct multiplication gives $e_{23} e_{31} = e_2 e_3^2 e_1 = e_2 e_1 = -e_{12}$ and $e_{23} e_{31} e_{12} = +1$ (NOT $-1$). However, Phase 1's actual **code** (`Cl30Def.lean:50–54`, `models.py:26–30`) implements Hamilton's exact quaternion relations:
> $$i^2 = j^2 = k^2 = ijk = -1, \qquad ij = +k,\quad jk = +i,\quad ki = +j.$$
> To embed Phase 1 `Cl30Even` $(s, x, y, z)$ **identically with zero sign changes** inside full $\mathrm{Cl}_{3,0}$ with right-handed pseudoscalar $I = e_{123}$ ($I^2 = -1$), we define the **Hamilton dual bivector basis**:
> $$B_1 := e_{32} = -e_{23} = -I e_1, \qquad B_2 := e_{13} = -e_{31} = -I e_2, \qquad B_3 := e_{21} = -e_{12} = -I e_3.$$
> Check: $B_1 B_2 = (-I e_1)(-I e_2) = I^2 e_{12} = -e_{12} = +B_3$; cyclically $B_2 B_3 = +B_1$, $B_3 B_1 = +B_2$; $B_1^2 = B_2^2 = B_3^2 = B_1 B_2 B_3 = -1$; $\widetilde{B_k} = -B_k$; and $I B_k = +e_k$. `triple-lean-lead` should keep this exact $(1, B_1, B_2, B_3)$ mapping when lifting `Cl30Even` into `Cl30`.

---

### 1.1 $\mathrm{Cl}^+_{3,0} \cong \mathbb{H}$ (4D Even Subalgebra, $\mathrm{Spin}(3) \cong SU(2)$)

- **Basis:** $(1,\; B_1,\; B_2,\; B_3)$ corresponding to Phase 1 components $(s, x, y, z)$.
- **Grades present:** $k \in \{0, 2\}$ (all elements are even: $\hat{a} = a$, $\bar{a} = \tilde{a} = (s, -x, -y, -z)$).
- **Grade projections:** $\langle a \rangle_0 = s$, $\langle a \rangle_2 = x B_1 + y B_2 + z B_3$.
- **Scalar inner product:** $\langle a \tilde{b} \rangle_0 = s_a s_b + x_a x_b + y_a y_b + z_a z_b$ (Euclidean, positive-definite).

| $\times$ | $1$ | $B_1$ | $B_2$ | $B_3$ |
| :---: | ---: | ---: | ---: | ---: |
| **$1$** | $1$ | $B_1$ | $B_2$ | $B_3$ |
| **$B_1$** | $B_1$ | $-1$ | $B_3$ | $-B_2$ |
| **$B_2$** | $B_2$ | $-B_3$ | $-1$ | $B_1$ |
| **$B_3$** | $B_3$ | $B_2$ | $-B_1$ | $-1$ |

- **Spin group:** $\mathrm{Spin}(3) = \{R \in \mathrm{Cl}^+_{3,0} : R\tilde{R} = 1\} \cong S^3 \cong SU(2)$, mapping to $SO(3)$ via $M \mapsto R M \tilde{R}$ (kernel $\{\pm 1\}$).
- **Bivector Lie algebra $\mathfrak{spin}(3) \cong \mathfrak{su}(2) \cong \mathfrak{so}(3)$:** For pure bivectors $A = \mathbf{a}\cdot\mathbf{B}$, $B = \mathbf{b}\cdot\mathbf{B}$:
  $$AB = -(\mathbf{a}\cdot\mathbf{b}) + (\mathbf{a}\times\mathbf{b})\cdot\mathbf{B}, \qquad [A, B] = 2(\mathbf{a}\times\mathbf{b})\cdot\mathbf{B},$$
  $$[B_1, B_2] = 2 B_3,\qquad [B_2, B_3] = 2 B_1,\qquad [B_3, B_1] = 2 B_2.$$
  Matches Phase 1 `models.py:470` (`clifford_comm(M, H) = (0, 2 m × h)`) verbatim.
- **Euler 4-square norm identity:** $\|ab\|^2 = \|a\|^2 \|b\|^2$ over any `[CommRing R]`.

---

### 1.2 $\mathrm{Cl}_{3,0} \cong M_2(\mathbb{C})$ (8D Full 3D Pauli / Geometric Algebra)

- **Basis:** $(1;\; e_1, e_2, e_3;\; B_1, B_2, B_3;\; I)$ where $B_1=-e_{23}, B_2=-e_{31}, B_3=-e_{12}, I=e_{123}$.
- **Grades & Physical Typing (Automatic Polar vs. Axial Parity):**

| Grade $k$ | Basis | Dim | Physical Role | $\hat{x}$ (Involution / $P$) | $\tilde{x}$ (Reversion) | $\bar{x}$ (Conj.) | Reflection $\rho_{e_1}(x) = e_1 \hat{x} e_1$ |
| :-: | :--- | :-: | :--- | :-: | :-: | :-: | :--- |
| $0$ | $1$ | $1$ | True scalar ($s$) | $+1$ | $+1$ | $+1$ | $+1$ |
| $1$ | $e_1, e_2, e_3$ | $3$ | **Polar vector** ($\mathbf{u}, \mathbf{E}, \mathbf{J}$) | $-1$ | $+1$ | $-1$ | $(-e_1, +e_2, +e_3)$ |
| $2$ | $B_1, B_2, B_3$ | $3$ | **Axial bivector** ($\mathbf{B}, \boldsymbol{\omega}, \mathbf{M}$) | $+1$ | $-1$ | $-1$ | $(+B_1, -B_2, -B_3)$ |
| $3$ | $I = e_{123}$ | $1$ | **Pseudoscalar** ($p$: helicity) | $-1$ | $-1$ | $+1$ | $-I$ |

- **Exact $8\times 8$ Multiplication Table** (machine-verified against Pauli matrices):

| $\times$ | $1$ | $e_1$ | $e_2$ | $e_3$ | $B_1$ | $B_2$ | $B_3$ | $I$ |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **$1$** | $1$ | $e_1$ | $e_2$ | $e_3$ | $B_1$ | $B_2$ | $B_3$ | $I$ |
| **$e_1$** | $e_1$ | $1$ | $-B_3$ | $B_2$ | $-I$ | $e_3$ | $-e_2$ | $-B_1$ |
| **$e_2$** | $e_2$ | $B_3$ | $1$ | $-B_1$ | $-e_3$ | $-I$ | $e_1$ | $-B_2$ |
| **$e_3$** | $e_3$ | $-B_2$ | $B_1$ | $1$ | $e_2$ | $-e_1$ | $-I$ | $-B_3$ |
| **$B_1$** | $B_1$ | $-I$ | $e_3$ | $-e_2$ | $-1$ | $B_3$ | $-B_2$ | $e_1$ |
| **$B_2$** | $B_2$ | $-e_3$ | $-I$ | $e_1$ | $-B_3$ | $-1$ | $B_1$ | $e_2$ |
| **$B_3$** | $B_3$ | $e_2$ | $-e_1$ | $-I$ | $B_2$ | $-B_1$ | $-1$ | $e_3$ |
| **$I$** | $I$ | $-B_1$ | $-B_2$ | $-B_3$ | $e_1$ | $e_2$ | $e_3$ | $-1$ |

*(Note: $I$ is **central** ($Ix = xI$ for all $x$), $I^2 = -1$, and for polar $\mathbf{u}$ and axial $\mathbf{b}\cdot\mathbf{B}$: $\frac{1}{2}(uB - Bu) = (\mathbf{u}\times\mathbf{b})\cdot\mathbf{e}$ [grade-1 **polar**!] and $\frac{1}{2}(uB + Bu) = -(\mathbf{u}\cdot\mathbf{b})I$ [grade-3 **pseudoscalar**!].)*

- **Scalar inner product:** $\langle x \tilde{y} \rangle_0 = s_x s_y + \mathbf{u}_x\cdot\mathbf{u}_y + \mathbf{b}_x\cdot\mathbf{b}_y + p_x p_y$ (positive-definite Euclidean $\mathbb{R}^8$!).
- **Exact Algebra Isomorphism $\phi : \mathrm{Cl}_{3,0} \xrightarrow{\sim} M_2(\mathbb{C})$ (Pauli Representation):**  
  Map $1 \mapsto I_2$, $e_k \mapsto \sigma_k$, $B_k \mapsto -i\sigma_k$, $I \mapsto i I_2$ (reversion $\tilde{x}$ equals Hermitian adjoint $M^\dagger$!):
  $$\phi(s, \mathbf{u}, \mathbf{b}, p) = \begin{pmatrix} (s + u_3) + i(p - b_3) & (u_1 - b_2) + i(-u_2 - b_1) \\ (u_1 + b_2) + i(u_2 - b_1) & (s - u_3) + i(p + b_3) \end{pmatrix}.$$
  Inverse $\phi^{-1}(C)$: $t_0 = \frac{1}{2}(C_{00}+C_{11}) = s+ip$, $t_3 = \frac{1}{2}(C_{00}-C_{11}) = u_3-ib_3$, $t_1 = \frac{1}{2}(C_{01}+C_{10}) = u_1-ib_1$, $t_2 = \frac{1}{2}(C_{10}-C_{01}) = b_2+iu_2$.
- **$\mathrm{Pin}(3)$ vs. $\mathrm{Spin}(3)$ Action:**
  - Under proper rotation $R \in \mathrm{Spin}(3) \subset \mathrm{Cl}^+_{3,0}$ ($R\tilde{R}=1$): $R(s, \mathbf{u}, \mathbf{b}, p)\tilde{R} = (s,\; A(R)\mathbf{u},\; A(R)\mathbf{b},\; p)$ — $s$ and $p$ are invariant, and **$\mathbf{u}$ and $\mathbf{b}$ share the exact same $SO(3)$ matrix $A(R)$**!
  - Under reflection $n \in S^2 \subset V_1$ ($n^2 = +1$, $n \in \mathrm{Pin}_+(3)$): $\rho_n(x) = n \hat{x} n$ fixes $s$, reflects $\mathbf{u} \mapsto \mathbf{u} - 2(\mathbf{n}\cdot\mathbf{u})\mathbf{n}$, maps axial $\mathbf{b} \mapsto -\mathbf{b} + 2(\mathbf{n}\cdot\mathbf{b})\mathbf{n}$ (i.e. $+\det(R_n) R_n \mathbf{b}$), and flips $p \mapsto -p$. Total inversion $P = \rho_{e_3}\rho_{e_2}\rho_{e_1}$ acts as exact grade involution $P(x) = \hat{x} = (s, -\mathbf{u}, +\mathbf{b}, -p)$.
- **Bivector Lie bracket:** Identical to §1.1 ($\mathfrak{spin}(3) = \mathrm{span}\{B_1, B_2, B_3\}$); additionally $[B_a, e_b] = +2\epsilon_{abc} e_c$, matching the adjoint vector representation $\mathbf{a}\times\mathbf{u}$.

---

### 1.3 $\mathrm{Cl}_{3,0,1}$ (16D Projective Geometric Algebra — $SE(3)$ Rigid / Guiding-Center Geometry)

- **Generators & Metric:** $e_0, e_1, e_2, e_3$ with **$e_0^2 = 0$**, $e_1^2 = e_2^2 = e_3^2 = +1$, $e_a e_b = -e_b e_a$ ($a \neq b$).
- **Grade Dimensions:** $\binom{4}{0} + \binom{4}{1} + \binom{4}{2} + \binom{4}{3} + \binom{4}{4} = 1 + 4 + 6 + 4 + 1 = 16$:
  - Grade 0 (1): $1$ (scalar)
  - Grade 1 (4): $e_1, e_2, e_3$ (Euclidean plane normals) + $e_0$ (plane at infinity)
  - Grade 2 (6): Euclidean bivectors $B_1 = e_{32}, B_2 = e_{13}, B_3 = e_{21}$ (rotation lines through origin) + ideal bivectors $e_{01}, e_{02}, e_{03}$ (directions / translation axes)
  - Grade 3 (4): $e_{123}$ (origin point) + $e_{032}, e_{013}, e_{021}$ (Cartesian coordinates of finite point $P = e_{123} + x e_{032} + y e_{013} + z e_{021}$)
  - Grade 4 (1): Pseudoscalar $\varepsilon := e_{0123}$, with **$\varepsilon^2 = 0$** (**non-invertible!** Do NOT divide by $\varepsilon$!)
- **Exact Dual Decomposition (Complete $16 \times 16$ Multiplication Rule):**  
  Write every element uniquely as $x = a + e_0 b$ with $a, b \in \mathrm{Cl}_{3,0}$ (on $\{e_1, e_2, e_3\}$). Because $e_0^2 = 0$ and $a e_0 = e_0 \hat{a}$:
  $$(a + e_0 b)(c + e_0 d) \;=\; ac \;+\; e_0(\hat{a} d + bc),$$
  $$\widehat{a + e_0 b} = \hat{a} - e_0 \hat{b}, \qquad \widetilde{a + e_0 b} = \tilde{a} + e_0 \bar{b}, \qquad \overline{a + e_0 b} = \bar{a} - e_0 \tilde{b}.$$
  *(Every single entry of the $16\times 16$ Cayley table is given identically by this formula combined with §1.2's $8\times 8$ table — machine-verified to `8.88e-16` for product and `0.0` for reversion!)*
- **Degenerate Scalar Inner Product:** $\langle (a + e_0 b)\widetilde{(c + e_0 d)} \rangle_0 = \langle a \tilde{c} \rangle_0$ (rank 8, annihilates the entire ideal $e_0 \mathrm{Cl}_{3,0}$!). For Euclidean/ideal norm control in neural layers, track the **Study pair** $(\|a\|^2,\; \|b\|^2)$ separately; never use degenerate $\langle x \tilde{x}\rangle_0$ alone as a norm guard on ideal components.
- **Even Subalgebra = Dual Quaternions $\mathrm{Cl}^+_{3,0,1} \cong \mathbb{H}[\varepsilon]/(\varepsilon^2)$ (8D):**  
  With $\varepsilon = e_{0123}$ ($\varepsilon^2 = 0$, $\tilde{\varepsilon} = +\varepsilon$, central in $\mathrm{Cl}^+_{3,0,1}$) and Hamilton basis $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21})$, we have $\varepsilon B_k = +e_{0k}$ ($k=1,2,3$) identically! Every even element is $q = r + \varepsilon d$ with $r, d \in \mathrm{Cl}^+_{3,0}$:
  $$(r + \varepsilon d)(r' + \varepsilon d') = rr' + \varepsilon(rd' + dr'), \qquad \widetilde{r + \varepsilon d} = \tilde{r} + \varepsilon \tilde{d}.$$
- **$\mathrm{Spin}(3,0,1) \cong SE(3)$ Double Cover & Study Condition:**  
  $R = r + \varepsilon d \in \mathrm{Spin}(3,0,1) \iff R \tilde{R} = 1 \iff \|r\|^2 = 1 \text{ and } \langle r, d \rangle = 0$.  
  Pure translation by $\mathbf{t} = (t_x, t_y, t_z)$: $T(\mathbf{t}) = 1 - \frac{1}{2}(t_x e_{01} + t_y e_{02} + t_z e_{03})$, verified $T(\mathbf{t}) P(\mathbf{p}) \widetilde{T(\mathbf{t})} = P(\mathbf{p} + \mathbf{t})$.  
  Poincaré/metric duality maps grade $k \leftrightarrow 4-k$ without metric inversion ($\star e_0 = e_{123}$, $\star e_1 = e_{032}$, $\star e_2 = e_{013}$, $\star e_3 = e_{021}$).
- **Lie Algebra $\mathfrak{se}(3)$ (6D Bivectors):**  
  $[B_a, B_b] = 2\epsilon_{abc} B_c$, $\quad [e_{23}, e_{02}] = -2e_{03}$, $\quad [e_{23}, e_{03}] = +2e_{02}$ (i.e. $[B_a, e_{0b}] = 2\epsilon_{abc} e_{0c}$), $\quad [e_{0a}, e_{0b}] = 0$ (Abelian translation ideal!).

---

### 1.4 $\mathrm{Cl}_{4,1}$ (32D Conformal Geometric Algebra — 3D CGA)

- **Generators & Metric:** $e_1, e_2, e_3, e_+, e_-$ with $e_1^2 = e_2^2 = e_3^2 = e_+^2 = +1$, **$e_-^2 = -1$**; pseudoscalar $I_{\mathrm{CGA}} = e_{123+-}$ with **$I_{\mathrm{CGA}}^2 = -1$** (invertible, central since $n=5$ is odd!).
- **Grade Dimensions:** $1 + 5 + 10 + 10 + 5 + 1 = 32$.
- **Null Basis (Origin $e_o$, Infinity $e_\infty$):**
  $$e_o := \tfrac{1}{2}(e_- - e_+), \qquad e_\infty := e_- + e_+ \quad \Longrightarrow \quad e_o^2 = e_\infty^2 = 0,\quad e_o \cdot e_\infty = -1.$$
  Minkowski plane $E := e_\infty \wedge e_o = e_+ e_-$ satisfies $E^2 = +1$, $\widetilde{E} = -E$.
- **Conformal Embeddings (Linearized Spheres, Planes, Circles, Lines & Guiding-Center Orbits):**
  - Point $\mathbf{x} \in \mathbb{R}^3 \mapsto X = \mathbf{x} + \frac{1}{2}\|\mathbf{x}\|^2 e_\infty + e_o$ (null: $X^2 = 0$); inner product **$X \cdot Y = -\frac{1}{2}\|\mathbf{x} - \mathbf{y}\|^2$**!
  - Sphere (center $\mathbf{c}$, radius $r$): $S = C - \frac{1}{2} r^2 e_\infty$ ($S^2 = +r^2$, dual representation: $X \cdot S = 0$).
  - Plane (unit normal $\mathbf{n}$, offset $d$): $\Pi = \mathbf{n} + d e_\infty$ ($\Pi^2 = +1$, $X \cdot \Pi = \mathbf{n}\cdot\mathbf{x} - d$).
- **Conformal Versors in $\mathrm{Spin}(4,1)$ ($R\tilde{R} = 1$, double cover of $\mathrm{Conf}^+(3) \cong SO^+(4,1)$):**
  - Rotation: $R = \exp(-\frac{\theta}{2} \mathbf{B})$ (embeds $\mathrm{Spin}(3) \subset \mathrm{Spin}(4,1)$).
  - Translation: $T(\mathbf{t}) = 1 - \frac{1}{2}\mathbf{t} e_\infty = \exp(-\frac{1}{2}\mathbf{t} e_\infty)$ ($T\tilde{T} = 1$ since $e_\infty^2 = 0$).
  - **Dilation** by $s > 0$ ($\mathbf{x} \mapsto s\mathbf{x}$): $D(s) = \exp\!\bigl(+\frac{1}{2}\ln(s)\,(e_o \wedge e_\infty)\bigr) = \cosh\!\frac{\ln s}{2} - \sinh\!\frac{\ln s}{2}\, E$ (verified: $\exp(+\frac{1}{2}\ln(s)\, E)$ maps $\mathbf{x} \mapsto \mathbf{x}/s$, opposite sign!).
  - Sphere inversion: $X \mapsto -S X S / S^2$ (improper versor in $\mathrm{Pin}(4,1)$).
- **Involutions & Inner Product:** Standard grade formulas from §1.0; note $\langle x \tilde{y}\rangle_0$ has **indefinite signature $(16, 16)$** (because $e_-^2 = -1$)! Neural architectures needing a positive-definite norm on $\mathrm{Cl}_{4,1}$ MUST use the Euclidean coordinate norm $\|x\|_2$ or grade-wise norms, NOT $\langle x \tilde{x}\rangle_0$!
- **Exact Algebra Isomorphism $\mathrm{Cl}_{4,1} \xrightarrow{\sim} M_4(\mathbb{C})$ (real dim $32$):**  
  Via Pauli matrices $\sigma_1, \sigma_2, \sigma_3$ and $J = \begin{pmatrix}0 & 1 \\ -1 & 0\end{pmatrix}$ ($J^2 = -I_2$):
  $$e_k \mapsto \sigma_3 \otimes \sigma_k \;\;(k=1,2,3), \qquad e_+ \mapsto \sigma_1 \otimes I_2, \qquad e_- \mapsto J \otimes I_2.$$
  All five Clifford anticommutators $\{g_a, g_b\} = 2\eta_{ab} I_4$ hold identically, and the 32 generated blade matrices have **full real rank `32/32`** (verified in Python).
- **Lie Algebra $\mathfrak{spin}(4,1) \cong \mathfrak{so}(4,1)$ (10D Bivectors):** 3 rotations $B_k$ + 3 translations $e_k e_\infty$ + 3 special conformal transformations $e_k e_o$ + 1 dilation $E = e_\infty \wedge e_o$.

---

### 1.5 $\mathrm{Cl}_{1,3}$ (16D Spacetime Algebra) & $n$-Qubit Pauli–Clifford Symplectic Algebra $(\mathbb{F}_2^{2n}, \omega)$

#### A. Spacetime Algebra $\mathrm{Cl}_{1,3} \cong M_2(\mathbb{H})$ (Minkowski Signature $(+,-,-,-)$)
*(Note: opposite signature $\mathrm{Cl}_{3,1} \cong M_4(\mathbb{R})$ is NOT isomorphic to $\mathrm{Cl}_{1,3} \cong M_2(\mathbb{H})$; keep signatures explicit!)*
- **Generators:** $\gamma_0^2 = +1$, $\gamma_1^2 = \gamma_2^2 = \gamma_3^2 = -1$, $\gamma_\mu \gamma_\nu = -\gamma_\nu \gamma_\mu$ ($\mu \neq \nu$).
- **Grade dimensions:** $1 + 4 + 6 + 4 + 1 = 16$; pseudoscalar $I_{\mathrm{STA}} = \gamma_0\gamma_1\gamma_2\gamma_3$ satisfies $I_{\mathrm{STA}}^2 = -1$.
- **Even subalgebra isomorphism $\mathrm{Cl}^+_{1,3} \cong \mathrm{Cl}_{3,0}$:** Relative spatial bivectors $\sigma_k := \gamma_k \gamma_0$ ($k=1,2,3$) satisfy $\sigma_k^2 = +1$, $\sigma_1\sigma_2\sigma_3 = I_{\mathrm{STA}}$, recovering §1.2 verbatim! Electromagnetic field bivector $F = \mathbf{E} + I_{\mathrm{STA}}\mathbf{B}$ unifies polar $\mathbf{E}$ and axial $\mathbf{B}$ in a single grade-2 object under $\mathrm{Spin}^+(1,3) \cong SL(2,\mathbb{C})$.
- **Exact Isomorphism $\mathrm{Cl}_{1,3} \xrightarrow{\sim} M_2(\mathbb{H})$ (real rank `16/16` verified):**
  $$\gamma_0 \mapsto \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}, \quad \gamma_1 \mapsto \begin{pmatrix} 0 & i \\ i & 0 \end{pmatrix}, \quad \gamma_2 \mapsto \begin{pmatrix} 0 & j \\ j & 0 \end{pmatrix}, \quad \gamma_3 \mapsto \begin{pmatrix} 0 & k \\ k & 0 \end{pmatrix}.$$
  Indefinite Minkowski inner product $\langle x\tilde{y}\rangle_0$ has signature $(8, 8)$ (do not use as a positive-definite norm).

#### B. $n$-Qubit Pauli–Clifford Symplectic Algebra $(\mathbb{F}_2^{2n}, \omega)$ (Stabilizer QEC)
- **Pauli Group $\mathcal{P}_n$:** Elements $i^\phi P(x, z)$ with $\phi \in \mathbb{Z}_4$, $x, z \in \mathbb{F}_2^n$, and canonical Weyl form $P(x, z) := \bigotimes_{j=1}^n i^{x_j z_j} X_j^{x_j} Z_j^{z_j}$ (Hermitian, $P(x,z)^2 = I$).
- **Symplectic Quotient $\mathcal{P}_n / \{\pm 1, \pm i\} \cong \mathbb{F}_2^{2n}$** with standard symplectic form:
  $$\omega\bigl((x, z), (x', z')\bigr) := x^T z' + z^T x' \pmod 2 = v^T \Lambda v', \qquad \Lambda = \begin{pmatrix} 0 & I_n \\ I_n & 0 \end{pmatrix}.$$
- **Exact Commutation & Multiplication Laws:**
  $$P(x, z) P(x', z') = (-1)^{\omega((x,z),(x',z'))} P(x', z') P(x, z),$$
  $$P(x, z) P(x', z') = i^{\sum_{j=1}^n \psi(x_j, z_j; x'_j, z'_j)} P(x \oplus x', z \oplus z'),$$
  where $\psi$ encodes the $\mathbb{Z}_4$ phase exponent ($\psi = 0$ if either is $I$ or they match; $+1$ for $(X,Y),(Y,Z),(Z,X)$; $-1$ for reverse).
- **Stabilizer Group $\mathcal{S}$:** Abelian subgroup $\langle g_1, \dots, g_{n-k}\rangle \subset \mathcal{P}_n$ with $-I \notin \mathcal{S}$, equivalent to an **isotropic subspace** $H \Lambda H^T = 0 \pmod 2$ of rank $n-k$.
- **Clifford Group $\mathcal{C}_n = N_{U(2^n)}(\mathcal{P}_n)$:** Short exact sequence:
  $$1 \longrightarrow \mathcal{P}_n / U(1) \longrightarrow \mathcal{C}_n / U(1) \longrightarrow \mathrm{Sp}(2n, \mathbb{F}_2) \longrightarrow 1, \qquad |\mathrm{Sp}(2n, \mathbb{F}_2)| = 2^{n^2}\prod_{j=1}^n (4^j - 1).$$
  Generator matrices acting by left multiplication on $(x, z)^T \in \mathbb{F}_2^{2n}$ (check $G^T \Lambda G = \Lambda \pmod 2$):
  $$H_j = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad S_j = \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix}, \qquad \mathrm{CNOT}_{c \to t} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 1 \end{pmatrix} \;\text{on } (x_c, x_t, z_c, z_t)^T.$$
- **Real Clifford / Majorana Bridge:** The $2n$ Majorana operators $\gamma_{2j-1} = (\prod_{m<j} Z_m) X_j$, $\gamma_{2j} = (\prod_{m<j} Z_m) Y_j$ generate $\mathrm{Cl}_{2n,0}(\mathbb{C})$ ($\{\gamma_a, \gamma_b\} = 2\delta_{ab}$), mapping parity-even Pauli strings directly to grade-$2k$ blades for fermionic / matchgate / stabilizer simulation.

---

## 2. Exact Bilinear-Rank & Low-FLOP Product / Sandwich Factorizations

### 2.1 Exact Howell–Lafon / de Groote 8-Multiplication Product for $\mathrm{Cl}^+_{3,0}$

Matching Phase 1 [`AlgebraAndSymmetry.lean:32–70`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/FrontierProofs/AlgebraAndSymmetry.lean#L32-L70) and [`models.py:33–50`](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/expb/models.py#L33-L50) **verbatim** for $a = (a_0, a_1, a_2, a_3)$ and $b = (b_0, b_1, b_2, b_3)$ in $(1, B_1, B_2, B_3)$:

$$\begin{aligned}
m_1 &= (a_0 + a_1)(b_0 + b_1), & m_5 &= (a_1 + a_3)(b_1 + b_2), \\
m_2 &= (a_3 - a_2)(b_2 - b_3), & m_6 &= (a_1 - a_3)(b_1 - b_2), \\
m_3 &= (a_0 - a_1)(b_2 + b_3), & m_7 &= (a_0 + a_2)(b_0 - b_3), \\
m_4 &= (a_2 + a_3)(b_0 - b_1), & m_8 &= (a_0 - a_2)(b_0 + b_3).
\end{aligned}$$

- **Division-free form (`de_groote_two_mul`, valid over any `[CommRing R]`)** computes $2(ab)$:
  $$\begin{aligned}
  2c_0 &= 2m_2 - (m_5 + m_6) + (m_7 + m_8), & 2c_2 &= 2m_3 + (m_5 - m_6) + (m_7 - m_8), \\
  2c_1 &= 2m_1 - (m_5 + m_6) - (m_7 + m_8), & 2c_3 &= 2m_4 + (m_5 - m_6) - (m_7 - m_8).
  \end{aligned}$$
- **Field form (`de_groote_mul`, valid over any `[OrderedField R]` / `RatQ` / IEEE-754)** with CSE (`s56± = m5 ± m6`, `s78± = m7 ± m8`):
  $$c_0 = m_2 + \tfrac{1}{2}(s_{78}^+ - s_{56}^+), \quad c_1 = m_1 - \tfrac{1}{2}(s_{56}^+ + s_{78}^+), \quad c_2 = m_3 + \tfrac{1}{2}(s_{56}^- + s_{78}^-), \quad c_3 = m_4 + \tfrac{1}{2}(s_{56}^- - s_{78}^-).$$
- **Exact operation count & optimality:** **`8` bilinear mults, `28` adds/subs, `4` halvings** (`×0.5`, exponent decrement in IEEE-754; note naive uses `16` mults, `12` adds/subs — de Groote achieves **2.0× fewer mults**, attaining the proven real bilinear-rank minimum $R_{\mathbb{R}}(\mathbb{H}) = 8$ of Howell–Lafon 1975 / de Groote 1976, whereas total scalar ops are `36` vs `28`!). Hence **de Groote wins on multiplier-bound hardware or block/matrix-entry quaternions**, while **fused Rodrigues/Cayley wins on scalar pure-bivector sandwich steps** (§2.2). *(Verified max error: `1.78e-15` in FP64.)*

---

### 2.2 Exact Fused Unit-Rotor & Rational-Cayley Sandwich Products

For a rotor $R = (r_0, \mathbf{r}) \in \mathrm{Cl}^+_{3,0}$ ($\|R\|^2 = r_0^2 + \|\mathbf{r}\|^2 > 0$) and a pure bivector $M = (0, \mathbf{m})$ in basis $(1, B_1, B_2, B_3)$:
$$R M \tilde{R} = (r_0 + \mathbf{r})\mathbf{m}(r_0 - \mathbf{r}) = r_0^2 \mathbf{m} + r_0(\mathbf{r}\mathbf{m} - \mathbf{m}\mathbf{r}) - \mathbf{r}\mathbf{m}\mathbf{r}.$$
Using $\mathbf{r}\mathbf{m} - \mathbf{m}\mathbf{r} = 2(\mathbf{r}\times\mathbf{m})$ and $-\mathbf{r}\mathbf{m}\mathbf{r} = (\mathbf{r}\cdot\mathbf{m})\mathbf{r} + \mathbf{r}\times(\mathbf{r}\times\mathbf{m}) = \|\mathbf{r}\|^2 \mathbf{m} + 2\mathbf{r}\times(\mathbf{r}\times\mathbf{m})$ (since $\mathbf{r}\times(\mathbf{r}\times\mathbf{m}) = (\mathbf{r}\cdot\mathbf{m})\mathbf{r} - \|\mathbf{r}\|^2\mathbf{m}$):
$$\boxed{R M \tilde{R} = \|R\|^2\,\mathbf{m} + 2\mathbf{r} \times \bigl(r_0 \mathbf{m} + \mathbf{r}\times\mathbf{m}\bigr)}$$
*(Verified to `7.11e-15` in FP64 across 200 random trials.)*

1. **Fused Unit-Rotor Rodrigues (`\|R\| = 1`, `0` divs, `0` sqrt):**
   $$\mathbf{t} = 2(\mathbf{r}\times\mathbf{m}), \qquad \mathbf{m}' = \mathbf{m} + r_0 \mathbf{t} + \mathbf{r}\times\mathbf{t}.$$
   **Exact cost:** `6` ($\mathbf{r}\times\mathbf{m}$) + `3` ($r_0\mathbf{t}$) + `6` ($\mathbf{r}\times\mathbf{t}$) = **`15` mults, `12` adds/subs, `3` shifts (`×2`), `0` divs**.
2. **Fused Rational-Cayley Rotor ($R = (1, \mathbf{r})$, `r_0 = 1`, `0` sqrt!):**
   $$d = 1 + r_1^2 + r_2^2 + r_3^2 > 0, \qquad c = \frac{2}{d}, \qquad \mathbf{s} = c\,\mathbf{r}, \qquad \mathbf{m}' = \mathbf{m} + \mathbf{s} \times (\mathbf{m} + \mathbf{r}\times\mathbf{m}).$$
   **Exact cost:** `3` ($r_i^2$) + `1` div ($c$) + `3` ($\mathbf{s}$) + `6` ($\mathbf{r}\times\mathbf{m}$) + `6` ($\mathbf{s}\times(\mathbf{m}+\mathbf{u})$) = **`18` mults, `1` div, `15` adds/subs, `0` sqrt**.  
   *(Verified `1.78e-15`! Strictly preserves $\|\mathbf{m}'\|^2 = \|\mathbf{m}\|^2$ over any `[OrderedField R]` including `RatQ`, and division-free numerator $d\mathbf{m}' = d\mathbf{m} + 2\mathbf{r}\times(\mathbf{m}+\mathbf{r}\times\mathbf{m})$ holds over any `[CommRing R]`!)*
3. **Shared Rotor → $SO(3)$ Matrix $A(R)$ for $K$ 3-Vectors (Full $\mathrm{Cl}_{3,0}$ uses $K = 2$!):**
   - From rational Cayley $(1, \mathbf{r})$: compute $r_i^2$ (`3m`), $c = 2/(1+\sum r_i^2)$ (`1d`), $\mathbf{s} = c\mathbf{r}$ (`3m`), and $\{s_i r_j\}_{i\le j}$ (`6m`):
     $$A(R) = \begin{pmatrix} 1 - s_2 r_2 - s_3 r_3 & s_1 r_2 - s_3 & s_1 r_3 + s_2 \\ s_1 r_2 + s_3 & 1 - s_1 r_1 - s_3 r_3 & s_2 r_3 - s_1 \\ s_1 r_3 - s_2 & s_2 r_3 + s_1 & 1 - s_1 r_1 - s_2 r_2 \end{pmatrix}.$$
     Total: **`12` mults + `1` div** to form $A(R)$, plus **`9K` mults** to rotate $K$ vectors (for full $\mathrm{Cl}_{3,0}$, scalar $s$ and pseudoscalar $pI$ are fixed at **`0` mults**, and $\mathbf{u}, \mathbf{b}$ share $A(R)$: **`30m + 1d`** total!).
   - From unit $R = (r_0, \mathbf{r})$: **`9` mults** to form $A(R)$ (`2r_i^2, 2r_i r_j, 2r_0 r_i`), plus **`9K` mults** (`27m` for full $\mathrm{Cl}_{3,0}$, verified `1.11e-15`!).

#### Sandwich Product FLOP Comparison Table (Exact Counts)

| Method (Target) | Mults | Divs | Sqrt | Adds / Subs | Shifts (`×2`/`×0.5`) | Best Regime |
| :--- | ---: | :-: | :-: | ---: | ---: | :--- |
| Naive $2 \times \mathrm{Cl}^+_{3,0}$ (general $R, M$) | `32` | `0` | `0` | `24` | `0` | Reference only |
| Naive specialized ($M_0=0$, unit $R$, drop $M'_0$) | `21` | `0` | `0` | `15` | `0` | Baseline |
| Double de Groote $2\times 8$ (general $R, M$) | `16` | `0` | `0` | `56` | `8` | Full-MV $(R, M)$ when mult-bound |
| **Fused Unit-Rotor Rodrigues** (pure biv., $\|R\|=1$) | **`15`** | **`0`** | **`0`** | **`12`** | `3` | **Fastest single bivector (unit $R$)** |
| **Fused Rational Cayley** (pure biv., $R=(1,\mathbf{r})$) | **`18`** | `1` | **`0`** | **`15`** | `0` | **Fastest single Cayley step (no `sqrt`)** |
| Amortized Cayley $A(R)$ ($K=2$, full $\mathrm{Cl}_{3,0}$) | **`30`** | `1` | **`0`** | `27` | `0` | **Fastest full 8D $\mathrm{Cl}_{3,0}$ Cayley** |
| Amortized Unit $A(R)$ ($K=2$, full $\mathrm{Cl}_{3,0}$) | **`27`** | **`0`** | **`0`** | `27` | `9` | **Fastest full 8D $\mathrm{Cl}_{3,0}$ (unit $R$)** |
| $2\times$ Rodrigues (full $\mathrm{Cl}_{3,0}$, unit $R$) | `30` | `0` | `0` | `24` | `6` | Branchless register-only alternative |
| $2\times$ Strassen $\mathrm{Cl}_{3,0}$ (arbitrary $R, M$) | `42` | `0` | `0` | `190` | `16` | General non-unit / non-rotor sandwich |
| Naive $2\times$ full $\mathrm{Cl}_{3,0}$ (`2×64`) | `128` | `0` | `0` | `112` | `0` | Reference only |

---

### 2.3 Exact Multi-Grade Bilinear-Rank Factorizations

#### Explicit 21-Mult $\mathrm{Cl}_{3,0}$ Product (`Strassen × Gauss`, Dominating 24-Mult `de Groote × Gauss`)
Using $\phi : \mathrm{Cl}_{3,0} \xrightarrow{\sim} M_2(\mathbb{C})$ from §1.2, absorb the $\frac{1}{2}$ factor of $\phi^{-1}$ into $A = \phi(\frac{1}{2} x)$, set $B = \phi(y)$, and compute the 7 Strassen products $P_1, \dots, P_7$ using Gauss 3-mult complex multiplication $g(u, v) = (k_1 - k_2) + i(k_3 - k_1 - k_2)$ where $k_1 = u_r v_r$, $k_2 = u_i v_i$, $k_3 = (u_r+u_i)(v_r+v_i)$:
$$\begin{aligned}
P_1 &= g(A_{11}+A_{22},\, B_{11}+B_{22}), & P_4 &= g(A_{22},\, B_{21}-B_{11}), & P_7 &= g(A_{12}-A_{22},\, B_{21}+B_{22}), \\
P_2 &= g(A_{21}+A_{22},\, B_{11}),        & P_5 &= g(A_{11}+A_{12},\, B_{22}), \\
P_3 &= g(A_{11},\, B_{12}-B_{22}),        & P_6 &= g(A_{21}-A_{11},\, B_{11}+B_{12}),
\end{aligned}$$
$$C_{11} = P_1+P_4-P_5+P_7,\quad C_{12} = P_3+P_5,\quad C_{21} = P_2+P_4,\quad C_{22} = P_1-P_2+P_3+P_6.$$
Recover $xy$ with **zero** final division: $t_0 = C_{11}+C_{22}$, $t_3 = C_{11}-C_{22}$, $t_1 = C_{12}+C_{21}$, $t_2 = C_{21}-C_{12}$, yielding $(s, u_1, u_2, u_3, b_1, b_2, b_3, p) = (\operatorname{Re} t_0, \operatorname{Re} t_1, \operatorname{Im} t_2, \operatorname{Re} t_3, -\operatorname{Im} t_1, \operatorname{Re} t_2, -\operatorname{Im} t_3, \operatorname{Im} t_0)$.  
*(Exact cost: **`21` mults, `95` adds/subs, `8` halvings**; verified `4.44e-15`! Strictly dominates `de Groote × Gauss` on $\mathrm{Cl}_{3,0} = \mathrm{Cl}^+_{3,0} \oplus I\mathrm{Cl}^+_{3,0}$ at **`24` mults, `104` adds/subs, `12` halvings** on every single count!)*

#### Complete Multi-Algebra Bilinear-Rank Table

| Algebra | Dim | Matrix Iso. (over $\mathbb{R}$) | Naive Mults | Best Exact Factorization (Self-Contained) | Mults | Reduction | Verified Max Err |
| :--- | :-: | :---: | ---: | :--- | ---: | :---: | :---: |
| $\mathrm{Cl}^+_{3,0}$ | `4` | $\mathbb{H}$ | `16` | Howell–Lafon / de Groote (§2.1) | **`8`** | **`2.00×`** | `1.78e-15` |
| $\mathrm{Cl}_{3,0}$ | `8` | $M_2(\mathbb{C})$ | `64` | `de Groote × Gauss` (`3×8`) | `24` | `2.67×` | `4.00e-15` |
| $\mathrm{Cl}_{3,0}$ | `8` | $M_2(\mathbb{C})$ | `64` | **`Strassen × Gauss` (`7×3`)** | **`21`** | **`3.05×`** | `4.44e-15` |
| $\mathrm{Cl}^+_{3,0,1}$ | `8` | $\mathbb{H}[\varepsilon]/(\varepsilon^2)$ | `64` | `3 × de Groote` ($rr', rd', dr'$) | **`24`** | **`2.67×`** | `1.11e-16` |
| $\mathrm{Cl}_{3,0,1}$ | `16` | $\mathrm{Cl}_{3,0}[\varepsilon]/(\varepsilon^2)$ | `256` | `3 × Strassen × Gauss` ($ac, \hat{a}d, bc$) | **`63`** | **`4.06×`** | `8.88e-16` |
| $\mathrm{Cl}_{1,3}$ | `16` | $M_2(\mathbb{H})$ | `256` | **`Strassen × de Groote` (`7×8`)** | **`56`** | **`4.57×`** | Rank `16/16` |
| $\mathrm{Cl}_{4,1}$ | `32` | $M_4(\mathbb{C})$ | `1,024` | `Strassen² × Gauss` (`7×7×3`) | **`147`** | **`6.97×`** | `1.96e-14` |

*(Literature note: for $M_4(\mathbb{C})$, AlphaEvolve (2025) reports a `48`-mult complex decomposition yielding `48 × 3 = 144` real mults, saving 3 mults over `147`; we standardize on the clean, zero-magic-constant `147` recursive Strassen²×Gauss kernel.)*

---

### 2.4 Lean 4 Stratification: Division-Free `[CommRing R]` vs. `[OrderedField R]` / `RatQ`

| Operation / Identity | `[CommRing R]` (Division-Free) | `[OrderedField R]` / `RatQ` (Exact Rational) | Proof Strategy for `triple-lean-lead` |
| :--- | :---: | :---: | :--- |
| `Cl30Even`, `Cl30`, `Cl301`, `Cl13`, `Cl41` product & associativity | **Yes** | Yes | `ext <;> cring` (pure polynomial identity) |
| Involutions ($\hat{\cdot}, \tilde{\cdot}, \bar{\cdot}$), anti-automorphism, Lie Jacobi | **Yes** | Yes | `ext <;> cring` |
| `de_groote_two_mul` ($2ab$), `cl30_two_mul_21` ($2xy$), `cl41_two_mul_147` ($2xy$) | **Yes** | Yes | Clear the $\frac{1}{2}$ factor into LHS `2 •`! |
| `de_groote_mul`, `cl30_mul_21`, `cl41_mul_147` (exact `1×`) | No (needs $2^{-1}$) | **Yes** | Cancel `(1+1)` via `two_mul_cancel` (same pattern as Phase 1) |
| Unnormalized Rodrigues-Cayley numerator $d \mathbf{m}'$ & norm $d^2 \|\mathbf{m}\|^2$ | **Yes** | Yes | `ext <;> cring`; pure bivector & sphere preserved identically |
| Normalized Cayley rotor step $\mathbf{m}' = \mathbf{m} + \frac{2}{1+\|\mathbf{r}\|^2}\mathbf{r}\times(\mathbf{m}+\mathbf{r}\times\mathbf{m})$ | No (needs $d^{-1}$) | **Yes** (`d > 0` proved!) | `cayley_denom_pos`: `0 < 1 + r²` over `[OrderedField R]` |
| Unit-rotor Rodrigues $\mathbf{m}' = \mathbf{m} + r_0 \mathbf{t} + \mathbf{r}\times\mathbf{t}$ (hyp. $r_0^2+\|\mathbf{r}\|^2=1$) | **Yes** | Yes | Substitute `normSq R = 1`, zero division! |
| PGA Study condition $R\tilde{R} = 1$, translation $T\mathbf{p}\tilde{T}$, $\mathfrak{se}(3)$ brackets | **Yes** (with $h = \frac{1}{2}t$) | Yes | `ext <;> cring` |
| $\mathrm{Sp}(2n, \mathbb{F}_2)$ CSS orthogonality $H_X H_Z^T = 0$ & symplectic preservation | **Yes** ($\mathbb{Z}_2$ / `Bool`) | Yes | Direct kernel `decide` / inductive shift algebra |
| Discrete Helmholtz–Hodge $\mathbb{P}_{\mathbf{k}}$ idempotence & $\nabla_h\cdot\mathbb{P}_{\mathbf{k}} v = 0$ | Numerator only ($\|\tilde{k}\|^2 \mathbb{P}_{\mathbf{k}}$) | **Yes** ($\|\tilde{k}\|^2 > 0$) | Polynomial ring identity after clearing $\|\tilde{k}\|^2$ |

---

## 3. General Group Equivariance & Schur Block-Diagonalization Framework

### 3.1 Real Schur Decomposition & Exact Dimensions with Frobenius–Schur Indicators

Let $G$ be a finite group (or compact Lie group with normalized Haar measure $\mu$; replace $\frac{1}{|G|}\sum_{g\in G}$ by $\int_G d\mu(g)$) acting linearly and orthogonally on a finite-dimensional real feature space $V$ with character $\chi_V$.

#### Frobenius–Schur Indicator (Over $\widehat{G}_{\mathbb{C}}$)
For each complex irreducible representation $\mu \in \widehat{G}_{\mathbb{C}}$ with character $\chi_\mu$:
$$\nu_\mu := \frac{1}{|G|} \sum_{g \in G} \chi_\mu(g^2) \;\in\; \begin{cases} \{+1\} & \text{real type } (\mathbb{D}_\mu = \mathbb{R}:\; \mu \text{ realizable over } \mathbb{R}), \\ \{0\} & \text{complex type } (\mathbb{D}_\mu = \mathbb{C}:\; \mu \not\cong \bar{\mu},\text{ paired as } \mu \oplus \bar{\mu}), \\ \{-1\} & \text{quaternionic / pseudoreal type } (\mathbb{D}_\mu = \mathbb{H}:\; \mu \cong \bar{\mu},\text{ requires } 2\text{ copies over } \mathbb{R}). \end{cases}$$

#### Exact Schur Decomposition Theorem (Both Complex- and Real-Indexed Forms)
Write $V_{\mathbb{C}} = V \otimes_{\mathbb{R}} \mathbb{C} \cong \bigoplus_{\mu \in \widehat{G}_{\mathbb{C}}} m_\mu W_\mu$ with $m_\mu = \langle \chi_V, \chi_\mu \rangle_G$ (note $m_{\bar\mu} = m_\mu$, and $m_\mu = 2 m_\mu^{\mathbb{H}} \in 2\mathbb{Z}_{\ge 0}$ whenever $\nu_\mu = -1$). Over $\mathbb{R}$, $V \cong \bigoplus_{\lambda \in \widehat{G}_{\mathbb{R}}} k_\lambda V_\lambda$, where $k_\lambda$ is the real multiplicity and $f_\lambda := \dim_{\mathbb{R}} \operatorname{End}_{\mathbb{R}[G]}(V_\lambda) \in \{1, 2, 4\}$.

**Proof sketch:** By complexification isomorphism $\operatorname{Hom}_{\mathbb{R}[G]}(V, V) \otimes_{\mathbb{R}} \mathbb{C} \cong \operatorname{Hom}_{\mathbb{C}[G]}(V_{\mathbb{C}}, V_{\mathbb{C}})$ and Schur's lemma, $\operatorname{End}_G(V)$ decomposes into independent blocks $M_{k_\lambda}(\mathbb{D}_\lambda)$! Imposing transpose symmetry $T = T^T$ (or skew $T = -T^T$) wrt a $G$-invariant inner product restricts each block to:
- **Real ($\nu = +1, \mathbb{D} = \mathbb{R}, k = m_\mu$):** symmetric $M_m^{\text{sym}}(\mathbb{R})$ has dim $\frac{m(m+1)}{2}$; skew has $\frac{m(m-1)}{2}$.
- **Complex pair ($\nu = 0, \mathbb{D} = \mathbb{C}, k = m_\mu = m_{\bar\mu}$):** under $a + ib \mapsto \begin{pmatrix} a & -b \\ b & a\end{pmatrix}$, $T^T = T \iff a^T = a, b^T = -b$ (complex **Hermitian**!), dim $k^2$; skew-Hermitian has dim $k^2$.
- **Quaternionic ($\nu = -1, \mathbb{D} = \mathbb{H}, k = m_\mu^{\mathbb{H}} = m_\mu / 2$):** under left-regular $\mathbb{H} \hookrightarrow M_4(\mathbb{R})$, $T^T = T \iff T = T^\dagger$ (**quaternionic Hermitian**: real diagonal + $\binom{k}{2}$ off-diag $\mathbb{H}$), dim $k + 4\binom{k}{2} = k(2k-1)$; skew has $3k + 4\binom{k}{2} = k(2k+1)$.

Summing across all three types yields the **exact unified character/multiplicity theorem**:
$$\boxed{\begin{aligned}
\dim_{\mathbb{R}} \operatorname{End}_G(V) &= \sum_{\mu \in \widehat{G}_{\mathbb{C}}} m_\mu^2 = \sum_{\lambda \in \widehat{G}_{\mathbb{R}}} f_\lambda k_\lambda^2 = \frac{1}{|G|} \sum_{g \in G} \chi_V(g)^2, \\[4pt]
\dim_{\mathbb{R}} \operatorname{Sym}^2_G(V) &= \frac{1}{2} \sum_{\mu \in \widehat{G}_{\mathbb{C}}} \bigl(m_\mu^2 + \nu_\mu m_\mu\bigr) = \frac{1}{2|G|} \sum_{g \in G} \bigl(\chi_V(g)^2 + \chi_V(g^2)\bigr), \\[4pt]
\dim_{\mathbb{R}} \Lambda^2_G(V) &= \frac{1}{2} \sum_{\mu \in \widehat{G}_{\mathbb{C}}} \bigl(m_\mu^2 - \nu_\mu m_\mu\bigr) = \frac{1}{2|G|} \sum_{g \in G} \bigl(\chi_V(g)^2 - \chi_V(g^2)\bigr),
\end{aligned}}$$
with exact check $\dim_{\mathbb{R}} \operatorname{Sym}^2_G(V) + \dim_{\mathbb{R}} \Lambda^2_G(V) = \dim_{\mathbb{R}} \operatorname{End}_G(V)$ identically!

| Verification Group | Rep $V$ | FS Type $\nu$ | Complex Mult $m_\mu$ | Real Block $\mathbb{D}_\lambda, k_\lambda$ | $\dim \operatorname{End}_G$ | $\dim \operatorname{Sym}^2_G$ | $\dim \Lambda^2_G$ |
| :--- | :--- | :-: | :--- | :--- | :-: | :-: | :-: |
| $D_4$ (Phase 1 anchor) | $\mathbb{R}^{64}$ board | all $+1$ | $10,6,6,10,16$ | $\mathbb{R}$ (all 5) | `528` | `288` | `240` |
| $\mathbb{Z}_4$ (complex test) | $\mathbb{R}^2$ ($90^\circ$ rot) | $0$ | $1, 1$ (pair) | $\mathbb{C}$, $k=1$ | `2` | `1` | `1` |
| $\mathbb{Z}_4$ (complex test) | $(\mathbb{R}^2)^{\oplus 3}$ | $0$ | $3, 3$ (pair) | $\mathbb{C}$, $k=3$ | `18` | `9` | `9` |
| $Q_8$ (quaternionic test) | $\mathbb{H}$ (4D irrep) | $-1$ | $2$ | $\mathbb{H}$, $k=1$ | `4` | `1` | `3` |
| $Q_8$ (quaternionic test) | $\mathbb{H}^{\oplus 2}$ (8D) | $-1$ | $4$ | $\mathbb{H}$, $k=2$ | `16` | `6` | `10` |

*(Trap avoided: forgetting $\nu_\mu = -1$ swaps $\operatorname{Sym}^2_G$ and $\Lambda^2_G$ on quaternionic representations — for $Q_8$ on $\mathbb{H}$, $\operatorname{Sym}^2_G$ is `1`, NOT `3`!)*

---

### 3.2 Exact Necessary & Sufficient Equivariance Conditions for Metriplectic Clifford v2

Consider $N$ sites ($i \in \{1,\dots,N\}$), $C$ Clifford channels ($c \in \{1,\dots,C\}$), state $M_{ic} \in \mathrm{Cl}$ (with inner product $\langle \cdot, \cdot \rangle_{\mathrm{Cl}}$ or Euclidean grade norm), and the Phase 1/v2 free energy (with optional site/pair coupling $J_{ij}$ generalizing $W_{\text{loc}}$ and $k_{ij}$):
$$\mathcal{F}(M; h_{\text{ext}}) = -\frac{1}{2\beta}\sum_{i=1}^N \log\sum_{j=1}^N \exp\!\left(\frac{\beta}{\sqrt{d_C}} \langle \tilde{M}_i, \tilde{M}_j \rangle + b_{ij}\right) - \frac{1}{2}\sum_{i,j=1}^N k_{ij}\,\langle M_i, W_{\text{loc}} M_j \rangle - \sum_{i=1}^N \langle h_{\text{ext}, i}, M_i \rangle,$$
where $\tilde{M}_i = W M_i$ (channel mixing $W$), $W_{\text{loc}} = \frac{1}{2}(U_{\text{loc}} + U_{\text{loc}}^T)$, and the v2 metriplectic Cayley step is:
$$H_i = -\nabla_{M_i} \mathcal{F}(M), \qquad \Omega_i = \gamma H_i + 2\alpha_{\mathrm{cl}} [M_i, H_i] = \gamma \mathbf{h}_i + \tilde{\alpha}(\mathbf{m}_i \times \mathbf{h}_i), \qquad \Delta t_{\text{eff}} = \frac{\Delta t}{1 + \tfrac{1}{2}\overline{\|\Omega\|}},$$
$$M_i^{(k+1)} = \frac{(1 + h_k \Omega_i) M_i^{(k)} \widetilde{(1 + h_k \Omega_i)}}{1 + h_k^2 \|\Omega_i\|^2}, \qquad \boxed{\tilde{\alpha} := \alpha_{\mathrm{lean}} = 2\alpha_{\mathrm{avx}} = 4\alpha_{\mathrm{cl}}}.$$
*(Note: since $[M, H] = (0, 2\,\mathbf{m}\times\mathbf{h})$, the factor of $2$ in $2\alpha_{\mathrm{cl}}[M,H] = 4\alpha_{\mathrm{cl}}(\mathbf{m}\times\mathbf{h})$ reconciles Phase 1 `models.py` ($\alpha_{\mathrm{cl}}$), `math_compiler_v2.md` ($\alpha_{\mathrm{avx}} = 2\alpha_{\mathrm{cl}}$), and `CliffordMetriplectic.lean` ($\alpha_{\mathrm{lean}} = 4\alpha_{\mathrm{cl}}$) identically! Where $h_k = \frac{1}{2} \Delta t_{\text{eff}}$, or generalized to v2's adaptive $\tilde{\alpha}_k, h_k$ and 2nd-order Cayley–Boris / multi-scale spectral coupling — see `math_dynamics_v2.md`.)*

Let $G$ act orthogonally on state tensors via $(g \cdot M)_{i, c} = \sum_{c'} \rho_{\text{ch}}(g)_{c c'}\; \bigl(\rho_{\text{alg}}(g) M_{\pi_g^{-1}(i), c'}\bigr)$, where $\pi_g \in S_N$ is a site permutation, $\rho_{\text{ch}}(g) \in O(C)$ is a channel symmetry, and $\rho_{\text{alg}}(g)$ belongs to $G_{\text{int}} \in \{SO(3)/SU(2),\; O(2),\; \mathrm{Pin}(3)\}$ acting on Clifford blades.

#### Theorem (Exact Equivariance & Zero-Redundancy Conditions)
Assume non-degenerate input states spanning $V$ and symmetric non-causal attention ($b_{ij}=b_{ji}$, $k_{ij}=k_{ji}$). Then $\mathcal{F}(g\cdot M; g\cdot h_{\text{ext}}) = \mathcal{F}(M; h_{\text{ext}})$ **and** the discrete Cayley step strictly commutes, $\Phi(g\cdot M; g\cdot h_{\text{ext}}) = g\cdot \Phi(M; h_{\text{ext}})$, for all $g \in G$ **if and only if** (up to left orthogonal gauge $W \mapsto Q W$ on $W$):

1. **Global Channel-Algebra Coupling $W$:**  
   - **Decoupled $G_{\text{int}} = SU(2)/SO(3)$ on pure bivectors $\mathbb{R}^3$:** Because $\mathbb{R}^3$ is an irreducible spin-1 rep ($\nu=+1$), Schur's lemma forces $W_{\text{full}} = W_{\text{ch}} \otimes I_3$ with **$W_{\text{ch}} \in \operatorname{End}_{G_{\text{ch}}}(\mathbb{R}^C)$** (zero cross-axis parameters!). More generally, $W^T W \in \operatorname{Sym}^2_{G_{\text{ch}}}(\mathbb{R}^C)$ is necessary & sufficient for $\mathcal{F}_{\text{att}}$ invariance (fixing the left orthogonal gauge $Q \in O(C)$ yields $W \in \operatorname{End}_{G_{\text{ch}}}(\mathbb{R}^C)$ with zero redundant gauge parameters).
   - **Uniaxial $G_{\text{int}} = O(2)$ (around $\hat{z}$):** $\mathbb{R}^3 = \mathbb{R}_{xy} \oplus \mathbb{R}_z$ splits into two irreps, so Schur forces $W_{\text{full}} = W_\perp \otimes I_2 \oplus W_\parallel \otimes I_1$ (with $W_\perp, W_\parallel \in \operatorname{End}_{G_{\text{ch}}}(\mathbb{R}^C)$).
   - **Full $\mathrm{Cl}_{3,0}$ under $\mathrm{Spin}(3) / \mathrm{Pin}(3)$:** Grades $0, 1, 2, 3$ are distinct $\mathrm{Pin}(3)$ irreps ($A_g, V_p, V_a, P_g$); **parity conservation forbids polar–axial ($1\leftrightarrow 2$) and scalar–pseudoscalar ($0\leftrightarrow 3$) linear mixing in $W$!** Thus:
     $$W_{\text{full}} = W^{(0)} \oplus (W^{(1)} \otimes I_3) \oplus (W^{(2)} \otimes I_3) \oplus W^{(3)},$$
     whereas under proper $SO(3)$ (without inversion $P$), $0\leftrightarrow 3$ and $1\leftrightarrow 2$ mixing blocks become legal!
2. **Local Coupling $U_{\text{loc}}$ & Kernel $k_{ij}$:**  
   Only the symmetric part $W_{\text{loc}} = \frac{1}{2}(U_{\text{loc}} + U_{\text{loc}}^T)$ enters $\mathcal{F}_{\text{loc}}$ when $k_{ij} = k_{ji}$ (the skew part $\frac{1}{2}(U_{\text{loc}} - U_{\text{loc}}^T)$ drops out identically — **parameterize $W_{\text{loc}} \in \operatorname{Sym}^2_{G_{\text{ch}}}(\mathbb{R}^C)$ directly to eliminate all skew redundancy!**).  
   - Decoupled case: $k_{\pi_g(i)\pi_g(j)} = k_{ij} = k_{ji} \ge 0$ (one scalar per **unordered** pair orbit of $G_{\text{space}}$!).
   - **Intertwined (spin-orbit / Kitaev) diagonal group $G_{\text{diag}}$:** Replace $k_{ij} W_{\text{loc}}$ by a pair-indexed tensor $J_{ij}$ satisfying **$J_{\pi_g(i)\pi_g(j)} = \rho(g)\, J_{ij}\, \rho(g)^T$** and $J_{ji} = J_{ij}^T$ (subsumes Kitaev bond-directional $S_i^{\gamma_{ij}} S_j^{\gamma_{ij}}$!).
3. **Attention Bias $b_{ij}$:**  
   $b_{\pi_g(i)\pi_g(j)} = b_{ij}$ and (non-causal) $b_{ij} = b_{ji}$: exactly **one free scalar per unordered node-pair orbit** of $G_{\text{space}}$ (for causal models, one scalar per directed pair orbit with $j \le i$). *(If $b_{ij}$ is generated by a relative-position MLP as in Phase 1 `models.py`, its input features must be $G_{\text{space}}$-invariant!)*
4. **External Field $h_{\text{ext}}$ & Scalar Rates:**  
   $h_{\text{ext}}$ transforms covariantly: $h_{\text{ext}, \pi_g(i)} = \rho(g) h_{\text{ext}, i}$ (in particular, a spatially uniform static field satisfies $h_{\text{ext}} = 0$ for $SO(3)$, or $h_{\text{ext}} = h_z B_3$ for $SO(2)_z$). Global scalars $\beta > 0, \alpha > 0, \gamma \in \mathbb{R}, \Delta t > 0$ are $G$-invariant (and $\beta, \alpha, \gamma, \Delta t$ may depend only on $G$-invariant norms/energies!).

**Proof of Commutation $\Phi(g\cdot M) = g\cdot \Phi(M)$:**
1. *Invariance of $\mathcal{F}$:* Immediate by substituting conditions 1–4 and using orthogonality $\langle \rho(g) u, \rho(g) v \rangle = \langle u, v \rangle$ plus relabeling $\sum_i \to \sum_{\pi_g(i)}$.
2. *Gradient / Effective-Field Equivariance:* By chain rule, for any orthogonal $g$, $\nabla_{gM} \mathcal{F}(gM) = g\,\nabla_M \mathcal{F}(M)$, hence $H_{\text{eff}}(g\cdot M) = g\cdot H_{\text{eff}}(M)$.
3. *Commutator & $\Omega$ Equivariance:* For $R_u \in \mathrm{Spin}(3)$, $R_u [A, B]\tilde{R}_u = [R_u A\tilde{R}_u, R_u B\tilde{R}_u]$. For improper reflection $n \in \mathrm{Pin}(3)$ acting on **pure axial bivectors** ($\hat{A}=+A, \hat{B}=+B$): $\rho_n([A,B]) = n(AB-BA)n = (nAn)(nBn) - (nBn)(nAn) = [\rho_n(A), \rho_n(B)]$. Thus $\Omega(g\cdot M) = g\cdot \Omega(M)$! *(Note: for polar vectors in $\mathrm{Cl}_{3,0}$, the generator $\Omega$ remains a grade-2 bivector, which is axial, so $R_u \in \mathrm{Spin}(3)$ conjugates both polar and axial identically while $\rho_n$ preserves the pure-bivector generator $\Omega$!)*
4. *Time-Reversal $\mathcal{T}$ Audit:* Under $\mathcal{T}: M \mapsto -M, H_{\text{eff}} \mapsto -H_{\text{eff}}$: the gyro term $[H, M] \mapsto +[H, M]$ is **$\mathcal{T}$-even** (conservative, reversible), while the Gilbert term $[[M, H], M] \mapsto -[[M, H], M]$ is **$\mathcal{T}$-odd** (entropy-producing, irreversible for $\alpha > 0$)!
5. *Step-Size Invariance & Cayley Commutation:* $\overline{\|\Omega(g\cdot M)\|} = \frac{1}{NC}\sum_{i,c} \|\rho(g)\Omega_{\pi_g^{-1}(i),c}\| = \overline{\|\Omega(M)\|}$, so $h_k$ is strictly $G$-invariant. Finally, for any $u \in \mathrm{Spin}(3)$:
   $$(1 + h\rho_u(\Omega))\,\rho_u(M)\,\widetilde{(1+h\rho_u(\Omega))} = u(1+h\Omega)\tilde{u}\; u M \tilde{u}\; u\widetilde{(1+h\Omega)}\tilde{u} = \rho_u\!\bigl((1+h\Omega)M\widetilde{(1+h\Omega)}\bigr),$$
   and $1 + h^2\|\rho_u(\Omega)\|^2 = 1 + h^2\|\Omega\|^2$. For improper $\rho_n$ on pure bivector $M$ and bivector $\Omega$: $(1+h n\Omega n)(n M n)(1 - h n\Omega n) = n\bigl((1+h\Omega)M(1-h\Omega)\bigr)n = \rho_n(\cdot)$. $\blacksquare$

*(Converse / Necessity: if condition 1–4 fails on any active orbit or irrep block, choosing a test state $M$ supported on that orbit/irrep produces $\mathcal{F}(g\cdot M) \neq \mathcal{F}(M)$ or $H_{\text{eff}}(g\cdot M) \neq g\cdot H_{\text{eff}}(M)$ immediately.)*

---

### 3.3 Multi-Scale Spectral / Graph Schur-Equivariant Blocks Across Uncapped Capacity Tiers

To harness full capacity (`4 KB – 2 MB`) without wasting a single symmetry-redundant weight:

1. **Abelian / Torus Spectral Block ($\mathbb{Z}_{\ell_1} \times \cdots \times \mathbb{Z}_{\ell_d}$):**  
   By the discrete Fourier transform $\mathcal{F}_d$, $\operatorname{End}_{\mathbb{T}_d}(\mathbb{R}^{N \times C}) \cong \bigoplus_{\mathbf{k}} M_C(\mathbb{C})$ (with Hermitian/reality constraint $W_{-\mathbf{k}} = \overline{W_{\mathbf{k}}}$). Adding a point group $P$ ($D_4, C_{6v}, \mathbb{Z}_2$) ties $W_{p\mathbf{k}} = \rho(p) W_{\mathbf{k}} \rho(p)^T$ across each star orbit of $\mathbf{k}$!
2. **Non-Abelian Finite-Group Real-Irrep Block ($G_{\text{space}}$):**  
   Transform spatial indices $X \mapsto \widehat{X} = U_G X$ into the real isotypic basis $V = \bigoplus_\lambda k_\lambda V_\lambda$; apply **independent dense blocks $W^{(\lambda)} \in M_{k_\lambda C}(\mathbb{D}_\lambda)$** (or Hermitian $M^{\text{sym}}$ for $W_{\text{loc}}$), eliminating cross-irrep couplings identically!
3. **Graph / Hypergraph Spectral Chebyshev Block (Arbitrary Sparse Automorphisms $\mathrm{Aut}(\mathcal{G})$):**  
   For any normalized graph/Tanner-graph Laplacian $L_{\mathcal{G}}$, polynomial filters $\sum_{t=0}^T T_t(\tilde{L}_{\mathcal{G}}) \otimes W_t$ commute automatically with **every** graph automorphism $g \in \mathrm{Aut}(\mathcal{G})$ ($P_g L_{\mathcal{G}} P_g^T = L_{\mathcal{G}}$), with parameter count independent of graph size $N$!
4. **Principal-Axis / Schur-Irrep X-Ray Distillation Contract:**  
   Train at Tier-1 (`4–64 KB`) or Tier-2 (`64 KB–2 MB`), then apply per-irrep SVD/Schur rotation $W^{(\lambda)} = U_\lambda \Sigma_\lambda V_\lambda^T$ (preserving exact functional output to `< 1e-5`, zero `LayerNorm`) to extract both (a) optimal Tier-0/1 bare-metal kernels and (b) closed-form dominant modes/laws.

| Capacity Tier | Parameter Count (`fp32`) | Memory Footprint | Resident Hardware | Typical Schur Block Configuration |
| :--- | :---: | :---: | :--- | :--- |
| **Tier-0** | `64 – 256` | `256 B – 1 KB` | Registers (`.rodata`) | Distilled rank-1–4 irrep laws / closed-form closure |
| **Tier-1** | `1K – 16K` | `4 KB – 64 KB` | L1 / CUDA smem | Full `End_G` / spectral star blocks, $C = 8\text{–}32$, $T = 4\text{–}8$ |
| **Tier-2** | `16K – 512K` | `64 KB – 2 MB` | L2 / warp-specialized `sm_90` | Multi-scale spectral + hypergraph + `Cl(3,0)`/`Cl(4,1)`, $C = 32\text{–}128$ |

---

## 4. Modular Domain Specialization Slots (Ready to Snap In)

### 4.1 `[ARCHIVED / NON-SELECTED]` Slot A — QEC: Rotated Surface Codes & IBM Bivariate Bicycle qLDPC

#### A. IBM Bivariate Bicycle (BB) Codes over $R_{\ell, m} = \mathbb{F}_2[x, y]/(x^\ell - 1, y^m - 1)$
Define $A(x,y) = x^{a_1} + y^{a_2} + y^{a_3}$, $B(x,y) = y^{b_1} + x^{b_2} + x^{b_3}$ (each weight 3), and $N = \ell m$ checks per sector, $n = 2N$ data qubits ($L, R$ blocks):
$$H_X = \begin{bmatrix} A & B \end{bmatrix} \in \mathbb{F}_2^{N \times 2N}, \qquad H_Z = \begin{bmatrix} B^T & A^T \end{bmatrix} \in \mathbb{F}_2^{N \times 2N},$$
where $(x^a y^b)^T = x^{-a} y^{-b}$. **CSS Orthogonality:** $H_X H_Z^T = A B + B A = 0 \pmod 2$ identically because $R_{\ell,m}$ is commutative of characteristic 2!

- **Tanner Graph Automorphism Group $G_{\text{BB}} = (\mathbb{Z}_\ell \times \mathbb{Z}_m) \rtimes \mathbb{Z}_2$ (order $2\ell m$):**
  - Translations $(t_x, t_y) \in \mathbb{Z}_\ell \times \mathbb{Z}_m$: shift every $(L, R, X, Z)$ index by $(+t_x, +t_y) \pmod{(\ell, m)}$.
  - **Transpose / $X\leftrightarrow Z$ Swap Involution $\tau$:** $L(a,b) \leftrightarrow R(-a,-b)$ and $X(a,b) \leftrightarrow Z(-a,-b)$.  
    *Proof:* $(H_X)_{r, cL} = A_{r,c} = 1 \iff c-r \in \operatorname{supp}(A) \iff (-r)-(-c) \in \operatorname{supp}(A) \iff A^T_{-r,-c} = 1 \iff (H_Z)_{-r, -cR} = 1$ (and identically for $B, B^T$). $\blacksquare$
- **Irrep Decomposition of $G_{\text{BB}}$:** With $n_{\text{inv}} = \#\{(a,b) : 2a\equiv 0\pmod\ell,\; 2b\equiv 0\pmod m\}$ ($=4$ for even $\ell, m$), $G_{\text{BB}}$ has $2 n_{\text{inv}} = 8$ real 1D irreps and $(\ell m - n_{\text{inv}})/2$ real 2D irreps (all $\nu = +1$!). Thus $V_q \cong \mathbb{R}[G_{\text{BB}}]$ (dim $2N$) and $V_{\text{node}} \cong \mathbb{R}[G_{\text{BB}}]^{\oplus 2}$ (dim $4N$), giving exact **closed-form Schur dimensions**:
  $$\dim\operatorname{End}_{G_{\text{BB}}}(V_q) = 2\ell m, \quad \dim\operatorname{Sym}^2_{G_{\text{BB}}}(V_q) = \ell m + \tfrac{\ell m + n_{\text{inv}}}{2}, \quad \dim\operatorname{End}_{G_{\text{BB}}}(V_{\text{node}}) = 8\ell m, \quad \dim\operatorname{Sym}^2_{G_{\text{BB}}}(V_{\text{node}}) = 5\ell m + n_{\text{inv}}.$$

#### Exact Machine-Verified BB & Surface Code Table

| Code | $(\ell, m)$ | $A,\; B$ | $\operatorname{rk}(H_X)=\operatorname{rk}(H_Z)$ | CSS | $|G_{\text{BB}}|$ | 1D / 2D Irreps | Directed Edges $\to$ **Orbits** | $\operatorname{End}_G(V_{\text{node}})$ vs $(4N)^2$ | $\operatorname{Sym}^2_G(V_{\text{node}})$ | $\operatorname{End}_G(V_q)$ vs $(2N)^2$ |
| :--- | :---: | :--- | :-: | :-: | :-: | :-: | :---: | :---: | :-: | :---: |
| **`[[72,12,6]]`** | $(6, 6)$ | $x^3+y+y^2,\; y^3+x+x^2$ | `30` (`k=12`) | **0** | `72` | `8 / 16` | `432 → 6` (`72×`) | `288` vs `20,736` (`72×`) | `184` | `72` vs `5,184` |
| **`[[144,12,12]]`** | $(12, 6)$ | $x^3+y+y^2,\; y^3+x+x^2$ | `66` (`k=12`) | **0** | `144` | `8 / 34` | `864 → 6` (`144×`) | `576` vs `82,944` (`144×`) | `364` | `144` vs `20,736` |
| **`[[288,12,18]]`** | $(12, 12)$ | $x^3+y^2+y^7,\; y^3+x+x^2$ | `138` (`k=12`) | **0** | `288` | `8 / 70` | `1,728 → 6` (`288×`) | `1,152` vs `331,776` (`288×`) | `724` | `288` vs `82,944` |
| Rotated `[[d^2,1,d]]` | $d=3,5,7$ | Planar checkerboard | $(d^2-1)/2$ | **0** | $D_2$ ($C_4$ swaps $X\leftrightarrow Z$) | — | Bulk weight-4, bdy weight-2 | Scales as $O(d^2)$ | — | — |

*(Remarkable property: for **every** IBM BB code of arbitrary blocklength $n$, $\tau$ merges the $3+3=6$ $X$-check and $3+3=6$ $Z$-check monomials into exactly **`6` size-independent edge orbits** — e.g., $6 \times C^2$ equivariant MPNN weights work zero-shot across `[[72]] → [[144]] → [[288]]`! Note also: for `[[d^2,1,d]]` rotated surface codes, $90^\circ$ rotation swaps $X\leftrightarrow Z$ checks while $180^\circ$ preserves $X$ and $Z$, verified for $d=3,5,7$ with `|X|=|Z|=4, 12, 24`.)*

---

### 4.2 `[SELECTED — PHASE 2 LOCKED]` Slot B — 3D Incompressible Resistive & Strongly Helical MHD Online LES SGS Closure

> **Target Architecture:** Triple-/Quad-Kernel Certified, $\mathrm{Pin}(3)/\mathrm{Spin}(3)$-Equivariant, Galilean- & Buckingham-$\Pi$ $\Delta$-Invariant, Zero-LayerNorm Metriplectic $\mathrm{Cl}_{3,0}$ SGS Closure with explicit SGS reservoir $e_{\mathrm{sgs}} = \frac{1}{2}r^2 \ge 0$ (`E_tot = E_res + E_sgs`). Primary deployed capacity: **`64–256 KB`**; Principal-Axis X-Ray Pareto ladder: **`512 B → 4 KB → 32 KB → 64 KB → 128 KB → 256 KB`**. *(Note: direct tokamak coil control and `< 1 µs` full `64³` latency [HBM3 floor `3.8 µs`] are explicitly out of scope; global Jacobi holds strictly on the Lie–Poisson gyro cell, not arbitrary neural $L_\theta$.)*

#### A. Sign-Verified $\mathrm{Cl}_{3,0}$ MHD Contraction Table (Hamilton Dual Basis vs. `ideation_proposal.md`)

In the locked Hamilton dual bivector basis $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12})$ with $I = e_{123}$ ($I^2 = -1$, $B_k = -I e_k$, $I B_k = +e_k$), represent **resolved magnetic field** as $\bar{B} := \sum_{k=1}^3 \bar{b}_k B_k = -I\bar{\mathbf{b}}$ and **resolved vorticity** as $\bar{\Omega} := -\nabla\wedge\bar{\mathbf{u}} = \sum_{k=1}^3 \bar{\omega}_k B_k = -I\bar{\boldsymbol{\omega}}$ so that the bivector components match $(\bar{b}_x, \bar{b}_y, \bar{b}_z)$ and $(\bar{\omega}_x, \bar{\omega}_y, \bar{\omega}_z)$ **with zero sign flip** relative to Phase 1 `Cl30Even`!

> [!WARNING]
> **Two Critical Contraction Traps Caught & Resolved (Python-Verified `< 5e-16`):**
> 1. **Dorst Left-Contraction Order Trap:** Under standard Dorst left-contraction $A \rfloor C := \sum \langle A_r C_s \rangle_{s-r}$ (zero if $r > s$), **$B \rfloor \mathbf{j} \equiv 0$** because $\operatorname{grade}(B) = 2 > \operatorname{grade}(\mathbf{j}) = 1$! Write **$\mathbf{j} \rfloor B$** (left contraction), **$B \lfloor \mathbf{j}$** (right contraction), or **$B \cdot_H \mathbf{j}$** (Hestenes inner product $\langle B\mathbf{j}\rangle_1 = B \lfloor \mathbf{j} = -\mathbf{j} \rfloor B$).
> 2. **Sign Map to `ideation_proposal.md` ($B_+ := +I\mathbf{b} = -B$) & Energy Norm Trap:** Because $B_k = -I e_k$ is opposite in sign to $e_{jk} = +I e_k$, every $B$-linear formula flips sign cleanly as shown below. Furthermore, **$B^2 = -|\mathbf{b}|^2$** (negative!); total energy MUST use reversion: $\frac{1}{2}\langle \mathbf{u}\tilde{\mathbf{u}} + B\tilde{B}\rangle_0 = \frac{1}{2}(|\mathbf{u}|^2 + |\mathbf{b}|^2)$.

| MHD Quantity (Vector Form) | Locked Dual Basis $B = -I\mathbf{b},\;\Omega = -\nabla\wedge\mathbf{u}$ | `ideation_proposal` Map $B_+ = +I\mathbf{b} = -B$ | Grade | Parity ($P$) | Verified Max Err |
| :--- | :--- | :--- | :-: | :-: | :---: |
| **Gauss's law** $\nabla\cdot\bar{\mathbf{b}} = 0$ | $\nabla \wedge \bar{B} = -(\nabla\cdot\bar{\mathbf{b}})I = 0$ | $\nabla \wedge \bar{B}_+ = +(\nabla\cdot\bar{\mathbf{b}})I = 0$ | $3$ | $-1$ | `0.0e+00` |
| **Current density** $\bar{\mathbf{j}} = \nabla\times\bar{\mathbf{b}}$ | $\bar{\mathbf{j}} = +\nabla \rfloor \bar{B} = -\bar{B} \lfloor \nabla$ | $\bar{\mathbf{j}} = -\nabla \rfloor \bar{B}_+ = +\bar{B}_+ \lfloor \nabla$ | $1$ | $-1$ | `0.0e+00` |
| **Lorentz force** $\bar{\mathbf{f}}_L = \bar{\mathbf{j}}\times\bar{\mathbf{b}}$ | $\bar{\mathbf{f}}_L = +\bar{\mathbf{j}} \rfloor \bar{B} = -\bar{B} \lfloor \bar{\mathbf{j}} = -\bar{B}\cdot_H \bar{\mathbf{j}}$ | $\bar{\mathbf{f}}_L = +\bar{B}_+ \cdot_H \bar{\mathbf{j}} = -\bar{\mathbf{j}}\rfloor \bar{B}_+$ | $1$ | $-1$ | `0.0e+00` |
| **Ideal EMF** $\bar{\mathbf{u}}\times\bar{\mathbf{b}}$ | $+\bar{\mathbf{u}} \rfloor \bar{B} = -\bar{B} \lfloor \bar{\mathbf{u}} = -\bar{B}\cdot_H \bar{\mathbf{u}}$ | $+\bar{B}_+ \cdot_H \bar{\mathbf{u}} = -\bar{\mathbf{u}}\rfloor \bar{B}_+$ | $1$ | $-1$ | `0.0e+00` |
| **Lamb vector** $\bar{\mathbf{l}} = \bar{\boldsymbol{\omega}}\times\bar{\mathbf{u}}$ | $\bar{\mathbf{l}} = +\bar{\Omega} \lfloor \bar{\mathbf{u}} = -\bar{\mathbf{u}} \rfloor \bar{\Omega}$ | $\bar{\mathbf{l}} = +\bar{\mathbf{u}}\rfloor(\nabla\wedge\bar{\mathbf{u}})$ *(negate $\bar{\Omega}$)* | $1$ | $-1$ | `0.0e+00` |
| **Induction eq.** $\partial_t\bar{\mathbf{b}} = \nabla\times(\bar{\mathbf{u}}\times\bar{\mathbf{b}}+\eta\nabla^2\bar{\mathbf{b}})$ | $\partial_t\bar{B} = -\nabla\wedge\bigl(\bar{\mathbf{u}}\rfloor\bar{B} - \eta\,\nabla\rfloor\bar{B}\bigr)$ | $\partial_t\bar{B}_+ = +\nabla\wedge\bigl(\bar{B}_+\cdot_H\bar{\mathbf{u}} + \eta\,\nabla\rfloor\bar{B}_+\bigr)$ | $2$ | $+1$ | `2.2e-16` |
| **Vector Laplacian** ($\nabla\cdot\bar{\mathbf{u}}=0$) | $\nabla^2\bar{\mathbf{u}} = \nabla\rfloor(\nabla\wedge\bar{\mathbf{u}}) = -\nabla\rfloor\bar{\Omega}$ | same (`∇·u=0` gives `∇⌋(∇∧u)=∇²u`) | $1$ | $-1$ | `4.4e-16` |
| **Cross helicity** $\bar{\mathbf{u}}\cdot\bar{\mathbf{b}}$ | $-\bar{\mathbf{u}} \wedge \bar{B} = +(\bar{\mathbf{u}}\cdot\bar{\mathbf{b}})I$ | $+\bar{\mathbf{u}} \wedge \bar{B}_+ = +(\bar{\mathbf{u}}\cdot\bar{\mathbf{b}})I$ | $3$ | $-1$ | `5.6e-17` |
| **Kinetic helicity** $\bar{\mathbf{u}}\cdot\bar{\boldsymbol{\omega}}$ | $-\bar{\mathbf{u}} \wedge \bar{\Omega} = +(\bar{\mathbf{u}}\cdot\bar{\boldsymbol{\omega}})I$ | $+\bar{\mathbf{u}} \wedge (\nabla\wedge\bar{\mathbf{u}}) = +(\bar{\mathbf{u}}\cdot\bar{\boldsymbol{\omega}})I$ | $3$ | $-1$ | `0.0e+00` |
| **Current helicity** $\bar{\mathbf{j}}\cdot\bar{\mathbf{b}}$ | $-\bar{\mathbf{j}} \wedge \bar{B} = +(\bar{\mathbf{j}}\cdot\bar{\mathbf{b}})I$ | $+\bar{\mathbf{j}} \wedge \bar{B}_+ = +(\bar{\mathbf{j}}\cdot\bar{\mathbf{b}})I$ | $3$ | $-1$ | `0.0e+00` |
| **Magnetic helicity** $\bar{\mathbf{A}}\cdot\bar{\mathbf{b}}$ | $-\bar{\mathbf{A}} \wedge \bar{B} = +(\bar{\mathbf{A}}\cdot\bar{\mathbf{b}})I$ | $+\bar{\mathbf{A}} \wedge \bar{B}_+ = +(\bar{\mathbf{A}}\cdot\bar{\mathbf{b}})I$ | $3$ | $-1$ | exact |
| **Quadratic energy** $\frac{1}{2}(|\bar{\mathbf{u}}|^2+|\bar{\mathbf{b}}|^2)$ | $\frac{1}{2}\langle \bar{\mathbf{u}}\tilde{\bar{\mathbf{u}}} + \bar{B}\tilde{\bar{B}}\rangle_0$ *(NOT $\bar{B}^2$!)* | $\frac{1}{2}\langle \bar{\mathbf{u}}\tilde{\bar{\mathbf{u}}} + \bar{B}_+\tilde{\bar{B}}_+\rangle_0$ | $0$ | $+1$ | `0.0e+00` |

*(Also verified full geometric-product split: $\nabla \bar{B} = (\nabla \rfloor \bar{B}) + (\nabla \wedge \bar{B}) = \bar{\mathbf{j}} - (\nabla\cdot\bar{\mathbf{b}})I$ to `0.0e+00`. Note: when computing $(\nabla \rfloor \bar{B})$ in Fourier space $\nabla \mapsto i\mathbf{k}$, apply $i^2 = -1$ for second-derivative terms!)*

#### B. Exact Galilean-Invariant, $\mathrm{Pin}(3)$-Equivariant & Buckingham-$\Pi$ `19/8/4/4` Germano–Leonard Feature Lift (`#257`, `#264`, `R1-B01`/`B11`/`J08`/`N05`/`N06`)

1. **Two Distinct Filter Scales (No `1.60×` Ambiguity — `R1-B11`):**
   - **Lattice spacing `h_grid := 2π/N`** (`0.1963` on `32³`, `0.0982` on `64³`): used for discrete central-FD `D_a`, `curl_h`, local scale $h_{\mathrm{grid}}\omega_\Delta$, and the separable binomial test filter $\mathcal{G} = (\frac{1}{4},\frac{1}{2},\frac{1}{4})^{\otimes 3}$ (`w_δ ∈ ℤ[1/2] ⊂ ℚ_{>0}`, $\sum w_\delta = 1$, transfer function $\hat{G}(\mathbf{k}) = \prod_{d=1}^3 \cos^2(k_d h_{\mathrm{grid}}/2)$, vanishing identically at Nyquist!).
   - **Sharp-spectral DNS→LES filter scale `Δ_cut := π/k_c`** (`k_c = 10` on `32³` $\Rightarrow 0.3142$; `k_c = 21` on `64³` $\Rightarrow 0.1496$): defines the explicit `2/3`-dealiased sharp-spectral LES cutoff (locked identically across DNS filtering, `(S1)`, `(S4)` `P_{2/3}P_spec`, and all baselines `B0–B7`) and normalized wavenumber $\xi := |\mathbf{k}|/k_c \in [0, 1]$.
   - **Exact Binomial Test-Filter Width Correction (`R1-B11`):** $\mathcal{G}$ has 1D variance $\sigma_{\mathcal{G}}^2 = \frac{1}{2} h_{\mathrm{grid}}^2$ (Gaussian width $\sqrt{12}\,\sigma_{\mathcal{G}} = \sqrt{6}\,h_{\mathrm{grid}}$ top-hat equivalent; exact Clark leading coefficient $\frac{1}{2} h_{\mathrm{grid}}^2$). **Do NOT write `Δ̂/Δ_cut = √2`** — the variance ratio $\sqrt{2}$ holds *strictly* for $\mathcal{G}\circ\mathcal{G}$ relative to $\mathcal{G}$, **not** relative to sharp cutoff $k_c$ or top-hat width $h_{\mathrm{grid}}$ (where variance adds as $\frac{1}{12}+\frac{1}{2}=\frac{7}{12}\Rightarrow\sqrt{7}$)! $\mathcal{G}$ is simply a fixed dimensionless grid-index local test filter identical on `32³` and `64³`.

2. **Exact 1-Voxel SMEM Germano–Leonard Scale-Similarity Tensors (`0` Extra FFTs, `0` Extra HBM, `RatQ`-Safe):**
   $$\mathbf{L}^u_{\mathrm{Germ}} := \operatorname{dev}\!\Big(\mathcal{G}(\bar{\mathbf{u}}\otimes\bar{\mathbf{u}} - \bar{\mathbf{b}}\otimes\bar{\mathbf{b}}) - (\mathcal{G}\bar{\mathbf{u}}\otimes\mathcal{G}\bar{\mathbf{u}} - \mathcal{G}\bar{\mathbf{b}}\otimes\mathcal{G}\bar{\mathbf{b}})\Big) \qquad (\text{sym. traceless, parity }+1),$$
   $$\boldsymbol{\mathcal{L}}^{\mathcal{E}}_{\mathrm{Germ}} := \mathcal{G}(\bar{\mathbf{u}}\rfloor\bar{B}) - (\mathcal{G}\bar{\mathbf{u}})\rfloor(\mathcal{G}\bar{B}) = \mathcal{G}(\bar{\mathbf{u}}\times\bar{\mathbf{b}}) - (\mathcal{G}\bar{\mathbf{u}})\times(\mathcal{G}\bar{\mathbf{b}}) \qquad (\text{grade-1 polar, parity }-1),$$
   $$q_{\mathrm{Germ}}^2 := \mathcal{G}(|\bar{\mathbf{u}}|^2 + |\bar{\mathbf{b}}|^2) - |\mathcal{G}\bar{\mathbf{u}}|^2 - |\mathcal{G}\bar{\mathbf{b}}|^2 = \sum_{\boldsymbol{\delta}} w_{\boldsymbol{\delta}}\big(|\bar{\mathbf{u}}_{\boldsymbol{\delta}} - \mathcal{G}\bar{\mathbf{u}}|^2 + |\bar{\mathbf{b}}_{\boldsymbol{\delta}} - \mathcal{G}\bar{\mathbf{b}}|^2\big) \ge 0.$$
   - **Verified exact properties (`500` trials incl. pure Nyquist checkerboard & tight cases):**
     - Exact Galilean **and** uniform guide-field $\mathbf{B}_0$-shift invariance (`shift_err = 1.96e-13` on $O(10)$ shifts; note **raw $\bar{\mathbf{b}}$** intentionally carries Alfvén waves, whereas $\mathbf{L}^u_{\mathrm{Germ}}, \boldsymbol{\mathcal{L}}^{\mathcal{E}}_{\mathrm{Germ}}, q_{\mathrm{Germ}}^2$, and gradients $(\bar{\mathbf{S}}_h, \bar{\boldsymbol{\omega}}_h, \bar{\mathbf{j}}_h)$ are strictly $\mathbf{B}_0$-shift invariant!). Enforce **zero mean magnetic field $\langle\bar{\mathbf{b}}\rangle_{\mathbb{T}^3} = \mathbf{0}$** on $\mathbb{T}^3$ so Coulomb helicity $\hat{h}_m$ is gauge-invariant (`R1-J08`).
     - Universal Nyquist-safe Cauchy–Schwarz bounds (verified): **`‖L^u_Germ‖_F / q_Germ² ≤ 1.0`** (tight empirical max **`0.7071`**) and **`‖L^E_Germ‖_2 / q_Germ² ≤ 0.5`** (tight empirical max **`0.5000`**)!

3. **Nyquist-Safe Local Scales & Bounded Sub-Grid Numbers (Strict `[0, 1)` — Zero OOD Extrapolation):**
   In Alfvén units ($[\bar{\mathbf{b}}] = [\bar{\mathbf{u}}]$), with zero-mean fluctuation $\bar{\mathbf{u}}' := \bar{\mathbf{u}} - \langle\bar{\mathbf{u}}\rangle_{\mathbb{T}^3}$ and **exact spectral** Coulomb vector potential $\hat{\bar{\mathbf{A}}}_{\mathbf{k}} := \frac{i\mathbf{k}\times\hat{\bar{\mathbf{b}}}_{\mathbf{k}}}{\|\mathbf{k}\|^2}$ strictly on the `2/3`-dealiased ball $0 < \|\mathbf{k}\| < N/3$ ($\hat{\bar{\mathbf{A}}}_{\mathbf{0}} = \mathbf{0}$; **zero** Nyquist `sin(π)` blow-up! Any fallback `i k_tilde` helper MUST explicitly zero integer indices `(k_a == 0) || (abs(k_a) == N/2)` and guard `kt2 > 1e-6` `fp32` / `1e-12` `fp64` per `R1-B03`!):
   $$\omega_\Delta(\mathbf{x}) := \sqrt{2\|\bar{\mathbf{S}}_h\|_F^2 + \|\bar{\boldsymbol{\omega}}_h\|^2 + \|\bar{\mathbf{j}}_h\|^2 + \frac{q_{\mathrm{Germ}}^2(\mathbf{x})}{h_{\mathrm{grid}}^2} + \epsilon_\Delta^2}, \qquad U_\Delta(\mathbf{x}) := \sqrt{e_{\mathrm{sgs}}(\mathbf{x}) + h_{\mathrm{grid}}^2\,\omega_\Delta(\mathbf{x})^2},$$
   $$\tilde{\mathbf{L}}^u_{\mathrm{Germ}} := \frac{\mathbf{L}^u_{\mathrm{Germ}}}{h_{\mathrm{grid}}^2\omega_\Delta^2}, \qquad \tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}} := \frac{\boldsymbol{\mathcal{L}}^{\mathcal{E}}_{\mathrm{Germ}}}{h_{\mathrm{grid}}^2\omega_\Delta^2}, \qquad \tilde{q}_{\mathrm{Germ}}^2 := \frac{q_{\mathrm{Germ}}^2}{h_{\mathrm{grid}}^2\omega_\Delta^2} \in [0, 1),$$
   $$\Pi_{Re} = \frac{\Delta_{\mathrm{cut}}^2\omega_\Delta}{\nu + \epsilon_\nu}, \quad s_{Re} := \frac{\Pi_{Re}}{1+\Pi_{Re}} \in [0,1), \qquad \Pi_{Rm} = \frac{\Delta_{\mathrm{cut}}^2\omega_\Delta}{\eta + \epsilon_\eta}, \quad s_{Rm} := \frac{\Pi_{Rm}}{1+\Pi_{Rm}} \in [0,1), \qquad s_{\mathrm{Pm}} := \frac{\mathrm{Pm}}{1+\mathrm{Pm}} \in (0,1).$$

| Grade / Tensor Type | Count | Exact Dimensionless Feature Channels (`19 / 8 / 4 / 4` + `4+1` — Zero Raw-$\mathbf{u}$ / Raw-$|\mathbf{k}|$ Leakage) | Parity ($P$) | Galilean Inv. |
| :--- | :-: | :--- | :-: | :-: |
| **Grade 0 (true scalars)** | `s_in = 19` | Base 16: $s_{Re},\; s_{Rm},\; s_{\mathrm{Pm}},\; \frac{e_{\mathrm{sgs}}}{U_\Delta^2},\; \frac{\|\bar{\mathbf{b}}\|^2}{U_\Delta^2},\; \frac{\|\bar{\mathbf{u}}'\|^2}{U_\Delta^2},\; \frac{2\|\bar{\mathbf{S}}_h\|_F^2}{\omega_\Delta^2},\; \frac{\|\bar{\boldsymbol{\omega}}_h\|^2}{\omega_\Delta^2},\; \frac{\|\bar{\mathbf{j}}_h\|^2}{\omega_\Delta^2},\; \frac{\operatorname{tr}(\bar{\mathbf{S}}_h^3)}{\omega_\Delta^3},\; \frac{\operatorname{tr}(\bar{\boldsymbol{\Omega}}_h^2\bar{\mathbf{S}}_h)}{\omega_\Delta^3},\; \frac{\bar{\mathbf{b}}^T\bar{\mathbf{S}}_h\bar{\mathbf{b}}}{U_\Delta^2\omega_\Delta},\; \frac{\bar{\mathbf{j}}_h^T\bar{\mathbf{S}}_h\bar{\mathbf{j}}_h}{\omega_\Delta^3},\; r_A^{\mathrm{loc}} := \frac{\|\bar{\mathbf{b}}\|^2}{\|\bar{\mathbf{b}}\|^2 + \|\bar{\mathbf{u}}'\|^2 + \epsilon^2},\; \frac{h_{\mathrm{grid}}\|\nabla_h e_{\mathrm{sgs}}\|}{U_\Delta^2},\; \frac{h_{\mathrm{grid}}\|\nabla_h\|\bar{\mathbf{b}}\|^2\|}{U_\Delta^2}$ **+ 3 Germano–Leonard:** $\tilde{q}_{\mathrm{Germ}}^2,\; \tilde{\Pi}_{\mathrm{Germ}}^u := \frac{\mathbf{L}^u_{\mathrm{Germ}}:\bar{\mathbf{S}}_h}{h_{\mathrm{grid}}^2\omega_\Delta^3},\; \tilde{\Pi}_{\mathrm{Germ}}^{\mathcal{E}} := \frac{\boldsymbol{\mathcal{L}}^{\mathcal{E}}_{\mathrm{Germ}}\cdot\bar{\mathbf{j}}_h}{h_{\mathrm{grid}}^2\omega_\Delta^3}$ | $+1$ | **Yes** *(uses $\bar{\mathbf{u}}'$)* |
| **Grade 1 (polar vectors)** | `v_in = 8` | Base 7: $\frac{\bar{\mathbf{j}}_h}{\omega_\Delta},\; \frac{\bar{\mathbf{f}}_L}{U_\Delta\omega_\Delta},\; \frac{\bar{\mathbf{l}}' = \bar{\boldsymbol{\omega}}_h\times\bar{\mathbf{u}}'}{U_\Delta\omega_\Delta},\; \frac{h_{\mathrm{grid}}\nabla_h e_{\mathrm{sgs}}}{U_\Delta^2},\; \frac{h_{\mathrm{grid}}\nabla_h\|\bar{\mathbf{b}}\|^2}{U_\Delta^2},\; \frac{\bar{\mathbf{S}}_h\bar{\mathbf{j}}_h}{\omega_\Delta^2},\; \frac{\bar{\boldsymbol{\omega}}_h\times\bar{\mathbf{j}}_h}{\omega_\Delta^2}$ **+ 1 Germano–Leonard:** $\tilde{\boldsymbol{\mathcal{L}}}^{\mathcal{E}}_{\mathrm{Germ}}$ | $-1$ | **Yes** *(uses $\bar{\mathbf{u}}'$)* |
| **Grade 2 (axial bivectors)** | `b_in = 4` | Base 2: $\frac{\bar{B}}{U_\Delta},\; \frac{\bar{\Omega}_h}{\omega_\Delta}$ **+ 2 Germano–Leonard axial contractions:** $\tilde{\mathbf{L}}^u_{\mathrm{Germ}}\frac{\bar{\boldsymbol{\omega}}_h}{\omega_\Delta},\; \tilde{\mathbf{L}}^u_{\mathrm{Germ}}\frac{\bar{\mathbf{b}}}{U_\Delta}$ *(dual-embedded in $\Lambda^2$)* | $+1$ | **Yes** |
| **Grade 3 (pseudoscalars)** | `p_in = 4` | $\hat{h}_J = \frac{\bar{\mathbf{j}}_h\cdot\bar{\mathbf{b}}}{U_\Delta\omega_\Delta}I,\; \hat{h}_k = \frac{\bar{\mathbf{u}}'\cdot\bar{\boldsymbol{\omega}}_h}{U_\Delta\omega_\Delta}I,\; \hat{h}_c = \frac{\bar{\mathbf{u}}'\cdot\bar{\mathbf{b}}}{U_\Delta^2}I,\; \hat{h}_m = \frac{\bar{\mathbf{A}}_h\cdot\bar{\mathbf{b}}}{h_{\mathrm{grid}} U_\Delta^2}I$ *(req. $\langle\bar{\mathbf{b}}\rangle = \mathbf{0}$)* | $-1$ | **Yes** *(uses $\bar{\mathbf{u}}'$ & Coulomb $\bar{\mathbf{A}}_h$)* |
| **Sym. traceless (basis)** | `4+1` | Parity $+1$: $\hat{\mathbf{S}}_h=\bar{\mathbf{S}}_h/\omega_\Delta$, $\hat{\mathbf{M}}_b=\operatorname{dev}(\bar{\mathbf{b}}\otimes\bar{\mathbf{b}})/U_\Delta^2$ *(locked `U_Δ²` denom!)*, $\hat{\mathbf{M}}_j=\operatorname{dev}(\bar{\mathbf{j}}_h\otimes\bar{\mathbf{j}}_h)/\omega_\Delta^2$, $\tilde{\mathbf{L}}^u_{\mathrm{Germ}}$; Parity $-1$: $\hat{\mathbf{S}}_B=\operatorname{dev}(\operatorname{sym}(\nabla_h\bar{\mathbf{b}}))/\omega_\Delta$ *(paired strictly with pseudoscalar; `dev` eliminates fp32 trace noise per `R1-N06`!)* | $+1$/$-1$ | **Yes** |

*(**Physical output scaling prefactors:** Curl potentials in `(S2a)` scale as $\hat{\boldsymbol{\Psi}}_\theta^{\mathrm{rev}}, \hat{\boldsymbol{\mathcal{E}}}_\theta^{\mathrm{rev}} \sim h_{\mathrm{grid}}\omega_\Delta$ (`[L T⁻¹]`, so $\nabla_h\times(r\hat{\boldsymbol{\Psi}})$ has units `[L T⁻²]`); `(S3)` curl-curl diffusivities scale as $\boldsymbol{\nu}_{\omega,\theta}, \boldsymbol{\eta}_\theta \sim h_{\mathrm{grid}}^2\omega_\Delta$ (`[L² T⁻¹]`, canceling `h_grid²` in `Λ_max = (4/h_grid²) max_x max(tr ν_ω, tr η)` identically!); diagnostic stress/EMF scale as $h_{\mathrm{grid}}^2\omega_\Delta^2$ (`[L² T⁻²]`). Note `ε_Δ` and `SafeSqrt` `ε_r` use **`train`-split-only** `U_rms` (`R1-J05`).)*

#### C. Pole-Free Helical Craya–Herring Fourier Basis & Spectral Projection (`R1-B02`, `R1-J07`)

For every nonzero wavevector $\mathbf{k} \in \mathbb{Z}^3 \setminus \{\mathbf{0}\}$ with $\hat{\mathbf{k}} = \mathbf{k}/\|\mathbf{k}\|$ and $k_\perp := \sqrt{\hat{k}_x^2 + \hat{k}_y^2}$, define the **explicit pole-free antipodal orthonormal triad**:
$$\mathbf{e}_1(\mathbf{k}) := \begin{cases} \dfrac{1}{k_\perp}(\hat{k}_y,\; -\hat{k}_x,\; 0), & k_\perp \ge 10^{-8}, \\[6pt] (\operatorname{sgn}(\hat{k}_z),\; 0,\; 0), & k_\perp < 10^{-8}\;\;(\text{exact }z\text{-axis pole!}), \end{cases} \qquad \mathbf{e}_2(\mathbf{k}) := \hat{\mathbf{k}}\times\mathbf{e}_1(\mathbf{k}), \qquad \mathbf{e}_\pm(\mathbf{k}) := \frac{\mathbf{e}_1(\mathbf{k}) \pm i\,\mathbf{e}_2(\mathbf{k})}{\sqrt{2}}.$$
- **Exact Orthonormal Helical Eigenproperties (verified across ALL `342` nonzero integer $\mathbf{k} \in [-3,3]^3$ incl. `±z` poles, `worst_err = 4.97e-16`!):**
  1. **Automatic Solenoidal:** $\mathbf{k}\cdot\mathbf{e}_s(\mathbf{k}) = 0$, $\langle \mathbf{e}_s, \mathbf{e}_{s'}\rangle = \delta_{ss'}$ ($s,s'\in\{+,-\}$).
  2. **Curl Eigenbasis:** $i\mathbf{k}\times\mathbf{e}_s(\mathbf{k}) = s\|\mathbf{k}\|\,\mathbf{e}_s(\mathbf{k})$ ($s = \pm 1$).
  3. **Exact Antipodal Reality & Spatial Parity ($P$):** Even at the $\pm\hat{\mathbf{z}}$ pole, $\mathbf{e}_1(-\mathbf{k}) = -\mathbf{e}_1(\mathbf{k})$ and $\mathbf{e}_2(-\mathbf{k}) = +\mathbf{e}_2(\mathbf{k})$ hold identically, giving $\mathbf{e}_+(-\mathbf{k}) = -\mathbf{e}_-(\mathbf{k}) = -\overline{\mathbf{e}_+(\mathbf{k})}$, real-field condition $u_s(-\mathbf{k}) = -\overline{u_s(\mathbf{k})}$, and parity:
     $$\text{polar } \mathbf{u}: \; u'_+(\mathbf{k}) = -\overline{u_-(\mathbf{k})}, \qquad \text{axial } \mathbf{b}: \; b'_+(\mathbf{k}) = +\overline{b_-(\mathbf{k})}.$$
  4. **Simultaneous Diagonalization of MHD Quadratic Invariants & Elsässer Fields** ($\mathbf{z}^\pm = \bar{\mathbf{u}} \pm \bar{\mathbf{b}}$):
     $$E_u(\mathbf{k}) = \tfrac{1}{2}(|u_+|^2+|u_-|^2), \quad E_b(\mathbf{k}) = \tfrac{1}{2}(|b_+|^2+|b_-|^2), \quad H_m(\mathbf{k}) = \frac{|b_+|^2 - |b_-|^2}{\|\mathbf{k}\|},$$
     $$H_k(\mathbf{k}) = \|\mathbf{k}\|(|u_+|^2 - |u_-|^2), \quad H_c(\mathbf{k}) = \operatorname{Re}(u_+^* b_+ + u_-^* b_-) = \tfrac{1}{4}\!\left(|z^+_+|^2+|z^+_-|^2 - |z^-_+|^2-|z^-_-|^2\right).$$
- **Scope of `(S2b)` Helical Cayley Rotation (`R1-B11`, `R1-J07`):** Rotating $(u_s(\mathbf{k}), b_s(\mathbf{k}))$ by odd-parity angle $a_s(\xi)$ satisfies **exact Lie–Poisson Jacobi strictly when $a_s(\xi)$ is state-independent** (almost-Poisson if depending on $\omega_\Delta$). It is **energy-conserving and chiral-dispersive** — exchanging $H_k/\|\mathbf{k}\| \leftrightarrow H_m\|\mathbf{k}\|$ and rotating $H_c$ (NOT individually conserving $H_m$ or $H_c$!).
- **Resolution-Invariant Radial Shells (`#257`) & Hybrid `(S1)/(S4)` Projector (`R1-B02`, `R1-B03`):** All radial filters are smooth functions $B_s(\xi)$ of normalized $\xi = |\mathbf{k}|/k_c \in [0, 1]$ (never raw integer $|\mathbf{k}|$). In the finalized hybrid stepper: **`(S1)` uses exact spectral $i\mathbf{k}$** (`0%` phase error, exact match to DNS & `B0–B7`), **`(S2a)/(S3)` use zero-FFT central-FD `curl_h`** (`div_FD = 0`), and **`(S4)` fuses ONE orthogonal projection $\mathbb{P}_{\mathrm{clean}} := \mathcal{P}_{2/3}\mathbb{P}_{\mathrm{spec}}$** (`0` extra FFTs; deposits $\Delta E_{\mathrm{proj}} = \frac{1}{2}\|(I-\mathbb{P}_{\mathrm{clean}})\bar{z}\|^2 \ge 0$ into monotone $Q_{\mathrm{filt}} \ge 0$, guaranteeing `div_spec = 0` and `0.00%` `[N/3, N/2]` pile-up!). For any central-FD $\tilde{\mathbb{P}}_h$ helper (MAC/FD references), **always** zero exact integer indices `(k_a == 0) || (abs(k_a) == N/2)` alongside `kt2 > 1e-6` (`fp32`) / `1e-12` (`fp64`).

#### D. Minimal $O(3)$-Equivariant Integrity Basis for Sub-Grid Stress $\boldsymbol{\tau}^{\mathrm{dev}}$ & Turbulent EMF $\boldsymbol{\mathcal{E}}$
1. **Incompressible Sub-Grid Stress $\boldsymbol{\tau}^{\mathrm{dev}} = \operatorname{dev}(\overline{\mathbf{u}'\otimes\mathbf{u}'} - \overline{\mathbf{b}'\otimes\mathbf{b}'})$ (symmetric, traceless, parity $+1$):**
   - **3D Hydro (Pope 1975 — 10 tensors, 5 invariants $\lambda_1=\operatorname{tr}\mathbf{S}^2, \lambda_2=\operatorname{tr}\boldsymbol{\Omega}^2, \lambda_3=\operatorname{tr}\mathbf{S}^3, \lambda_4=\operatorname{tr}\boldsymbol{\Omega}^2\mathbf{S}, \lambda_5=\operatorname{tr}\boldsymbol{\Omega}^2\mathbf{S}^2$):**
     $$\begin{aligned}
     T^{(1)} &= \mathbf{S}, & T^{(2)} &= \mathbf{S}\boldsymbol{\Omega}-\boldsymbol{\Omega}\mathbf{S}, & T^{(3)} &= \operatorname{dev}(\mathbf{S}^2), & T^{(4)} &= \operatorname{dev}(\boldsymbol{\Omega}^2), \\
     T^{(5)} &= \boldsymbol{\Omega}\mathbf{S}^2-\mathbf{S}^2\boldsymbol{\Omega}, & T^{(6)} &= \operatorname{dev}(\boldsymbol{\Omega}^2\mathbf{S}+\mathbf{S}\boldsymbol{\Omega}^2), & T^{(7)} &= \boldsymbol{\Omega}\mathbf{S}\boldsymbol{\Omega}^2-\boldsymbol{\Omega}^2\mathbf{S}\boldsymbol{\Omega}, & T^{(8)} &= \mathbf{S}\boldsymbol{\Omega}\mathbf{S}^2-\mathbf{S}^2\boldsymbol{\Omega}\mathbf{S}, \\
     T^{(9)} &= \operatorname{dev}(\boldsymbol{\Omega}^2\mathbf{S}^2+\mathbf{S}^2\boldsymbol{\Omega}^2), & T^{(10)} &= \boldsymbol{\Omega}\mathbf{S}^2\boldsymbol{\Omega}^2-\boldsymbol{\Omega}^2\mathbf{S}^2\boldsymbol{\Omega}.
     \end{aligned}$$
   - **3D MHD Extensions (4 leading parity-$+1$ Maxwell tensors + 1 pseudoscalar-paired):** $\mathbf{M}_b = \operatorname{dev}(\bar{\mathbf{b}}\otimes\bar{\mathbf{b}})$, $\mathbf{M}_b\boldsymbol{\Omega}-\boldsymbol{\Omega}\mathbf{M}_b$, $\operatorname{dev}(\mathbf{M}_b\mathbf{S}+\mathbf{S}\mathbf{M}_b)$, $\operatorname{dev}(\bar{\mathbf{j}}\otimes\bar{\mathbf{j}})$, plus $\psi\,\bar{\mathbf{S}}_B$ ($\psi$ pseudoscalar!). *(In 2D pure hydro, $\operatorname{dev}(\mathbf{S}^2)=0$, leaving only $T^{(1)}, T^{(2)}$.)*
2. **Sub-Grid Turbulent EMF $\boldsymbol{\mathcal{E}} = \overline{\mathbf{u}'\times\mathbf{b}'}$ (Grade-1 Polar Vector, Parity $-1$):**
   $$\boldsymbol{\mathcal{E}} = \underbrace{\alpha_{\mathrm{emf}}(\mathcal{I},\psi)\,\langle I\,\bar{B}\rangle_1}_{\text{helical }\alpha\text{-dynamo (}\alpha_{\mathrm{emf}}\text{ pseudoscalar!)}} \;\underbrace{-\; \beta_{\mathrm{turb}}(\mathcal{I})\,\bar{\mathbf{j}}}_{\text{anisotropic }\beta\text{-diffusivity}} \;+\; \underbrace{\gamma_{\mathrm{emf}}(\mathcal{I})\,\langle \mathbf{g}\bar{B}\rangle_1}_{\text{pumping (}\mathbf{g}\text{ polar)}} \;+\; \underbrace{\delta(\mathcal{I})\,\langle \bar{\Omega}\bar{\mathbf{j}}\rangle_1}_{\bar{\boldsymbol{\omega}}\times\bar{\mathbf{j}}\text{ Rädler}} \;+\; \underbrace{\kappa(\mathcal{I})\,\bar{\mathbf{S}}\bar{\mathbf{j}}}_{\text{shear-current}},$$
   where $\alpha_{\mathrm{emf}}(\mathcal{I},\psi) = \hat{\alpha}_J(\mathcal{I})\hat{h}_J + \hat{\alpha}_k(\mathcal{I})\hat{h}_k + \hat{\alpha}_m(\mathcal{I})\hat{h}_m$ (note $\langle I\bar{B}\rangle_1 = +\bar{\mathbf{b}}$ in our locked basis $B=-I\mathbf{b}$, so $\psi\langle I\bar{B}\rangle_1$ is strictly polar!), and $\mathbf{g} \in \{h_{\mathrm{grid}}\nabla_h e_{\mathrm{sgs}}, h_{\mathrm{grid}}\nabla_h\|\bar{\mathbf{b}}\|^2\}$.

#### E. Single Authoritative FP32 Pareto Formula & Zero-Diff Ladder (`512 B → 256 KB`, `R1-B01`/`B11`)

Every tensor respects strict $\mathrm{Pin}(3)$-equivariance (zero cross-grade $0\leftrightarrow 3$ or $1\leftrightarrow 2$ linear mixing, zero `LayerNorm`, zero skew waste in $W_{\mathrm{loc}} \in \operatorname{Sym}^2_G$, and zero redundant skew params in shell factor $L_s = Q_s J Q_s^T$ with fixed symplectic $J$ and even $r_L$). With `C_tot = C_0 + C_1 + C_2 + C_3`, **`D_inv = C_tot + 4`**, and `D_gate = C_tot + 2 n_s`:
- **`p_lift`** $= 19 C_0 + 8 C_1 + 4 C_2 + 4 C_3$ (grade-pure `19/8/4/4` Germano–Leonard lift from §4.2.B)
- **`p_W`** $= C_0^2 + C_1^2 + C_2^2 + C_3^2$ (shared looped grade-pure channel mixer)
- **`p_gate`** $= (C_{\mathrm{tot}}+4)H + H + H(C_{\mathrm{tot}}+2 n_s) + (C_{\mathrm{tot}}+2 n_s)$ ($G$-invariant gate MLP)
- **`p_Wloc`** $= \sum_{g=0}^3 \frac{C_g(C_g+1)}{2}$ (strictly symmetric $\operatorname{Sym}^2_G$)
- **`p_spec`** $= n_s\bigl((r_L + r_M)(C_1 + C_2) + 4\bigr)$ (radial $\xi$-shell skew $L_s = Q_s J Q_s^T$ & PSD $M_s = U_s U_s^T$ + 4 shell rates)
- **`p_gp`** $= 2 C_1 C_2 + C_2 C_3 + C_1 C_3$ ($\mathrm{Pin}(3)$-legal bilinear grade products: $(1\times 2)\!\to\!1$, $(1\times 1)\!\to\!2$, $(2\times 3)\!\to\!1$, $(1\times 3)\!\to\!2$)
- **`p_out`** $= 16 C_0 + 4 C_3 + 4 C_1 + 4 C_2 + 6$ (curl-potential head: $\hat{\boldsymbol{\Psi}}^{\mathrm{rev}}_\theta \in \Lambda^2$, $\hat{\boldsymbol{\mathcal{E}}}^{\mathrm{rev}}_\theta \in \Lambda^1$, PSD factor weights + 6 global scalars)

**Exact `0`-Float Residual vs. `ARCHITECTURE_MATH_SPEC.md` Table 3.3 & `math_compiler_v2.md` §8.3:**

| Tier ID | $(C_0, C_1, C_2, C_3,\; H,\; n_s,\; r_L, r_M)$ | `lift` | `W` | `gate` | `Wloc` | `spec` | `gp` | `out` | **Total `f32`** | **Exact Bytes / Cap (`%`)** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`MHD-512B`** | *Distilled closed-form* (Germano+EMF+$\Psi$+Padé) | — | — | — | — | — | — | — | **`128`** | **`512 B` / `512 B` (`100.0%`)** |
| **`MHD-4K`** | `(4, 4, 4, 3,\; 10,\; 4,\; 2, 2)` | `136` | `57` | `453` | `36` | `144` | `56` | `114` | **`996`** | **`3,984 B` / `4,096 B` (`97.3%`)** |
| **`MHD-32K`** | `(15, 15, 15, 8,\; 26,\; 8,\; 4, 4)` | `497` | `739` | `3,371` | `396` | `1,952` | `690` | `398` | **`8,043`** | **`32,172 B` / `32,768 B` (`98.2%`)** |
| **`MHD-64K`** *(Primary min)* | `(21, 21, 21, 11,\; 36,\; 10,\; 6, 6)` | `695` | `1,444` | `6,322` | `759` | `5,080` | `1,344` | `554` | **`16,198`** | **`64,792 B` / `65,536 B` (`98.9%`)** |
| **`MHD-128K`** *(Primary mid)* | `(30, 30, 30, 16,\; 48,\; 12,\; 8, 8)` | `994` | `2,956` | `11,698` | `1,531` | `11,568` | `2,760` | `790` | **`32,297`** | **`129,188 B` / `131,072 B` (`98.6%`)** |
| **`MHD-256K`** *(Primary max)* | `(40, 40, 40, 24,\; 64,\; 16,\; 10, 10)` | `1,336` | `5,376` | `20,976` | `2,760` | `25,664` | `5,120` | `1,062` | **`62,294`** | **`249,176 B` / `262,144 B` (`95.1%`)** |

---

### 4.3 `[ARCHIVED / NON-SELECTED]` Slot C — Frustrated Quantum Spin Systems ($J_1\text{–}J_2$, Kitaev–Heisenberg, $\text{Fe}_4\text{S}_4$)

#### A. Global $SU(2) / SO(3)$ Spin-Rotation Invariants (Weyl First Fundamental Theorem)
Represent spins/ansatz vectors as pure bivectors $\mathbf{M}_i \in \mathrm{span}\{B_1, B_2, B_3\} \subset \mathrm{Cl}^+_{3,0}$. The complete algebra of $SU(2)$-invariant polynomials is generated by:
1. **Two-spin inner products** $d_{ij} = \mathbf{M}_i \cdot \mathbf{M}_j$ ($\mathcal{T}$-even, parity $+1$).
2. **Three-spin scalar chirality** $\chi_{ijk} = \mathbf{M}_i \cdot (\mathbf{M}_j \times \mathbf{M}_k) = \det[\mathbf{M}_i, \mathbf{M}_j, \mathbf{M}_k]$ ($\mathcal{T}$-odd!). Note Gram relation $\chi_{ijk}^2 = \det(d_{ab})_{a,b\in\{i,j,k\}}$: for $\mathcal{T}$-invariant singlets (e.g. $\text{Fe}_4\text{S}_4$ $S=0$ ground state), only even products of $\chi_{ijk}$ survive; for chiral spin liquids, odd powers of $\chi_{ijk}$ remain active!

#### B. Lattice Space Groups, Exact Schur Counts & Sublattice/Spin-Orbit Structure

| System (Sites $N$) | Symmetry Group $G$ (Order $|G|$) | $\dim\operatorname{End}_G(\mathbb{R}^N)$ vs $N^2$ | $\dim\operatorname{Sym}^2_G(\mathbb{R}^N)$ | $\dim\Lambda^2_G(\mathbb{R}^N)$ | Reduction ($\operatorname{End}_G$) | Key Algebraic / Physical Property |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **$J_1\text{–}J_2$** $L=4$ (`16`) | $(\mathbb{Z}_4^2)\rtimes D_4$ (`128`) | `6` vs `256` | `6` | `0` | **`42.7×`** | Square torus; $\binom{L/2+2}{2}$ orbits ($L$ even) |
| **$J_1\text{–}J_2$** $L=6$ (`36`) | $(\mathbb{Z}_6^2)\rtimes D_4$ (`288`) | `10` vs `1,296` | `10` | `0` | **`129.6×`** | Frustrated $J_2/J_1\approx 0.5$ regime |
| **$J_1\text{–}J_2$** $L=8$ (`64`) | $(\mathbb{Z}_8^2)\rtimes D_4$ (`512`) | `15` vs `4,096` | `15` | `0` | **`273.1×`** | Exact Marshall–Peierls sign at $J_2=0$ |
| **Honeycomb** $L=2$ (`8`) | $(\mathbb{Z}_2^2)\rtimes C_{6v}$ (`48`) | `4` vs `64` | `4` | `0` | `16.0×` | $a_1 \equiv -a_1 \pmod 2$ (no skew orbit) |
| **Honeycomb** $L=3$ (`18`) | $(\mathbb{Z}_3^2)\rtimes C_{6v}$ (`108`) | **`7`** vs `324` | **`6`** | **`1`** | `46.3×` | **Chiral skew NNN orbit** $(1,2,A)$! |
| **Honeycomb** $L=4$ (`32`) | $(\mathbb{Z}_4^2)\rtimes C_{6v}$ (`192`) | **`10`** vs `1,024` | **`9`** | **`1`** | `102.4×` | **Haldane $\Lambda^2_G$ orbit** persists for $L\ge 3$! |
| **$\text{Fe}_4\text{S}_4$** (`4` Fe) | $T_d \cong S_4$ (`24`) | `2` vs `16` | `2` | `0` | `8.0×` | $\mathbb{R}^4 = A_1 \oplus T_2$ (1 diag + 1 bond orb) |
| **$\text{Fe}_4\text{S}_4$** JT (`4` Fe) | $D_{2d}$ (`8`) | `3` vs `16` | `3` | `0` | `5.3×` | $\mathbb{R}^4 = A_1 \oplus B_2 \oplus E$ (2 intradimer + 4 cross) |

- **Marshall–Peierls Sign Structure ($J_1\text{–}J_2$):** On the bipartite square torus ($A/B$ checkerboard), the exact ground state at $J_2 = 0$ satisfies $\operatorname{sgn}\psi(\sigma) = (-1)^{N_A^\downarrow(\sigma)}$. Multiply ansatz amplitudes by this exact fixed sign prior (forcing the Clifford network to learn only nodal deviations induced by frustration $J_2 / J_1 \in [0.4, 0.6]$!).
- **Kitaev–Heisenberg Spin-Orbit-Locked Symmetry:** The Kitaev term $K\sum_{\langle ij\rangle_\gamma} S_i^\gamma S_j^\gamma$ ($\gamma \in \{x,y,z\}$) breaks continuous $SU(2)$ to the **spin-space locked discrete octahedral group** $G_{\text{spin}} = V_4 \rtimes S_3 \cong O$ (order `24`, generated by pure-spin $\pi$-rotations $C_{2x}, C_{2y}, C_{2z}$ plus coupled lattice–spin permutations: $C_3$ cycles $(x,y,z)$ bonds *and* $(S^x, S^y, S^z)$; mirror $\sigma_{xy}$ swaps $x\leftrightarrow y$ bonds *and* maps $(S^x, S^y, S^z)\mapsto (S^y, S^x, -S^z) \in SO(3)$!). Apply the intertwined equivariance condition $J_{\pi_g(i)\pi_g(j)} = \rho(g) J_{ij} \rho(g)^T$ from §3.2! (Exact conserved plaquette fluxes $W_p = \prod_{j\in\partial p} \sigma_j^{\gamma_j}$ commute with $H$ at $J=0$.)
- **Honeycomb Chiral Skew Orbit Catch:** Because the honeycomb point group $C_{6v}$ contains no $180^\circ$ rotation fixing sublattice $A$, next-nearest-neighbor $A$–$A$ vectors like $(1, 2)$ are **not** equivalent to their negatives $(2, 1)$ for $L \ge 3$! Therefore $\dim\operatorname{End}_G > \dim\operatorname{Sym}^2_G$ by `1` (corresponding physically to the $\mathcal{T}$-breaking Haldane complex-phase coupling). Symmetric Hamiltonians MUST restrict to $\operatorname{Sym}^2_G$ (`6` at $L=3$, `9` at $L=4$).
- **$\text{Fe}_4\text{S}_4$ Active Space:** All-ferric $\mathrm{Fe}(\mathrm{III})_4$ ($S_i = 5/2$, $\dim = 6^4 = 1,296$) and mixed-valence $\mathrm{Fe}(\mathrm{III})_2\mathrm{Fe}(\mathrm{II})_2$ (Jahn–Teller distorted $T_d \to D_{2d}$, 2 dimers of $S=9/2$ coupled to total $S=0$, double-exchange parameter $B$). Using $T_d$ (or $D_{2d}$) intertwined with global $SU(2)$ cuts interaction parameters to `2` (or `3`) symmetric bond scalars per channel pair, leaving room in Tier-1 (`4–64 KB`) for full multi-channel $S$-dependent correlation descriptors!

---

## 5. Verification Log & Cross-Team Handoff Checklist

All algebraic identities, Cayley tables, bilinear-rank factorizations, CSS ranks, discrete projectors, Frobenius–Schur formulas, and group Schur counts were independently verified via pure-Python exact/FP64 scripts (`0` external dependencies):

| Check | Result | Tolerance / Exact |
| :--- | :--- | :---: |
| `de Groote` 8-mult vs. `Cl30Even.mul` (200 trials) | **PASS** | `1.78e-15` |
| Fused Unit-Rotor Rodrigues `15m` & Cayley `18m+1d` (200 trials) | **PASS** | `7.11e-15` / `1.78e-15` |
| Unit Rotor $\to SO(3)$ `9m` matrix $A(R)$ (200 trials) | **PASS** | `1.11e-15` |
| $\mathrm{Cl}_{3,0}$ `21m` Strassen×Gauss & `24m` de Groote×Gauss (200 trials) | **PASS** | `4.44e-15` / `4.00e-15` |
| $\mathrm{Cl}_{3,0}$ $8\times 8$ table, $\mathrm{Pin}(3)$ $\rho_{e_1}$, axial×polar parity | **PASS** | Exact |
| $\mathrm{Cl}_{3,0,1}$ assoc., $e_{0123}^2=0$, `63m` dual rule, rev, `24m` Study, $T(\mathbf{t})$ | **PASS** | `0.0` – `8.88e-16` |
| $\mathrm{Cl}_{1,3}\xrightarrow{\sim} M_2(\mathbb{H})$ Clifford relations + real rank | **PASS** | `16/16` exact |
| $\mathrm{Cl}_{4,1}$ null basis, $X\cdot Y=-\frac{1}{2}\|x-y\|^2$, $D(s)$, $M_4(\mathbb{C})$ rank & `147m` | **PASS** | `32/32`, `1.96e-14` |
| Frobenius–Schur indicators on $D_4$, $\mathbb{Z}_4$ ($\nu=0$), $Q_8$ ($\nu=-1$) | **PASS** | Exact integer |
| IBM BB `[[72,12,6]]`, `[[144,12,12]]`, `[[288,12,18]]` CSS, ranks, $\tau$, `6` edge orbs | **PASS** | Exact GF(2) |
| Rotated surface code `[[9,1,3]]`, `[[25,1,5]]`, `[[49,1,7]]` CSS | **PASS** | Exact GF(2) |
| Discrete Helmholtz–Hodge $\mathbb{P}_h$ (central FD, `8×8`, non-Nyquist) | **PASS** | `1.11e-16` / `4.44e-16` |
| **Phase 2 MHD:** ALL $\mathrm{Cl}_{3,0}$ contractions ($B=-I\mathbf{b}$ & $B_+=+I\mathbf{b}$ map), Dorst $B\rfloor\mathbf{j}\equiv 0$, $B^2=-|\mathbf{b}|^2$, induction & Laplacian | **PASS** | `0.0` – `4.44e-16` |
| **Phase 2 MHD:** Craya–Herring pole-free antipodal gauge (`342` nonzero integer $\mathbf{k} \in [-3,3]^3$ incl. `±z` poles) | **PASS** | `worst_err = 4.97e-16` |
| **Phase 2 R1:** Germano–Leonard `500` trials incl. Nyquist & tight (`||L^u||_F/q²`, `||L^E||_2/q²`, Galilean/`B_0` shift) | **PASS** | `0.7071`, `0.5000`, `1.96e-13` |
| **Phase 2 R1:** Exact `19/8/4/4` Pareto formula vs Table 3.3 (`MHD-512B..MHD-256K`, `D_inv=C_tot+4`) | **PASS** | **`0`-float diff (`95.1%–100%`)** |
| Slot C `[ARCHIVED]`: $J_1\text{–}J_2$ ($L=4,6,8$), Honeycomb ($L=2,3,4$), $\text{Fe}_4\text{S}_4$ ($T_d, D_{2d}$) | **PASS** | Exact group enum. |

**Phase 2 / R1-Patched Handoff Notes (Target: 3D Helical Resistive MHD):**
- **`impl-exp-lead`:** Enforce `B=-Ib` / `Omega=-nabla^u` dual coords (§4.2.A), `tilde_alpha = alpha_lean = 2*alpha_avx = 4*alpha_cl`, distinct `h_grid := 2π/N` vs `Δ_cut := π/k_c`, `19/8/4/4` Germano–Leonard lift (§4.2.B, `M_b` denom `U_Δ²`, `dev(sym(∇_h b))/ω_Δ`, `⟨b⟩ = 0`, `train`-only `U_rms`), pole-free Craya–Herring (§4.2.C), spectral `A_hat` on `0 < |k| < N/3` + integer Nyquist mask in any `k_tilde` helper, and exact `MHD-512B..MHD-256K` counts (`128..62,294 f32`).
- **`triple-lean-lead`:** Lock `B6` to §4.2.A signs (`j ⌋ B`, `B ⌊ j`, `B ·_H j`; `<B ~B>_0 = |b|^2`; `(B_1,B_2,B_3)=(e_{32},e_{13},e_{21})`), and keep `S2b` Jacobi/helicity statements scoped to state-independent `a_s(ξ)`.
- **`audit-design-lead`:** All R1 findings assigned to `math_symmetry_v2.md` (`R1-B01`, `R1-B11`, `R1-J07`, `R1-J08`, `R1-N05`, `R1-N06`) are cleared and Python-verified above (`0`-diff Table 3.3 parity, `342`-mode pole-free CH, `0.7071`/`0.5000` Germano bounds, distinct `h_grid`/`Δ_cut` + exact `σ_G²=½h_grid²`).
