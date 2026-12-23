# Metriplectic Clifford v2 Dynamics Specification — 3D Incompressible Resistive & Strongly Helical MHD LES (`math_dynamics_v2.md`)

> **Status:** Round 1 Audit-Patched Specification (`R1-B01..B04`, `R1-B10..B11`, `R1-J06..J09`, `R1-N02..N06` resolved per `#283` / `#288`, `audits/DESIGN_AUDIT_R1.md`, `audits/r1_math_audit.md`). Target: **Candidate B — 3D Incompressible Resistive & Strongly Helical MHD Online LES SGS Closure**.
> **Author:** `ma-dynamics` (exclusively owns `src/math_dynamics_v2.md`; 1-to-1 synced with `src/ARCHITECTURE_MATH_SPEC.md`, `src/math_symmetry_v2.md`, `src/math_compiler_v2.md`, `src/lean_theorem_spec.md`, and `audits/ideation_proposal.md`).
> **Capacity & Pareto Mandate:** Primary deployed model **`64–256 KB`** (NO `548 B` cap!), plus Principal-Axis / Schur-Irrep X-Ray Pareto ladder (exact FP32): **`512 B` (`128`), `3,984 B` (`996`), `32,172 B` (`8,043`), `64,792 B` (`16,198`), `129,188 B` (`32,297`), `249,176 B` (`62,294`)**.
> **Verification Architecture:** **Quad-Kernel Lean 4 (`v4.14.0`: `lean` + `nanoda` Rust + `lean4checker` + `lean4lean`)**, **`111` active theorems** (`75` Core + `36` `Domain.MHD` `B1–B9`/`B8b`, zero Mathlib, zero `OrderedExpField`, standard axioms only).

---

## 0. Conventions, Cross-Module Standards & Honest Scope Boundaries

### 0.1 Exact $\mathrm{Cl}_{3,0}$ Algebra & Hamilton Dual Bivector Basis (`ALG-02` Certified)

Full 8D real Clifford algebra $\mathrm{Cl}_{3,0}$ with orthonormal polar generators $e_1, e_2, e_3$ ($e_i^2 = +1$, $e_i e_j = -e_j e_i$ for $i\neq j$) and central pseudoscalar $I := e_{123}$ ($I^2 = -1$):

- **Exact Hamilton Dual Bivector Basis (Global Cross-Module Standard):**
  $$(B_1, B_2, B_3) := (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12}),$$
  $$B_1^2 = B_2^2 = B_3^2 = -1, \qquad B_1 B_2 = +B_3, \quad B_2 B_3 = +B_1, \quad B_3 B_1 = +B_2, \quad B_1 B_2 B_3 = -1, \qquad B_k = -I e_k, \quad I B_k = +e_k.$$
- **Ring Isomorphism with Phase 1 `Cl30Even R` (`Cl30Def.lean`):** $(s, x, y, z) \mapsto s + x B_1 + y B_2 + z B_3 = s - x e_{23} - y e_{31} - z e_{12}$ embeds `Cl30Even` ($xy=+z, yz=+x, zx=+y$) identically into $\mathrm{Cl}_{3,0}$.
- **Geometric Product, Reversion, Inner Product & Commutator on $\mathrm{Cl}^+_{3,0}$:**
  For $a = (a_0, \mathbf{a})$, $b = (b_0, \mathbf{b})$:
  $$ab = \big(a_0 b_0 - \mathbf{a}\cdot\mathbf{b},\; a_0\mathbf{b} + b_0\mathbf{a} + \mathbf{a}\times\mathbf{b}\big), \quad \tilde{a} = (a_0, -\mathbf{a}), \quad \langle a, b\rangle := \langle a\tilde{b}\rangle_0 = a_0 b_0 + \mathbf{a}\cdot\mathbf{b}, \quad \|a\|^2 = a_0^2 + \|\mathbf{a}\|^2,$$
  $$[a, b] := ab - ba = (0, 2\,\mathbf{a}\times\mathbf{b}), \qquad [[M, H], M] = (0, 4 r^2 \mathbf{h}_\perp) = -[M, [M, H]], \qquad \langle H, [[M, H], M]\rangle = +\|[M, H]\|^2 \ge 0.$$
- **Grade-Specific MHD State Typing in $\mathrm{Cl}_{3,0}$ (Dorst Left Contraction Verified `0.00e+00`, §8 Check #1!):**
  - True scalars ($\Lambda^0$, parity $+$): $e_{\text{sgs}}, \bar{E}, h_{\text{grid}}, \Delta_{\text{cut}}, s_{Re}, s_{Rm}, s_{\mathrm{Pm}}, q_{\text{Germ}}^2$.
  - Polar vectors ($\Lambda^1$, parity $-$): velocity $\bar{\mathbf{u}} = \sum_k \bar{u}_k e_k$, current **$\bar{\mathbf{j}} = \nabla\times\bar{\mathbf{b}} = +\nabla\rfloor\bar{B} = -\bar{B}\lfloor\nabla$** *(R1-B01 fix — verified `err = 0.00e+00`!)*, Lorentz force $\bar{\mathbf{j}}\rfloor\bar{B} = \bar{B}\lfloor\bar{\mathbf{j}} = \bar{\mathbf{j}}\times\bar{\mathbf{b}}$ *(never write Dorst $\bar{B}\rfloor\bar{\mathbf{j}} \equiv 0$!)*, EMF $\bar{\boldsymbol{\mathcal{E}}}$, Germano EMF $\boldsymbol{\mathcal{L}}_{\text{Germ}}^{\mathcal{E}}$.
  - Axial bivectors ($\Lambda^2$, parity $+$): magnetic field $\bar{B} = \sum_k \bar{b}_k B_k = -I\bar{\mathbf{b}}$ (equivalently $B_+ = +I\bar{\mathbf{b}} = -\bar{B}$), vorticity $\bar{\Omega} = -\nabla\wedge\bar{\mathbf{u}} = \sum_k \bar{\omega}_k B_k = -I\bar{\boldsymbol{\omega}}$, reversible momentum potential $\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}}$.
  - Pseudoscalars ($\Lambda^3$, parity $-$): cross-helicity $\bar{h}_c = \bar{\mathbf{u}}\cdot\bar{\mathbf{b}}$ ($\bar{\mathbf{u}}\wedge\bar{B} = -(\bar{\mathbf{u}}\cdot\bar{\mathbf{b}})I$), magnetic helicity $\bar{h}_m = \bar{\mathbf{A}}\cdot\bar{\mathbf{b}}$, kinetic helicity $\bar{h}_k = \bar{\mathbf{u}}\cdot\bar{\boldsymbol{\omega}}$, current helicity $\bar{h}_J = \bar{\mathbf{j}}\cdot\bar{\mathbf{b}}$.

### 0.2 Exact Damping Convention Map & Phase 1 Sign Reconciliation

$$\boxed{\tilde{\alpha} := \alpha_{\text{lean}} = 2\,\alpha_{\text{avx}} = 4\,\alpha_{\text{cl}}}$$

| Convention / Module | Rotor Generator $\Omega$ ($\Delta t = 2h$) | Continuous Equation $\dot{M} = \frac{1}{2}[\Omega, M]$ | Lyapunov Rate $\dot{\mathcal{F}} = -\langle H_{\text{eff}}, \dot{M}\rangle$ |
| :--- | :--- | :--- | :--- |
| **Unified Vector Form (`MetriplecticV2` Lean)** | $\boldsymbol{\omega} = \gamma\mathbf{h} + \tilde{\alpha}(\mathbf{m}\times\mathbf{h})$ | $\dot{\mathbf{m}} = \gamma(\mathbf{h}\times\mathbf{m}) + \tilde{\alpha}(r^2\mathbf{h} - (\mathbf{m}\cdot\mathbf{h})\mathbf{m})$ | $-\tilde{\alpha}\|\mathbf{m}\times\mathbf{h}\|^2$ |
| **AVX-512 / CUDA ($\alpha_{\text{avx}} = \tilde{\alpha}/2$)** | $\Omega = \gamma H + \alpha_{\text{avx}}[M, H]$ | $\dot{M} = \frac{\gamma}{2}[H, M] + \frac{\alpha_{\text{avx}}}{2}[[M, H], M]$ | $-\frac{\alpha_{\text{avx}}}{2}\|[M, H]\|^2$ |
| **Phase 1 `expb/models.py` ($\alpha_{\text{cl}} = \tilde{\alpha}/4$)** | $\Omega = \gamma H + 2\alpha_{\text{cl}}[M, H]$ | $\dot{M} = \frac{\gamma}{2}[H, M] + \alpha_{\text{cl}}[[M, H], M]$ | $-\alpha_{\text{cl}}\|[M, H]\|^2$ |
| **Phase 1 `CliffordMetriplectic.lean` Thm 1c** | $H_{\text{lean}} = -H_{\text{eff}}$, $\gamma_{\text{lean}} = -\gamma/2$ | $\gamma_{\text{lean}}[H_{\text{lean}}, M] + \alpha_{\text{cl}}[M, [M, H_{\text{lean}}]]$ | $-\alpha_{\text{cl}}\|[M, H_{\text{lean}}]\|^2$ |

### 0.3 Honest Scope Boundaries & Distinct Length-Scale Definitions (`R1-B11`, `R1-J07`, `R1-J08`)

- **Two Distinct Length Scales (NEVER Conflate!):**
  - **Lattice spacing:** $h_{\text{grid}} := 2\pi / N$ (used in central-FD $\nabla_h, \nabla_h\times$, curl-curl bound $4/h_{\text{grid}}^2$, and discrete binomial test filter $\mathcal{G} = (\frac{1}{4},\frac{1}{2},\frac{1}{4})^{\otimes 3}$).
  - **Sharp-spectral DNS→LES filter scale:** $\Delta_{\text{cut}} := \pi / k_c$ ($k_c = 10$ on $32^3$, $k_c = 21$ on $64^3$; ratio $\Delta_{\text{cut}}/h_{\text{grid}} = N/(2k_c) \approx 1.60$ on $32^3$, $1.52$ on $64^3$). Used in Buckingham-$\Pi$ scalings $(\Pi_{Re}, \Pi_{Rm}, \Delta_{\text{cut}}^2\omega_\Delta)$ and Yoshizawa cold-start $e_{\text{sgs},0}$.
- **No Fake Global Jacobi Claim:** Arbitrary spatially coupled neural `(S2a)` satisfies exact skew-symmetry, $\mathcal{A}_\theta\nabla s_{\text{irr}} = 0$, and exact $\Delta E_{\text{tot}} = 0$ (*almost-Poisson*). **Exact Jacobi identity** holds **strictly** on the decoupled `(S2b)` Lie–Poisson gyro cell **when angles $a_s(\xi)$ are state-independent** (almost-Poisson if depending on $\omega_\Delta$).
- **Chiral-Dispersive `(S2b)` Disclosure (`R1-B11`):** `(S2b)` conserves total and mode-wise energy $|\hat{\mathbf{u}}(\mathbf{k})|^2 + |\hat{\mathbf{b}}(\mathbf{k})|^2$ identically, **NOT** $H_m$ or $H_c$ individually — it exchanges $H_k/|\mathbf{k}| \leftrightarrow H_m|\mathbf{k}|$ and $H_c$ (e.g., `+1147%` on $H_m k$ at $a_+=0.35, a_-=-0.15$).
- **`(S1)` Fallback Helicity Disclosure (`R1-B11`):**Headline `R1–R4` runs **hard-assert `s1_fallback_count == 0`**. The Rank-2 Rational Cayley-Ideal fallback guarantees exact $\Delta E = 0$ and $\nabla\cdot\mathbf{b} = 0$ for arbitrary oversized $\tau > 0$ in Lean `B8`, **but** distorts $H_c$ (`~42.6%`) and $H_m$ (`~17.9%`) at $\tau = 1.0$.
- **Zero-Mean Magnetic Field & $\mathbf{B}_0$ Scope (`R1-J08`):** Enforce $\langle \bar{\mathbf{b}}\rangle_{\mathbb{T}^3} = 0$ so Coulomb $\bar{\mathbf{A}}$ and $H_m$ are gauge-invariant. The full closure is Galilean ($\mathbf{U}_0$) invariant and $\mathrm{Pin}(3)$-equivariant; **only** Germano–Leonard features and $(\bar{\mathbf{S}}_h, \bar{\boldsymbol{\omega}}_h, \bar{\mathbf{j}}_h)$ are $\mathbf{B}_0$-shift invariant (raw $\bar{\mathbf{b}}$ is kept intentionally to carry Alfvén waves).
- **Hardware & Formal Scope:** `32³` fused `sm_90` targets `<= 15 µs` (`L2`-resident); `< 1 µs` is single-point `B=1` AVX-512; `64³` has a `3.76–4.38 µs` HBM3 floor. Periodic-box MHD LES is NOT claimed as direct tokamak coil control. Quad-kernel Lean 4 certifies exact discrete algebraic laws over `RatQ`/`OrderedField`, not Clay PDE regularity or bit-exact IEEE-754 CUDA.

---

## 1. Phase 1 `K = 3 → 32` Readout Drift Root Cause (Summary)

Phase 1 zero-`LayerNorm` `M2`/`cliff548` held norm drift `< 3.4e-6` (`fp32`) / `< 1.8e-15` (`fp64`) and `100%` (`480/480`) monotone Lyapunov drops yet drifted past $K_{\text{train}}=3$ (`B1a` `16K` OOD: `0.1068 → 5.3994`, `F: -10.4 → -109.8` `10.6×` drop; `cliff548`: `0.0982 → 0.3135`). Four root causes: (1) transient-only supervision ignoring $\mathrm{grad}_{\mathcal{M}}\mathcal{F}(M^{(3)})$, (2) unbounded $\|W_R\|_2$ amplifying $O(1)$ rad sweeps on unit spheres, (3) $O(N)$ row-LSE curvature and heuristic `dt_eff` missing discrete overshoot, and (4) non-differentiable `no_grad` backtracking (`expb/models.py:735–754`). §4 eliminates all four inside the internal non-local equilibrium coupling core of `L_θ, M_θ`.

---

## 2. Exact 1-to-1 Code↔Lean Hybrid 4-Stage Operator-Split 3D Helical MHD LES Stepper

### 2.1 Explicit DNS→LES Filter, Discrete Operators & Exact Ideal MHD Invariants (`R1-B02`, `R1-B03`)

- **Locked DNS→LES Filter:** Exact **`2/3`-dealiased sharp spectral cutoff** $\mathcal{P}_{2/3}$ at $k_c = 10$ (`32³`) and $k_c = 21$ (`64³`) on $\mathbb{T}^3 = [0, 2\pi)^3$ (zero ambiguity; distinct from the discrete binomial local test filter $\mathcal{G}$ in §3.2!).
- **State, Reservoir & Monotone Ledgers:**
  $$q := (\bar{\mathbf{u}}, \bar{\mathbf{b}}, r), \quad \bar{z} := (\bar{\mathbf{u}}, \bar{\mathbf{b}}), \quad e_{\text{sgs}}(\mathbf{x}) := \tfrac{1}{2}r(\mathbf{x})^2 \ge 0, \quad E_{\text{tot}}(q) := \tfrac{1}{2}\big(\|\bar{\mathbf{u}}\|_h^2 + \|\bar{\mathbf{b}}\|_h^2 + \|r\|_h^2\big),$$
  with $\langle f, g\rangle_h := h_{\text{grid}}^3 \sum_{\mathbf{x}\in\Lambda} f(\mathbf{x})\cdot g(\mathbf{x})$, cumulative irreversible SGS dissipation ledger $s_{\text{irr}} \ge 0$ (`(S3)`), molecular dissipation ledger $Q_{\text{mol}} \ge 0$ (`(S4c)`), and spectral projection-cleanup ledger $Q_{\text{filt}} \ge 0$ (`(S4a)`).
- **Two Commuting Discrete Derivative Families (Cleanly Separated!):**
  1. **Exact spectral $i\mathbf{k}$ (used in `(S1)`, `(S4a–c)`, and $\hat{\bar{\mathbf{A}}}_{\mathbf{k}}$):** Zero phase-speed dispersion error (`1.000×` at $k_c$!), exact match to spectral DNS and baselines `B0–B7`. Coulomb vector potential $\hat{\bar{\mathbf{A}}}_{\mathbf{k}} := (i\mathbf{k}\times\hat{\bar{\mathbf{b}}}_{\mathbf{k}})/\|\mathbf{k}\|^2$ computed **strictly** on $0 < \|\mathbf{k}\| \le k_c$ (`P_{2/3}`; exact `0.0` at $\mathbf{k} = 0$ and outside `P_{2/3}`).
  2. **Zero-FFT periodic central-FD $\nabla_h, \nabla_h\times, \nabla_h\cdot$ (used inside cooperative `sm_90` `(S2a)` and `(S3)`):** $(D_a f)(\mathbf{x}) := \frac{f(\mathbf{x}+h_{\text{grid}}\mathbf{e}_a)-f(\mathbf{x}-h_{\text{grid}}\mathbf{e}_a)}{2h_{\text{grid}}}$ (symbol $i\tilde{k}_a$, $\tilde{k}_a = \sin(k_a h_{\text{grid}})/h_{\text{grid}}$). Strictly skew ($D_a^\top = -D_a$), commuting ($D_a D_b = D_b D_a$), and satisfies $\nabla_h\cdot(\nabla_h\times\mathbf{v}) = 0$ identically! *(Nyquist IEEE-754 safety `R1-B03`: in ANY diagnostic helper dividing by $\|\tilde{\mathbf{k}}\|^2$, explicitly mask exact integer indices `(k_a == 0) || (|k_a| == N/2)` to `0` AND require `kt2 > 1e-6` [`fp32`] / `1e-12` [`fp64`], eliminating `sin(π)/h_grid` `1.6e15` blow-up!)*
- **Dealiased Rotational (Lamb) Ideal MHD RHS (`(S1)`):**
  $$\mathcal{R}_u(\bar{\mathbf{u}}, \bar{\mathbf{b}}) := \mathbb{P}_{\text{spec}}\mathcal{P}_{2/3}\big(\bar{\mathbf{u}}\times\bar{\boldsymbol{\omega}} + \bar{\mathbf{j}}\times\bar{\mathbf{b}}\big), \qquad \mathcal{R}_b(\bar{\mathbf{u}}, \bar{\mathbf{b}}) := \nabla_{\text{spec}}\times\mathcal{P}_{2/3}\big(\bar{\mathbf{u}}\times\bar{\mathbf{b}}\big).$$
  Preserves $\nabla_{\text{spec}}\cdot\bar{\mathbf{u}} = \nabla_{\text{spec}}\cdot\bar{\mathbf{b}} = 0$ and ideal $E, H_c, H_m$ identically (`dE=8.67e-19, dHc=0.00, dHm=-6.30e-19`).

### 2.2 Zero-`sqrt` Building Blocks: Skew Relaxation-RK2 & Rank-2 Rational Cayley

1. **Skew Relaxation-RK2 (`v1 = A Z, v2 = A v1`, 2 matvecs, exact over `RatQ`):**
   $$\boxed{\gamma_{\text{rev}} := \begin{cases} \dfrac{\|v_1\|_h^2}{\|v_1\|_h^2 + \frac{\tau^2}{4}\|v_2\|_h^2} \in (0, 1] & \text{if } \|v_1\|_h^2 > 0, \\[6pt] 0 & \text{if } \|v_1\|_h^2 = 0, \end{cases} \qquad Z' := Z + \gamma_{\text{rev}}\big(\tau v_1 + \tfrac{\tau^2}{2} v_2\big).}$$
   *(Zero-branch unified to `0` across all docs per `R1-N02`! Exact $\|Z'\|_h^2 = \|Z\|_h^2$ ∀`τ > 0`, 2nd-order `order = 2.000/2.003`, preserves every linear invariant subspace.)*
2. **Rank-2 Rational Cayley Rotation (for orthogonal $u\perp v$, any $w$, $d = 1 + s^2\|u\|_h^2\|v\|_h^2 \ge 1$):**
   $$\Phi^{\text{rk2}}_{\text{Cay}}(u, v; s)(w) := w + \frac{2s}{1 + s^2\|u\|_h^2\|v\|_h^2}\Big[\big(\langle u, w\rangle_h - s\|u\|_h^2\langle v, w\rangle_h\big)v - \big(\langle v, w\rangle_h + s\|v\|_h^2\langle u, w\rangle_h\big)u\Big].$$
   Exact $\|w'\|_h^2 = \|w\|_h^2$ over `RatQ`, zero `sqrt`, preserves every linear invariant subspace.

### 2.3 Hybrid 4-Stage Operator-Split Time-Stepper `(S1) → (S2a) → (S3) → (S4a + S4b/S2b + S4c)`

#### Stage `(S1)` — Resolved Ideal MHD (Exact Spectral `i k`, Guarded RRK4 + Fallback)
Compute RK4 increment $\Delta\bar{z} = \frac{\tau}{6}(k_1 + 2k_2 + 2k_3 + k_4)$ using exact spectral $\mathcal{R}_{\text{MHD}}$ (`0%` dispersion error!).
- **Zero-norm guard (`R1-B11`):** If $\|\bar{z}^n\|_h^2 == 0$: return $\bar{z}^{(1)} = 0$, $\tau_{\text{step}} = \tau$, `fb = False`.
- Set $\gamma_n := -2\langle \bar{z}^n, \Delta\bar{z}\rangle_h / \|\Delta\bar{z}\|_h^2$ (else $1$ if $\|\Delta\bar{z}\|_h^2 \le \varepsilon_{\text{zero}}$).
- If $\gamma_n \in [0.5, 1.5]$: $\bar{z}^{(1)} = \bar{z}^n + \gamma_n\Delta\bar{z}$, $\tau_{\text{step}} = \gamma_n\tau$ (4th-order, exact $\bar{E}^{(1)} = \bar{E}^n$, `div_spec = 0`).
- Else: Rank-2 Rational Cayley-Ideal fallback $\bar{z}^{(1)} = \Phi^{\text{rk2}}_{\text{Cay}}(\bar{z}^n, k_1; \frac{\tau}{2\|\bar{z}^n\|_h^2})(\bar{z}^n)$, $\tau_{\text{step}} = \tau$ (exact $\bar{E}^{(1)} = \bar{E}^n$, `div_spec = 0` ∀$\tau > 0$; **`s1_fallback_count == 0` hard-asserted on headline `R1–R4`**!).

#### Stage `(S2a)` — Zero-FFT Curl-Potential Local-Reservoir Skew Relaxation-RK2 (`#265(1)`, `R1-B01`)
On $Z^{(1)} = (\bar{\mathbf{u}}^{(1)}, \bar{\mathbf{b}}^{(1)}, r^{(1)})$ with canonical $r^{(1)}(\mathbf{x}) = +\sqrt{2 e_{\text{sgs}}^{(1)}(\mathbf{x})} \ge 0$ *(re-absorbing any prior `fp32` `√` round-down residual $e_{\text{rem}} = e_{\text{sgs}} - \frac{1}{2}r^2 \ge 0$ at step start — `R1-J09`!)*, evaluate frozen $\mathrm{Pin}(3)$-equivariant, $\Delta_{\text{cut}}$-scaled axial momentum potential $\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}}$ (parity $+$) and polar EMF $\hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}}$ (parity $-$) [both in velocity units $LT^{-1}$, seeded by the Germano–Leonard lift §3.2!]:
$$\mathcal{A}_\theta := \begin{pmatrix} 0 & 0 & \mathcal{B}_u \\ 0 & 0 & \mathcal{B}_b \\ -\mathcal{B}_u^\top & -\mathcal{B}_b^\top & 0 \end{pmatrix}, \qquad \mathcal{B}_u r := \nabla_h\times\!\big(r\,\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}}\big), \qquad \mathcal{B}_b r := \nabla_h\times\!\big(r\,\hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}}\big).$$
- **Exact discrete local adjoint:** $(-\mathcal{B}_u^\top\bar{\mathbf{u}} - \mathcal{B}_b^\top\bar{\mathbf{b}})(\mathbf{x}) = -\bar{\boldsymbol{\omega}}_h(\mathbf{x})\cdot\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}}(\mathbf{x}) - \bar{\mathbf{j}}_h(\mathbf{x})\cdot\hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}}(\mathbf{x})$ (both true scalars $+$!).
- **Zero FFTs, exact `div_FD`-free increments:** $\nabla_h\cdot(\bar{\mathbf{u}}^{(2)} - \bar{\mathbf{u}}^{(1)}) = 0$ and $\nabla_h\cdot(\bar{\mathbf{b}}^{(2)} - \bar{\mathbf{b}}^{(1)}) = 0$ identically!
- **Integrate with 2-matvec Skew Relaxation-RK2** (§2.2(1)): $E_{\text{tot}}^{(2)} = E_{\text{tot}}^{(1)}$, $e_{\text{sgs}}^{(2)}(\mathbf{x}) := \frac{1}{2}(r^{(2)}(\mathbf{x}))^2 \ge 0$, $s_{\text{irr}}^{(2)} = s_{\text{irr}}^{(1)}$!
- **Quiet-voxel precision (`R1-B11`):** At voxels with $r(\mathbf{x}) = 0$, the **$O(\tau)$** backscatter flux into $(\bar{\mathbf{u}}, \bar{\mathbf{b}})$ is identically **`0.00e+00`** ($v_{1,u} = v_{1,b} = 0$); the **$O(\tau^2)$** term $v_{2,u} = \nabla_h\times(-(\bar{\boldsymbol{\omega}}_h\cdot\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}} + \bar{\mathbf{j}}_h\cdot\hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}})\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}})$ can perform conservative forward absorption from active $(\bar{\mathbf{u}}, \bar{\mathbf{b}})$ into $r$ (exact $\Delta E_{\text{tot}} = 0$).

#### Stage `(S3)` — Zero-FFT Curl-Curl PSD Metric Damping, `4/h_grid²` Shared `τ_eff` & Local Deposit (`R1-B04`, `R1-B10`)
Define symmetric PSD curl-curl dissipation on $\bar{z}^{(2)} = (\bar{\mathbf{u}}^{(2)}, \bar{\mathbf{b}}^{(2)})$:
$$D_u\bar{\mathbf{u}} := \nabla_h\times\!\big(\boldsymbol{\nu}_{\omega,\theta}(\mathbf{x})\,\nabla_h\times\bar{\mathbf{u}}\big), \qquad D_b\bar{\mathbf{b}} := \nabla_h\times\!\big(\boldsymbol{\eta}_\theta(\mathbf{x})\,\nabla_h\times\bar{\mathbf{b}}\big),$$
with PSD $\boldsymbol{\nu}_{\omega,\theta} = \Delta_{\text{cut}}^2\omega_\Delta B_u B_u^\top \succeq 0$, $\boldsymbol{\eta}_\theta = \Delta_{\text{cut}}^2\omega_\Delta B_b B_b^\top \succeq 0$ (zero FFTs, exact `div_FD`-free increments!).

- **Lean-Identical, `N`-Independent Pure-`OrderedField` Spectral Bound (`R1-B04` — Eliminates `32,768×` Freeze!):**
  By $(a - b)^2 \le 2(a^2 + b^2)$ and periodic shift summation, **$\|\nabla_h\times\mathbf{f}\|_h^2 \le \frac{4}{h_{\text{grid}}^2}\|\mathbf{f}\|_h^2$** identically over `OrderedField R` (verified `max ratio = 0.2569 ≤ 1.0`, §8 Check #2!). Using $\lambda_{\max}(BB^\top) \le \operatorname{tr}(BB^\top)$ (zero `sqrt`/`eig`):
  $$\boxed{\Lambda_{\max} := \frac{4}{h_{\text{grid}}^2}\max_{\mathbf{x}\in\Lambda}\max\!\big(\operatorname{tr}(\boldsymbol{\nu}_{\omega,\theta}(\mathbf{x})),\; \operatorname{tr}(\boldsymbol{\eta}_\theta(\mathbf{x}))\big) \ge \lambda_{\max}(D_\theta), \qquad \tau_{\text{eff}} := \frac{\tau_{\text{step}}}{1 + \tau_{\text{step}}\Lambda_{\max}}.}$$
  **ONE shared $\tau_{\text{eff}}$** governs both $\bar{\mathbf{u}}$ and $\bar{\mathbf{b}}$ identically in Lean `mhdS3LocalDissStep`, PyTorch, and `sm_90` CUDA! (Note $\Delta_{\text{cut}}^2 / h_{\text{grid}}^2 = (N/(2k_c))^2 \approx 2.5$ is resolution-invariant!)
- **Update & Cancellation-Free `double[6]` (FP64) Reduction (`R1-B10`):**
  $$\bar{z}^{(3)} := \bar{z}^{(2)} - \tau_{\text{eff}}\,D_\theta\,\bar{z}^{(2)}, \qquad d_{\text{loc}}(\mathbf{x}) := \bar{\boldsymbol{\omega}}_h^\top\boldsymbol{\nu}_{\omega,\theta}\bar{\boldsymbol{\omega}}_h + \bar{\mathbf{j}}_h^\top\boldsymbol{\eta}_\theta\bar{\mathbf{j}} \ge 0,$$
  $$I_{\text{loc}} := h_{\text{grid}}^3\sum_{\mathbf{x}} d_{\text{loc}}(\mathbf{x}), \qquad \Delta E_{\text{diss}} := \tau_{\text{eff}}\,I_{\text{loc}} - \tfrac{1}{2}\tau_{\text{eff}}^2\,\|D_\theta\bar{z}^{(2)}\|_h^2 \ge \tfrac{1}{2}\tau_{\text{eff}}\,I_{\text{loc}} \ge 0,$$
  computed strictly in **FP64 (`double[6]`)** (never naive FP32 `E2 - E3`, which suffers **`8.0%`** cancellation error at `τ_eff = 1e-3, ν = 1e-5` [`ad-r1-math` Check C] and **`21.9%`** at `32³`, `ν = 1e-5` [`ma-compile`], vs **`3.40e-10`** rel err with this `double[6]` cancellation-free formula!).
- **Strictly Local Deposit & Canonical Non-Negative `r` + `SafeSqrt` (`R1-B01`, `R1-B11`, `R1-J09`):**
  $$\rho_{\text{diss}} := \begin{cases} \Delta E_{\text{diss}} / I_{\text{loc}} \in [\frac{1}{2}\tau_{\text{eff}},\, \tau_{\text{eff}}] & I_{\text{loc}} > 0 \\ 0 & I_{\text{loc}} = 0 \end{cases}, \qquad e_{\text{sgs}}^{(3)}(\mathbf{x}) := e_{\text{sgs}}^{(2)}(\mathbf{x}) + \rho_{\text{diss}}\,d_{\text{loc}}(\mathbf{x}) \ge e_{\text{sgs}}^{(2)}(\mathbf{x}) \ge 0,$$
  $$r^{(3)}(\mathbf{x}) := \mathrm{SafeSqrt}\big(2 e_{\text{sgs}}^{(3)}(\mathbf{x})\big) \ge 0, \qquad s_{\text{irr}}^{(3)} := s_{\text{irr}}^{(2)} + \Delta E_{\text{diss}} \ge s_{\text{irr}}^{(2)}.$$
  - **`SafeSqrt` contract (`R1-B11`):** Forward returns exact $+\sqrt{2e}$; backward uses $\partial r/\partial e = (2e + \varepsilon_r^2)^{-1/2}$ with $\varepsilon_r := 10^{-6} U_{\text{rms}}$ (`train`-only `U_rms`!). Exact backward relative error $\mathrm{rel\_err} = 1 - (1 + \varepsilon_r^2/(2e))^{-1/2} \approx \varepsilon_r^2/(4e)$: **`1.0e-11` at $e=2.5\text{e-}2$**, `2.5e-9` at $10^{-4}$, `2.5e-7` at $10^{-6}$, `2.49e-3` at $10^{-10}$, `86%` at $10^{-14}$ (verified §8, Check #4!).
  - **Curl-curl vs strain-rate disclosure (`R1-J06`):** Identical for constant $\nu$ (`2.47e-16`), **but** for 90%-modulated $\nu(\mathbf{x})$ pointwise force differs by `25.3%` and `2|S|²` vs `|ω|²` differs by `750%` of mean `|ω|²` (global integral identical) — curl-curl deposits $\delta e_{\text{sgs}}(\mathbf{x})$ in vortex cores rather than irrotational strain stagnation points.
  - **Optional `(S3b)` conservative `r`-advection:** Skew-split $-\frac{1}{2}(\bar{\mathbf{u}}\cdot\nabla_h r + \nabla_h\cdot(\bar{\mathbf{u}} r))$ integrated via Skew-RRK2 (exact $\|r'\|_h^2 = \|r\|_h^2$); pair `r ← |r|` with `SafeSqrt(r²)` during training (`R1-N03`).

#### Stage `(S4)` — Fused 1-FFT-Pair Projection Cleanup + `(S2b)` Craya–Herring + Spectral Crank–Nicolson (`R1-B02`, `R1-J07`)
All three sub-steps share **one single forward/inverse FFT pair (`0` extra FFTs!)**:
- **`(S4a)` Orthogonal Spectral Cleanup $\mathcal{P}_{\text{clean}} := \mathcal{P}_{2/3}\mathbb{P}_{\text{spec}}$:** Eliminates all `[N/3, N/2]` high-$k$ / Nyquist energy injected by physical-space `(S2a)/(S3)` (**`0.00%` post-step pile-up**, `‖div_spec‖_∞ < 1e-12`!). Exact projected energy $\Delta E_{\text{proj}} := \frac{1}{2}(\|\bar{z}^{(3)}\|_h^2 - \|\mathcal{P}_{\text{clean}}\bar{z}^{(3)}\|_h^2) = \frac{1}{2}\|(I - \mathcal{P}_{\text{clean}})\bar{z}^{(3)}\|_h^2 \ge 0$ enters monotone ledger **$Q_{\text{filt}}^{n+1} := Q_{\text{filt}}^n + \Delta E_{\text{proj}} \ge Q_{\text{filt}}^n$** (`P0` gate: `Q_filt / ΔE_diss < 1%`!).
- **`(S4b)` Optional `(S2b)` Mode-Wise Craya–Herring Helical Rational Cayley Rotation:** Uses exact spectral $\mathbf{k}$ and **pole-free antipodal gauge** (`R1-J07`): at $k_x = k_y = 0, k_z \neq 0$, $\mathbf{e}_1(\mathbf{k}) = \mathrm{sgn}(k_z)\hat{\mathbf{x}}, \mathbf{e}_2(\mathbf{k}) = \hat{\mathbf{y}}$; elsewhere $\mathbf{e}_1(\mathbf{k}) = (\mathbf{k}\times\hat{\mathbf{z}})/\|\mathbf{k}_\perp\|, \mathbf{e}_2(\mathbf{k}) = \hat{\mathbf{k}}\times\mathbf{e}_1(\mathbf{k})$ (guarantees $\mathbf{e}_1(-\mathbf{k})=-\mathbf{e}_1(\mathbf{k})$, $\mathbf{e}_2(-\mathbf{k})=+\mathbf{e}_2(\mathbf{k})$, $\mathbf{e}_+(-\mathbf{k})=-\overline{\mathbf{e}_+(\mathbf{k})}$!). Rotates each $(u_s(\mathbf{k}), b_s(\mathbf{k}))$ by rational $c_s(\xi) = \frac{1-a_s(\xi)^2}{1+a_s(\xi)^2}$, $d_s(\xi) = \frac{2a_s(\xi)}{1+a_s(\xi)^2}$ using odd-in-parity pseudoscalar angles $a_s(\xi)$ ($P: a_+\mapsto -a_-$; chiral-dispersive per §0.3!).
- **`(S4c)` Spectral Crank–Nicolson:** Using exact full $\|\mathbf{k}\|^2$: $c_u(\mathbf{k}) = \frac{1-\frac{1}{2}\tau_{\text{step}}\nu\|\mathbf{k}\|^2}{1+\frac{1}{2}\tau_{\text{step}}\nu\|\mathbf{k}\|^2}$, $c_b(\mathbf{k}) = \frac{1-\frac{1}{2}\tau_{\text{step}}\eta\|\mathbf{k}\|^2}{1+\frac{1}{2}\tau_{\text{step}}\eta\|\mathbf{k}\|^2}$ ($c_{u,b}^2 \le 1$ ∀$\tau > 0$); deposits $\Delta E_{\text{mol}} \ge 0$ into $Q_{\text{mol}}^{n+1} = Q_{\text{mol}}^n + \Delta E_{\text{mol}}$.

### 2.4 Global-in-Time Non-Blow-Up (`B8` Unforced & `B8b` Forced) & Hybrid Divergence Distinction (`R2-PA-02`, `R2-PA-04`)

Composing `(S1) → (S2a) → (S3) → (S4a + S4b + S4c)` (instantiated concretely by Lean theorem **`mhd_full_4stage_valid`**, where `div_FD` holds on zero-FFT `(S2a)/(S3)` increments while `div_spec` is enforced at every step boundary `t_n` by `(S1)/(S4a)`, with energy composing across hybrid stages via Parseval + `orthProj_energy_nonincreasing`!) gives, for **all** $n \in \mathbb{N}$, **all** $\tau_n > 0$, **all** $\theta$, and any $e_{\text{sgs},0}(\mathbf{x}) \ge 0$, $\nabla_{\text{spec}}\cdot\bar{\mathbf{u}}_0 = \nabla_{\text{spec}}\cdot\bar{\mathbf{b}}_0 = 0$:
$$E_{\text{tot}}(t_n) + Q_{\text{mol}}(t_n) + Q_{\text{filt}}(t_n) = E_{\text{tot}}(0), \qquad e_{\text{sgs}}(t_n, \mathbf{x}) \ge 0, \qquad Q_{\text{mol}}, Q_{\text{filt}} \text{ non-decreasing},$$
$$\boxed{\|\bar{\mathbf{u}}(t_n)\|_h^2 + \|\bar{\mathbf{b}}(t_n)\|_h^2 \le 2\,E_{\text{tot}}(0) \quad \text{AND} \quad \nabla_{\text{spec}}\cdot\bar{\mathbf{u}}(t_n) = \nabla_{\text{spec}}\cdot\bar{\mathbf{b}}(t_n) = 0 \qquad \forall n \in \mathbb{N}.}$$
- **Regime Alignment (`R2-PA-02`):**
  - **Exact unforced `B8`:** Verified directly on the dedicated **unforced spun-up helical inverse-cascade subset `R1_decay`** ($\mathbf{f} \equiv 0$, initial helical peak straddling $k_0 \in [7, 12]$, $\sigma_m = \pm 0.95$) and decaying control `R4`.
  - **Forced steady `R1` & `OOD-3` (`B8b`):** Uses **resolved helical forcing $k_f \in [6, 8]$** (strictly $< k_c = 10 < 21$ on **both** `32³` and `64³`, identical $\bar{\mathbf{f}}$ fed to DNS, `B0–B7`, and v2, sign-balanced $\sigma_m \in \{+0.95, -0.95\}$, spun-up $t=0$ states; Kessar–Balarac–Plunian *PoP* 2016!). With bounded solenoidal forcing $\|\bar{\mathbf{f}}^n\|_h \le F_{\max}$, **`B8b` (`mhd_les_forced_energy_budget`) guarantees the finite-horizon linear $O(T_n)$ energy bound** $\sqrt{2 E_{\text{tot}}(t_n)} \le \sqrt{2 E_{\text{tot}}(0)} + T_n F_{\max}$ *(NOT a time-uniform absorbing ball when `(S2a)` reservoir exchange is active in `OOD-3` — a uniform absorbing ball $\sqrt{2\bar{E}(\bar{z}^n)} \le \rho_{\text{CN}}^n\sqrt{2\bar{E}(\bar{z}^0)} + \frac{\tau F_{\max}}{1 - \rho_{\text{CN}}}$ holds only with `(S2a)` disabled/bounded and $\nu, \eta > 0$ on $1 \le \|\mathbf{k}\| \le k_c$!)*.

---

## 3. Buckingham-$\Pi$ Dimensionless Scaling, Germano–Leonard Lift & Cold-Start Reservoir

### 3.1 Dimensionless Variables & Bounded Saturating Groups (`R1-B11`, `R1-J05`, `R1-J08`)

$$\omega_\Delta(\mathbf{x}) := \sqrt{2\|\bar{\mathbf{S}}_h\|_F^2 + \|\bar{\boldsymbol{\omega}}_h\|^2 + \|\bar{\mathbf{j}}_h\|^2 + \frac{q_{\text{Germ}}^2}{h_{\text{grid}}^2} + \epsilon_\Delta^2}, \qquad U_\Delta(\mathbf{x}) := \sqrt{e_{\text{sgs}}(\mathbf{x}) + \Delta_{\text{cut}}^2\omega_\Delta(\mathbf{x})^2},$$
with `train`-only floor $\epsilon_\Delta > 0$ (`R1-J05`; guarantees $U_\Delta \ge \Delta_{\text{cut}}\epsilon_\Delta > 0$ strictly without a separate $+\epsilon_U^2$!), **bounded saturating Reynolds/Prandtl numbers** (strictly in $[0, 1)$ for zero-shot `2×–4× Re` OOD!):
$$s_{Re} := \frac{\Pi_{Re}}{1 + \Pi_{Re}}, \quad \Pi_{Re} = \frac{\Delta_{\text{cut}}^2\omega_\Delta}{\nu + \epsilon_\nu}; \qquad s_{Rm} := \frac{\Pi_{Rm}}{1 + \Pi_{Rm}}, \quad \Pi_{Rm} = \frac{\Delta_{\text{cut}}^2\omega_\Delta}{\eta + \epsilon_\eta}; \qquad s_{\mathrm{Pm}} := \frac{\mathrm{Pm}}{1 + \mathrm{Pm}},$$
normalized radial spectral shells $\xi := |\mathbf{k}|/k_c \in [0, 1]$, **`dev(sym(∇_h b))/ω_Δ`** (`R1-N04`), and magnetic stress **`M_b := dev(b⊗b)/U_Δ²`** (`R1-J08`). Output prefactors: $\boldsymbol{\nu}_{\omega,\theta} = \Delta_{\text{cut}}^2\omega_\Delta\hat{\boldsymbol{\nu}}_{\omega,\theta}$, $\boldsymbol{\eta}_\theta = \Delta_{\text{cut}}^2\omega_\Delta\hat{\boldsymbol{\eta}}_\theta$, $\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}} = \Delta_{\text{cut}}\omega_\Delta\tilde{\boldsymbol{\Psi}}_\theta^{\text{rev}}$, $\hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}} = \Delta_{\text{cut}}\omega_\Delta\tilde{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}}$.

### 3.2 Exact 1-Voxel SMEM Germano–Leonard Scale-Similarity Lift & Cold-Start `e_sgs,0` (`#264–#265`, `R1-B01`, `R1-B11`)

Separable discrete binomial test filter $\mathcal{G} := (\frac{1}{4}, \frac{1}{2}, \frac{1}{4})^{\otimes 3}$ (`0` extra FFTs, `0` extra HBM, `100%` `RatQ`-safe):
$$\mathbf{L}_{\text{Germ}}^u := \operatorname{dev}\!\Big(\mathcal{G}(\bar{\mathbf{u}}\otimes\bar{\mathbf{u}} - \bar{\mathbf{b}}\otimes\bar{\mathbf{b}}) - (\mathcal{G}\bar{\mathbf{u}}\otimes\mathcal{G}\bar{\mathbf{u}} - \mathcal{G}\bar{\mathbf{b}}\otimes\mathcal{G}\bar{\mathbf{b}})\Big), \qquad \boldsymbol{\mathcal{L}}_{\text{Germ}}^{\mathcal{E}} := \mathcal{G}(\bar{\mathbf{u}}\times\bar{\mathbf{b}}) - \mathcal{G}\bar{\mathbf{u}}\times\mathcal{G}\bar{\mathbf{b}},$$
$$q_{\text{Germ}}^2(\mathbf{x}) := \sum_{\boldsymbol{\delta}\in\{-1,0,1\}^3} w_{\boldsymbol{\delta}}\Big(\big|\bar{\mathbf{u}}(\mathbf{x}+\boldsymbol{\delta}h_{\text{grid}}) - \mathcal{G}\bar{\mathbf{u}}(\mathbf{x})\big|^2 + \big|\bar{\mathbf{b}}(\mathbf{x}+\boldsymbol{\delta}h_{\text{grid}}) - \mathcal{G}\bar{\mathbf{b}}(\mathbf{x})\big|^2\Big) \ge 0,$$
where $w_{\boldsymbol{\delta}} = w_{\delta_x} w_{\delta_y} w_{\delta_z}$ ($w_0 = \frac{1}{2}, w_{\pm 1} = \frac{1}{4}$, $\sum w_{\boldsymbol{\delta}} = 1$) — algebraically identical to $\mathcal{G}(|\bar{\mathbf{u}}|^2 + |\bar{\mathbf{b}}|^2) - |\mathcal{G}\bar{\mathbf{u}}|^2 - |\mathcal{G}\bar{\mathbf{b}}|^2$, manifestly non-negative, and immune to FP32 catastrophic cancellation under large constant $\mathbf{U}_0$ boosts (`R2-PA-08`)!
- **Filter-width accuracy (`R1-B11`):** 1D variance $\sigma_{\mathcal{G}}^2 = \frac{1}{2}h_{\text{grid}}^2$ (top-hat width $\sqrt{6}\,h_{\text{grid}}$, leading Clark coefficient $\frac{1}{2}h_{\text{grid}}^2$). Ratio $\sqrt{2}$ holds **only** for $\mathcal{G}\circ\mathcal{G}$ vs $\mathcal{G}$ — NOT relative to sharp-spectral cutoff $k_c$! $\mathcal{G}$ is a fixed dimensionless grid-index discrete test filter (identical on `32³` and `64³`).
- **Universal Nyquist-safe bounds:** Normalized by $h_{\text{grid}}^2\omega_\Delta^2 \ge q_{\text{Germ}}^2$, $\|\tilde{\mathbf{L}}_{\text{Germ}}^u\|_F \le 1$ (tight empirical `0.7071`) and $\|\tilde{\boldsymbol{\mathcal{L}}}_{\text{Germ}}^{\mathcal{E}}\|_2 \le \frac{1}{2}$ (tight `0.5000`).
- **Yoshizawa/Leonard Cold-Start Reservoir (`#265(2)`, zero DNS leakage!):**
  $$e_{\text{sgs},0}(\mathbf{x}) := c_e\,\Delta_{\text{cut}}^2\omega_\Delta(\mathbf{x})^2 + \tfrac{1}{2}c_q\,q_{\text{Germ}}(\mathbf{x})^2 \ge 0 \qquad (c_e = 0.05,\; c_q = 0.5).$$

---

## 4. Internal Non-Local Equilibrium Coupling Core (Zero `K = 3 → 32` Drift)

Inside `L_θ, M_θ`, latent unit bivector spinors $M = (M_{\mathbf{x}, c}) \in (S^2_r)^{N^3\times C}$ ($r=1$) evolve via exact rational Rodrigues–Cayley steps ($\boldsymbol{\omega}_i = \gamma\mathbf{h}_i + \tilde{\alpha}_i(\mathbf{m}_i\times\mathbf{h}_i)$, $\mathbf{h}_i = -\nabla_{\mathbf{m}_i}\mathcal{F}_\theta(M)$, $\Delta t = 2h_i$, $d_i = 1 + h_i^2\|\boldsymbol{\omega}_i\|^2 \ge 1$):
$$\mathrm{Cay}(h_i, \Omega_i, M_i) = \left(0,\; \mathbf{m}_i + \frac{2h_i}{1 + h_i^2\|\boldsymbol{\omega}_i\|^2}\Big(\boldsymbol{\omega}_i\times\mathbf{m}_i + h_i\,\boldsymbol{\omega}_i\times(\boldsymbol{\omega}_i\times\mathbf{m}_i)\Big)\right).$$

- **Theorem 4.1 (Smooth, Zero-Backtracking, Zero-`sqrt` Discrete Lyapunov Bound — `R1-J08`):**
  Replacing `max(0, x)` by the smooth $C^\infty$ upper bound $\mathrm{softplus}(x; \beta) = \beta^{-1}\log(1 + e^{\beta x}) > \max(0, x)$ ($\eta = \frac{1}{2}$), set:
  $$h_{\max, i} := \frac{\tilde{\alpha}_i(1 - \eta)}{\tilde{\alpha}_i^2\,\mathrm{softplus}(\langle\mathbf{m}_i, \mathbf{h}_i\rangle; \beta) + L^+_{\mathcal{F}}\big(\gamma^2 + \tilde{\alpha}_i^2 r_i^2\big)}, \qquad h_{\text{omg}, i} := \frac{2}{1 + \|\boldsymbol{\omega}_i\|^2}, \qquad h_i := \big(h_{\text{nom}}^{-1} + h_{\max, i}^{-1} + h_{\text{omg}, i}^{-1}\big)^{-1}.$$
  Then $\mathcal{F}_\theta(M') - \mathcal{F}_\theta(M) \le -\eta\tilde{\alpha}_{\min}\sum_i h_i\|\mathbf{m}_i\times\mathbf{h}_i\|^2 \le 0$ unconditionally (zero `no_grad` backtracking!).
- **PSD Spectral Coupling (`R1-J08`):** Parameterize multi-scale radial coupling as **$W_{\text{spec}}(\xi) = U(\xi)^\top U(\xi) \succeq 0$** ($\xi = |\mathbf{k}|/k_c$) so **$L^+_{\text{spec}} \equiv 0$ identically** (zero $\lambda_{\min}$ estimation error, grid-size $N$-invariant!). Local symmetric stencil contributes $L^+_{\text{loc}} \le \max_i\sum_{j\in\mathcal{N}(i)} |w_{ij}|\,\|U_{ij}\|_2$; external MHD lift contributes $L^+_{\text{ext}} = 0$.
- **Fixed-Point Coincidence, Safeguarded Anderson-DEQ & Readout Invariance:** $\Phi(M) = M \iff [M_i, H_i(M)] = 0\;\forall i$ (zero $\pi$-wrap); exact tangent-space Jacobian $J_{\Phi,T} = I_{2S} + 2h^*(I_{2S} - h^*\gamma KJ_S)^{-1}(\gamma RJ_S - \tilde{\alpha} R^2)\mathcal{H}_{\mathcal{M}}$ *(Phase 1 quadratic benchmark: `JT_err = 9.96e-10`; to be re-measured on MHD DEQ in P0/P3 — `R1-N01`!)*; safeguarded Anderson-DEQ ($m_{\text{aa}}\in\{3..5\}$, sphere retraction, accept iff $\mathcal{F}(M_{\text{try}}) \le \mathcal{F}(M_{\text{plain}})$; *Phase 1 benchmark: `3.68×` speedup, `87` vs `320` iters — re-measure on MHD DEQ in P0/P3!*) + $m$-step phantom gradient / tangent-projected adjoint; multi-horizon + $\lambda_{\text{eq}}$ + $\lambda_{\text{stab}}$ + $\lambda_W\|W_R\|_F^2$ objective + real-analytic Łojasiewicz convergence $\lim_{K\to\infty} R_\phi(M^{(K)}) = R_\phi(M^*)$.

---

## 5. Conservation-Preserving `Operator ⊥ Sparse-Routing` Gates & Two-Generator Anchor

- **Gate C2 (Shock / Current-Sheet Sparse Mask — Exact Under Hard Top-$k$):** Scaling PSD $\Lambda_\theta(\mathbf{x}) \leftarrow g(\mathbf{x})\Lambda_\theta(\mathbf{x})$ in `(S3)` and $(\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}}, \hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}}) \leftarrow g(\mathbf{x})(\hat{\boldsymbol{\Psi}}_\theta^{\text{rev}}, \hat{\boldsymbol{\mathcal{E}}}_\theta^{\text{rev}})$ in `(S2a)` for any $\mathrm{Pin}(3)$-invariant $g(\mathbf{x}) \in [0, 1]$ (even discontinuous $\{0, 1\}$ top-$k$) preserves $\Delta E_{\text{tot}} = 0$, $\Delta E_{\text{diss}} \ge 0$, and `div_FD`-free increments identically!
- **Gate C1 / C3:** Condition external field $h_{\text{ext}}$ ($L^+_{\text{ext}} = 0$) on bounded $(s_{Re}, s_{Rm}, s_{\mathrm{Pm}})$ and keep diagnostics strictly post-DEQ.
- **Continuous Spin–Bath GENERIC Anchor:** With $z = (M, s)$, $E = E_{\text{int}} + U(s)$, $S = s$, $T = U'(s) > 0$, $G_i w = (D_i w, -\frac{1}{T}\langle D_i H_i, w\rangle)$, $\mathcal{L} = \mathrm{blkdiag}(\frac{\gamma}{2}D_i, 0)$, $\mathcal{M} = \sum_i \frac{\tilde{\alpha}_i}{4} T G_i G_i^\top \succeq 0$ yields $\mathcal{L}^\top = -\mathcal{L}$, $\mathcal{L}\nabla S = 0$, $\mathcal{M}\nabla E = 0$, $\dot{E} = 0$, $\dot{S} \ge 0$, and Casimir invariance $C_i = \frac{1}{2}\|M_i\|^2$ identically.

---

## 6. 1-to-1 Implementation & Quad-Kernel Lean 4 Theorem Map (`111` Active Theorems)

```text
Algorithm 1: HybridMetriplecticMHD3DLESStep(u, b, e_sgs, s_irr, Q_mol, Q_filt, tau, nu, eta, k_c)
  1. [S1] Exact spectral (i k) P_{2/3} RRK4 on (u, b):
          If ||z||_h^2 == 0: u1,b1 = 0,0; tau_step = tau
          Else if 0.5 <= gamma_n <= 1.5: u1,b1 = z + gamma_n*dz; tau_step = gamma_n*tau
          Else: Rank-2 Rational Cayley-Ideal fallback [assert s1_fallback_count == 0 in R1-R4!]
  2. [Lift & DEQ] Compute G=(1/4,1/2,1/4)^3 Germano-Leonard (L^u, L^E, q_Germ^2), omega_Delta, U_Delta,
          saturating (s_Re, s_Rm, s_Pm); run Anderson-DEQ (W_spec = U^T U >= 0, softplus h_max) ->
          Psi_rev, E_rev, nu_omega = B_u B_u^T, eta_sgs = B_b B_b^T, optional Gate C2 g(x) in [0,1].
          r1 = SafeSqrt(2 * e_sgs)  [canonical r >= 0; re-absorbs any prior fp32 sqrt residual!]
  3. [S2a] Zero-FFT central-FD curl_h Skew-RRK2 on Z=(u1, b1, r1) [gamma_rev=0 if ||v1||^2==0]:
          B_u r = curl_h(r * Psi_rev), B_b r = curl_h(r * E_rev), adj = -w_h.Psi_rev - j_h.E_rev
          -> (u2, b2, r2), e_sgs2 = 0.5 * r2^2  [exact E_tot2 == E_tot1, div_FD increments == 0]
  4. [S3] Zero-FFT curl-curl PSD D_u = curl_h(nu_w curl_h), D_b = curl_h(eta_sgs curl_h):
          Lambda_max = (4 / h_grid^2) * max_x max(tr nu_w, tr eta_sgs)  [Lean-identical!]
          tau_eff = tau_step / (1 + tau_step * Lambda_max)              [ONE shared tau_eff!]
          u3, b3 = u2 - tau_eff * Du, b2 - tau_eff * Db
          In double[6] (FP64): I_loc, Dz_sq = ||D z2||^2, dE_diss = tau_eff*I_loc - 0.5*tau_eff^2*Dz_sq
          rho_diss = dE_diss / I_loc (0 if I_loc == 0) in [0.5*tau_eff, tau_eff]
          e_sgs3 = e_sgs2 + rho_diss * d_loc(x);  s_irr3 = s_irr + dE_diss
  5. [S4] Fused 1-FFT-pair:
          (S4a) P_clean = P_{2/3} P_spec; Q_filt += 0.5*(||z3||^2 - ||P_clean z3||^2)  [>= 0, 0% high-k]
          (S4b) Optional pole-free Craya-Herring S2b chiral Cayley rotation (exact spectral k)
          (S4c) Spectral Crank-Nicolson (exact ||k||^2); Q_mol += dE_mol >= 0
  6. Return (u_next, b_next, e_sgs3, s_irr3, Q_mol_next, Q_filt_next)
```

| Spec Component | Lean 4 Theorem (`lean_theorem_spec.md`, Quad-Kernel `111` Active) | Exact Sync Guarantee |
| :--- | :--- | :--- |
| §0.1 `B_k=(e32,e13,e21)`, `j=+∇⌋B` | `B6`: `mhd_cl30_grade_parity_equivariance` | Exact 8D `Cl30` |
| §2.2 Skew-RRK2 (`γ_rev=0` if `v1=0`) | `skewRelaxRK2_gamma_bounds`, `skewRelaxRK2_norm_preserving` | Exact `RatQ` isometry |
| §2.3 `(S3)` `4/h_grid²` + shared `τ_eff` | `centralDiff1D_normSq_le`, `curl_h_normSq_le`, `mhd_s3_curlCurl_bound`, `mhd_s3_rho_diss_bounds` | **Zero `O(N)` gap** (`R1-B04`) |
| §2.3 `(S4a)` `P_clean` → `Q_filt ≥ 0` | `orthProj_energy_nonincreasing` | Exact `RatQ` energy balance |
| §2.3 `(S1→S2a→S2b→S3→S4)` full step | `mhd_full_4stage_valid`, `B8`: `mhd_les_global_non_blowup` (+ `B8b`) | Concrete `ValidMhdStep` (`div u = div b = 0`) |
| §2.3 `(S2a)` vs `(S2b)` backscatter | `B9`: `mhd_reversible_backscatter_helicity_neutral` (`S2b` only; `S2a` ΔE=0 + `Π<0`) | Honest scope (`R1-J09`) |
| §4.1 `softplus` Lyapunov + fixed-point | `cayley_rodrigues_equiv`, `discrete_cayley_lyapunov_descent`, `discrete_fixed_point_iff` | Exact `OrderedField R` |

---

## 7. Independent `float64` Numerical Witness Verification (Round 2 Patched)

| Check | Identity / Simulation Verified | Measured Result (`float64`) |
| :---: | :--- | :--- |
| **1** | Dorst left contractions: `j = +∇⌋B` vs `∇×b`; `j⌋B` vs `j×b`; `B⌋j` | `err=0.00e+00`, `err=0.00e+00`, **`B⌋j={}`** |
| **2** | Pure-`OrderedField` `curl_h` bound `‖curl_h f‖² ≤ (4/h_grid²)‖f‖²` & `z=0` `(S1)` guard | `max ratio=0.2569 ≤ 1.0`, `zero_z_ok=True` |
| **3** | **100-step Patched Hybrid `(S1_spec → S2a_curl → S3_curl → S4_fused)`** (`N=16`, variable `ν_ω, η`, pole-free Craya `(S2b)`, `P_clean` → `Q_filt`, CN → `Q_mol`) | **`max\|ΔE\|=8.88e-16`**, **`max‖∇_spec·b‖_∞=2.47e-16`**, **`max hk_postS4=2.62e-32`**, **`fb=0`**, `Q_filt/ΔE_diss=1.97%` *(unfiltered white-noise stress test; vs `0.002%` turbulent-spectrum rollout in `ARCH_SPEC`, P0 gate `<1%`)* |
| **4** | `SafeSqrt` exact backward relative error (`ε_r = 1e-6`, vs `ε_r²/(4e)`) | `e=2.5e-2: 1.0e-11` · `1e-4: 2.5e-9` · `1e-6: 2.5e-7` · `1e-10: 2.49e-3` · `1e-14: 0.86` |
| **5** | Phase 2 prior: `rk2_cayley_ortho`, `α̃` map, `A_s2a` skew & `r=0` `O(τ)` leak, `Skew-RRK2` order, extreme `τ=50` / `τ=100`, `RRK4` order | `rk2=4.10e-15`, `α̃=0.00`, `skew=5.77e-15`, `O(τ) leak=0.00`, **`Skew-RRK2=2.000/2.003`**, `τ=50: \|ΔE\|=1.78e-15`, `RRK4=3.995` |
| **6** | Phase 1 benchmarks *(re-measure on MHD DEQ in P0/P3 per `R1-N01`)*: `JT_err` (quadratic), Anderson-DEQ ($m_{\text{aa}}=5$), Thm 4.1 (`0/100` random indef. quads, matching `ARCH_SPEC`), Spin–bath GENERIC | `JT_err=9.96e-10`, `3.68×` (`87` vs `320`), `0/100` viols, `L∇S=0.00`, `M∇E=1.51e-15` |
