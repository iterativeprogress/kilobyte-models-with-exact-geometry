# Round 1 Mathematical Soundness, Experimental Rigor & Triple-Kernel Lean 4 Audit Rubric

- **Owner:** `ad-r1-math` (Round 1 Mathematical Soundness, Experimental Rigor & Trap-Bank Auditor)
- **Reports To:** `@audit-design-lead`
- **Target Design Artifacts (Audited Upon Round 1 Trigger):**
  - `src/ARCHITECTURE_MATH_SPEC.md` (and any referenced equations/diagrams)
  - `src/lean_theorem_spec.md`
  - `audits/ideation_proposal.md` (experimental plan, splits, baselines, ablations, statistical power)
- **Operating Principle:** **Zero-trust equation-by-equation verification.** Every sign, factor of 2, signature, metric, boundary condition, hypothesis, statistical test, and Lean axiom must be verified explicitly before `[DESIGN-GO]`. Any gap that can corrupt scientific validity, invalidate a headline claim, or waste overnight H100 budget is a `BLOCKER`.

---

## 0. Fast-Fail Gate Summary (Must All Pass for Round 1 Clear)

| Gate ID | Dimension | Hard Pass Threshold | Default Severity if Violated |
| :--- | :--- | :--- | :---: |
| **G1** | Clifford / Spinor Algebra Faithfulness | Exact $(p,q,r)$, basis multiplication table, involution signs, non-degeneracy of inner product, and faithful domain representation verified with zero sign errors. | `BLOCKER` |
| **G2** | Metriplectic / GENERIC & Readout-Drift Fix | $L=-L^\top$, $M=M^\top\succeq 0$, $L\nabla S=0$, $M\nabla E=0$ (or exact free-energy analogue), **discrete** conservation/descent proved, and Phase 1 `K=3 -> 32` readout drift fixed via provable equilibrium contraction. | `BLOCKER` |
| **G3** | Cayley / Boris Integrator Well-Posedness | Denominator strictly bounded away from $0$ (no light-cone / ideal-line / division-by-zero traps), exact manifold invariance checked in `fp64`/`fp32`, and step-size/stability domain stated. | `BLOCKER` |
| **G4** | Symmetry, Bilinear Rank & X-Ray Kernel Contract | Schur block dims verified arithmetically, rank bounds consistent with target algebra, non-`548 B`-capped model sizing justified honestly vs SOTA (`10×–1,000×` leaner), and Principal-Axis / Schur-Irrep X-Ray → analytical/C/CUDA extraction preserves invariants at `parity < 1e-5` (no silent loss of equivariance/norm/conservation). | `MAJOR` / `BLOCKER` |
| **G5** | Statistical Power & Experimental Rigor | `>= 5` independent seeds, unbiased `ddof=1` std, 95% CIs, exact paired/nonparametric tests + multiplicity control, zero leakage across disjoint ID/OOD splits, pre-registered one-by-one ablation matrix, zero seed/HP cherry-picking. | `BLOCKER` |
| **G6** | Triple-Kernel Lean 4 Spec & Non-Vacuity | Every theorem non-vacuous, faithful to the implemented architecture & headline claims, feasible in pure Lean `v4.14.0` (no Mathlib bloat) across `lean` + `nanoda` + `lean4checker`/`lean4lean` using ONLY `{propext, Classical.choice, Quot.sound}`. | `BLOCKER` |

---

## 1. Equation-by-Equation Mathematical Audit Checklist (`src/ARCHITECTURE_MATH_SPEC.md`)

### 1.1 Clifford / Geometric Algebra Signature, Multiplication Table, Involutions & Representation Faithfulness

Check every item explicitly against written equations and reference code snippets:

- **`ALG-01` — Explicit Signature & Basis Squaring:**
  - Verify the spec states exact $(p, q, r)$ with orthogonal generators $e_i e_j + e_j e_i = 2\eta_{ij}$ ($\eta_{ii} \in \{+1, -1, 0\}$), ordered basis, and total dimension $2^{p+q+r}$ (or even subalgebra $2^{p+q+r-1}$).
  - Verify the choice matches the domain symmetry (see Reference Table below). Reject any "Clifford-like" layer that drops cross-terms or uses ad-hoc elementwise products while claiming Clifford invariance.

- **`ALG-02` — Sign-Verified Multiplication Table & Subalgebra Closure:**
  - Spot-check AND algebraically verify **every** non-trivial product sign, especially cyclic bivector orderings!
  - **Classic Sign Trap in $\mathrm{Cl}^+(3,0)$:**
    - With $B_1 = e_{23}, B_2 = e_{31}, B_3 = e_{12}$: $B_1^2 = B_2^2 = B_3^2 = -1$, **BUT** $B_1 B_2 = e_2(e_3 e_3)e_1 = -e_{12} = -B_3$ (anti-cyclic!).
    - Standard quaternion convention $ij = k, jk = i, ki = j, ijk = -1$ holds for $i = -e_{23},\; j = -e_{31},\; k = -e_{12}$ (equivalently $e_{32}, e_{13}, e_{21}$), **matching Pauli matrices** via $e_a \leftrightarrow \sigma_a$ ($\sigma_1\sigma_2 = i\sigma_3 \implies e_{12} = i\sigma_3, e_{23} = i\sigma_1, e_{31} = i\sigma_2$).
    - Reject any spec that writes $e_{23} e_{31} = +e_{12}$ while claiming $\mathrm{Cl}^+(3,0)$ associativity/Pauli correspondence.
  - Check **associativity & subalgebra closure**: e.g., odd-grade elements are NOT closed under multiplication; non-associative octonions $\mathbb{O}$ / sedenions break rotor composition $(R_2 R_1) M \widetilde{(R_2 R_1)} = R_2(R_1 M \widetilde{R_1})\widetilde{R_2}$.

- **`ALG-03` — Involution Signs (Grade Involution, Reversion, Clifford Conjugation):**
  - Verify exact formula on homogeneous $k$-blades $A_k$:

| Grade $k$ | Grade Involution $\hat{A}_k = (-1)^k A_k$ | Reversion $\tilde{A}_k = (-1)^{k(k-1)/2} A_k$ | Clifford Conjugation $\bar{A}_k = (-1)^{k(k+1)/2} A_k$ |
| :---: | :---: | :---: | :---: |
| $0$ | $+$ | $+$ | $+$ |
| $1$ | $-$ | $+$ | $-$ |
| $2$ | $+$ | $-$ | $-$ |
| $3$ | $-$ | $-$ | $+$ |
| $4$ | $+$ | $+$ | $+$ |

  - Verify anti-automorphism property $\widetilde{AB} = \tilde{B}\tilde{A}$ and $\overline{AB} = \bar{B}\bar{A}$ (NOT $\tilde{A}\tilde{B}$!) and automorphism property $\widehat{AB} = \hat{A}\hat{B}$.
  - Verify sandwich action uses $\hat{R}^{-1}$ / $\tilde{R}$ correctly for odd versors (reflections require $-\hat{v} x v^{-1}$ or $-v x v^{-1}$ depending on grade parity).

- **`ALG-04` — Signature-Specific Representation Faithfulness & Norm Definiteness:**

| Algebra | Dim | Metric / Basis Trap | Inner Product $\langle A\tilde{B}\rangle_0$ | Domain Faithfulness Audit Check |
| :--- | :---: | :--- | :--- | :--- |
| **$\mathrm{Cl}^+(3,0) \cong \mathbb{H}$** | $4$ | Anti-cyclic $e_{23}e_{31}=-e_{12}$; unit spinors double-cover $SO(3)$ ($\pm R$ same rotation!). | **Positive definite:** $s^2+x^2+y^2+z^2$ | Check pure-bivector ($s=0$) vs full-spinor ($s\neq 0$) state spaces; verify double-cover sign invariance on spin-$1/2$ vs spin-$1$ observables. |
| **$\mathrm{Cl}(3,0)$** | $8$ | Pseudoscalar $I=e_{123}$, $I^2=-1$, central. Odd-parity flips sign under reflection $P$. | **Positive definite:** $\sum_k A_k^2$ | Verify grade-0 (scalar), 1 (polar vector), 2 (axial bivector/magnetic field), 3 (pseudoscalar/helicity) are NOT improperly added or mixed violating parity/dimensional analysis! |
| **$\mathrm{Cl}(3,0,1)$ (PGA)** | $16$ (even $8$) | Nilpotent $e_0^2=0$; dual pseudoscalar; $(e_0 v)^2=0$. | **Degenerate PSD:** blind to $e_0$ terms! | **TRAP:** $\langle A\tilde{A}\rangle_0=0 \not\Rightarrow A=0$. Bounding $\langle A\tilde{A}\rangle_0$ does NOT bound translations; Euclidean + ideal norms must be controlled separately. |
| **$\mathrm{Cl}(1,3)$** | $16$ (even $8$) | Must declare $(+,-,-,-)$ vs $(-,+,+,+)$. Under $(+,-,-,-)$: rotations $e_{ab}^2=-1$, boosts $e_{0a}^2=+1$. | **Indefinite (Minkowski):** $e_1\tilde{e}_1=-1$, $e_{01}\widetilde{e_{01}}=-1$ | **TRAP:** Calling $\langle M\tilde{M}\rangle_0$ a "norm" does NOT prevent hyperbolic blowup along the light cone! Verify positive-definite Frobenius/energy norm separately for Lyapunov/stability claims. |
| **$\mathrm{Cl}(4,1)$ (CGA)** | $32$ (even $16$) | Signature $(+,+,+,+,-)$: null basis $e_0=\frac{1}{2}(e_--e_+)$, $e_\infty=e_-+e_+$ ($e_0^2=e_\infty^2=0$, $e_0\cdot e_\infty=-1$); rotations $e_{ab}^2=-1$, translations $(e_i e_\infty)^2=0$, dilations $(e_0\wedge e_\infty)^2=(e_- e_+)^2=+1$. | **Indefinite** (mixed signs from $e_-^2=-1$) | **TRAP:** Dilation/inversion generators square to $+1$ (singular Cayley risk) and null blades have zero reversion norm! Verify Euclidean/conformal component bounds separately and reject unnormalized versors drifting off the conformal cone. |
| **Pauli / $SU(2)$ Spinor** | $\mathbb{C}^2$ / $\mathbb{C}^{2^n}$ | Pauli matrices $\{\mathbf{1},\sigma_x,\sigma_y,\sigma_z\}$ obey $\sigma_a\sigma_b = \delta_{ab}\mathbf{1} + i\epsilon_{abc}\sigma_c$ (over $\mathbb{C}$, NOT $\mathbb{R}$!). | Hermitian $\langle \psi|\phi\rangle$ / Hilbert–Schmidt $\operatorname{Tr}(A^\dagger B)$ | **QEC TRAP:** Do NOT conflate real geometric algebra $\mathrm{Cl}(p,q,r)$ with the $n$-qubit quantum Clifford group $\mathcal{C}_n$ (normalizer of Pauli group $\mathcal{P}_n$) or binary symplectic $\mathbb{F}_2^{2n}$ CSS tableaux ($H_X H_Z^\top = 0 \pmod 2$). Verify exact isomorphism if bridging $\mathrm{Spin}(3)\cong SU(2)\subset\mathrm{Cl}^+(3,0)$. |

- **`ALG-05` — Coordinate-Frame & Physical Units Check:**
  - Verify every added term in an equation has matching Clifford grade (or explicitly justified paravector/multivector coupling), tensor variance, and physical dimension.
  - Reject any hidden `LayerNorm`, `RMSNorm`, or ad-hoc per-coordinate clipping inside a layer advertised as "zero-`LayerNorm` / exact equivariant / norm-conserving".

---

### 1.2 Metriplectic / GENERIC Bracket Conditions, Conservation Laws & Phase 1 `K=3 -> 32` Readout-Drift Fix

Check **both** continuous ODE form and discrete layer-$k$ update form!

- **`MET-01` — Bracket Formulation & Sign Consistency:**
  - **Standard GENERIC form** (conserves energy $E(z)$, increases entropy $S(z)$):
    $$\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z)$$
    Must verify explicitly:
    1. **Skew-symmetry:** $L(z) = -L(z)^\top$ (plus Jacobi identity if claiming genuine Poisson/Lie–Poisson structure — verify Jacobi explicitly, not just skew-symmetry!).
    2. **Symmetry & PSD:** $M(z) = M(z)^\top \succeq 0$ (prove PSD by explicit factorization $M = B B^\top$, Gram/double-bracket structure, or eigenvalue bound; watch out for learned $M_\theta$ lacking PSD enforcement!).
    3. **Non-interaction / Degeneracy conditions:**
       $$L(z)\nabla S(z) = 0 \qquad \text{AND} \qquad M(z)\nabla E(z) = 0$$
       (Check both analytically AND for any parameterized neural $L_\theta, M_\theta$ — claiming "GENERIC-inspired" while violating degeneracy does NOT conserve $E$ or monotonically raise $S$!)
    4. **Derived Laws (check signs!):** $\dot{E} = \nabla E^\top L\nabla E + \nabla E^\top M\nabla S = 0$ and $\dot{S} = \nabla S^\top M\nabla S \ge 0$ (if writing $-M\nabla S$, entropy DECREASES — sign error!).
  - **Equivalent Free-Energy / LLG Form** (isothermal $\mathcal{F} = E - TS$, constant $T > 0$):
    $$\dot{z} = \big(J(z) - R(z)\big)\nabla\mathcal{F}(z), \qquad J = -J^\top,\; R = R^\top \succeq 0$$
    with Casimirs $C_m(z)$ obeying $J(z)\nabla C_m(z) = 0$ AND $R(z)\nabla C_m(z) = 0$.
    - Verify **LLG Sign Trap:** For $\dot{M}_i = \frac{\gamma}{2}[B_i, M_i] - \alpha[M_i, [M_i, H_i^{\text{eff}}]]$ with $M_i, B_i, H_i^{\text{eff}} \in \mathrm{Im}\,\mathrm{Cl}^+(3,0)$ and $H_i^{\text{eff}} = -\nabla_{M_i}\mathcal{F}$:
      - Verify identity $\langle H, -[M, [M, H]]\rangle_0 = +\|[M, H]\|^2 \ge 0$ (check sign of $\alpha$: $\alpha > 0$ drives $M$ **parallel** to $H^{\text{eff}}$ to **minimize** $\mathcal{F}$; $\alpha < 0$ maximizes $\mathcal{F}$ and explodes!).
      - **CRITICAL COUPLING TRAP:** Check whether $B_i(M) = H_i^{\text{eff}}(M)$! If $B_i$ and $H_i^{\text{eff}}$ are **independent** learned projections, then $\langle H_i^{\text{eff}}, [B_i, M_i]\rangle_0 \neq 0$ in general — **free-energy Lyapunov descent $\dot{\mathcal{F}} \le 0$ is FALSE!** Require either $B_i \equiv H_i^{\text{eff}}$ (up to scalar factor), an explicit orthogonality constraint $\sum_i \langle H_i^{\text{eff}}, [B_i, M_i]\rangle_0 = 0$, or downgrade the claim.
      - Check **antiparallel unstable equilibria**: $[M_i, H_i^{\text{eff}}] = 0$ holds at BOTH minima ($M_i \parallel +H_i^{\text{eff}}$) AND maxima/saddles ($M_i \parallel -H_i^{\text{eff}}$). Convergence claims must distinguish critical points from local/global minima.
  - **Multi-site, Spectral/Fourier & Hypergraph Coupling Symmetry:** For $\mathcal{F}(M) = \sum_{i,j} \langle M_i, W_{ij} M_j\rangle_0$, $H_i^{\text{eff}} = -\nabla_{M_i}\mathcal{F}$ requires **symmetric** coupling $W_{ij} = W_{ji}^\top$! Check: (a) if attention weights $A_{ij}(M)$ are row-softmaxed (asymmetric!), $H_i^{\text{eff}} = -\sum_j A_{ij} V_j$ is **NOT** a gradient of any scalar potential $\mathcal{F}$ and the Lyapunov proof collapses; (b) for **multi-scale spectral/Fourier** operators, verify Parseval/Plancherel preservation, Hermitian symmetry of real-field FFT modes ($\hat{u}_{-k} = \hat{u}_k^*$), dealiasing (e.g., 2/3-rule), and zero hidden dissipation leaking into conservative $L$; (c) for **non-local graph/hypergraph coupling** (e.g., qLDPC Tanner factor graphs), verify exact incidence/adjoint duality ($B_e = B_v^\top$); (d) for **Operator $\perp$ Sparse-Routing hybrid gates**, verify hard discrete/sparse gating preserves Casimirs/constraints and does NOT introduce non-differentiable chattering or break Lyapunov descent during switching!

- **`MET-02` — Discrete Conservation Laws (Domain-Specific Checklist):**
  Verify that conservation is proven **for the discrete step $z^{(k)} \mapsto z^{(k+1)}$**, NOT merely hand-waved from $\dot{C} = 0$ in continuous time!
  - **Energy / Free Energy:** Exact discrete-gradient (Gonzalez / Average Vector Field) construction for $E(z^{(k+1)}) = E(z^{(k)})$, OR explicit step-size/descent-lemma bound for $\mathcal{F}(z^{(k+1)}) \le \mathcal{F}(z^{(k)})$ (continuous $\dot{\mathcal{F}} \le 0$ does NOT imply discrete descent for finite $\Delta t$ or non-convex/state-dependent $H^{\text{eff}}$!).
  - **State Norm / Casimirs:** Exact $\|M_i^{(k+1)}\| = \|M_i^{(k)}\|$ (to machine precision), total magnetization / momentum / angular momentum / enstrophy / magnetic helicity $\mathcal{H} = \int \mathbf{A}\cdot\mathbf{B}\,dV$ (MHD) / mass-momentum-energy moments (Vlasov–Poisson) / unitarity $\|\psi\| = 1$ (quantum spin).
  - **Discrete Constraint Preservation (QEC / qLDPC):** Exact binary parity check / syndrome map $s = H_Z e \pmod 2$ (and $H_X e_Z \pmod 2$), logical-operator commutation vs stabilizer-equivalence modulo $\operatorname{im}(H_X^\top)$, and hard validity check that predicted correction $\hat{e}$ satisfies $H \hat{e} = s \pmod 2$ (NOT just low soft loss!). Also verify continuous relaxation → hard binary rounding does not destroy syndrome consistency!
  - **Learned Parameter Constraints:** How are $L=-L^\top$, $M\succeq 0$, $M\nabla E=0$, $L\nabla S=0$, or $\mathrm{div}\,\mathbf{B}=0$ enforced **during optimization** (structural parameterization vs soft penalty)? Soft penalty alone CANNOT support a claim of "exact conservation"!

- **`MET-03` — Proof That Phase 1's `K=3 -> 32` Readout Drift Is Genuinely Fixed:**
  Recall Phase 1's exact failure mode (`B1a`): zero-LN `Cl+(3,0)` kept norm drift `< 3.4e-6` and monotonic $\mathcal{F}$, yet **readout accuracy drifted when extrapolating from `K=3` training depth to `K=8..32`**. Why? Because **norm conservation + monotonic $\mathcal{F}$ does NOT guarantee fixed-point convergence of $M^{(k)}$ nor readout invariance $g(M^{(k)}) \approx g(M^*)$!**
  To clear `MET-03`, `src/ARCHITECTURE_MATH_SPEC.md` MUST provide **all four**:
  1. **Adaptive / Positive Gilbert Damping $\alpha(k) > 0$:** Explicit formula for $\alpha(k)$ (strictly positive lower bound $\alpha(k) \ge \alpha_{\min} > 0$, upper bound preventing discrete overshoot/stiffness $\alpha(k)\Delta t_k < c_{\max}$). Check whether damping drives trajectories strictly to fixed points ($k \to \infty \implies \|M^{(k+1)} - M^{(k)}\| \to 0$) rather than limit cycles or frozen transients ($\alpha(k) \to 0$ too fast leaves un-decayed transient error; $\alpha(k) \to \infty$ freezes dynamics prematurely!).
  2. **Discrete Lyapunov Descent Proof:** Explicit inequality $\mathcal{F}(M^{(k+1)}) - \mathcal{F}(M^{(k)}) \le -\eta_k \|r_k\|^2$ (with $\eta_k > 0$ and residual $r_k = 0 \iff M^{(k)}$ is a fixed point / equilibrium), handling state-dependent $H^{\text{eff}}(M)$ via Lipschitz constant $L_{\mathcal{F}}$ or backtracking/damped Cayley line search.
  3. **Fixed-Point Contraction & Readout Stability Bound:** Explicit condition showing the step map $T$ satisfies $\|T(x) - T(y)\| \le \kappa \|x - y\|$ with $\kappa < 1$ (locally around $M^*$ via spectral radius $\rho(\partial_M T|_{M^*}) < 1$, or globally), yielding the readout drift bound:
     $$\|g(M^{(k)}) - g(M^*)\| \le L_g \|M^{(k)} - M^*\| \le L_g \kappa^{k - k_0} \|M^{(k_0)} - M^*\| \xrightarrow{k\to\infty} 0.$$
     Also check **training-inference depth alignment** (deep equilibrium solve / randomized $K \in [K_{\min}, K_{\max}]$ / Jacobian regularization / equilibrium supervision so readout $g$ is trained on $M^*$, NOT exclusively on an unconverged `K=3` transient!).
  4. **Implicit / Anderson-Accelerated DEQ & Phantom-Gradient Stability (If Using Equilibrium Backprop):**
     - **Implicit Function Theorem (IFT) check:** Invertibility of $(I - J_T(M^*))$ with explicit condition number / spectral-gap bound $\sigma_{\min}(I - J_T(M^*)) \ge 1 - \kappa > 0$.
     - **Anderson Acceleration (AA) safety check:** Verify AA mixing weights $\beta_m$, window size $m$, regularization $\lambda I$ preventing singular Gram matrix $G^\top G$ in the least-squares step, safeguard/fallback step when an AA iterate *increases* the residual or Lyapunov energy $\mathcal{F}$, and **manifold retraction** (AA linear combinations of unit spinors leave $S^2$/versor manifold unless retracted/projected!).
     - **Phantom / truncated-Neumann gradient validity:** If replacing $(I - J_T^\top)^{-1}$ with $K_b$-step unrolled or damped Jacobian-free phantom gradient $P_\gamma$, verify approximation error bound $\|P_\gamma - (I - J_T^\top)^{-1}\| \le \delta$ and descent-direction alignment $\langle g_{\text{phantom}}, g_{\text{exact}} \rangle > 0$ (e.g., $\kappa < 1$ and damping $\gamma \in (0, 1]$). Check that forward tolerance $\epsilon_{\text{fwd}}$ and backward tolerance $\epsilon_{\text{bwd}}$ are specified, and check for hidden `stop_gradient` hacks masking divergent Jacobians.

---

### 1.3 Rational Cayley / Boris Integrator Well-Posedness

- **`CAY-01` — Denominator Non-Singularity Across All Signatures:**
  - Verify the exact Cayley rotor formula and evaluate $\det / \text{scalar-norm}$ of the denominator analytically:
    - **$\mathrm{Cl}^+(3,0)$ pure bivector $B$ ($B = -\tilde{B}, B^2 = -\|B\|^2$):**
      $$g = 1 + \frac{\Delta t}{2} B \implies g\tilde{g} = 1 + \frac{\Delta t^2}{4}\|B\|^2 \ge 1.$$
      Strictly positive for all finite $\Delta t, B$ — **EXCEPT** watch for **floating-point overflow** when $\Delta t \|B\| > 10^{19}$ (`fp32`) or underflow of `1/norm`! Require safe scaling / clamping check or bounded $B$.
    - **$\mathrm{Cl}^+(3,0)$ general even multivector $g = s + B$:** Check whether $s = 0, B = 0$ is possible! If `1` is replaced by a learned scalar $s(x)$, $s^2 + \|B\|^2$ can hit $0$ → division-by-zero / `NaN`!
    - **$\mathrm{Cl}(1,3)$ Lorentz bivector $B$ (CRITICAL TRAP):** For boost $K_a = e_{0a}$ ($K_a^2 = +1$ under $(+,-,-,-)$), $(1 + \frac{\Delta t}{2}B)\widetilde{(1 + \frac{\Delta t}{2}B)} = 1 - \frac{\Delta t^2}{4}\|K\|^2$, which **hits $0$ on the light cone** ($\frac{\Delta t}{2}\|K\| = 1$) and **flips sign** beyond it! Spec MUST prove spectral/boost-norm bound or use exact $\cosh/\sinh$ hyperbolic rotor / polar decomposition.
    - **$\mathrm{Cl}(3,0,1)$ PGA motor $g = s_E + B_E + e_0(s_T + B_T)$ (CRITICAL TRAP):** Dual norm inverse $(a + \varepsilon b)^{-1} = a^{-1} - \varepsilon b a^{-2}$ **diverges when $a = 0$** (pure ideal/translation elements). Spec must guarantee $a \ge \delta > 0$ (e.g., $s_E = 1 \implies a^2 = 1 + \|B_E\|^2 \ge 1$).
    - **$\mathrm{Cl}(4,1)$ CGA dilation bivector $e_0 \wedge e_\infty$ (CRITICAL TRAP):** Because $(e_0\wedge e_\infty)^2 = +1$, $(1 + \frac{\Delta t}{2}\alpha e_0\wedge e_\infty)\widetilde{(1 + \frac{\Delta t}{2}\alpha e_0\wedge e_\infty)} = 1 - \frac{\Delta t^2}{4}\alpha^2$ hits $0$ at $\frac{\Delta t}{2}|\alpha| = 1$ (same light-cone singularity as $\mathrm{Cl}(1,3)$ boosts!). Require explicit step-size bound or exact exponential $\cosh/\sinh$ dilation factor.
    - **Matrix Cayley $(I - \frac{\Delta t}{2} A)^{-1}(I + \frac{\Delta t}{2} A)$ with skew $A = -A^\top$:** Eigenvalues of $A$ are purely imaginary $\implies \det(I - \frac{\Delta t}{2} A) \ge 1$ (always invertible). **TRAP:** If $A$ has ANY non-zero symmetric part (e.g., learned unconstrained matrix or approximate skew), eigenvalues can hit $2/\Delta t$ → **exact singularity**!
- **`CAY-02` — Exact Sphere / Unitary / Symplectic / Orthogonality Invariance:**
  - Verify algebraic proof of $R\tilde{R} = 1$ and $\|R M \tilde{R}\|^2 = \|M\|^2$ (for `Cl+(3,0)` / `SO(n)` / `SU(n)`), checking that division by $\|g\|$ (square-root normalization) vs exact **rational** Cayley $R M \tilde{R} = \frac{g M \tilde{g}}{g\tilde{g}}$ (zero `sqrt`!) is stated accurately! Note: **rational Cayley uses NO `sqrt`, NO `exp`, NO `sin`/`cos`** — check whether `sqrt` sneaks in and whether `fp32` rounding drift over $K$ steps is bounded ($\sim K \varepsilon_{\text{mach}}$ vs exponential).
- **`CAY-03` — Boris Push Specific Checks (Plasma / Charged-Particle / MHD):**
  - Verify exact leapfrog staggering ($\mathbf{v}^{n-1/2} \to \mathbf{v}^{n+1/2}$, $\mathbf{x}^n \to \mathbf{x}^{n+1}$), $\mathbf{t} = \frac{q\Delta t}{2m}\mathbf{B}$, $\mathbf{s} = \frac{2\mathbf{t}}{1 + |\mathbf{t}|^2}$, checking: (i) $1 + |\mathbf{t}|^2 \ge 1$, (ii) exact energy conservation when $\mathbf{E} = 0$ ($|\mathbf{v}^+|^2 = |\mathbf{v}^-|^2$), (iii) exact phase-space volume preservation ($\det J = 1$), (iv) $\mathbf{E}\times\mathbf{B}$ drift accuracy & gyro-phase error for $\omega_c \Delta t > 2$, and (v) relativistic Boris $\gamma$ factor update consistency (no $v \ge c$ tachyon bugs!).

---

### 1.4 Symmetry Equivariance, Schur Block-Diagonalization, Bilinear Rank & X-Ray → Bare-Metal Contract

- **`SYM-01` — Group Action, Irrep Decomposition & Schur Block-Diagonalization:**
  - Verify explicit group $G$ (e.g., $D_4, C_{4v}, SO(3), SU(2), SE(3)$, lattice translations $\mathbb{Z}_L^d$, CSS automorphism group, gauge symmetry), character table, and multiplicity sum check: $\sum_\rho n_\rho d_\rho = \dim V$.
  - Verify Schur parameter count formula: $\dim\operatorname{End}_G(V) = \sum_\rho n_\rho^2$ (for complex / absolutely irreducible real irreps; **TRAP**: check Frobenius–Schur indicator! Over $\mathbb{R}$, complex-type irreps contribute $2 n_\rho^2$ and quaternionic-type irreps contribute $4 n_\rho^2$ — applying $\sum n_\rho^2$ blindly over $\mathbb{R}$ silently miscounts parameters!).
  - Verify **exact** equivariance of EVERY nonlinearity, bias, coupling, damping scalar $\alpha(M)$, and boundary condition (e.g., pointwise `ReLU` breaks $SO(3)$/$SU(2)$ equivariance; non-invariant bias breaks $D_4$/parity!).

- **`SYM-02` — Bilinear Rank Bounds & Exactness:**
  - Verify every cited low-rank multiplication formula (e.g., **de Groote / Howell–Lafon 8-mult** for $\mathrm{Cl}^+(3,0) \cong \mathbb{H}$, Karatsuba, Strassen, Winograd, tensor-train/MPS) against: (i) exact algebraic identity in all basis components (zero approximation error claimed as exact!), (ii) exact count of bilinear multiplications (vs scalar constants/additions — do NOT conflate 8 bilinear mults with 8 total FLOPs!), and (iii) known lower bounds (e.g., $\operatorname{rank}(\mathbb{H}) = 8$ over $\mathbb{R}$? Actually note: Howell–Lafon proved **8** for non-commutative $\mathbb{H}$ over $\mathbb{R}$ — verify field $\mathbb{R}$ vs $\mathbb{C}$ since complexified $\mathbb{H}\otimes\mathbb{C}\cong M_2(\mathbb{C})$ has rank **7** via Strassen!).

- **`SYM-03` — Principal-Axis X-Ray → Closed-Form Analytical / Bare-Metal Kernel Extraction Contract:**
  - Verify the SVD / Schur / eigendecomposition rotation step is **lossless** ($W = U \Sigma V^\top$, orthogonal $U, V$ absorbed into adjacent layers without altering any linear map, nonlinearity commutation verified!).
    - **TRAP:** Absorbing orthogonal $U$ across a **coordinate-wise** nonlinearity (e.g., `tanh`, `ReLU`, `gelu`) or **element-wise** `Cl` product changes the function! Only rotations that commute with the algebra/nonlinearity (e.g., $SO(3)$ automorphisms on $\mathrm{Cl}^+(3,0)$ bivectors, or basis changes purely inside linear sandwich pairs $W_2 W_1$) are lossless!
  - Verify **truncation / distillation contract**: exact error metric (spectral/Frobenius + worst-case output + invariant violation), threshold, and re-verification that symmetries/conservation/sign conventions survive pruning (remember Phase 1's `F7` finding: zero-retrain vs retrained ablation behaved completely differently!).
  - Verify **bare-metal kernel extraction contract** (AVX-512 / fused `sm_90` CUDA):
    - Numerical parity gate: `max_abs_err < 1e-5` (and relative error `< 1e-5` or explicitly stated ULP bound for `fp32`; separate `fp64` reference check) across edge cases (zero input, large-norm/stiff input, near-boundary input, random batches `B = 1..65,536`).
    - **Zero silent loss of invariants:** norm drift, Casimir/energy drift, syndrome consistency, and equivariance error must be verified **on the compiled C/CUDA binary**, not just on PyTorch!
    - **Exact memory/byte accounting (unconstrained capacity per directive `#159`):** Model is NOT capped at `548 B` (`4 KB` / `64 KB` / `512 KB` / `2 MB` allowed when beating SOTA decisively!), **but** every claimed parameter/byte count and `×` compression factor vs SOTA MUST be exact: ELF `.rodata` section tagging, `size -A` / `objdump` verification, zero hidden `.bss` lookup tables or host-side precomputed caches masquerading as analytical weights, and exact precision declaration (`fp32`/`fp16`/`bf16`/`tf32` — enforce `allow_tf32=False` during reference parity checks!).

---

## 2. Statistical & Experimental Rigor Trap-Bank

Audit `audits/ideation_proposal.md` (and experimental protocol sections of `src/ARCHITECTURE_MATH_SPEC.md`) against every trap below.

### 2.1 Multi-Seed Power, Estimation & Hypothesis Testing

| Check ID | Requirement | Common Trap to Catch & Kill |
| :--- | :--- | :--- |
| **`STAT-01`** | **`>= 5` independent seeds** (`seed` controls model init, data ordering, MC sampling, noise draws where applicable). | Running 1 seed (`seed=42`) or varying only eval noise while reusing 1 trained checkpoint ("pseudo-replication"). |
| **`STAT-02`** | **Unbiased sample std (`ddof=1`) + 95% CI** reported for every headline metric & baseline (plus median/IQR for heavy-tailed latencies or error rates). | Using `np.std(..., ddof=0)` silently understating uncertainty by $\sqrt{n/(n-1)}$ ($\approx 11.8\%$ low at $n=5$!); reporting $\pm$ SE labeled as SD; omitting CIs. |
| **`STAT-03`** | **Exact paired / nonparametric significance tests** matching sampling design (paired $t$-test only with normality check, else exact Wilcoxon signed-rank / permutation test / paired cluster bootstrap; Wilson or Clopper–Pearson exact CI for binary rates like LER/win-rate!). | Using unpaired $t$-test on shared test batches/seeds; asymptotic Wald CI near $p \approx 0$ or $1$ (e.g., QEC logical error rates with `0` or `< 10` failures! Require exact Poisson/binomial upper bound or Rule-of-3 when $k=0$!). |
| **`STAT-04`** | **Multiple-comparison control** (Holm–Bonferroni, Benjamini–Hochberg FDR, or pre-registered single primary endpoint). | Testing 20 variants × 6 metrics × 4 OOD levels and declaring significance on the one cell with $p = 0.04$ (p-hacking / garden of forking paths). |
| **`STAT-05`** | **Power / Sample-Size Justification** before overnight runs (compute minimum detectable effect MDE at $\alpha=0.05$, power $1-\beta \ge 0.80$; for rare events like QEC LER $p \approx 10^{-4}$, require enough shots for `>= 30–100` logical errors per point!). | Underpowered claims like Phase 1's `26–4–20` (`9%` power, `p = 0.46`) framed as a win, or `0/1000` logical errors claimed as "LER = 0". |
| **`STAT-06`** | **Latency & Speedup Rigor:** Warmup, CUDA sync (`torch.cuda.synchronize()` / CUDA events), CPU pinning/threads declared, `B=1` AND batched regimes, same precision & compiler flags, mean/median/p95 across repeats, separating model-eval vs framework-launch overhead. | Comparing C++ AVX-512 single-sample latency against eager PyTorch GPU launch overhead and calling it an algorithmic speedup; ignoring memory bandwidth / HBM vs L1/register residency. |
| **`STAT-07`** | **Strict NaN/Inf & Failure Reporting:** `allow_nan=False` JSON logging; report failed/diverged seeds explicitly (NEVER silently drop a diverged seed from the average!). | Cherry-picking 5 "converged" seeds out of 8 runs; silently capping outliers/clipping NaNs; hiding baseline divergences. |

### 2.2 Strict ID vs OOD Splits, Zero Leakage & Pre-Registered Ablations

| Check ID | Requirement | Common Trap to Catch & Kill |
| :--- | :--- | :--- |
| **`SPLIT-01`** | **Explicit Disjoint ID vs OOD Splits** along domain-critical axes: rollout **horizon** ($T_{\text{OOD}} \gg T_{\text{ID}}$ / loop depth $K_{\text{OOD}} \gg K_{\text{ID}}$), **resolution** ($N_{\text{OOD}} > N_{\text{ID}}$), **physical regime** (Reynolds / Lundquist / coupling / noise rate $p$ / correlation length), **code distance** ($d_{\text{OOD}} > d_{\text{ID}}$), or **system size** ($L_{\text{OOD}} > L_{\text{ID}}$). | Calling a random held-out subset of the same simulation trajectory "OOD generalization"; testing only `K=3 -> 4` when claiming asymptotic stability. |
| **`SPLIT-02`** | **Zero Data / Symmetry / Trajectory / Normalization Leakage:** Group split by `trajectory_id` / `game_id` / `circuit_seed` AND canonical symmetry orbit (e.g., $D_4$/translation/rotation duplicates!). Fit ALL scalers, PCA/SVD bases, mean/std, temperature, and stopping thresholds strictly on `train` (never `val`/`test`/`OOD`). | Random frame split leaking adjacent PDE timesteps ($t$ in train, $t+1$ in test!); duplicate $D_4$ board reflections across train/val; fitting SVD/normalization on full dataset; tuning early stopping / X-Ray truncation threshold directly on `test` / `OOD`. |
| **`SPLIT-03`** | **Zero Hyperparameter or Seed Cherry-Picking & Equal Baseline Tuning Budget:** Pre-register fixed tuning budget (e.g., identical grid size / trials / GPU-hours / wall-clock) for our model AND every real SOTA baseline; freeze winning HPs on `val` ONLY, evaluate `test`/`OOD` **once** after freeze (or report full sweep). | Spending 20 H100 runs tuning our v2 model while running `FNO` / `BP+OSD` / `PyMatching` / `ViT-NQS` with broken default HPs or starved iterations. |
| **`SPLIT-04`** | **Pre-Registered One-by-One Ablation Matrix:** Isolate **every single v2 innovation** via strict leave-one-out removal (retrained from scratch with matched seed set & budget, NOT only zero-retrain drop!), PLUS a zero-retrain check where mechanism identity matters (cf. Phase 1 `F7` corner-dipole caveat!). Minimum required rows (adapt to chosen domain): (1) full v2, (2) − Clifford/spinor lift (Euclidean baseline), (3) − reversible gyro/Poisson term ($\gamma=0$), (4) − adaptive Gilbert damping (fixed $\alpha$ / $\alpha=0$), (5) − rational Cayley (forward Euler / RK4), (6) − zero-LN (re-add `LayerNorm`), (7) − equilibrium/fixed-point training (Phase 1 `K=3`-only), (8) − symmetry/Schur projection, (9) − Principal-Axis X-Ray pruning, (10) − non-local coupling (local stencil control). | Bundling 5 changes together and crediting all gain to "Clifford metriplectic geometry"; removing a component without retraining and claiming the resulting collapse proves necessity. |
| **`SPLIT-05`** | **Domain-Specific Quantitative Integrity Traps:** *(Check the matching row)* | **QEC/qLDPC:** Same `Stim` noise model & detector graph, exact circuit-level + correlated noise, measure logical error rate **including decoder timeout/failure** as logical error, match wall-clock/shot budget vs `PyMatching`, `BP+OSD`, `Relay-BP`. **MHD / Vlasov–Poisson:** Exact spectral/DNS ground truth with grid-refinement convergence check, energy/enstrophy/helicity/Gauss-law ($\nabla\cdot\mathbf{B}=0$, $\nabla\cdot\mathbf{E}=\rho-\rho_0$) drift, **a posteriori** online rollout stability (NOT just 1-step *a priori* MSE!), no numerical-viscosity cheating vs `FNO`/`Dynamic Smagorinsky`. **Quantum Spin / NQS:** Exact $E/N$ variance ($\operatorname{Var}_E \to 0$ check!), $V$-score, strict zero bias in MCMC autocorrelation time $\tau_{\text{int}}$ & burn-in, explicit total-$S$/parity sector match, comparison to published `ViT-NQS`/`MinSR`/`ED`/`DMRG` at identical $L, J_2/J_1$. **Bilinear Rank:** Exact symbolic identity verification over declared field ($\mathbb{R}$/$\mathbb{C}$/$\mathbb{F}_2$), zero floating-point rounding passed off as exact rank! |

---

## 3. Triple-Kernel Lean 4 Specification & Non-Vacuity Audit (`src/lean_theorem_spec.md`)

Remember the mandatory user requirement: **triple-kernel verification (`lean` v4.14.0 + `nanoda` + `lean4checker`/`lean4lean`), standard axioms ONLY, ZERO `sorry`, ZERO Lean bugs, ZERO non-trivial Mathlib bloat blocking overnight completion.**

### 3.1 Non-Vacuity & Architecture-Faithfulness Checklist

| Check ID | Audit Question | Exact Failure / Red Flag (Auto-Reject or Fix) |
| :--- | :--- | :--- |
| **`LEAN-01`** | **Hypothesis Satisfiability (Zero Vacuous `False → P`)** | Every theorem's hypotheses MUST admit an explicit, constructively exhibited **non-trivial witness** (separate `example` / `theorem *_witness` in the spec!). Watch for mutually contradictory hypotheses (e.g., $L > 0 \land L < 0$, empty carrier type, $\alpha > 0 \land \alpha = 0$, impossible dimension). |
| **`LEAN-02`** | **Non-Degenerate Definitions** | Inspect every core definition (`mul`, `rev`, `comm`, `bracket`, `cayley_step`, `damping`, `lyapunov`, `syndrome`, `encode/decode`). Reject trivial stubs (`def normSq _ := 0`, `def energy _ := 0`, `Prop := True`, `axiom` pretending to be `def`). Confirm concrete test evaluations (`rfl` / `decide` in `Prop` or proof terms — NOT `native_decide`!). |
| **`LEAN-03`** | **Typeclass Instantiation Check (Phase 1 `OrderedExpField` Lesson!)** | If any theorem quantifies over an abstract typeclass (e.g., `[OrderedExpField K]` for Maslov/Cole–Hopf/Lyapunov), flag explicitly whether a **concrete model/witness** is constructed in pure Lean 4 (e.g., `RatQ` / `Float`-free constructive witness, or discrete rational/polynomial surrogate). Never present an abstract typeclass theorem with zero concrete instances as verifying `ℝ` without documenting that exact scope gap! |
| **`LEAN-04`** | **Faithful Bridge to Implemented Architecture & Headline Claims** | Map EVERY headline math claim in `src/ARCHITECTURE_MATH_SPEC.md` and `audits/ideation_proposal.md` to either **(a) a Lean-verified theorem** (stating exact scope: exact rational `RatQ` / finite-field $\mathbb{F}_2$ / ring `cring` / real surrogate) OR **(b) explicitly marked "Empirical / Floating-Point — NOT Lean-proved."** Reject theorem-padding (proving easy toy identities like `1 + 1 = 2` while claiming "the full neural network is formally verified") and reject domain mismatch (e.g., proving continuous ODE norm conservation while implementing an unverified discrete Euler step!). |
| **`LEAN-05`** | **Exact Quantifier Strength & Boundary Cases** | Check `∀` vs `∃`, strict `<` vs `≤`, non-zero edge cases ($n \ge 1$, $k \ge 7$, $\Delta t > 0$, $\alpha > 0$, non-unit initial norm), and avoid existential trivialities (`∃ c, ...` satisfied by `c = 0` or `c = 1` when the claim intends $c > 0$ or sharp bound!). |
| **`LEAN-06`** | **Explicit Theorem-to-Code Correspondence Table** | Spec must include a 1-to-1 matrix: `Theorem Name | Lean Module | Exact Statement | Hypothesis Witness | Corresponding Python/C/CUDA Function | Exact Gap (e.g., RatQ vs fp32)`. |

### 3.2 Pure-Lean-4 Triple-Kernel Feasibility & Axiom Policy

| Check ID | Hard Requirement | Failure Condition (`BLOCKER`) |
| :--- | :--- | :--- |
| **`KERN-01`** | **Toolchain Pin (`lean` `v4.14.0`, Zero-Mathlib Preferred):** Pure `Init`/`Std` + local `FrontierLab` algebra foundation (`cring`, `RatQ`, `Cl30Even`, etc.). | Pulling in full `Mathlib` without pre-built cache or verified `lean4export` + `nanoda` compatibility (causes overnight OOM/timeouts and export blowups across `nanoda`!). Any proof relying on `omega`/`linarith`/`ring` heavy Mathlib tactics when simple pure-Lean `ring`-style lemmas or `cring` suffice must be flagged and scoped cleanly. |
| **`KERN-02`** | **Strict Standard-Axiom Whitelist:** Every exported theorem MUST satisfy `#print axioms T ⊆ {propext, Classical.choice, Quot.sound}`. | Presence of ANY of: `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, `native_decide`, `admit`, `axiom` (custom), `unsafe`, `@[implemented_by]`, `@[extern]`, `@[csimp]` replacing proof-relevant definitions, `partial def` inside theorem statements, or `implemented_by` soundness holes! |
| **`KERN-03`** | **Triple-Kernel Export Compatibility (`lean` + `nanoda` + `lean4checker`/`lean4lean`):** Confirm every planned theorem uses only kernel features cleanly exported by `lean4export` (`v4.14.0`) and accepted by `nanoda` (`ammkrn/nanoda_lib`) AND `lean4checker` (and `lean4lean` if built). | Heavy kernel-level `decide` reduction on huge `Nat`/matrix terms that time out or stack-overflow in `nanoda`'s Rust reducer (prefer algebraic/structural proofs + small factored lemmas over giant closed `decide` terms!), universe-polymorphism quirks, or unverified `Quot`/inductive encodings. |
| **`KERN-04`** | **No `Lean` Kernel Bug Exposure:** Avoid known `v4.14.0` soundness-adjacent constructs: no `meta`/`unsafe` leakage, no `native_decide`, no oversized `match` compilation reliance, and keep proof terms compact and independently re-checkable in cold replay (`lake clean && lake build` → `lean4export` → `nanoda` + `lean4checker`). | Spec proposes `native_decide` for $D_4$ character tables, bilinear rank witnesses, or parity-check matrices (auto-`BLOCKER` — emits `Lean.ofReduceBool`!). |
| **`KERN-05`** | **Overnight Proof-Budget Realism:** Each theorem has an explicit proof sketch & tactic strategy (direct algebraic rewrite, induction, `Fin` case split, helper lemma chain) realistic for `tl-core` + `tl-domain` to finish cleanly with `0 sorry` well before paper writing. | Spec lists open research problems (e.g., proving global convergence of non-convex neural SGD, Millennium-level Navier–Stokes smoothness, or full constructive `ℝ` spectral theorem from scratch in zero-Mathlib `Init`) without reducing them to provable core lemmas! |

---

## 4. Round 1 Finding Taxonomy & Actionable Fix-List Template

### 4.1 Severity Definitions

- **`BLOCKER` (Must Fix Before `[DESIGN-GO]` — Hard Stop):**
  - Wrong algebra sign, signature, involution, or norm-definiteness claim (`ALG-*`).
  - Broken metriplectic/GENERIC degeneracy ($L\nabla S\neq 0$, $M\nabla E\neq 0$, wrong sign, $B\neq H^{\text{eff}}$, asymmetric attention claimed as gradient) OR missing discrete descent / unfixed `K=3 -> 32` readout-drift mechanism (`MET-*`).
  - Potentially singular Cayley/Boris denominator (`CAY-*`).
  - Data/symmetry/normalization leakage, `< 5` seeds, missing/unfair SOTA baselines, or unpowered/unfalsifiable primary claim (`STAT-*`, `SPLIT-*`).
  - Vacuous/false Lean theorem, `native_decide`/`sorry`/custom axiom dependency, unfeasible Mathlib bloat, or architecture-theorem mismatch (`LEAN-*`, `KERN-*`).
- **`MAJOR` (Must Fix in Round 1 Revision or Document Explicitly Before Run):**
  - Missing edge-case bound (e.g., floating-point overflow clamp on $\Delta t \|B\|$, non-trivial witness omitted from `lean_theorem_spec.md`, `ddof=1` or multiplicity correction omitted, missing one secondary ablation row, missing Frobenius–Schur check note, parity test missing extreme input regimes, unstated `allow_tf32=False`).
- **`MINOR` (Clarity / Tightness / Editorial Improvement — Non-Blocking):**
  - Notation collision, missing cross-reference between spec equation number and Lean theorem name, minor formatting or ambiguity in hyperparameter grid or stopping-tolerance reporting.

### 4.2 Round 1 Report & Surgical Fix-List Output Template

When triggered by `@audit-design-lead`, write the Round 1 audit using this exact structure:

```markdown
# Round 1 Mathematical Soundness, Experimental Rigor & Lean 4 Audit Report

- **Auditor:** `ad-r1-math`
- **Audited Commit / Timestamp / Files:** `<exact paths + SHA256 or line counts>`
- **Verdict:** `PASS` | `REVISE (BLOCKERs/MAJORs remain)` | `REJECT`
- **Counts:** `BLOCKER: <n>` | `MAJOR: <n>` | `MINOR: <n>`

## 1. Gate Scorecard (G1–G6)
| Gate | Status (`PASS`/`FAIL`/`PARTIAL`) | Blocking IDs | One-Line Justification |
| :--- | :---: | :--- | :--- |
| G1: Clifford / Spinor Algebra | ... | ... | ... |
| G2: Metriplectic / GENERIC & Readout-Drift Fix | ... | ... | ... |
| G3: Cayley / Boris Well-Posedness | ... | ... | ... |
| G4: Symmetry, Bilinear Rank & X-Ray Kernel Contract | ... | ... | ... |
| G5: Statistical Power, Splits & Ablations | ... | ... | ... |
| G6: Triple-Kernel Lean 4 Spec & Non-Vacuity | ... | ... | ... |

## 2. Equation-by-Equation Verification Log
| Spec Ref (`file:line` / `Eq. #`) | Check ID | Claim Verified | Verification Method (Algebra / Python Counterexample / Witness) | Result |
| :--- | :--- | :--- | :--- | :---: |

## 3. Itemized Findings & Surgical Fix List

### For `math-arch-lead` (`src/ARCHITECTURE_MATH_SPEC.md`, `src/lean_theorem_spec.md`)
- **`[BLOCKER | R1-M-01]` (`<Check ID>`, `<file:line / Eq. #>`)**
  - **Defect:** `<exact mathematical flaw or minimal counterexample>`
  - **Impact:** `<what breaks in code, Lean, or headline claim>`
  - **Exact Required Fix:** `<drop-in corrected equation / hypothesis / witness / proof scope>`
  - **Re-Audit Acceptance Test:** `<how ad-r1-math / ad-r2-* will verify fix>`

### For `clean-ideate-lead` (`audits/ideation_proposal.md`)
- **`[BLOCKER | R1-E-01]` (`<Check ID>`, `<file:line / §#>`)**
  - **Defect:** `<exact statistical, split, leakage, baseline, or claim-scope flaw>`
  - **Impact:** `<how it invalidates the experiment or wastes H100 budget>`
  - **Exact Required Fix:** `<exact seed count / split rule / ablation row / CI test / scoped claim>`
  - **Re-Audit Acceptance Test:** `<objective verification condition>`

## 4. Confirmed Clean / Passed Items (Do Not Regress)
- `<concise list of verified equations, non-vacuous theorems, and sound controls>`
```

---

## 5. Round 1 Trigger Execution Protocol (For `ad-r1-math`)

1. Upon wake-up from `@audit-design-lead`, read the exact target files specified (checking SHA/line counts so findings cite exact `file:line` and `Eq. #`).
2. Independently **verify algebra and counterexamples numerically** (using a quick read-only `python3` scratch script for multiplication tables, involution signs, discrete energy/Lyapunov steps, Cayley denominators, Schur dimension sums, power calculations, and `TC`/rank checks — never trust prose derivations alone!).
3. Write the completed Round 1 report strictly to the output path directed by `@audit-design-lead` (without modifying `src/`, `inputs/`, `analysis/`, or `archive_phase1/`).
4. Post ONE concise summary to `@audit-design-lead` with verdict, `BLOCKER`/`MAJOR`/`MINOR` counts, top 3 findings, and report path, then park with `swarm_wait`.
