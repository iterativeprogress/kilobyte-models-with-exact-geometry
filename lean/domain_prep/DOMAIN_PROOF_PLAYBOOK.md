# Domain Proof Playbook — Pure Lean 4 (`v4.14.0`, Zero Mathlib, `nanoda`-Friendly)

Prep reference for `FrontierLab/Domain*.lean`. No domain is finalized yet; upon `[DOMAIN-GO]` + `src/lean_theorem_spec.md`, instantiate the matching section into `FrontierLab/DomainDefs.lean`, `FrontierLab/DomainTheorems.lean`, and `FrontierLab/DomainWitnesses.lean` (export from `FrontierLab.lean`).

## 0. Hard Constraints & `nanoda`-Friendly Design Rules

- **Toolchain & Axioms:** `leanprover/lean4:v4.14.0`, zero Mathlib/external deps, zero `sorry`/`admit`/`axiom`/`unsafe`/`partial`/`extern`/`implemented_by`/`native_decide`/`ofReduceBool`/`trustCompiler`. Transitive axioms must lie strictly in `{propext, Classical.choice, Quot.sound}` (prefer constructive proofs without `Classical.choice` wherever easy).
- **Reuse `FrontierLab` Core:** Build directly on `Zero`, `One`, `CommRing`, `OrderedCommRing`, `OrderedField`, `RatQ` (`Algebra.lean`), and `Cl30Even`, `rev`, `ip`, `normSq`, `comm`, `IsPureBivector` (`Cl30Def.lean`).
- **Keep Kernel Terms Small (`nanoda` / `lean4export` / `lean4checker` / `lean4lean`):**
  1. Never prove sized statements by `decide` over large `Fin n` tables or deep `simp` unfolding; prove polymorphically for all `n : Nat` by induction on `n` and algebraic rewriting (`rw`/`calc`).
  2. Define finite sums recursively on `n` (`finSum : (n : Nat) → (Fin n → R) → R`), never via `List.range` / `Array.foldl`, so `finSum_add`, `finSum_smul`, `finSum_zero`, and `finSum_swap` are 3–5 line structural inductions.
  3. Keep `v2` capacity scaling (directive `#159`: `4 KB`–`2 MB`, multi-grade Clifford, spectral/graph couplings, DEQ/Cayley–Boris) **symbolic in Lean**: quantify over abstract `(n, H, J, A, B)` rather than instantiating giant concrete matrices in Lean source. Put small concrete non-vacuity witnesses (`n = 2..4`, `l = m = 2..3`) in `DomainWitnesses.lean` so every `structure`/`class` is constructively inhabited.
  4. Avoid `Quotient.sound` blowups on `RatQ` inside inner loops: prove theorems polymorphically over `[OrderedField R]`, then instantiate once with `RatQ` (witnessing non-vacuity via `OrderedField RatQ`).

```lean
-- Shared zero-Mathlib finite sum & inner product (reusable across all 3 domains)
def finSum {R : Type u} [CommRing R] : (n : Nat) → (Fin n → R) → R
  | 0, _     => 0
  | n + 1, f => f ⟨n, Nat.lt_succ_self n⟩ + finSum n (fun i => f i.castSucc)

def dot {R : Type u} [CommRing R] {n : Nat} (u v : Fin n → R) : R :=
  finSum n (fun i => u i * v i)
-- Core 4-line induction lemmas: finSum_zero, finSum_add, finSum_neg, finSum_smul,
-- finSum_swap (Fubini), dot_comm, dot_add_left, dot_smul_left, dot_self_nonneg.
```

---

## 1. Candidate A — QEC (Surface Codes & IBM Bivariate Bicycle qLDPC)

### 1.1 Representations (`GF(2)` via `Bool`, zero `ZMod` overhead)
```lean
abbrev BVec (n : Nat) := Fin n → Bool
def bvXor {n : Nat} (a b : BVec n) : BVec n := fun i => xor (a i) (b i)

def finXor : (n : Nat) → (Fin n → Bool) → Bool
  | 0, _     => false
  | n + 1, f => xor (f ⟨n, Nat.lt_succ_self n⟩) (finXor n (fun i => f i.castSucc))

def dot2 {n : Nat} (a b : BVec n) : Bool := finXor n (fun i => a i && b i)

structure Pauli (n : Nat) where
  x : BVec n
  z : BVec n

def symp {n : Nat} (p q : Pauli n) : Bool :=
  xor (dot2 p.x q.z) (dot2 p.z q.x)

structure CSSCode (mx mz n : Nat) where
  hx : Fin mx → BVec n
  hz : Fin mz → BVec n
  commutes : ∀ (i : Fin mx) (j : Fin mz), dot2 (hx i) (hz j) = false

def synX {mx mz n : Nat} (C : CSSCode mx mz n) (ez : BVec n) : BVec mx :=
  fun i => dot2 (C.hx i) ez
def synZ {mx mz n : Nat} (C : CSSCode mx mz n) (ex : BVec n) : BVec mz :=
  fun j => dot2 (C.hz j) ex
```

### 1.2 Core Proof Strategies (All Constructive, Zero `Classical.choice`)
1. **`GF(2)` & `dot2` algebra:** `xor_comm`, `xor_assoc`, `xor_self`, `and_xor_distrib_left` are 1-line `by cases a <;> cases b <;> rfl`. Deduce `dot2_comm`, `dot2_xor_left`, `dot2_xor_right`, `dot2_zero`, and `symp_self : symp p p = false` by induction on `n` using `finXor_xor` and `finXor_swap`.
2. **Pauli-Clifford commutation `[P₁, P₂] = 0 ↔ ⟨P₁, P₂⟩_s = 0`:** Model signed Pauli operators with phase `ph : Fin 4` (representing `i^{ph}`) where `P₁ * P₂` has phase `ph₁ + ph₂ + 2 * (count of X·Z overlaps mod 2)` — specifically prove the single-qubit `4`-case lemma on `(x₁, z₁, x₂, z₂) : Bool` (`by cases x₁ <;> cases z₁ <;> cases x₂ <;> cases z₂ <;> decide`, only 16 tiny cases!), then lift to `n` qubits by induction on `n` showing `mulPhase p q - mulPhase q p = (if symp p q then 2 else 0) mod 4`. Thus `pmul P₁ P₂ = pmul P₂ P₁ ↔ symp P₁ P₂ = false` (phase offset `0` vs `2`, i.e., `+1` vs `-1`).
   - *Clifford equivariance:* Define elementary symplectic generators (`H`, `CNOT`, `S`) on `Pauli n`; prove each preserves `symp (g p) (g q) = symp p q` in 3–5 lines. Any finite circuit `List CliffGate` preserves `symp` by list induction!
3. **CSS condition & syndrome linearity:**
   - `synX C (bvXor e₁ e₂) = bvXor (synX C e₁) (synX C e₂)` via `funext i; exact dot2_xor_right _ _ _`.
   - Stabilizer blindness: `synX C (C.hz j) = 0` directly from `C.commutes`, and for any `s ∈ rowSpan C.hz` (inductive predicate `InRowSpan`), `synX C s = 0` by structural induction on the membership proof!
4. **Logical operators & stabilizer equivalence:**
   - `InRowSpan rows v` (inductive: `zero`, `add_row i`), proving closure under `bvXor`.
   - Coset equivalence `e₁ ~_Z e₂ := InRowSpan C.hz (bvXor e₁ e₂)`: prove it is an equivalence relation, preserves syndrome (`synX C e₁ = synX C e₂`), and preserves commutation with every X-logical `lx` (`∀ j, dot2 lx (C.hz j) = false → dot2 lx e₁ = dot2 lx e₂`).
   - Define `IsLogicalZ C lz := (∀ i, dot2 (C.hx i) lz = false) ∧ ¬ InRowSpan C.hz lz`; prove coset invariance (`lz₁ ~_Z lz₂ → IsLogicalZ C lz₁ → IsLogicalZ C lz₂`).
5. **IBM Bivariate Bicycle (BB) qLDPC Symbolic Proof (All `(l, m)` at once!):**
   - Represent elements of `GF(2)[x, y]/(x^l - 1, y^m - 1)` as `Poly2 l m := Fin l → Fin m → Bool` with cyclic index shift `shiftX`/`shiftY` and convolution `conv2` (using `Fin.add`/`Fin.sub` modular arithmetic, zero matrix expansion!).
   - Prove `conv2_comm : conv2 A B = conv2 B A` and `transpose_conv2` (`Aᵀ` reverses shifts) symbolically over any `(l, m)`. Then `H_X = [A | B]`, `H_Z = [Bᵀ | Aᵀ]` satisfies `H_X H_Zᵀ = A B + B A = 0` in 3 lines for *every* BB code (including `[[144, 12, 12]]` gross code!) with O(1) kernel cost.
6. **Metriplectic Clifford Spin-Glass Lyapunov Descent on Syndrome Energy:**
   - Map syndrome bits to Ising spins `spin : Bool → Int := fun b => if b then -1 else 1`, proving the homomorphism `spin (xor a b) = spin a * spin b`.
   - Define weighted syndrome energy `synEnergy w syn := finSum m (fun c => w c * (1 - spin (syn c)))` (or integer defect count `2 * Σ w_c [syn_c = true]`) for `w c ≥ 0`.
   - Prove: (a) `synEnergy w s ≥ 0`, and for `∀ c, w c > 0`, `synEnergy w s = 0 ↔ ∀ c, s c = false`; (b) single-qubit X-flip exact delta `synEnergy w (synZ C (bvXor e (basis q))) - synEnergy w (synZ C e) = 2 * Σ_{c} w c * (if C.hz c q then spin (synZ C e c) else 0)`; (c) any strictly-negative-delta flip sequence strictly decreases `synEnergy` by `≥ 2`, bounding step count by `synEnergy w s₀ / 2` (exact finite termination to a local minimum without `Classical.choice`!).
   - Connect continuous relaxation (`m_q ∈ S²` via `Cl30Even` / `Vec3` Cayley rotor): reuse `MetriplecticV2` Lyapunov descent on `F(m) = -⟨h, m⟩` + exact sign-rounding soundness.

**Witnesses (`DomainWitnesses.lean`):** `[[4, 2, 2]]` CSS code (or `[[7, 1, 3]]` Steane), concrete BB code at `(l, m) = (2, 2)`, non-trivial logical `lz` proved `¬ InRowSpan C.hz lz` by finding an explicit `lx` with `dot2 lx lz = true` and `∀ j, dot2 lx (C.hz j) = false` (dual-certificate trick — instant, zero search!).

---

## 2. Candidate B — MHD / Vlasov–Poisson Plasma Turbulence Closures

### 2.1 Representations (Polymorphic over `CommRing` / `OrderedCommRing` / `OrderedField`)
```lean
abbrev Vec (n : Nat) (R : Type u) := Fin n → R
abbrev LinOp (n : Nat) (R : Type u) := Vec n R → Vec n R

def IsLinear {n : Nat} {R : Type u} [CommRing R] (A : LinOp n R) : Prop :=
  (∀ u v, A (fun i => u i + v i) = fun i => A u i + A v i) ∧
  (∀ c u, A (fun i => c * u i) = fun i => c * A u i)

def IsSkew {n : Nat} {R : Type u} [CommRing R] (L : LinOp n R) : Prop :=
  ∀ u v, dot u (L v) = -dot (L u) v

def IsPSD {n : Nat} {R : Type u} [OrderedCommRing R] (M : LinOp n R) : Prop :=
  (∀ u v, dot u (M v) = dot (M u) v) ∧ (∀ u, 0 ≤ dot u (M u))

-- Discrete exterior calculus / finite-volume / spectral vector-calculus complex
structure DiscreteVecCalc (nS nV : Nat) (R : Type u) [CommRing R] where
  grad : Vec nS R → Vec nV R
  curl : Vec nV R → Vec nV R
  div  : Vec nV R → Vec nS R
  div_curl_zero : ∀ f, div (curl f) = fun _ => 0   -- ∇·(∇×f) = 0
  curl_grad_zero : ∀ φ, curl (grad φ) = fun _ => 0 -- ∇×(∇φ) = 0
  div_adj_grad : ∀ φ u, dot φ (div u) = -dot (grad φ) u -- SBP / periodic BC
  curl_symm    : ∀ u v, dot u (curl v) = dot (curl u) v
```

### 2.2 Core Proof Strategies
1. **Discrete `∇·B = 0` & Divergence-Free Induction:** With `B_{t} = curl E_ind` (ideal `E_ind = u × B` or resistive `E_ind = u × B - η J`), `div B_t = div (curl E_ind) = 0` in 1 line. For Forward Euler / Midpoint / Crank–Nicolson, induction on `k : Nat` gives `∀ k, div (B k) = 0` from `div (B 0) = 0`.
2. **GENERIC Casimirs (Magnetic Helicity, Cross-Helicity, Enstrophy):**
   - For any skew operator `L` with `L (gradC) = 0`, prove `⟨gradC, L gradE⟩ = -⟨L gradC, gradE⟩ = 0` (also reuse `MetriplecticV2` Theorem V2.1!).
   - *Discrete Magnetic Helicity* `H_m = ⟨A, B⟩` with `B = curl A`: under ideal induction `∂_t A = u × B - grad φ`, `∂_t B = curl (u × B)`, using `curl_symm`, `div_adj_grad`, `div B = 0`, and pointwise triple-product orthogonality `u×B · B = 0`: `dH_m/dt = ⟨∂_t A, B⟩ + ⟨A, ∂_t B⟩ = ⟨u×B, B⟩ - ⟨grad φ, B⟩ + ⟨curl A, u×B⟩ = 0 + ⟨φ, div B⟩ + ⟨B, u×B⟩ = 0`!
   - *Discrete Cross-Helicity* `H_c = ⟨u, B⟩` & *2D Enstrophy* `Z = ½‖ω‖²`: reduce via pointwise `u · (ω × u) = 0` / skew advection `IsSkew (advect u)` + `div_adj_grad` to 4–6 line algebraic cancellations.
   - *Spectral Triad / Shell Conservation:* For any single triad `(k, p, q)` with `k + p + q = 0` and transverse modes (`k·u_k = 0`), prove energy & enstrophy triad-sum cancellation directly on `(Vec3 R)^3` over `CommRing` — independent of Fourier cutoff `N_k`!
3. **Closed-Form Sub-Grid Eddy-Viscosity / Hyper-Resistivity Closures (First & Second Law):**
   - Factor any eddy-viscosity / hyper-resistivity operator in Gram form `M_ν z := fun x => ν(z) • Kᵀ (K x)` where `ν(z) ≥ 0` (Smagorinsky `ν_t = (C_s Δ)² |S|`, Leray, or `p`-th hyper-viscosity `K = (-Δ)^{p/2}` / repeated `curl` or `grad`).
   - Prove `IsPSD` immediately: `dot u (Kᵀ (K v)) = dot (K u) (K v)` and `0 ≤ ν(z) * dot (K u) (K u)` by `OrderedCommRing.mul_nonneg` + `sq_nonneg`.
   - *Exact First Law (Total Energy Conservation):* With internal-energy state `e_int` (`d e_int/dt = ν(z) ‖K z‖² ≥ 0`), total energy `E_tot = ½‖z‖² + e_int` satisfies `dE_tot/dt = ⟨z, L z⟩ - ν(z)‖K z‖² + ν(z)‖K z‖² = 0`! For pure-state entropy/GENERIC form `ż = L(∇E) + M(∇S)` with `M` projected orthogonal to `∇E` (`M(∇E) = 0`), `⟨∇E, ż⟩ = 0` and `⟨∇S, ż⟩ = ⟨∇S, M(∇S)⟩ ≥ 0`.
4. **Algebraic Discrete Energy-Norm Stability & Unconditional Non-Blowup:**
   - **Midpoint / Crank–Nicolson Theorem (zero `Real`/`exp` needed!):** If `z_{k+1} - z_k = Δt * (L_k z_mid - ν_k • Kᵀ (K z_mid))` where `z_mid = ½(z_{k+1} + z_k)`, `IsSkew L_k`, `Δt ≥ 0`, `ν_k ≥ 0`, pair both sides with `z_mid`:
     - LHS: `dot z_mid (z_{k+1} - z_k) = ½ (‖z_{k+1}‖² - ‖z_k‖²)` (exact polarization identity!).
     - RHS: `Δt * 0 - Δt * ν_k * ‖K z_mid‖² ≤ 0`.
     - Induction on `k`: `∀ k, ‖z_k‖² ≤ ‖z_0‖²` AND exact discrete dissipation telescope `½‖z_0‖² - ½‖z_K‖² = Σ_{k<K} Δt * ν_k * ‖K z_mid,k‖²`!
   - **Vlasov–Poisson Analog:** Combine skew phase-space advection `L_VP` (`⟨f, L_VP f⟩ = 0` ⇒ exact discrete `L²` Casimir) with coupled Poisson electric field `E = -grad φ`, `div E = ρ(f)`: exact energy conservation `½‖v‖² + ½‖E‖²` via `div_adj_grad`.

**Witnesses (`DomainWitnesses.lean`):** 1-triad 3D wavevector `(k, p, q) = ((1,0,0), (0,1,0), (-1,-1,0))` over `RatQ`, explicit `3×3` skew matrix `L` + `2×3` Gram factor `K`, explicit 2-step Crank–Nicolson trajectory proving `‖z₂‖² ≤ ‖z₀‖²` and `div B_k = 0`.

---

## 3. Candidate C — Frustrated Quantum Many-Body Magnetism (`J₁–J₂` / Kitaev–Heisenberg / `Fe₄S₄`)

### 3.1 Representations (Constructive `Cpx R` + Real Fast-Path over `OrderedField R`)
```lean
@[ext] structure Cpx (R : Type u) where
  re : R
  im : R
-- CommRing (Cpx R) instance + conj ⟨a.re, -a.im⟩ + absSq a := a.re*a.re + a.im*a.im
-- Prove over OrderedCommRing R: 0 ≤ absSq a, absSq a = 0 ↔ a = 0, absSq (a*b) = absSq a * absSq b

abbrev CVec (n : Nat) (R : Type u) := Fin n → Cpx R
def cip {n : Nat} {R : Type u} [CommRing R] (u v : CVec n R) : Cpx R :=
  finSum n (fun i => Cpx.conj (u i) * v i)
def cnormSq {n : Nat} {R : Type u} [OrderedCommRing R] (u : CVec n R) : R :=
  finSum n (fun i => Cpx.absSq (u i)) -- exact equality: cip u u = ⟨cnormSq u, 0⟩

def IsHermitian {n : Nat} {R : Type u} [CommRing R] (H : CVec n R → CVec n R) : Prop :=
  ∀ u v, cip u (H v) = cip (H u) v
-- Real symmetric fast-path (Vec n R, dot, IsSymm) shares the exact same proof structure!
```

### 3.2 Core Proof Strategies
1. **Inner-Product & Hermitian Properties (Zero `sqrt` / Zero `Real`):**
   - `cip_conj_symm : cip v u = Cpx.conj (cip u v)` via `finSum` induction + `Cpx.conj_mul`.
   - `cip_self : cip u u = ⟨cnormSq u, 0⟩`, `cnormSq_nonneg : 0 ≤ cnormSq u`, and `cnormSq_eq_zero_iff : cnormSq u = 0 ↔ u = 0` (sum of nonneg terms equals 0 ↔ each term equals 0, by induction on `n`!).
   - `hermitian_expect_im_zero : IsHermitian H → (cip ψ (H ψ)).im = 0` (3 lines from `cip_conj_symm`: `z = conj z → z.im = 0` since `2 * z.im = 0` in `OrderedField`).
   - Gram positivity: if `adj A A†`, then `cip ψ (A† (A ψ)) = cip (A ψ) (A ψ) = ⟨cnormSq (A ψ), 0⟩` ⇒ `(cip ψ (A† (A ψ))).re ≥ 0`.
2. **Rayleigh–Ritz Variational Principle (Two Constructive Forms, Zero Spectral-Theorem Axiom!):**
   - **Form 1 (Orthogonal Eigenbasis):** Given `basis : Fin d → CVec n R` with `cip (basis j) (basis k) = 0` for `j ≠ k`, `H (basis k) = (lam k) • basis k` (`lam k : R`), `E₀ ≤ lam k`, and `ψ = Σ c_k • basis k`:
     - Prove Parseval `cnormSq ψ = Σ |c_k|² * cnormSq (basis k)` and spectral expectation `(cip ψ (H ψ)).re = Σ |c_k|² * lam k * cnormSq (basis k)`.
     - Term-by-term monotonicity gives `E₀ * cnormSq ψ ≤ (cip ψ (H ψ)).re`, and over `OrderedField R` for `ψ ≠ 0` (`0 < cnormSq ψ`): `E₀ ≤ (cip ψ (H ψ)).re * (cnormSq ψ)⁻¹`.
   - **Form 2 (Sum-of-Squares / Frustration-Free / Anderson Cluster Lower Bound):**
     If `H ψ - E₀ • ψ = Σ_{α < m} w_α • (A_α† (A_α ψ))` with `∀ α, 0 ≤ w_α` (an exact algebraic certificate exported from Python/SDP over `RatQ`!), then:
     `(cip ψ (H ψ)).re - E₀ * cnormSq ψ = Σ_α w_α * cnormSq (A_α ψ) ≥ 0`
     immediately! Covers:
     - **Majumdar–Ghosh (`J₁–J₂` at `J₂ = J₁/2`):** rewrite each 3-site block `h_{i,i+1,i+2} = S_i·S_{i+1} + S_{i+1}·S_{i+2} + S_i·S_{i+2}` as `½ (S_tot² - 9/4)` and observe `S_tot² - 3/4 ≥ 0` on spin-`1/2` triples (eigenvalues `{3/4, 15/4}`, explicit SoS on `ℂ⁸`!), giving exact ground-state lower bound `E₀ ≥ -(3/8) N J₁` for *all* chain lengths `N` by summing `N` blocks!
     - **Anderson Cluster Bounds (`J₁–J₂` / `Fe₄S₄` cubane):** decompose `H = Σ_c H_c`, prove `H_c - e_c I = Σ w_{c,α} A† A` on the small local cluster, then lift `E₀ ≥ Σ_c e_c` globally to arbitrary lattice size `N` via `finSum`!
3. **Global `SU(2)` Spinor Invariance of Heisenberg Exchange `S_i · S_j` under `Cl+(3,0)`:**
   - **Classical / Vector-Spin Level (direct reuse of `Cl30Def.lean`):**
     For pure bivectors `s₁, s₂ : Cl30Even R` (`s₁.s = 0`, `s₂.s = 0`), define `sand q v := q * v * rev q`.
     Prove `sand_isPure : IsPureBivector v → IsPureBivector (sand q v)`, `normSq_sand : normSq (sand q v) = (normSq q)^2 * normSq v`, and polarize `2 * ip a b = normSq (a + b) - normSq a - normSq b` to get:
     `ip (sand q s₁) (sand q s₂) = (normSq q)^2 * ip s₁ s₂`.
     Hence for unit spinors (`normSq q = 1`), `ip (sand q s₁) (sand q s₂) = ip s₁ s₂` over any `CommRing`!
   - **Quantum Spin-`1/2` `SU(2)` Level (exact `2×2` representation of `Cl+(3,0)`):**
     Embed `q = ⟨s, x, y, z⟩ : Cl30Even R` into `SU2Mat q : Mat2 (Cpx R) := ![![⟨s, -z⟩, ⟨-y, -x⟩], ![⟨y, -x⟩, ⟨s, z⟩]]` (note `det = normSq q`, `U† U = normSq q • I` — proved in 4 `ring`/component lines!).
     Define exact Pauli matrices `σ_x, σ_y, σ_z : Mat2 (Cpx R)` and verify the homomorphism identity `U(q)† σ_α U(q) = Σ_β R_{αβ}(q) σ_β` where `R(q)` is the exact `Cl+(3,0)` sandwich matrix (orthogonal: `R(q)ᵀ R(q) = (normSq q)^2 • I`).
     Then for the two-site Heisenberg swap/exchange operator on `ℂ⁴ = ℂ² ⊗ ℂ²` (`H_ij = σ_x⊗σ_x + σ_y⊗σ_y + σ_z⊗σ_z`, or directly `2 * SWAP - I`!):
     - **Ultra-clean shortcut:** prove `H_ij = 2 * SWAP - I` directly on `Fin 4 → Cpx R`, and prove `(U ⊗ U) ∘ SWAP = SWAP ∘ (U ⊗ U)` in 4 lines by bilinear Kronecker factorization `(U a) ⊗ (U b) = (U ⊗ U) (a ⊗ b)`! Then `(U ⊗ U)† H_ij (U ⊗ U) = H_ij` for *every* `q : Cl30Even R` with `normSq q = 1`!
     - Lift to arbitrary `N`-site Heisenberg Hamiltonian `H = Σ_{i,j} J_{ij} S_i · S_j` (invariant under global `U^{\otimes N}`)!
     - *Kitaev–Heisenberg note:* Prove bond-directional `K_γ S_i^γ S_j^γ` invariance under discrete `π`-spinor rotations `q ∈ {e₂₃, e₃₁, e₁₂}` (each flips two components, preserves squares) and cubic cyclic permutation `q_C3 = (1 + e₂₃ + e₃₁ + e₁₂)/2` (`normSq = 1` over `RatQ`!).

**Witnesses (`DomainWitnesses.lean`):** Spin-`1/2` singlet `(|01⟩ - |10⟩) : CVec 4 RatQ` achieving exact `H_12 ψ = -3 ψ` (eigenvalue `-3/4` for `S₁·S₂ = ¼ H_12`), non-trivial unit spinor `q = ⟨3/5, 4/5, 0, 0⟩ : Cl30Even RatQ` (`normSq q = 1`, zero `sqrt`!), and 2×2/3-site SoS certificate verified over `RatQ`.

---

## 4. Integration Checklist Upon `[DOMAIN-GO]`

1. Read `src/lean_theorem_spec.md` and map every numbered spec item 1-to-1 to Lean theorem names in `FrontierLab/DomainDefs.lean`, `FrontierLab/DomainTheorems.lean`, `FrontierLab/DomainWitnesses.lean`.
2. Export new modules from `FrontierLab/FrontierLab.lean` (do NOT alter core proof signatures in `MetriplecticV2.lean`).
3. Verify: `lake build`, zero forbidden tokens (`sorry`, `admit`, `axiom `, `unsafe`, `partial `, `native_decide`), `#print axioms` strictly `⊆ {propext, Classical.choice, Quot.sound}`, and report exact theorem/def counts + witness coverage to `@triple-lean-lead` for Round 1 triple-kernel audit.
