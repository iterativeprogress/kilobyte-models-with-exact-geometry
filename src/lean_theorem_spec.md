# Master Triple-Kernel Lean 4 Formal Proof Specification (`FrontierLab` — Metriplectic Clifford Architecture v2)

**Status:** Phase 2 Specialized Specification — **TARGET LOCKED: Candidate B — 3D Incompressible Resistive & Strongly Helical MHD Online LES SGS Closure** ([ideation_proposal.md](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md)) — Ready for `audit-design-lead` Round 1/2 & `triple-lean-lead` (`tl-core` & `tl-domain`)  
**Baseline:** Upgraded from Phase 1 `FrontierProofs` ([LEAN_VERIFICATION_REPORT.md](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/LEAN_VERIFICATION_REPORT.md): 289 theorems, 4,633 lines, `14.56 s` clean build on `leanprover/lean4:v4.14.0`, zero Mathlib, zero forbidden tokens, `86` audited top-level declarations using only `{propext, Classical.choice, Quot.sound}`).  
**Target Toolchain:** `leanprover/lean4:v4.14.0` — **QUAD-KERNEL VERIFICATION** (4 independent kernels **built, configured, and adversarially self-tested** under [KERNEL_SETUP_REPORT.md](file:///Users/gavin/Desktop/deducing/lean/kernels/KERNEL_SETUP_REPORT.md) via `lean/kernels/run_triple_kernel.sh`): (1) official `lean` v4.14.0 C++ kernel, (2) `nanoda_bin` Rust kernel (`nanoda_lib v0.4.33`) via `lean4export` NDJSON 3.1.0, (3) `lean4checker` v4.14.0 fresh `.olean` replayer, and (4) `lean4lean` independent Lean-in-Lean kernel.  
**Global Cross-Module Standards (synchronized across `math_dynamics_v2.md`, `math_symmetry_v2.md`, `math_compiler_v2.md`, `lean_theorem_spec.md`):**
1. **Exact Hamilton Dual Bivector Basis in $\mathrm{Cl}_{3,0}$:** $(B_1, B_2, B_3) = (e_{32}, e_{13}, e_{21}) = (-e_{23}, -e_{31}, -e_{12})$, pseudoscalar $I = e_{123}$ ($I^2 = -1$, $B_k = -I e_k$, $I B_k = +e_k$, $B_1 B_2 = +B_3$).
2. **Exact Damping Convention Map:** $\tilde{\alpha} := \alpha_{\text{lean}} = 2\alpha_{\text{avx}} = 4\alpha_{\text{cl}}$, so $\boldsymbol{\Omega} = \gamma\mathbf{h} + \tilde{\alpha}(\mathbf{m}\times\mathbf{h}) = \gamma\mathbf{h} + 2\alpha_{\text{avx}}(\mathbf{m}\times\mathbf{h}) = \gamma H + 2\alpha_{\text{cl}}[M, H]$ everywhere (since $[M, H] = 2(\mathbf{m}\times\mathbf{h})$ in `Cl30Even`).
3. **Uncapped Pareto Capacity (per directive `#159`/`#197`):** Primary deployed MHD closure **`64–256 KB`** (no artificial `548 B` cap!), plus Principal-Axis X-Ray Pareto ladder **`512 B → 4 KB → 32 KB → 64 KB → 128 KB → 256 KB`**.
4. **Honest Scope Boundaries:** **NO** global Jacobi identity claimed for arbitrary neural spatially coupled $L_\theta(z)$ (exact Jacobi holds strictly on the Lie–Poisson gyro cell; global skew-symmetry + degeneracy + exact First/Second Laws hold everywhere); **NO** `< 1 µs` claim for full `64³` 3D grid (HBM3 speed-of-light lower bound `3.8 µs`); **NO** claim of direct tokamak poloidal coil control; **NO** claim of Clay-level smooth continuous 3D MHD regularity or bit-exact IEEE-754 CUDA equivalence (Lean certifies exact `RatQ`/`OrderedField` algebra, symmetries, discrete First/Second Laws, solenoidal preservation, and global-in-time non-blow-up).

---

## 1. Strict Pure-Lean-4 Triple-Kernel Engineering Contract

### 1.1 Zero-Mathlib, Zero-Escape-Hatch Invariants
1. **Dependencies:** Pure Lean 4 `Init` only (zero Mathlib, zero Batteries/Std external packages). Target clean rebuild (`lake clean && lake build`): **`< 20 s`** for `FrontierLab.Core` and **`< 30 s`** with one specialized `FrontierLab.Domain.*` slot.
2. **Standard Foundational Axioms Only:** Every theorem, lemma, instance, and public definition must depend **exclusively** on a subset of:
   - `propext`
   - `Classical.choice`
   - `Quot.sound`
   (Zero `sorryAx`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`, zero custom axioms.)
3. **Hard-Fail Forbidden Tokens (strictly ZERO occurrences outside docstrings/comments):**
   `sorry`, `sorryAx`, `admit`, `axiom`, `unsafe`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, `extern`.  
   Also ZERO guillemet-escaped equivalents (`«sorry»`, `«axiom»`, etc.), ZERO core Prop redefinitions (`True`, `False`, `Eq`, `And`, `Or`, `Not`), ZERO `#print` / `theorem` / `lemma` macro hijacks, and ZERO kernel-bypass `set_option` flags (`debug.skipKernelTC`, `debug.proofAsSorry`, `debug.byAsSorry`, `debug.skipProofs`, `debug.checkKernel`, `warn.sorry`, `trustCompiler`, `allowAxiom`).
4. **Warning-Token Hygiene (matching [audit_lean_nonvacuity.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/verify/audit_lean_nonvacuity.py#L43-L50)):**
   - **ZERO** `opaque`, `partial`, `lcProof`, `lcCast`, `initialize`, `builtin_initialize`.
   - **Decouple `import Lean`:** In Phase 1, `PolyRing.lean` imported `Lean` to define `elab "cring"`. In v2, **split** it into:
     - `FrontierLab/PolyRing.lean` — pure `Init` only (`RExpr`, `Poly`, `norm`, `eval`, `eval_eq_of_norm_eq`). Zero `import Lean`!
     - `FrontierLab/PolyRingTactic.lean` — elaboration-only `import Lean` defining `elab "cring"`. Never listed as a theorem-proof dependency in exported kernel environments (`lean4export` exports only `FrontierLab.Core` / `FrontierLab.Domain` declarations and their transitive `Init.*` proof terms, which contain **zero** `Lean.*` meta-constants).

### 1.2 `nanoda`, `lean4export`, and `lean4checker` / `lean4lean` Term-Size Discipline
Independent Lean 4 kernels (`nanoda` in Rust; `lean4lean` in Lean) lack the C++ compiler's native GMP/fast-path optimizations and reject malformed universe/meta artifacts. Every proof in `FrontierLab` must obey:
1. **No giant kernel `decide` / `bv_decide` tables:** Never evaluate large ground matrices (e.g., $64 \times 64$, $144 \times 144$, or $2^{4384}$) via `decide`. Restrict `decide` strictly to tiny finite enumerations ($\le 8$ elements, e.g., `D4`, `Bool`/`F2`, `Fin 3`, 1-qubit `Pauli1`).
2. **Algebraic reflection over concrete enumeration:** Close multilinear/ring identities via `cring` (`eval_eq_of_norm_eq ... rfl` on canonical sorted monomial lists — typically $10$–$120$ monomials, producing tiny constant-size kernel terms). For `Cl30` (8D, up to 64 bilinear terms per coordinate), prove component-wise identities via `simp only [...] <;> cring` (never monolithic 8-tuple `rfl` over expanded products!).
3. **Factored arithmetic for big constants:** Prove large numeric bounds (e.g., BB `[[144,12,12]]` or capacity bounds) via symbolic/exponent identities rather than WHNF reduction of huge `Nat` numerals.
4. **Shallow `set_option` & universe hygiene:** Use default `maxHeartbeats` (`200000`) and avoid `maxRecDepth` hacks except a documented bounded bump (`≤ 2048`) strictly inside `PolyRingTactic.lean` if ever needed. Keep polymorphic structures at a single universe `Type u`, and keep concrete finite structures (`F2`, `Int`, `RatQ`, `GaussQ`, `Pauli1`, `D4`) in `Type 0` (prevents universe-param explosion in `lean4export` / `nanoda`).
5. **No compiler-only primitives in proofs:** Avoid `WellFounded.fix` when structural recursion on `Nat` / `List` / `Fin n` suffices (keeps reduction tiny and transparent in `nanoda` and `lean4lean`).
6. **Exact Triple-Kernel Execution Pipeline (target for `triple-lean-lead`):**
   ```bash
   # Kernel 1: Lean v4.14.0 C++ Kernel + Axiom & Non-Vacuity Audit
   lake clean && lake build
   lake env lean AxiomAudit.lean
   bash verify/audit_lean.sh . verify/lean_audit_v2.json

   # Export pure kernel environment (pin lean4export to v4.14.0 tag/commit)
   lake env lean4export FrontierLab -- <public FrontierLab theorem names> > build/frontier_v2.export

   # Kernel 2: Independent Rust Lean 4 Kernel (nanoda)
   nanoda_bin --config nanoda_v414.json build/frontier_v2.export

   # Kernel 3: Independent Environment Replay (lean4checker / lean4lean pinned to v4.14.0)
   lake env lean4checker --fresh FrontierLab
   # (or lean4lean --fresh FrontierLab)
   ```
   **Acceptance Gate:** All three kernels exit `0`, report zero errors, zero unknown constants, zero `Lean.*` runtime dependencies in exported proof terms, and zero axioms outside `{propext, Classical.choice, Quot.sound}`. (Note: verify `nanoda` config matches Lean v4.14.0 quotient/eta-struct/nat-lit rules and assert no `nat_lit` primitive shortcut issues.)

### 1.3 Fixing Phase 1 Nuance `L-4` (`OrderedExpField` Un-Inhabited Typeclass Elimination)
In Phase 1 ([Algebra.lean](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/FrontierProofs/Algebra.lean#L542-L551)), `OrderedExpField` abstracted `(ℝ, exp, log)` without providing a constructive instance in Lean 4, causing Theorems 4 and 6e/6f to carry an un-witnessed typeclass caveat (`L-4`).

**Architecture v2 Fix (100% Elimination in Core):**
- **STRICT RULE:** `OrderedExpField` is **excluded** from `FrontierLab.Core` and from all three `FrontierLab.Domain` slots.
- Every theorem in `FrontierLab.Core` and `FrontierLab.Domain` is proved **solely** over constructively inhabited algebraic structures with explicit concrete instances proved in-repo:
  - `CommRing R` — inhabited by `Int`, `RatQ`, `GaussQ`, `F2`, and `BivRing l m`
  - `OrderedCommRing R` — inhabited by `Int`, `RatQ`
  - `OrderedField R` — inhabited by `RatQ`
  - `StarRing R` / `OrderedComplexField R` — inhabited constructively by **`GaussQ`** ($\mathbb{Q}[i] = \mathbb{Q} \times \mathbb{Q}$ with `conj (a, b) = (a, -b)` and exact real-part order `re_nonneg`)!
- For Shaw's total-correlation gap (Phase 1 Theorem 6e/6f), `FrontierLab.Core` certifies the exact **algebraic determinant-ratio theorem** `∏_i Σ_ii / det(Σ) > 1` (equivalently `det(Σ) < ∏_i Σ_ii`) over `OrderedField R` / `RatQ` — zero `log`, zero `exp`, zero `sqrt`!
- *(Phase 1 heritage `OrderedExpField` theorems 4 & 6e/6f remain archived read-only under [archive_phase1/exp/lean/](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/), never required for any v2 claim.)*

---

## 2. Exact Project & Module Layout (`FrontierLab`)

```text
/Users/gavin/Desktop/deducing/lean/
├── lakefile.lean                         # Package «FrontierLab», root #[`FrontierLab], pure Init
├── lean-toolchain                        # leanprover/lean4:v4.14.0
├── FrontierLab.lean                      # Root aggregator (Core + selected Domain slot)
├── AxiomAudit.lean                       # Exhaustive #print axioms audit (generated + checked)
├── FrontierLab/
│   ├── Algebra.lean                      # Module 1a: CommRing, OrderedCommRing, OrderedField,
│   │                                     #   Int, RatQ, GaussQ (Q[i]), F2, finSum, Vec, Mat
│   ├── PolyRing.lean                     # Module 1b: Pure Init reflective ring normalizer
│   ├── PolyRingTactic.lean               # Module 1c: Elaboration-only `cring` tactic (`import Lean`)
│   ├── GenericMetriplectic.lean          # Module 2: General n-dim GENERIC (L,M,∇E,∇S), Casimirs,
│   │                                     #   multi-grade direct sum, Operator ⊥ Sparse-Routing gate
│   ├── CliffordV2.lean                   # Module 3: Cl30Even + full 8D Cl30, Rodrigues-Cayley,
│   │                                     #   discrete Lyapunov, fixed-point iff, telescoping,
│   │                                     #   Cayley-Boris reversibility, Banach contraction
│   ├── SymmetryAndXRay.lean              # Module 4: de Groote 8-mult, O(C)/B_C/SO(3) gauge inv.,
│   │                                     #   n-dim rational Schur-Hadamard, Frobenius truncation
│   ├── Extensions/                       # Optional Phase 2 multi-grade hooks (non-blocking Core)
│   │   └── MultiGradeHooks.lean          #   Cl_{3,0,1} (PGA), Cl_{1,3}, Cl_{4,1} (CGA) specs
│   └── Domain/                           # Modular slots (compile chosen target upon [target-selected])
│       ├── QEC.lean                      # Slot A: F2 Pauli, CSS, IBM BB cyclic ring, spin glass
│       ├── MHD.lean                      # Slot B: Skew advection, Lorentz-induction, div(curl)=0,
│       │                                 #   cross/mag helicity, PSD SGS dissipation
│       └── SpinSystems.lean              # Slot C: GaussQ SU(2)/Heisenberg, Kitaev W_p,
│                                         #   Rayleigh-Ritz SOS/LDLT, D4/S4, MinSR QGT & push-through
└── verify/
    ├── audit_lean.sh                     # Kernel 1 independent #print axioms + #check driver
    ├── audit_lean_nonvacuity.py          # Updated v2 pillar table + non-vacuity checks
    └── triple_kernel_verify.sh           # Runs Kernel 1 + lean4export + nanoda + lean4checker
```

### Phase 1 → Phase 2 Migration Map
| Phase 1 (`FrontierProofs`) | Phase 2 (`FrontierLab`) | Change Summary |
| :--- | :--- | :--- |
| `Algebra.lean` (1,049 lines) | `Algebra.lean` | Reuse `CommRing`, `OrderedCommRing`, `OrderedField`, `Int`, `RatQ`; **remove** `OrderedExpField` from Core; **add** `F2`, `GaussQ`, `finSum`, `Vec`, `Mat`, `dotVec`, `matVec`, `transpose`, `matMul`, `det` |
| `PolyRing.lean` (394 lines) | `PolyRing.lean` + `PolyRingTactic.lean` | Split pure `Init` soundness kernel from `import Lean` tactic elaborator |
| `Cl30Def.lean` (83 lines) | Integrated into `CliffordV2.lean` | Keep exact `Cl30Even` API (`s, x, y, z`); embed isomorphically into full 8D `Cl30` |
| `CliffordMetriplectic.lean` (343 lines) | `CliffordV2.lean` | Retain Thms 1a–1c; **add** 8D `Cl30`, Rodrigues-Cayley equivalence, discrete quadratic Lyapunov descent, fixed-point iff, multi-step telescoping, Cayley–Boris, Banach contraction |
| `AlgebraAndSymmetry.lean` (1,790 lines) | `SymmetryAndXRay.lean` | Retain de Groote 8-mult (`Thm 2`); **add** $O(C)/B_C/SO(3)$ gauge invariance, $n$-dim rational Hadamard & Shaw algebraic ratio, Frobenius truncation; keep $D_4$/`548 B` in Phase 1 archive |
| `ControlAndInfoBounds.lean` (835 lines) | Archived (Phase 1) | `OrderedExpField` Thm 4/6e/6f retired from Core (`L-4` fix); 2D Shaw algebraic identities upgraded to $n$-dim rational Schur-Hadamard |
| *(none)* | `GenericMetriplectic.lean` | **NEW**: General `n`-dim GENERIC laws, Casimirs, `psd_quad_zero_imp_matVec_zero`, multi-grade direct sum, `Operator ⊥ Sparse-Routing` conservation-preserving gate |
| *(none)* | `Domain/{QEC,MHD,SpinSystems}.lean` | **NEW**: Modular theorem slots for Candidates A, B, C |

**Theorem Budget Summary (exact `theorem` signatures in §§3–4):**
- `FrontierLab.Core` (Modules 1–4): **75 public theorems** (`M1`: 14, `M2`: 11, `M3`: 34, `M4`: 16; plus inherited Phase 1 `Cl30Even` Thms 1a–1c & constructive instances `Int`/`RatQ`/`GaussQ`/`F2`).
- `FrontierLab.Domain.MHD` (**SELECTED** — `B1–B5 (13), B6 (3), B7 (12), B8/B8b/B8c (6), B9 (2)`): **36 public theorems** → **111 active Core + MHD theorem signatures**.
- Archived non-selected slots: `Slot A (QEC)`: 16 | `Slot C (SpinSystems)`: 14 (**141 total** exact Lean 4.14.0 theorem signatures in spec).

---

## 3. Complete Core Architecture v2 Theorem Suite (`FrontierLab.Core`)

> **Notation & Naming:** All Lean 4 identifiers below use `namespace FrontierLab.*` and exact Phase 1 API conventions (`CommRing.ofInt`, `OrderedField.inv`, `OrderedField.div`, `Cl30Even.mul`, `Cl30Even.rev`, `Cl30Even.ip`, `Cl30Even.normSq`, `Cl30Even.comm`, `IsPureBivector`). Every signature is stated so it elaborates directly under Lean `v4.14.0` without Mathlib.

---

### Module 1: `FrontierLab.Algebra`, `FrontierLab.PolyRing`, `FrontierLab.PolyRingTactic`

#### Inherited Core Typeclasses & Instances (from Phase 1 [Algebra.lean](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/lean/FrontierProofs/Algebra.lean#L17-L1047))
- `class CommRing (R : Type u)` — 9 ring laws (`add_assoc`, `add_comm`, `zero_add`, `add_left_neg`, `sub_eq_add_neg`, `mul_assoc`, `mul_comm`, `one_mul`, `left_distrib`).
- `class OrderedCommRing (R : Type u) extends CommRing R, LE R, LT R` — total order, `add_le_add_left`, `mul_nonneg`, `mul_pos`, `zero_lt_one`.
- `class OrderedField (R : Type u) extends OrderedCommRing R` — `inv : R → R`, `mul_inv_cancel`.
- Concrete constructive instances:
  - `instOrderedCommRingInt : OrderedCommRing Int`
  - `instOrderedFieldRatQ : OrderedField RatQ` (`Quotient` over `RawRat := { num : Int, den : Int, den_pos : 0 < den }`, equivalence `a.num * b.den = b.num * a.den`).

#### New Constructive Extensions in v2
```lean
namespace FrontierLab

/-- Characteristic-2 finite field F₂ (`false = 0`, `true = 1`, `xor = + = -`, `and = *`). -/
abbrev F2 := Bool
def F2.instCommRing : CommRing F2 := ...
theorem F2.char_two (a : F2) : a + a = 0
theorem F2.add_self_cancel (a b : F2) : a + b + b = a
theorem F2.zero_ne_one : (0 : F2) ≠ 1

/-- Constructive Gaussian rationals Q[i] = RatQ × RatQ with exact conjugation. -/
@[ext] structure GaussQ where
  re : RatQ
  im : RatQ

namespace GaussQ
def conj (z : GaussQ) : GaussQ := ⟨z.re, -z.im⟩
def normSqQ (z : GaussQ) : RatQ := z.re * z.re + z.im * z.im
def inv (z : GaussQ) : GaussQ :=
  let d := OrderedField.inv (normSqQ z)
  ⟨z.re * d, -z.im * d⟩
instance instCommRing : CommRing GaussQ := ...
theorem conj_mul (a b : GaussQ) : conj (a * b) = conj b * conj a
theorem mul_conj_eq (z : GaussQ) : z * conj z = ⟨normSqQ z, 0⟩
theorem normSqQ_nonneg (z : GaussQ) : 0 ≤ normSqQ z
theorem normSqQ_eq_zero_iff (z : GaussQ) : normSqQ z = 0 ↔ z = ⟨0, 0⟩
theorem mul_inv_cancel {z : GaussQ} (hz : z ≠ ⟨0, 0⟩) : z * inv z = ⟨1, 0⟩
end GaussQ

/-- Finite sum and linear algebra primitives over pure `Init` (zero Mathlib). -/
def finSum {R : Type u} [CommRing R] : (n : Nat) → (Fin n → R) → R
  | 0, _     => 0
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ + finSum n (fun i => f i.succ)

abbrev Vec (R : Type u) (n : Nat) := Fin n → R
abbrev Mat (R : Type u) (m n : Nat) := Fin m → Fin n → R

def dotVec {R : Type u} [CommRing R] {n : Nat} (u v : Vec R n) : R :=
  finSum n (fun i => u i * v i)
def matVec {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) (v : Vec R n) : Vec R m :=
  fun i => finSum n (fun j => A i j * v j)
def transpose {R : Type u} {m n : Nat} (A : Mat R m n) : Mat R n m :=
  fun j i => A i j
def matMul {R : Type u} [CommRing R] {m k n : Nat} (A : Mat R m k) (B : Mat R k n) : Mat R m n :=
  fun i j => finSum k (fun r => A i r * B r j)
def vecAdd {R : Type u} [CommRing R] {n : Nat} (u v : Vec R n) : Vec R n := fun i => u i + v i
def vecSmul {R : Type u} [CommRing R] {n : Nat} (c : R) (u : Vec R n) : Vec R n := fun i => c * u i
def basisVec {R : Type u} [CommRing R] {n : Nat} (i : Fin n) : Vec R n :=
  fun j => if i = j then 1 else 0
def idMat {R : Type u} [CommRing R] (n : Nat) : Mat R n n :=
  fun i j => if i = j then 1 else 0
def permMat {R : Type u} [CommRing R] {N : Nat} (π : Fin N → Fin N) : Mat R N N :=
  fun i j => if j = π i then 1 else 0

/-- Key `finSum` / matrix lemmas (all pure `CommRing R`, structural induction on `Nat`). -/
theorem finSum_comm {R : Type u} [CommRing R] (m n : Nat) (f : Fin m → Fin n → R) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j))
theorem dotVec_matVec_transpose {R : Type u} [CommRing R] {m n : Nat}
    (A : Mat R m n) (u : Vec R m) (v : Vec R n) :
    dotVec u (matVec A v) = dotVec (matVec (transpose A) u) v
theorem finSum_nonneg {R : Type u} [OrderedCommRing R] {n : Nat} {f : Fin n → R}
    (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum n f
theorem finSum_eq_zero_of_nonneg {R : Type u} [OrderedCommRing R] {n : Nat} {f : Fin n → R}
    (hf : ∀ i, 0 ≤ f i) (hsum : finSum n f = 0) : ∀ i, f i = 0
theorem two_mul_cancel_ord {R : Type u} [OrderedCommRing R] {a b : R}
    (h : ((1 : R) + 1) * a = ((1 : R) + 1) * b) : a = b

/-- Recursive Laplace determinant (exact over any `CommRing R`, used for `n`-dim Hadamard). -/
def detMat {R : Type u} [CommRing R] : (n : Nat) → Mat R n n → R
  | 0, _     => 1
  | n + 1, A =>
    finSum (n + 1) (fun j =>
      (if j.val % 2 = 0 then (1 : R) else -1) * A ⟨0, Nat.zero_lt_succ n⟩ j *
        detMat n (fun r c => A r.succ (j.succAbove c)))

/-- Reflective ring soundness kernel (`FrontierLab/PolyRing.lean`, zero `import Lean`). -/
theorem PolyRing.eval_eq_of_norm_eq {R : Type u} [CommRing R]
    (env : Nat → R) (e1 e2 : PolyRing.RExpr) (h : PolyRing.norm e1 = PolyRing.norm e2) :
    PolyRing.eval env e1 = PolyRing.eval env e2

end FrontierLab
```
- **Proof Notes:** All `finSum` lemmas follow by structural induction on `n` and `cring` (tiny terms). `two_mul_cancel_ord` follows from `(1+1)*(a-b)=0`, `0 < 1+1`, and order trichotomy (no division needed!). `F2` lemmas are 1-line `cases` proofs (zero axioms!). `GaussQ` lemmas reuse `RatQ`'s `OrderedField` instance and `cring`.
- **Note on `detMat` term size:** `detMat` is proved symbolically by Gaussian-elimination / Schur-complement induction — **never** unfolded on large concrete matrices via `decide`!
- **Axioms:** `F2`: **none**; `GaussQ` / `finSum` / `PolyRing`: `[propext, Quot.sound]` (with `Classical.choice` only where `if i = j` / `OrderedCommRing` trichotomy is used, or `Fin` decidable equality avoids `Classical.choice`).

---

### Module 2: `FrontierLab.GenericMetriplectic` (NEW in v2)

General finite-dimensional two-generator GENERIC dynamics $\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z)$, direct-sum multi-grade composition, and conservation-preserving `Operator ⊥ Sparse-Routing` gate.

```lean
namespace FrontierLab.GenericMetriplectic
open FrontierLab

/-- Matrix predicates. -/
def IsSkew {R : Type u} [CommRing R] {n : Nat} (L : Mat R n n) : Prop :=
  ∀ i j, L i j = -(L j i)
def IsSym {R : Type u} [CommRing R] {n : Nat} (M : Mat R n n) : Prop :=
  ∀ i j, M i j = M j i
def IsPSD {R : Type u} [OrderedCommRing R] {n : Nat} (M : Mat R n n) : Prop :=
  ∀ v : Vec R n, 0 ≤ dotVec v (matVec M v)

/-- Finite-dimensional GENERIC state specification (fixed point or instant z). -/
structure GenericOp (R : Type u) [OrderedCommRing R] (n : Nat) where
  L : Mat R n n
  M : Mat R n n
  gradE : Vec R n
  gradS : Vec R n
  skew_L : IsSkew L
  sym_M : IsSym M
  psd_M : IsPSD M
  degen_LS : matVec L gradS = fun _ => 0
  degen_ME : matVec M gradE = fun _ => 0

/-- Continuous-time GENERIC vector field ż = L ∇E + M ∇S. -/
def genericRHS {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) : Vec R n :=
  vecAdd (matVec G.L G.gradE) (matVec G.M G.gradS)

/-- Theorem G1a: Skew-symmetric quadratic form vanishes identically (division-free!). -/
theorem skew_quad_zero {R : Type u} [OrderedCommRing R] {n : Nat}
    {L : Mat R n n} (hL : IsSkew L) (u : Vec R n) :
    dotVec u (matVec L u) = 0

/-- Theorem G1b (Division-Free PSD Kernel Lemma over any `OrderedCommRing R`!):
    If M is symmetric PSD and vᵀ M v = 0, then M v = 0 identically. -/
theorem psd_quad_zero_imp_matVec_zero {R : Type u} [OrderedCommRing R] {n : Nat}
    {M : Mat R n n} (hSym : IsSym M) (hPSD : IsPSD M) {v : Vec R n}
    (h0 : dotVec v (matVec M v) = 0) :
    matVec M v = fun _ => 0

/-- Theorem G2 (GENERIC First Law — Exact Energy Conservation: Ė = ⟨∇E, ż⟩ = 0). -/
theorem generic_first_law {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) :
    dotVec G.gradE (genericRHS G) = 0

/-- Theorem G3 (GENERIC Second Law — Entropy Non-Decrease: Ṡ = ⟨∇S, ż⟩ ≥ 0). -/
theorem generic_second_law {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) :
    0 ≤ dotVec G.gradS (genericRHS G)

/-- Theorem G4 (Exact Casimir Conservation: L ∇C = 0 ∧ M ∇C = 0 → Ċ = 0). -/
theorem generic_casimir_conservation {R : Type u} [OrderedCommRing R] {n : Nat}
    (G : GenericOp R n) (gradC : Vec R n)
    (hLC : matVec G.L gradC = fun _ => 0) (hMC : matVec G.M gradC = fun _ => 0) :
    dotVec gradC (genericRHS G) = 0

/-- Theorem G5 (Exact Equilibrium Characterization: Ṡ = 0 ↔ M ∇S = 0). -/
theorem generic_equilibrium_iff {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) :
    dotVec G.gradS (genericRHS G) = 0 ↔ matVec G.M G.gradS = fun _ => 0

/-- Theorem G5b (Strict Entropy Production for SPD-on-Complement M). -/
theorem generic_strict_entropy_pos {R : Type u} [OrderedCommRing R] {n : Nat}
    (G : GenericOp R n) (hne : matVec G.M G.gradS ≠ fun _ => 0) :
    0 < dotVec G.gradS (genericRHS G)

/-- Theorem G6 (Multi-Grade Direct-Sum Composition Theorem):
    Block-diagonal composition of two GENERIC systems (e.g. Cl⁺_{3,0} ⊕ Cl_{3,0} or
    multi-scale spectral + local graph modes) yields a valid GENERIC system preserving
    First Law, Second Law, and summed Casimirs. -/
def genericDirectSum {R : Type u} [OrderedCommRing R] {n1 n2 : Nat}
    (G1 : GenericOp R n1) (G2 : GenericOp R n2) : GenericOp R (n1 + n2)

theorem generic_direct_sum_laws {R : Type u} [OrderedCommRing R] {n1 n2 : Nat}
    (G1 : GenericOp R n1) (G2 : GenericOp R n2) :
    dotVec (genericDirectSum G1 G2).gradE (genericRHS (genericDirectSum G1 G2)) = 0 ∧
    0 ≤ dotVec (genericDirectSum G1 G2).gradS (genericRHS (genericDirectSum G1 G2)) ∧
    dotVec (genericDirectSum G1 G2).gradS (genericRHS (genericDirectSum G1 G2)) =
      dotVec G1.gradS (genericRHS G1) + dotVec G2.gradS (genericRHS G2)

/-- Theorem G7 (Conservation-Preserving Operator ⊥ Sparse-Routing Gate — per #197!):
    Given E expert operators (L_e, M_e) sharing (∇E, ∇S) and ANY non-negative sparse
    routing gate g : Fin E → R (e.g. top-k softmax/entmax/ReLU, even discontinuous!),
    the routed operators L_g = ∑ g_e L_e, M_g = ∑ g_e M_e form a valid GenericOp
    satisfying exact First Law, Second Law, and shared Casimir invariance. -/
def sparseRoutedGeneric {R : Type u} [OrderedCommRing R] {n E : Nat}
    (experts : Fin E → GenericOp R n) (gradE gradS : Vec R n)
    (hE : ∀ e, (experts e).gradE = gradE) (hS : ∀ e, (experts e).gradS = gradS)
    (g : Fin E → R) (hg : ∀ e, 0 ≤ g e) : GenericOp R n

theorem sparse_routed_generic_laws {R : Type u} [OrderedCommRing R] {n E : Nat}
    (experts : Fin E → GenericOp R n) (gradE gradS : Vec R n)
    (hE : ∀ e, (experts e).gradE = gradE) (hS : ∀ e, (experts e).gradS = gradS)
    (g : Fin E → R) (hg : ∀ e, 0 ≤ g e) :
    let G := sparseRoutedGeneric experts gradE gradS hE hS g hg
    dotVec G.gradE (genericRHS G) = 0 ∧
    0 ≤ dotVec G.gradS (genericRHS G) ∧
    (∀ gradC : Vec R n,
      (∀ e, matVec (experts e).L gradC = fun _ => 0 ∧ matVec (experts e).M gradC = fun _ => 0) →
      dotVec gradC (genericRHS G) = 0)

/-- Concrete constructive witnesses (Int & RatQ, n = 3, nontrivial L ≠ 0, M ≠ 0). -/
theorem generic_witness_ratQ : ∃ (G : GenericOp RatQ 3),
    dotVec G.gradE (genericRHS G) = 0 ∧
    0 < dotVec G.gradS (genericRHS G) ∧
    genericRHS G ≠ (fun _ => 0)
theorem generic_witness_int : ∃ (G : GenericOp Int 3),
    dotVec G.gradE (genericRHS G) = 0 ∧
    0 < dotVec G.gradS (genericRHS G)

end FrontierLab.GenericMetriplectic
```
- **Proof Strategies (100% division-free!):**
  - `skew_quad_zero`: Swap indices via `finSum_comm`, apply `hL i j` to show `⟨u, Lu⟩ = -⟨u, Lu⟩`, hence `(1+1)*⟨u, Lu⟩ = 0`, cancel via `two_mul_cancel_ord`.
  - `psd_quad_zero_imp_matVec_zero`: Fix arbitrary `u : Vec R n`, set `a := ⟨u, M u⟩`, `b := ⟨u, M v⟩`, evaluate `hPSD` at `w := ((1+1)*b) • u + (-(a + 1)) • v`. Expanding via `hSym` and `h0` gives `0 ≤ (2b)² a + 2(2b)(-(a+1))b = -4 b²`! If `b ≠ 0`, `sq_pos_of_ne_zero` gives `-4 b² < 0`, contradiction! Hence `b = 0`. Instantiate `u := basisVec i` to get `(M v)_i = 0` for all `i`. *(Zero division, zero `sqrt`, works over `Int` and `RatQ`!)*
  - `generic_first_law`: `⟨∇E, L∇E⟩ + ⟨∇E, M∇S⟩ = 0 + ⟨M∇E, ∇S⟩ = 0` using `skew_quad_zero`, `dotVec_matVec_transpose`, `hSym`, and `degen_ME`.
  - `generic_second_law`: `⟨∇S, L∇E⟩ + ⟨∇S, M∇S⟩ = -⟨L∇S, ∇E⟩ + ⟨∇S, M∇S⟩ = ⟨∇S, M∇S⟩ ≥ 0` using `hSkew`, `degen_LS`, and `psd_M`.
  - `generic_casimir_conservation`: Identical transpose swap using `hSkew` and `hSym`.
  - `generic_equilibrium_iff`: `(→)` directly from `psd_quad_zero_imp_matVec_zero`; `(←)` trivial `dotVec_zero_right`.
  - `sparse_routed_generic_laws`: `finSum` linearity preserves skew, sym, degeneracy, and Casimirs; `finSum_nonneg` with `hg e : 0 ≤ g e` preserves `IsPSD`.
- **Expected Axioms:** `[propext, Quot.sound]` (plus `Classical.choice` only in `basisVec` if `Fin` equality uses classical; use `DecidableEq (Fin n)` to keep most theorems `[propext, Quot.sound]`).

---

### Module 3: `FrontierLab.CliffordV2` (Upgrading Phase 1 `CliffordMetriplectic`)

#### 3.1 Exact Basis Sign Convention & Full 8D $\mathrm{Cl}_{3,0}(R)$
To embed Phase 1's `Cl30Even R` (`s, x, y, z` satisfying `x*y = +z`, `x² = y² = z² = xyz = -1`) **isomorphically without a single sign flip**, choose the oriented right-handed bivector basis in $\mathrm{Cl}_{3,0}(R)$ ($e_1^2 = e_2^2 = e_3^2 = +1$, $e_i e_j = -e_j e_i$):
- Grade 0 (scalar): `s` ($1$)
- Grade 1 (polar vector): `v1, v2, v3` ($e_1, e_2, e_3$)
- Grade 2 (axial bivector): `b1` ($e_{32} = -e_{23}$), `b2` ($e_{13} = -e_{31}$), `b3` ($e_{21} = -e_{12}$)
- Grade 3 (pseudoscalar): `p` ($I = e_1 e_2 e_3$, $I^2 = -1$, central, $b_i e_i = -I$)

*(Verified by exact rational script over 30 random trials: `embed(a * b) = embed(a) * embed(b)`, `rev(embed a) = embed(rev a)`, full 8D associativity, reversion anti-automorphism, grade involution automorphism, pseudoscalar centrality, and exact grade-1 polar / grade-2 axial preservation under rotor sandwich!)*

Exact 8D product coordinates (verified directly against `e_i e_j = -e_j e_i, e_i² = +1`):
- `s`:  `a.s*b.s + a.v1*b.v1 + a.v2*b.v2 + a.v3*b.v3 - a.b1*b.b1 - a.b2*b.b2 - a.b3*b.b3 - a.p*b.p`
- `v1`: `a.s*b.v1 + a.v1*b.s + a.v2*b.b3 - a.v3*b.b2 + a.b1*b.p + a.b2*b.v3 - a.b3*b.v2 + a.p*b.b1`
- `v2`: `a.s*b.v2 - a.v1*b.b3 + a.v2*b.s + a.v3*b.b1 - a.b1*b.v3 + a.b2*b.p + a.b3*b.v1 + a.p*b.b2`
- `v3`: `a.s*b.v3 + a.v1*b.b2 - a.v2*b.b1 + a.v3*b.s + a.b1*b.v2 - a.b2*b.v1 + a.b3*b.p + a.p*b.b3`
- `b1`: `a.s*b.b1 - a.v1*b.p - a.v2*b.v3 + a.v3*b.v2 + a.b1*b.s + a.b2*b.b3 - a.b3*b.b2 - a.p*b.v1`
- `b2`: `a.s*b.b2 + a.v1*b.v3 - a.v2*b.p - a.v3*b.v1 - a.b1*b.b3 + a.b2*b.s + a.b3*b.b1 - a.p*b.v2`
- `b3`: `a.s*b.b3 - a.v1*b.v2 + a.v2*b.v1 - a.v3*b.p + a.b1*b.b2 - a.b2*b.b1 + a.b3*b.s - a.p*b.v3`
- `p`:  `a.s*b.p - a.v1*b.b1 - a.v2*b.b2 - a.v3*b.b3 - a.b1*b.v1 - a.b2*b.v2 - a.b3*b.v3 + a.p*b.s`

#### 3.2 Complete Lean 4 Signatures (`FrontierLab.CliffordV2`)
```lean
namespace FrontierLab.CliffordV2
open FrontierLab

/-- Retains exact Phase 1 Cl30Even API (`s, x, y, z`, `mul`, `rev`, `ip`, `normSq`, `comm`,
    `IsPureBivector`, `cayley_gen`, `cayley_step`, `metriplectic_rhs`) plus Thms 1a-1c. -/

/-- Full 8D Clifford algebra Cl_{3,0}(R). -/
@[ext] structure Cl30 (R : Type u) where
  s : R
  v1 : R; v2 : R; v3 : R   -- grade 1: polar vectors (e1, e2, e3)
  b1 : R; b2 : R; b3 : R   -- grade 2: axial bivectors (e32, e13, e21)
  p : R                    -- grade 3: pseudoscalar I = e1 e2 e3

namespace Cl30
def mul {R : Type u} [CommRing R] (a b : Cl30 R) : Cl30 R := ... -- exact formula above
def rev {R : Type u} [CommRing R] (a : Cl30 R) : Cl30 R :=
  ⟨a.s, a.v1, a.v2, a.v3, -a.b1, -a.b2, -a.b3, -a.p⟩
def gradeInv {R : Type u} [CommRing R] (a : Cl30 R) : Cl30 R :=
  ⟨a.s, -a.v1, -a.v2, -a.v3, a.b1, a.b2, a.b3, -a.p⟩
def embedEven {R : Type u} [CommRing R] (q : Cl30Even R) : Cl30 R :=
  ⟨q.s, 0, 0, 0, q.x, q.y, q.z, 0⟩
def IsPolarVec {R : Type u} [CommRing R] (a : Cl30 R) : Prop :=
  a.s = 0 ∧ a.b1 = 0 ∧ a.b2 = 0 ∧ a.b3 = 0 ∧ a.p = 0
def IsAxialBivec {R : Type u} [CommRing R] (a : Cl30 R) : Prop :=
  a.s = 0 ∧ a.v1 = 0 ∧ a.v2 = 0 ∧ a.v3 = 0 ∧ a.p = 0
def vecNormSq {R : Type u} [CommRing R] (a : Cl30 R) : R :=
  a.v1 * a.v1 + a.v2 * a.v2 + a.v3 * a.v3
def bivecNormSq {R : Type u} [CommRing R] (a : Cl30 R) : R :=
  a.b1 * a.b1 + a.b2 * a.b2 + a.b3 * a.b3
def pseudoscalar {R : Type u} [CommRing R] : Cl30 R :=
  ⟨0, 0, 0, 0, 0, 0, 0, 1⟩
def sandwich {R : Type u} [CommRing R] (r x : Cl30 R) : Cl30 R :=
  mul (mul r x) (rev r)
end Cl30

/-- Theorem C1: Full 8D Cl_{3,0} algebraic laws & Spin(3) embedding. -/
theorem cl30_mul_assoc {R : Type u} [CommRing R] (a b c : Cl30 R) :
    Cl30.mul (Cl30.mul a b) c = Cl30.mul a (Cl30.mul b c)
theorem cl30_rev_mul {R : Type u} [CommRing R] (a b : Cl30 R) :
    Cl30.rev (Cl30.mul a b) = Cl30.mul (Cl30.rev b) (Cl30.rev a)
theorem cl30_gradeInv_mul {R : Type u} [CommRing R] (a b : Cl30 R) :
    Cl30.gradeInv (Cl30.mul a b) = Cl30.mul (Cl30.gradeInv a) (Cl30.gradeInv b)
theorem cl30_pseudoscalar_sq {R : Type u} [CommRing R] :
    Cl30.mul (Cl30.pseudoscalar : Cl30 R) Cl30.pseudoscalar = ⟨-1,0,0,0,0,0,0,0⟩
theorem cl30_pseudoscalar_central {R : Type u} [CommRing R] (a : Cl30 R) :
    Cl30.mul Cl30.pseudoscalar a = Cl30.mul a Cl30.pseudoscalar
theorem cl30_embedEven_mul {R : Type u} [CommRing R] (a b : Cl30Even R) :
    Cl30.mul (Cl30.embedEven a) (Cl30.embedEven b) = Cl30.embedEven (Cl30Even.mul a b)
theorem cl30_embedEven_rev {R : Type u} [CommRing R] (a : Cl30Even R) :
    Cl30.rev (Cl30.embedEven a) = Cl30.embedEven (Cl30Even.rev a)

/-- Theorem C2: Independent preservation of grade-1 polar vectors & grade-2 axial bivectors
    (and exact Spin(3) norm preservation when ‖r‖² = 1; norm scaling ‖r‖⁴ in general). -/
theorem cl30_rotor_preserves_polar {R : Type u} [CommRing R] (r : Cl30Even R) {v : Cl30 R}
    (hv : Cl30.IsPolarVec v) :
    Cl30.IsPolarVec (Cl30.sandwich (Cl30.embedEven r) v) ∧
    Cl30.vecNormSq (Cl30.sandwich (Cl30.embedEven r) v) =
      (Cl30Even.normSq r * Cl30Even.normSq r) * Cl30.vecNormSq v
theorem cl30_rotor_preserves_axial {R : Type u} [CommRing R] (r : Cl30Even R) {b : Cl30 R}
    (hb : Cl30.IsAxialBivec b) :
    Cl30.IsAxialBivec (Cl30.sandwich (Cl30.embedEven r) b) ∧
    Cl30.bivecNormSq (Cl30.sandwich (Cl30.embedEven r) b) =
      (Cl30Even.normSq r * Cl30Even.normSq r) * Cl30.bivecNormSq b
theorem cl30_rotor_unit_norm_polar_axial {R : Type u} [CommRing R] (r : Cl30Even R)
    (hr : Cl30Even.normSq r = 1) {v b : Cl30 R}
    (hv : Cl30.IsPolarVec v) (hb : Cl30.IsAxialBivec b) :
    Cl30.vecNormSq (Cl30.sandwich (Cl30.embedEven r) v) = Cl30.vecNormSq v ∧
    Cl30.bivecNormSq (Cl30.sandwich (Cl30.embedEven r) b) = Cl30.bivecNormSq b
/-- Parity distinction: gradeInv negates polar vectors and fixes axial bivectors,
    and commutes with every Spin(3) rotor sandwich! -/
theorem cl30_parity_commutes_rotor {R : Type u} [CommRing R] (r : Cl30Even R) (x : Cl30 R) :
    Cl30.gradeInv (Cl30.sandwich (Cl30.embedEven r) x) =
    Cl30.sandwich (Cl30.embedEven r) (Cl30.gradeInv x)

/-- 3D vector primitives corresponding to pure bivectors (0, x, y, z). -/
abbrev Vec3 (R : Type u) := R × R × R
def cross3 {R : Type u} [CommRing R] (u v : Vec3 R) : Vec3 R :=
  (u.2.1 * v.2.2 - u.2.2 * v.2.1,
   u.2.2 * v.1 - u.1 * v.2.2,
   u.1 * v.2.1 - u.2.1 * v.1)
def dot3 {R : Type u} [CommRing R] (u v : Vec3 R) : R :=
  u.1 * v.1 + u.2.1 * v.2.1 + u.2.2 * v.2.2
def ofVec3 {R : Type u} [CommRing R] (v : Vec3 R) : Cl30Even R := ⟨0, v.1, v.2.1, v.2.2⟩
def toVec3 {R : Type u} (a : Cl30Even R) : Vec3 R := (a.x, a.y, a.z)

/-- Fast square-root-free bare-metal C/CUDA Rodrigues-Cayley kernel (two equivalent forms). -/
def rodriguesCayley {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) : Vec3 R :=
  let dInv := OrderedField.inv (1 + (h * h) * dot3 w w)
  let c := ((1 : R) + 1) * h * dInv
  let wxm := cross3 w m
  let wxwxm := cross3 w wxm
  (m.1 + c * (wxm.1 + h * wxwxm.1),
   m.2.1 + c * (wxm.2.1 + h * wxwxm.2.1),
   m.2.2 + c * (wxm.2.2 + h * wxwxm.2.2))

def rodriguesCayleyCompact {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) : Vec3 R :=
  let dInv := OrderedField.inv (1 + (h * h) * dot3 w w)
  let a := 1 - (h * h) * dot3 w w
  let b := ((1 : R) + 1) * (h * h) * dot3 w m
  let g := ((1 : R) + 1) * h
  let wxm := cross3 w m
  ((a * m.1 + b * w.1 + g * wxm.1) * dInv,
   (a * m.2.1 + b * w.2.1 + g * wxm.2.1) * dInv,
   (a * m.2.2 + b * w.2.2 + g * wxm.2.2) * dInv)

/-- Theorem C3: Exact Rodrigues-Cayley Kernel Equivalence (certifies bare-metal C/CUDA kernel!). -/
theorem cayley_rodrigues_equiv {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    cayley_step h (ofVec3 w) (ofVec3 m) = ofVec3 (rodriguesCayley h w m)
theorem cayley_rodrigues_compact_equiv {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    rodriguesCayley h w m = rodriguesCayleyCompact h w m
theorem cayley_rodrigues_equiv_ratQ (h : RatQ) (w m : Vec3 RatQ) :
    cayley_step h (ofVec3 w) (ofVec3 m) = ofVec3 (rodriguesCayley h w m) ∧
    rodriguesCayley h w m = rodriguesCayleyCompact h w m

/-- Exact step-displacement squared norm (denominator appears to power 1, NOT 2!). -/
theorem cayley_step_diff_normSq {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    let m' := rodriguesCayley h w m
    let Δ := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
    dot3 Δ Δ = OrderedField.div ((((1:R)+1)*((1:R)+1)) * (h * h) * dot3 (cross3 w m) (cross3 w m))
                                (1 + (h * h) * dot3 w w)

/-- Combined gyro + Gilbert bivector generator using the global damping convention map
    α̃ := α_lean = 2 α_avx = 4 α_cl:
    Ω = γ H + α_lean (M × H) = γ H + 2 α_avx (M × H) = γ H + 2 α_cl [M, H]
    (since Cl30Even.comm (ofVec3 m) (ofVec3 H) = ofVec3 (2 • (m × H))). -/
def llgOmega {R : Type u} [CommRing R] (γ α : R) (H m : Vec3 R) : Vec3 R :=
  let mxh := cross3 m H
  (γ * H.1 + α * mxh.1, γ * H.2.1 + α * mxh.2.1, γ * H.2.2 + α * mxh.2.2)

/-- Exact commutator-cross factor: ‖[M, H]‖² = 4 ‖M × H‖². -/
theorem normSq_comm_eq_four_cross {R : Type u} [CommRing R] (m H : Vec3 R) :
    Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 H)) =
      ((1:R)+1)*((1:R)+1) * dot3 (cross3 m H) (cross3 m H)

/-- Exact orthogonal norm of Ω × m: γ and α decouple orthogonally! -/
theorem llgOmega_cross_normSq {R : Type u} [CommRing R] (γ α : R) (H m : Vec3 R) :
    dot3 (cross3 (llgOmega γ α H m) m) (cross3 (llgOmega γ α H m) m) =
      (γ * γ + α * α * dot3 m m) * dot3 (cross3 m H) (cross3 m H)

/-- Exact discrete work identity (gyro parameter γ cancels out identically!). -/
theorem cayley_llg_linear_work_eq {R : Type u} [OrderedField R] (h γ α : R) (H m : Vec3 R) :
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    let Δ := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
    dot3 H Δ =
      OrderedField.div (((1:R)+1) * h * α * (1 - h * α * dot3 m H) * dot3 (cross3 m H) (cross3 m H))
                       (1 + (h * h) * dot3 w w)

/-- Symmetric 3×3 coupling operator J, effective field H_eff(m) = J m + h_ext,
    and quadratic/bilinear free energy F(m) = -(1/2) ⟨m, J m⟩ - ⟨h_ext, m⟩. -/
def freeEnergyQuad {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hext m : Vec3 R) : R :=
  let half := OrderedField.inv ((1 : R) + 1)
  -(half * dot3 m (applyMat3 J m)) - dot3 hext m

/-- Theorem C4a (Exact Discrete-Time Lyapunov Descent — ALL γ, ALL symmetric J, ALL h_ext!). -/
theorem discrete_cayley_lyapunov_descent {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h) (hα : 0 ≤ α) (hLJ : 0 ≤ L_J)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v)
    (hStep : let H := effField J hext m
             h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) ≤ α) :
    let H := effField J hext m
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    freeEnergyQuad J hext m' ≤ freeEnergyQuad J hext m

/-- Theorem C4b (Sharp Quantitative Descent Rate in Commutator Norm & Strict Inequality!). -/
theorem discrete_cayley_lyapunov_rate {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h) (hα : 0 < α) (hLJ : 0 ≤ L_J)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v)
    (hStep : let H := effField J hext m
             h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) ≤ α * OrderedField.inv ((1:R)+1)) :
    let H := effField J hext m
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    let c := OrderedField.div (h * α) (((1:R)+1)*((1:R)+1) * (1 + (h * h) * dot3 w w))
    freeEnergyQuad J hext m' - freeEnergyQuad J hext m ≤
      -(c * Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 H)))

theorem discrete_cayley_lyapunov_strict_descent {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h) (hα : 0 < α) (hLJ : 0 ≤ L_J)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v)
    (hStep : let H := effField J hext m
             h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) ≤ α * OrderedField.inv ((1:R)+1))
    (hne : Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m)) ≠ Cl30Even.zero) :
    freeEnergyQuad J hext (rodriguesCayley h (llgOmega γ α (effField J hext m) m) m) <
      freeEnergyQuad J hext m

/-- Theorem C5 (Exact Discrete-Continuous Fixed-Point Equivalence — certifies K=3 → 32 fix!). -/
theorem discrete_fixed_point_iff_general {R : Type u} [OrderedField R] {h : R}
    (hh : h ≠ 0) (w m : Vec3 R) :
    rodriguesCayley h w m = m ↔ cross3 w m = (0, 0, 0)

theorem discrete_fixed_point_iff {R : Type u} [OrderedField R] {h γ α : R}
    (hh : h ≠ 0) (H m : Vec3 R)
    (hNondeg : γ ≠ 0 ∨ (α ≠ 0 ∧ m ≠ (0, 0, 0))) :
    rodriguesCayley h (llgOmega γ α H m) m = m ↔
      Cl30Even.comm (ofVec3 m) (ofVec3 H) = Cl30Even.zero

/-- Theorem C6 (Multi-Step Telescoping Energy Bound & O(1/K) Stationarity Guarantee). -/
theorem multistep_residual_telescoping {R : Type u} [OrderedCommRing R]
    (K : Nat) (F : Nat → R) (c res : Nat → R)
    (hstep : ∀ k, k < K → F (k + 1) - F k ≤ -(c k * res k)) :
    finSum K (fun k => c k.val * res k.val) ≤ F 0 - F K

theorem multistep_min_commutator_bound {R : Type u} [OrderedField R]
    (K : Nat) (hK : 0 < K) (F : Nat → R) (c res : Nat → R) (cMin FMin : R)
    (hcMin : 0 < cMin)
    (hc : ∀ k, k < K → cMin ≤ c k)
    (hres : ∀ k, k < K → 0 ≤ res k)
    (hlow : FMin ≤ F K)
    (hstep : ∀ k, k < K → F (k + 1) - F k ≤ -(c k * res k)) :
    ∃ k : Fin K, res k.val ≤ OrderedField.div (F 0 - FMin) (CommRing.ofNat K * cMin)

/-- Theorem C7 (Operator ⊥ Sparse-Routing Discrete Cayley Preservation & Descent). -/
def routedOmega {R : Type u} [CommRing R] {E : Nat} (g : Fin E → R) (ws : Fin E → Vec3 R) : Vec3 R :=
  (finSum E (fun e => g e * (ws e).1),
   finSum E (fun e => g e * (ws e).2.1),
   finSum E (fun e => g e * (ws e).2.2))

theorem routed_cayley_norm_preservation {R : Type u} [OrderedField R] {E : Nat}
    (h : R) (g : Fin E → R) (ws : Fin E → Vec3 R) (m : Vec3 R) :
    Cl30Even.normSq (cayley_step h (ofVec3 (routedOmega g ws)) (ofVec3 m)) =
      Cl30Even.normSq (ofVec3 m)

theorem routed_cayley_llg_equiv {R : Type u} [CommRing R] {E : Nat}
    (g γs αs : Fin E → R) (H m : Vec3 R) :
    routedOmega g (fun e => llgOmega (γs e) (αs e) H m) =
      llgOmega (finSum E (fun e => g e * γs e)) (finSum E (fun e => g e * αs e)) H m
-- Note: combined with `discrete_cayley_lyapunov_descent`, ANY sparse non-negative routing
-- weights with α_eff = ∑ g_e α_e > 0 guarantee exact discrete energy descent AND S² invariance!

/-- Theorem C8 (Discrete Cayley-Boris Integrator — per #197!):
    Exact time-reversibility, exact implicit-midpoint form, and exact linear Hamiltonian energy conservation. -/
theorem cayley_boris_reversible {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    rodriguesCayley (-h) w (rodriguesCayley h w m) = m

theorem cayley_boris_implicit_midpoint {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    let m' := rodriguesCayley h w m
    let half := OrderedField.inv ((1 : R) + 1)
    let avg := ((m.1 + m'.1) * half, (m.2.1 + m'.2.1) * half, (m.2.2 + m'.2.2) * half)
    let c := ((1 : R) + 1) * h
    let wxavg := cross3 w avg
    (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2) = (c * wxavg.1, c * wxavg.2.1, c * wxavg.2.2)

theorem cayley_boris_linear_energy_conserving {R : Type u} [OrderedField R] (h : R) (B m : Vec3 R) :
    dot3 B (rodriguesCayley h B m) = dot3 B m

/-- Theorem C9 (Algebraic Fixed-Point Contraction — certifies Anderson/DEQ convergence, zero completeness axiom!). -/
def iterateN {α : Type u} (T : α → α) : Nat → α → α
  | 0, x     => x
  | k + 1, x => T (iterateN T k x)

def powR {R : Type u} [CommRing R] : R → Nat → R
  | _, 0     => 1
  | L, k + 1 => L * powR L k

theorem contraction_fixed_point_unique {R : Type u} [OrderedCommRing R] {α : Type u}
    (dist : α → α → R) (T : α → α) (L : R)
    (hNonneg : ∀ x y, 0 ≤ dist x y) (hDef : ∀ x y, dist x y = 0 → x = y)
    (hLlt : L < 1) (hLip : ∀ x y, dist (T x) (T y) ≤ L * dist x y)
    {x y : α} (hx : T x = x) (hy : T y = y) : x = y

theorem contraction_iterate_bound {R : Type u} [OrderedCommRing R] {α : Type u}
    (dist : α → α → R) (T : α → α) (L : R)
    (hLnn : 0 ≤ L) (hLip : ∀ x y, dist (T x) (T y) ≤ L * dist x y)
    {xStar : α} (hFix : T xStar = xStar) (x0 : α) (k : Nat) :
    dist (iterateN T k x0) xStar ≤ powR L k * dist x0 xStar

theorem contraction_residual_bound {R : Type u} [OrderedCommRing R] {α : Type u}
    (dist : α → α → R) (T : α → α) (L : R)
    (hTri : ∀ x y z, dist x z ≤ dist x y + dist y z)
    (hLip : ∀ x y, dist (T x) (T y) ≤ L * dist x y)
    {xStar : α} (hFix : T xStar = xStar) (x : α) :
    (1 - L) * dist x xStar ≤ dist x (T x)

/-- Concrete RatQ witnesses verifying non-vacuity and exact numerical equality. -/
theorem clifford_v2_witness_ratQ : ∃ (h γ α : RatQ) (J : Mat RatQ 3 3) (hext m : Vec3 RatQ),
    0 < h ∧ 0 < α ∧
    rodriguesCayley h (llgOmega γ α (effField J hext m) m) m ≠ m ∧
    freeEnergyQuad J hext (rodriguesCayley h (llgOmega γ α (effField J hext m) m) m) <
      freeEnergyQuad J hext m

end FrontierLab.CliffordV2
```
- **Exact Algebraic Verification:** All key polynomial identities in `C1`–`C8` (including the exact 8D `Cl30` formula, `cayley_rodrigues_equiv`, `cayley_step_diff_normSq`, `llgOmega_cross_normSq`, `cayley_llg_linear_work_eq`, `discrete_cayley_lyapunov_descent`, `cayley_boris_reversible`, and `cayley_boris_implicit_midpoint`) were pre-verified over **50 randomized exact rational trials (`fractions.Fraction`)** with zero discrepancy.
- **Note on `discrete_cayley_lyapunov_descent` Sign Precision:** Using `Ω = γ H + α (M × H)` decreases $\mathcal{F}(M) = -\frac{1}{2}\langle M, JM\rangle - \langle h_{\text{ext}}, M\rangle$ (where $H_{\text{eff}} = -\nabla\mathcal{F} = JM + h_{\text{ext}}$). Because `⟨H, M × (M × H)⟩ = -‖M × H‖²` in `cross3`, the exact linear work is $+\frac{2 h \alpha}{1 + h^2\|\Omega\|^2}(1 - h\alpha\langle M, H\rangle)\|M \times H\|^2$ with $\gamma$ canceling **identically**. (Compare Phase 1 Theorem 1c, which used opposite-sign $\mathcal{F}_{\text{pos}} = +\langle H, M\rangle$ with `Ω = γ H + α (H × M)`; both conventions agree via $H \mapsto -H$!)
- **Expected Axioms:** `[propext, Quot.sound]` (`discrete_fixed_point_iff` / `clifford_v2_witness_ratQ` may include `Classical.choice` if using `normSq_eq_zero_iff` by contradiction).

---

### Module 4: `FrontierLab.SymmetryAndXRay` (NEW in v2)

Exact de Groote 8-multiplication, **mathematically exact** Orthogonal Gauge Invariance (carefully distinguishing channel-space $O(C)$ vs signed-permutation $B_C$ vs spin-fiber $SO(3)$!), $n$-dimensional rational Schur-complement Hadamard inequality & Shaw algebraic ratio (zero `OrderedExpField`!), and Frobenius spectral truncation bound (X-Ray distillation).

```lean
namespace FrontierLab.SymmetryAndXRay
open FrontierLab FrontierLab.GenericMetriplectic FrontierLab.CliffordV2

/-- 4.1 Exact de Groote 8-Multiplication (carried directly from Phase 1 Thm 2). -/
def de_groote_two_mul {R : Type u} [CommRing R] (a b : Cl30Even R) : Cl30Even R := ...
def de_groote_mul {R : Type u} [OrderedField R] (a b : Cl30Even R) : Cl30Even R := ...
theorem de_groote_two_mul_exact {R : Type u} [CommRing R] (a b : Cl30Even R) :
    de_groote_two_mul a b = Cl30Even.smul ((1 : R) + 1) (Cl30Even.mul a b)
theorem de_groote_8mult_exact {R : Type u} [OrderedField R] (a b : Cl30Even R) :
    de_groote_mul a b = Cl30Even.mul a b
theorem de_groote_8mult_exact_ratQ (a b : Cl30Even RatQ) :
    de_groote_mul a b = Cl30Even.mul a b

/-- 4.2 Principal-Axis Orthogonal Gauge Invariance (certifying X-Ray 0.00e+00 invariance!).
    Mathematically precise separation of channel-space O(C) vs permutation S_C / spin-sign B_C vs spin-fiber SO(3): -/
def IsOrthogonal {R : Type u} [CommRing R] {C : Nat} (Q : Mat R C C) : Prop :=
  matMul (transpose Q) Q = idMat C ∧ matMul Q (transpose Q) = idMat C

def multiChanNormSq {R : Type u} [CommRing R] {C : Nat} (M : Fin C → Vec3 R) : R :=
  finSum C (fun c => dot3 (M c) (M c))

def applyChanQ {R : Type u} [CommRing R] {C : Nat} (Q : Mat R C C) (M : Fin C → Vec3 R) :
    Fin C → Vec3 R :=
  fun i => (finSum C (fun j => Q i j * (M j).1),
            finSum C (fun j => Q i j * (M j).2.1),
            finSum C (fun j => Q i j * (M j).2.2))

def conjMatQ {R : Type u} [CommRing R] {C : Nat} (Q J : Mat R C C) : Mat R C C :=
  matMul (matMul Q J) (transpose Q)

def multiChanEnergy {R : Type u} [OrderedField R] {C : Nat}
    (J : Mat R C C) (h : Fin C → Vec3 R) (M : Fin C → Vec3 R) : R :=
  let half := OrderedField.inv ((1 : R) + 1)
  -(half * finSum C (fun i => finSum C (fun j => J i j * dot3 (M i) (M j)))) -
    finSum C (fun i => dot3 (h i) (M i))

def multiChanEffField {R : Type u} [CommRing R] {C : Nat}
    (J : Mat R C C) (h M : Fin C → Vec3 R) : Fin C → Vec3 R :=
  fun i => (finSum C (fun j => J i j * (M j).1) + (h i).1,
            finSum C (fun j => J i j * (M j).2.1) + (h i).2.1,
            finSum C (fun j => J i j * (M j).2.2) + (h i).2.2)

/-- Theorem S1a (Channel-Space O(C) Gauge Invariance: Norm, Free Energy, H_eff, Shared-Rotor Cayley). -/
theorem principal_axis_gauge_invariance {R : Type u} [OrderedField R] {C : Nat}
    (Q J : Mat R C C) (h M : Fin C → Vec3 R) (stepH : R) (wShared : Vec3 R)
    (hQ : IsOrthogonal Q) :
    multiChanNormSq (applyChanQ Q M) = multiChanNormSq M ∧
    multiChanEnergy (conjMatQ Q J) (applyChanQ Q h) (applyChanQ Q M) = multiChanEnergy J h M ∧
    multiChanEffField (conjMatQ Q J) (applyChanQ Q h) (applyChanQ Q M) =
      applyChanQ Q (multiChanEffField J h M) ∧
    (fun c => rodriguesCayley stepH wShared (applyChanQ Q M c)) =
      applyChanQ Q (fun c => rodriguesCayley stepH wShared (M c))

/-- Theorem S1b (Spin-Fiber SO(3) Equivariance of Arbitrary Per-Channel Nonlinear Cayley!).
    Note: dense channel O(C) does NOT commute with per-channel nonlinear cross products M_c × H_c;
    fiber SO(3) (det R = 1, Rᵀ R = I) commutes identically with EVERY per-channel step! -/
def det3 {R : Type u} [CommRing R] (A : Mat R 3 3) : R := detMat 3 A

theorem spin_so3_gauge_equivariance_cayley {R : Type u} [OrderedField R]
    (Rmat : Mat R 3 3) (hOrth : IsOrthogonal Rmat) (hDet : det3 Rmat = 1)
    (stepH γ α : R) (H m : Vec3 R) :
    rodriguesCayley stepH (llgOmega γ α (applyMat3 Rmat H) (applyMat3 Rmat m))
      (applyMat3 Rmat m) =
    applyMat3 Rmat (rodriguesCayley stepH (llgOmega γ α H m) m)

/-- Note: Per-channel nonlinear Cayley is equivariant under channel permutations S_C ⊂ O(C),
    and under signed permutations B_C acting on state M while keeping axial rotor bivector w unsigned
    (since `rodriguesCayley h w` is linear in M, whereas `(-w) × (-m) = +(w × m)` flips sign!). -/
def IsSignedPerm {R : Type u} [CommRing R] {C : Nat} (Q : Mat R C C) : Prop :=
  ∃ (π : Fin C → Fin C) (s : Fin C → R),
    (∀ i, s i * s i = 1) ∧ Function.Bijective π ∧
    ∀ i j, Q i j = if j = π i then s i else 0

theorem perm_equivariance_per_channel_cayley {R : Type u} [OrderedField R] {C : Nat}
    (π : Fin C → Fin C) (stepH : R) (w M : Fin C → Vec3 R) :
    (fun i => rodriguesCayley stepH (applyChanQ (permMat π) w i) (applyChanQ (permMat π) M i)) =
      applyChanQ (permMat π) (fun i => rodriguesCayley stepH (w i) (M i))

theorem signed_perm_state_equivariance_cayley {R : Type u} [OrderedField R] {C : Nat}
    (Q : Mat R C C) (π : Fin C → Fin C) (s : Fin C → R)
    (hQ : ∀ i j, Q i j = if j = π i then s i else 0)
    (stepH : R) (w M : Fin C → Vec3 R) :
    (fun i => rodriguesCayley stepH (applyChanQ (permMat π) w i) (applyChanQ Q M i)) =
      applyChanQ Q (fun i => rodriguesCayley stepH (w i) (M i))

/-- 4.3 Exact n-Dim Rational Schur-Complement Hadamard Inequality (ZERO sqrt/log/OrderedExpField!). -/
def prodDiag {R : Type u} [CommRing R] : (n : Nat) → Mat R n n → R
  | 0, _     => 1
  | n + 1, A => A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ *
                prodDiag n (fun r c => A r.succ c.succ)

/-- Schur complement of A_{00} = d > 0 in A : Mat R (n+1) (n+1). -/
def schurComp {R : Type u} [OrderedField R] {n : Nat} (A : Mat R (n + 1) (n + 1)) : Mat R n n :=
  let dInv := OrderedField.inv (A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩)
  fun r c => A r.succ c.succ - A r.succ ⟨0, Nat.zero_lt_succ n⟩ * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv

/-- Theorem S2a (Schur-Complement Determinant Factorization: det(A) = d * det(S)). -/
theorem det_eq_pivot_mul_schur {R : Type u} [OrderedField R] {n : Nat}
    (A : Mat R (n + 1) (n + 1)) (hd : A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ ≠ 0) :
    detMat (n + 1) A = A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ * detMat n (schurComp A)

/-- Theorem S2b (PSD Determinant Nonnegativity & n-Dim Hadamard Inequality over `OrderedField R`!). -/
theorem hadamard_det_le_prod_diag {R : Type u} [OrderedField R] {n : Nat}
    (A : Mat R n n) (hSym : IsSym A) (hPSD : IsPSD A) :
    0 ≤ detMat n A ∧ detMat n A ≤ prodDiag n A

/-- Theorem S2c (Strict n-Dim Hadamard Gap whenever any off-diagonal entry is nonzero!). -/
theorem hadamard_strict_gap_of_offdiag_ne_zero {R : Type u} [OrderedField R] {n : Nat}
    (A : Mat R n n) (hSym : IsSym A) (hPSD : IsPSD A) (hDiagPos : ∀ i, 0 < A i i)
    (i j : Fin n) (hij : i ≠ j) (hoff : A i j ≠ 0) :
    detMat n A < prodDiag n A

/-- Theorem S2d (2D Shaw Exact Identities & Algebraic Ratio Form — L-4 Free!). -/
theorem shaw_trace_invariant {R : Type u} [CommRing R] {a b c s : R} (hcs : c * c + s * s = 1) :
    (a * (c * c) + b * (s * s)) + (a * (s * s) + b * (c * c)) = a + b
theorem shaw_hadamard_identity {R : Type u} [CommRing R] {a b c s : R} (hcs : c * c + s * s = 1) :
    (a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c)) - a * b =
      (a - b) * (a - b) * (c * s) * (c * s)
theorem shaw_det_ratio_gt_one {R : Type u} [OrderedField R] {a b c s : R}
    (ha : 0 < a) (hb : 0 < b) (hcs : c * c + s * s = 1) (hab : a ≠ b) (hrot : c * s ≠ 0) :
    1 < OrderedField.div ((a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c))) (a * b)

/-- 4.4 Frobenius Spectral Truncation Bound (X-Ray Principal-Axis Distillation Certificate). -/
def frobSq {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) : R :=
  finSum m (fun i => finSum n (fun j => A i j * A i j))

/-- Theorem S3a (Exact Orthogonal-Basis Frobenius Norm Invariance: ‖U A Vᵀ‖_F² = ‖A‖_F²). -/
theorem frobSq_orth_invariant {R : Type u} [CommRing R] {m n : Nat}
    (U : Mat R m m) (V : Mat R n n) (A : Mat R m n)
    (hU : IsOrthogonal U) (hV : IsOrthogonal V) :
    frobSq (matMul (matMul U A) (transpose V)) = frobSq A

/-- Theorem S3b (Exact Diagonal Tail Truncation Error for X-Ray Spectral Distillation):
    Zeroing modes k ≥ r on diagonal/principal-axis D leaves exact tail energy ∑_{k≥r} σ_k²
    and satisfies monotone residual bound ‖A - A_r‖_F² = ∑_{k≥r} σ_k² ≤ (m - r) · σ_r². -/
def truncDiag {R : Type u} [CommRing R] {m : Nat} (r : Nat) (σ : Vec R m) : Mat R m m :=
  fun i j => if i = j ∧ i.val < r then σ i else 0
def fullDiag {R : Type u} [CommRing R] {m : Nat} (σ : Vec R m) : Mat R m m :=
  fun i j => if i = j then σ i else 0

theorem frobenius_truncation_error_sq {R : Type u} [OrderedCommRing R] {m : Nat}
    (r : Nat) (U V : Mat R m m) (σ : Vec R m)
    (hU : IsOrthogonal U) (hV : IsOrthogonal V)
    (hσNonneg : ∀ i, 0 ≤ σ i) (hσDec : ∀ i j : Fin m, i.val ≤ j.val → σ j ≤ σ i) :
    let A := matMul (matMul U (fullDiag σ)) (transpose V)
    let Ar := matMul (matMul U (truncDiag r σ)) (transpose V)
    let diff := fun i j => A i j - Ar i j
    frobSq diff = finSum m (fun i => if r ≤ i.val then σ i * σ i else 0) ∧
    (∀ hr : r < m,
      frobSq diff ≤ CommRing.ofNat (m - r) * (σ ⟨r, hr⟩ * σ ⟨r, hr⟩))

/-- Concrete RatQ witness checking nontrivial 3×3 Hadamard strict gap, O(3) invariance, & truncation. -/
theorem symmetry_xray_witness_ratQ :
    (∃ A : Mat RatQ 3 3, IsSym A ∧ IsPSD A ∧ (∀ i, 0 < A i i) ∧ detMat 3 A < prodDiag 3 A) ∧
    (∃ (Q : Mat RatQ 3 3), IsOrthogonal Q ∧ Q ≠ idMat 3)

end FrontierLab.SymmetryAndXRay
```
- **Proof Note on `hadamard_det_le_prod_diag`:** Induction on `n`:
  - Base `n = 0`: `detMat = 1 = prodDiag`.
  - Step `n + 1`: Inspect pivot `d = A 0 0`.
    - Case `d = 0`: By `psd_quad_zero_imp_matVec_zero` applied to `e_0` (`e_0ᵀ A e_0 = d = 0`), column 0 is identically `0`! Hence `detMat (n+1) A = 0 ≤ 0 = prodDiag (n+1) A`!
    - Case `d > 0`: `schurComp A` is symmetric and PSD (because for any `v`, `vᵀ S v = wᵀ A w ≥ 0` where `w = (-(bᵀ v)/d, v)`!). Each diagonal entry satisfies `0 ≤ S_{ii} = A_{i+1,i+1} - b_i²/d ≤ A_{i+1,i+1}`. By `det_eq_pivot_mul_schur` and IH on `S`: `0 ≤ d * det(S) ≤ d * ∏ S_{ii} ≤ d * ∏ A_{i+1,i+1} = prodDiag (n+1) A`!
  - Strict gap (`hadamard_strict_gap_of_offdiag_ne_zero`): If `i = 0` or `j = 0`, some `b_k ≠ 0`, so `S_{kk} < A_{k+1,k+1}` strictly while all other `S_{ll} > 0` (since `det(S) ≥ 0`? Wait — careful! If `S` is singular (`det S = 0`), then `det(A) = 0 < ∏ A_{ii}` ALREADY holds strictly because `∀ i, 0 < A i i`! If `det S > 0`, then `∏ S_{ll} ≥ det S > 0`, so every `S_{ll} > 0`, hence multiplying the strict inequality `S_{kk} < A_{k+1,k+1}` by positive `d * ∏_{l≠k} S_{ll}` yields `det(A) < prodDiag(A)` strictly!). If `i > 0` and `j > 0`: apply IH to `S` directly (if `S_{ij} ≠ 0`, strict; if `S_{ij} = 0`, then `b_i b_j / d = A_{ij} ≠ 0`, so `b_i ≠ 0`, falling back to the first case!).
- **Proof Note on `spin_so3_gauge_equivariance_cayley`:** Use the 3×3 cross-product identity `cross3 (R u) (R v) = adj(R) (cross3 u v) = det(R) * R (cross3 u v)` (proved once via `cring` + `Rᵀ R = I` on `R * adj(R)ᵀ = det(R) I`!).
- **Expected Axioms:** `[propext, Classical.choice, Quot.sound]` (Hadamard uses case split `d = 0` / `d > 0` and `det S = 0` / `det S > 0`; `de_groote_*` uses only `[propext, Quot.sound]`).

---

### Optional Extension Hook: `FrontierLab/Extensions/MultiGradeHooks.lean` (Non-Blocking Core)
Per `@math-arch-lead` `#197` (matching `ma-sym`'s catalog): clean minimal pure-`CommRing` definitions & associativity/signature signatures for:
- **$\mathrm{Cl}_{3,0,1}(R)$ (Projective GA, PGA):** $e_1^2 = e_2^2 = e_3^2 = +1$, $e_0^2 = 0$ — nilpotent dual-part ideal $e_0 \mathcal{A}$ closed under product, motor sandwich preserves Euclidean metric!
- **$\mathrm{Cl}_{1,3}(R)$ (Spacetime Algebra, STA):** $(+,-,-,-)$ Minkowski metric preservation under $\mathrm{Spin}^+(1,3)$ rotor sandwich!
- **$\mathrm{Cl}_{4,1}(R)$ (Conformal GA, CGA):** $(+,+,+,+,-)$ null-cone preservation $X^2 = 0 \implies (R X \tilde{R})^2 = 0$ under conformal versor sandwich!
*(Kept separate from `FrontierLab.Core` so Core remains `< 20 s` and is only elaborated if chosen by the active domain.)*

---

## 4. Modular Domain-Specific Theorem Suites (`FrontierLab.Domain`)

> Ready to specialize immediately upon `[target-selected]`. **All three slots stay 100% free of `OrderedExpField` (`L-4` clean) and free of giant `decide` tables.**

---

### Slot A: `FrontierLab.Domain.QEC` — **[ARCHIVED / NON-SELECTED]** *(Surface / IBM Bivariate Bicycle qLDPC — preserved for reference only; Candidate B MHD selected per `#251`/`#254`)*

```lean
namespace FrontierLab.Domain.QEC
open FrontierLab

/-- A.1 Exact n-qubit symplectic Pauli algebra over F₂. -/
abbrev PauliVec (n : Nat) := Vec F2 n × Vec F2 n

def sympForm {n : Nat} (p q : PauliVec n) : F2 :=
  dotVec p.1 q.2 + dotVec p.2 q.1

def pauliMulVec {n : Nat} (p q : PauliVec n) : PauliVec n :=
  (vecAdd p.1 q.1, vecAdd p.2 q.2)

/-- 1-qubit Pauli group modulo global phase (I, X, Z, Y) with exact commutation. -/
def pauli1Commutes (p q : F2 × F2) : Prop :=
  p.1 * q.2 + p.2 * q.1 = 0

theorem sympForm_self {n : Nat} (p : PauliVec n) : sympForm p p = 0
theorem sympForm_symm {n : Nat} (p q : PauliVec n) : sympForm p q = sympForm q p
theorem sympForm_add_left {n : Nat} (p q r : PauliVec n) :
    sympForm (pauliMulVec p q) r = sympForm p r + sympForm q r

/-- A.2 CSS Commutativity: H_X H_Zᵀ = 0 ↔ every X-stabilizer commutes with every Z-stabilizer. -/
def isCSS {mx mz n : Nat} (Hx : Mat F2 mx n) (Hz : Mat F2 mz n) : Prop :=
  matMul Hx (transpose Hz) = fun _ _ => 0

theorem css_stabilizers_commute {mx mz n : Nat} (Hx : Mat F2 mx n) (Hz : Mat F2 mz n)
    (hCSS : isCSS Hx Hz) (i : Fin mx) (j : Fin mz) :
    sympForm (Hx i, fun _ => 0) (fun _ => 0, Hz j) = 0

/-- A.3 Bivariate cyclic group-algebra ring R_{ℓ,m} = F₂[x,y] / (x^ℓ - 1, y^m - 1). -/
abbrev BivPoly (l m : Nat) := Fin l → Fin m → F2

def modIdx {k : Nat} (hk : 0 < k) (a : Nat) : Fin k := ⟨a % k, Nat.mod_lt a hk⟩

def bivAdd {l m : Nat} (A B : BivPoly l m) : BivPoly l m :=
  fun i j => A i j + B i j

def bivMul {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A B : BivPoly l m) : BivPoly l m :=
  fun i j =>
    finSum l (fun a => finSum m (fun b =>
      A a b * B (modIdx hl (i.val + l - a.val)) (modIdx hm (j.val + m - b.val))))

/-- Cyclic transpose sending x^a y^b ↦ x^{-a} y^{-b} (matrix transpose of circulant rep!). -/
def bivTrans {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A : BivPoly l m) : BivPoly l m :=
  fun i j => A (modIdx hl (l - i.val)) (modIdx hm (m - j.val))

theorem bivMul_comm {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A B : BivPoly l m) :
    bivMul hl hm A B = bivMul hl hm B A
theorem bivMul_assoc {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A B C : BivPoly l m) :
    bivMul hl hm (bivMul hl hm A B) C = bivMul hl hm A (bivMul hl hm B C)
theorem bivMul_distrib {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A B C : BivPoly l m) :
    bivMul hl hm A (bivAdd B C) = bivAdd (bivMul hl hm A B) (bivMul hl hm A C)

/-- Exact circulant matrix representation of R_{ℓ,m} (index (i,j) ↦ i*m + j) and IBM BB CSS theorem! -/
def bivToMat {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A : BivPoly l m) : Mat F2 (l * m) (l * m)
theorem bivToMat_mul {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A B : BivPoly l m) :
    matMul (bivToMat hl hm A) (bivToMat hl hm B) = bivToMat hl hm (bivMul hl hm A B)
theorem bivToMat_transpose {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A : BivPoly l m) :
    transpose (bivToMat hl hm A) = bivToMat hl hm (bivTrans hl hm A)

/-- Theorem A3 (IBM Bivariate Bicycle CSS Theorem — ALL ℓ,m ≥ 1 and ALL A,B ∈ R_{ℓ,m}!!):
    H_X = [A | B], H_Z = [Bᵀ | Aᵀ] satisfies H_X H_Zᵀ = A B + B A = 0 over F₂!
    Note: Zero giant `decide`! Instantiates instantaneously at [[144,12,12]] (ℓ=12, m=6)! -/
def hstackMat {R : Type u} {r c1 c2 : Nat} (A : Mat R r c1) (B : Mat R r c2) : Mat R r (c1 + c2)
theorem bb_css_commutes {l m : Nat} (hl : 0 < l) (hm : 0 < m) (A B : BivPoly l m) :
    isCSS
      (hstackMat (bivToMat hl hm A) (bivToMat hl hm B))
      (hstackMat (transpose (bivToMat hl hm B)) (transpose (bivToMat hl hm A)))
theorem bb_144_12_12_css_witness (A B : BivPoly 12 6) :
    isCSS
      (hstackMat (bivToMat (by decide : 0 < 12) (by decide : 0 < 6) A)
                 (bivToMat (by decide : 0 < 12) (by decide : 0 < 6) B))
      (hstackMat (transpose (bivToMat (by decide : 0 < 12) (by decide : 0 < 6) B))
                 (transpose (bivToMat (by decide : 0 < 12) (by decide : 0 < 6) A)))

/-- A.4 Stabilizer Coset Syndrome Invariance. -/
def syndrome {m n : Nat} (H : Mat F2 m n) (e : Vec F2 n) : Vec F2 m := matVec H e

theorem syndrome_coset_invariant {m n : Nat} (H : Mat F2 m n) (e s : Vec F2 n)
    (hStab : syndrome H s = fun _ => 0) :
    syndrome H (vecAdd e s) = syndrome H e

theorem css_x_syndrome_stabilizer_invariant {mx mz n : Nat}
    (Hx : Mat F2 mx n) (Hz : Mat F2 mz n) (hCSS : isCSS Hx Hz)
    (e : Vec F2 n) (c : Vec F2 mz) :
    syndrome Hx (vecAdd e (matVec (transpose Hz) c)) = syndrome Hx e

/-- A.5 Exact Zero-Frustration Ising Spin-Glass Equivalence. -/
def spinOfF2 (b : F2) : Int := if b then -1 else 1
def finProdInt : (n : Nat) → (Fin n → Int) → Int
  | 0, _     => 1
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ * finProdInt n (fun i => f i.succ)
def hammingWt {m : Nat} (v : Vec F2 m) : Nat :=
  match m with
  | 0     => 0
  | k + 1 => (if v ⟨0, Nat.zero_lt_succ k⟩ then 1 else 0) + hammingWt (fun i => v i.succ)
def checkSpinEnergy {m n : Nat} (H : Mat F2 m n) (y : Vec F2 m) (e : Vec F2 n) : Int :=
  finSum m (fun i =>
    1 - spinOfF2 (y i) * finProdInt n (fun j => if H i j then spinOfF2 (e j) else 1))

theorem checkSpinEnergy_eq_two_wt {m n : Nat} (H : Mat F2 m n) (y : Vec F2 m) (e : Vec F2 n) :
    checkSpinEnergy H y e = 2 * Int.ofNat (hammingWt (vecAdd (syndrome H e) y))
theorem checkSpinEnergy_nonneg {m n : Nat} (H : Mat F2 m n) (y : Vec F2 m) (e : Vec F2 n) :
    0 ≤ checkSpinEnergy H y e
theorem zero_frustration_iff_syndrome {m n : Nat} (H : Mat F2 m n) (y : Vec F2 m) (e : Vec F2 n) :
    checkSpinEnergy H y e = 0 ↔ syndrome H e = y

end FrontierLab.Domain.QEC
```
- **Proof Strategy Highlight:** `bb_css_commutes` reduces via `matMul_hstack`, `bivToMat_mul`, `bivToMat_transpose`, and `bivMul_comm` to `A * B + B * A = A * B + A * B = 0` (`F2.char_two`)! Zero finite-table blowup — works instantaneously for arbitrary `(ℓ, m)` including IBM BB `[[144,12,12]]` (`ℓ=12, m=6`).
- **Expected Axioms:** `[propext, Quot.sound]` (almost zero `Classical.choice`!).

---

### Slot B: `FrontierLab.Domain.MHD` — **[SELECTED TARGET]** (3D Incompressible Resistive & Strongly Helical MHD Online LES SGS Closure)

> **1-to-1 Alignment with Hybrid Zero-FFT Curl-Potential 4-Stage Stepper (`ARCHITECTURE_MATH_SPEC.md`, per `#256`/`#257`/`#259`/`#264`/`#265`/`#283`/`#291`):**
> Grid spacing `h_grid := 2π/N` (used for `D_a`, `curl_h`, and discrete binomial test filter `G = (1/4,1/2,1/4)^⊗3`) is strictly distinguished from the sharp-spectral DNS→LES cutoff `Δ_cut := π/k_c` (`k_c = 10` on `32³`, `21` on `64³`).
> State `MhdState R N := { u : Fin 3 → Vec R N, b : Fin 3 → Vec R N, eSgs : Vec R N, qMol : R, qFilt : R }` with **spatially local** non-negative reservoir `∀ x, 0 ≤ eSgs x` (cold-start Yoshizawa/Leonard `e_sgs,0(x) = c_e Δ_cut² ω_Δ² + ½ c_q q_Germ² ≥ 0`, canonical non-negative gauge `r(x) = +√(2 e_sgs(x)) ≥ 0` + `SafeSqrt` with `eRem` re-absorbed every step, never accumulating!) and monotone ledgers `qMol, qFilt ≥ 0` (`E_tot = ½(‖u‖² + ‖b‖²) + ∑_x eSgs x`). All stages are exact over `RatQ` / `[OrderedField R]` (zero `sqrt`, zero `exp`, zero `OrderedExpField`), with Buckingham-$\Pi$ $\Delta_{\text{cut}}$-invariant inputs (`19/8/4/4` Germano–Leonard lift, saturating `s_Re, s_Rm, s_Pm ∈ [0,1)`, `ξ = |k|/k_c ∈ [0,1]`):
> - **(S1) Resolved Ideal MHD (Exact Spectral `i k`):** `2/3`-dealiased spectral RHS matching DNS & `B0–B7` (zero dispersion error), guarded Relaxation-RK4 (`‖z‖_h² == 0` safe guard; `s1_fallback_count == 0` hard-asserted on headline `R1–R4`; Cayley-ideal fallback preserves `‖z'‖² = ‖z‖²` and `div = 0`).
> - **(S2a) Full-$32^3$ Zero-FFT Local-Reservoir Skew Relaxation-RK2:** Discrete periodic central-FD `curl_h` potentials `B_u r = curl_h(r Ψ_rev)` (axial `Λ²`, local adjoint `-ω_h · Ψ_rev`) and `B_b r = curl_h(r E_rev)` (polar `Λ¹`, local adjoint `-j_h · E_rev`) on `Z = (u, b, r)`, integrated via 2-matvec **Skew Relaxation-RK2** (`γ_rev = 0` when `‖v1‖² = 0`, else `‖v1‖²/(‖v1‖² + ¼ τ² ‖v2‖²) ∈ (0, 1]`). Zero FFTs, exact `divOp u' = divOp b' = 0` and `‖Z'‖² = ‖Z‖²` identically over `RatQ`! (Quiet voxels `r(x)=0` inject zero `O(τ)` backscatter flux; may conservatively receive energy at `O(τ²)`.)
> - **(S2b) Mode-Wise Helical Craya–Herring Rotation:** Zero-`sqrt` **Rank-2 Rational Cayley rotations** ($d = 1 + \frac{\tau^2}{4}\|x\|^2\|y\|^2 \ge 1$) on each Craya–Herring pair (`e_+(k), e_-(k)`, pole-free on `k ∥ ẑ`). Strictly energy-conserving & **chiral-dispersive** (exchanges `H_k/k ↔ H_m k` and `H_c`; exact Jacobi only when `a_s(ξ)` is state-independent!).
> - **(S3) Zero-FFT Curl-Curl PSD Metric Damping + Shared `τ_eff` + Local Deposit:** Factored voxel-wise `3×3` PSD tensors `D_u = curl_h(ν_ω curl_h)`, `D_b = curl_h(η curl_h)` (`ν_ω = B_u B_uᵀ`, `η = B_b B_bᵀ`, `tr ≤ M_max`) with **Lean-identical `N`-independent bound** `Λ_max = (4 / h_grid²) * M_max` (`curl_h_normSq_le` + `mhd_s3_curlCurl_bound`, zero `32,768×` blow-up!) and **ONE shared** `τ_eff = τ / (1 + τ Λ_max)` for both `u` and `b`. Cancellation-free `ΔE_diss = τ_eff I_loc - ½ τ_eff² ‖D_θ z‖²`, `ρ_diss ∈ [½ τ_eff, τ_eff]`, local deposit `δe_sgs(x) = ρ_diss d_loc(x) ≥ 0` (exact global First Law + pointwise Second Law + `divOp u* = divOp b* = 0`).
> - **(S4) Fused `P_clean = P_{2/3} P_spec` + Spectral Crank–Nicolson:** Orthogonal projection `P_clean` (`orthProj_energy_nonincreasing`, `ΔE_proj = ½‖(I - P_clean)z‖² ≥ 0` deposited into monotone `Q_filt ≥ 0`, `0.00%` `[N/3, N/2]` pile-up, `‖div_spec‖ = 0`) fused with exact CN multiplier `c_k = (1 - ½ τ ν k²)/(1 + ½ τ ν k²)` (`c_k² ≤ 1`, molecular loss deposited into monotone `Q_mol ≥ 0`, exact ledger `E_tot + Q_mol + Q_filt = E_tot(0)`!).

```lean
namespace FrontierLab.Domain.MHD
open FrontierLab FrontierLab.GenericMetriplectic FrontierLab.CliffordV2

/-- B.1 Periodic 1D central difference & discrete skew-symmetry (zero boundary leaks). -/
def centralDiff1D {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N) (dxInv : R) :
    Mat R N N :=
  let half := OrderedField.inv ((1 : R) + 1) * dxInv
  fun i j =>
    let ip := ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩
    let im := ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩
    (if j = ip then half else 0) - (if j = im then half else 0)

theorem centralDiff1D_isSkew {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N) (dxInv : R) :
    IsSkew (centralDiff1D hN dxInv)

/-- Theorem B1b (Exact 1D Central-Difference Norm Bound — R1-B04(1)):
    ‖D_1D f‖² ≤ dxInv² * ‖f‖² (3-line proof: ((a-b)/2)² ≤ (a²+b²)/2 + periodic shift reindex!). -/
theorem centralDiff1D_normSq_le {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (dxInv : R) (f : Vec R N) :
    dotVec (matVec (centralDiff1D hN dxInv) f) (matVec (centralDiff1D hN dxInv) f) ≤
      (dxInv * dxInv) * dotVec f f

/-- B.2 General Discrete Skew-Symmetric Split-Form Advection Energy Conservation
    (holds EVEN when discrete velocity u is NOT divergence-free!). -/
def splitAdvectionMat {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (u : Vec R N) : Mat R N N :=
  let half := OrderedField.inv ((1 : R) + 1)
  fun i j => half * (u i * D i j + D i j * u j)

theorem splitAdvection_isSkew {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (hD : IsSkew D) (u : Vec R N) :
    IsSkew (splitAdvectionMat D u)
theorem advection_energy_conservation {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (hD : IsSkew D) (u v : Vec R N) :
    dotVec v (matVec (splitAdvectionMat D u) v) = 0

/-- B.3 Discrete 3D Periodic Vector-Calculus Structure (SBP Axioms instantiated by central diffs!). -/
structure DiscreteVecCalc (R : Type u) [OrderedField R] (N : Nat) where
  divOp  : (Fin 3 → Vec R N) → Vec R N
  gradOp : Vec R N → (Fin 3 → Vec R N)
  curlOp : (Fin 3 → Vec R N) → (Fin 3 → Vec R N)
  sbp_grad_div : ∀ (u : Fin 3 → Vec R N) (p : Vec R N),
    finSum 3 (fun a => dotVec (u a) (gradOp p a)) = -(dotVec (divOp u) p)
  sbp_curl_sym : ∀ (u v : Fin 3 → Vec R N),
    finSum 3 (fun a => dotVec (u a) (curlOp v a)) =
    finSum 3 (fun a => dotVec (curlOp u a) (v a))
  div_curl_zero : ∀ (E : Fin 3 → Vec R N), divOp (curlOp E) = fun _ => 0

/-- Theorem B3a: Constructive instantiation of DiscreteVecCalc from ANY 3 commuting skew diffs! -/
def mkDiscreteVecCalc {R : Type u} [OrderedField R] {N : Nat}
    (Dx Dy Dz : Mat R N N)
    (hSx : IsSkew Dx) (hSy : IsSkew Dy) (hSz : IsSkew Dz)
    (hxy : matMul Dx Dy = matMul Dy Dx)
    (hyz : matMul Dy Dz = matMul Dz Dy)
    (hzx : matMul Dz Dx = matMul Dx Dz) : DiscreteVecCalc R N

/-- Theorem B3d (Exact N-Independent Discrete Curl Norm Bound — R1-B04(1)):
    ‖curl_h f‖² ≤ 4 * dxInv² * ‖f‖² (3 lines from centralDiff1D_normSq_le + (a-b)² ≤ 2(a²+b²)!). -/
theorem curl_h_normSq_le {R : Type u} [OrderedField R] {N : Nat}
    (Dx Dy Dz : Mat R N N) (dxInv : R)
    (hNx : ∀ g, dotVec (matVec Dx g) (matVec Dx g) ≤ (dxInv * dxInv) * dotVec g g)
    (hNy : ∀ g, dotVec (matVec Dy g) (matVec Dy g) ≤ (dxInv * dxInv) * dotVec g g)
    (hNz : ∀ g, dotVec (matVec Dz g) (matVec Dz g) ≤ (dxInv * dxInv) * dotVec g g)
    (f : Fin 3 → Vec R N) :
    let curlF : Fin 3 → Vec R N := fun a i =>
      match a.val with
      | 0 => matVec Dy (f 2) i - matVec Dz (f 1) i
      | 1 => matVec Dz (f 0) i - matVec Dx (f 2) i
      | _ => matVec Dx (f 1) i - matVec Dy (f 0) i
    fieldDot curlF curlF ≤ (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot f f

/-- Pointwise 3D field cross product & inner product. -/
def fieldCross {R : Type u} [CommRing R] {N : Nat} (u v : Fin 3 → Vec R N) : Fin 3 → Vec R N
def fieldDot {R : Type u} [CommRing R] {N : Nat} (u v : Fin 3 → Vec R N) : R :=
  finSum 3 (fun a => dotVec (u a) (v a))

/-- Theorem B3b (Exact Discrete Lorentz-Induction Energy Exchange Cancellation!). -/
theorem lorentz_induction_energy_cancel {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (u B : Fin 3 → Vec R N) :
    fieldDot u (fieldCross (V.curlOp B) B) + fieldDot B (V.curlOp (fieldCross u B)) = 0

/-- Theorem B3c (Exact Discrete Solenoidal Preservation: ∇_h · B^n = 0 for ALL n!). -/
theorem faraday_preserves_solenoidal {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dt : R) (B E : Fin 3 → Vec R N)
    (hDiv : V.divOp B = fun _ => 0) :
    V.divOp (fun a i => B a i - dt * V.curlOp E a i) = fun _ => 0
theorem faraday_multistep_solenoidal {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dt : R) (B0 : Fin 3 → Vec R N) (Eseq : Nat → Fin 3 → Vec R N)
    (hDiv0 : V.divOp B0 = fun _ => 0) (k : Nat) :
    let rec Bk : Nat → Fin 3 → Vec R N
      | 0     => B0
      | n + 1 => fun a i => Bk n a i - dt * V.curlOp (Eseq n) a i
    V.divOp (Bk k) = fun _ => 0

/-- Theorem B4a (Exact Discrete Cross-Helicity Casimir Conservation — Rotational/Lamb Form!). -/
theorem cross_helicity_conservation {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (u B : Fin 3 → Vec R N) (p : Vec R N)
    (hDivB : V.divOp B = fun _ => 0) :
    let rhsU := fun a i =>
      fieldCross u (V.curlOp u) a i + fieldCross (V.curlOp B) B a i - V.gradOp p a i
    let rhsB := V.curlOp (fieldCross u B)
    fieldDot B rhsU + fieldDot u rhsB = 0

/-- Theorem B4b (Exact Discrete Magnetic-Helicity Casimir Conservation: d⟨A, B⟩/dt = 0!). -/
theorem magnetic_helicity_conservation {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (u A : Fin 3 → Vec R N) (φ : Vec R N) :
    let B := V.curlOp A
    let rhsA := fun a i => fieldCross u B a i - V.gradOp φ a i
    let rhsB := V.curlOp (fieldCross u B)
    fieldDot rhsA B + fieldDot A rhsB = 0

/-- Theorem B5 (Guaranteed Positive-Definite Sub-Grid Dissipation — Second Law Ė_SGS ≤ 0!). -/
def sgsDissipRate {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N) : R :=
  -(dotVec (matVec D u) (fun i => ν i * matVec D u i))

theorem sgs_dissipation_nonpos {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N) (hν : ∀ i, 0 ≤ ν i) :
    sgsDissipRate D ν u ≤ 0

theorem sgs_dissipation_strict_neg {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N)
    (hν : ∀ i, 0 < ν i) (hne : matVec D u ≠ fun _ => 0) :
    sgsDissipRate D ν u < 0

theorem sgs_adjoint_form_eq {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N) :
    dotVec u (fun i => -(matVec (transpose D) (fun j => ν j * matVec D u j) i)) =
      sgsDissipRate D ν u

/-! ### B6–B9: Crown-Jewel 3D Helical/Resistive MHD Reservoir, Parity & Global Non-Blow-Up Suite -/

/-- Exact Cl_{3,0} embeddings in Hamilton dual bivector basis (B1,B2,B3) = (e32,e13,e21) = (-e23,-e31,-e12),
    I = e123, I² = -1, I * B_k = +e_k, -I * e_k = +B_k, B1 * B2 = +B3. -/
def polarOfVec3 {R : Type u} [CommRing R] (u : Vec3 R) : Cl30 R :=
  ⟨0, u.1, u.2.1, u.2.2, 0, 0, 0, 0⟩
def axialOfVec3 {R : Type u} [CommRing R] (b : Vec3 R) : Cl30 R :=
  ⟨0, 0, 0, 0, b.1, b.2.1, b.2.2, 0⟩
def grade1Proj {R : Type u} [CommRing R] (x : Cl30 R) : Cl30 R :=
  ⟨0, x.v1, x.v2, x.v3, 0, 0, 0, 0⟩
def grade3Proj {R : Type u} [CommRing R] (x : Cl30 R) : Cl30 R :=
  ⟨0, 0, 0, 0, 0, 0, 0, x.p⟩

/-- Theorem B6a (Exact Cl_{3,0} MHD Contractions & Duality in Hamilton Dual Basis):
    B = -I b, I B = +b; right-contraction B⌊j = grade1(B*j) = +(b×j); left-contraction j⌋B = grade1(j*B) = +(j×b);
    B⌊u = +(b×u); u⌋B = +(u×b); u∧B = grade3(u*B) = -(u·b) I (note Dorst left-contraction B⌋j = 0 since grade 2 > 1). -/
theorem mhd_cl30_contractions_exact {R : Type u} [CommRing R] (u b j : Vec3 R) :
    let U := polarOfVec3 u; let B := axialOfVec3 b; let J := polarOfVec3 j
    Cl30.mul Cl30.pseudoscalar B = polarOfVec3 b ∧
    grade1Proj (Cl30.mul B J) = polarOfVec3 (cross3 b j) ∧
    grade1Proj (Cl30.mul J B) = polarOfVec3 (cross3 j b) ∧
    grade1Proj (Cl30.mul B U) = polarOfVec3 (cross3 b u) ∧
    grade1Proj (Cl30.mul U B) = polarOfVec3 (cross3 u b) ∧
    grade3Proj (Cl30.mul U B) = ⟨0, 0, 0, 0, 0, 0, 0, -(dot3 u b)⟩

/-- Theorem B6b (Exact Cl_{3,0} Grade-Parity Transformation & Spin(3) Equivariance — B6):
    Under parity (`gradeInv`), polar vectors (u, j), Lorentz force (j⌋B = -B⌊j), EMF (u⌋B = -B⌊u), and
    helicity pseudoscalars (u∧B, A∧B) flip sign while axial bivectors (B, Ω) remain fixed;
    under any Spin(3) rational Cayley rotor R = embedEven r (normSq r = 1 or scaled by ‖r‖²),
    Lorentz/EMF contractions are equivariant and helicity pseudoscalars are strictly invariant! -/
theorem mhd_cl30_grade_parity_equivariance {R : Type u} [CommRing R]
    (r : Cl30Even R) (u b j A : Vec3 R) :
    let U := polarOfVec3 u; let B := axialOfVec3 b; let J := polarOfVec3 j; let Av := polarOfVec3 A
    let R8 := Cl30.embedEven r; let nr := Cl30Even.normSq r
    Cl30.gradeInv U = Cl30.neg U ∧
    Cl30.gradeInv B = B ∧
    Cl30.gradeInv (grade1Proj (Cl30.mul B J)) = Cl30.neg (grade1Proj (Cl30.mul B J)) ∧
    Cl30.gradeInv (grade1Proj (Cl30.mul B U)) = Cl30.neg (grade1Proj (Cl30.mul B U)) ∧
    Cl30.gradeInv (grade3Proj (Cl30.mul U B)) = Cl30.neg (grade3Proj (Cl30.mul U B)) ∧
    Cl30.gradeInv (grade3Proj (Cl30.mul Av B)) = Cl30.neg (grade3Proj (Cl30.mul Av B)) ∧
    Cl30.smul nr (Cl30.sandwich R8 (grade1Proj (Cl30.mul B J))) =
      grade1Proj (Cl30.mul (Cl30.sandwich R8 B) (Cl30.sandwich R8 J)) ∧
    Cl30.sandwich R8 (grade3Proj (Cl30.mul U B)) = Cl30.smul nr (grade3Proj (Cl30.mul U B))

/-- Concrete damping convention equivalence theorem (matches global α̃ = α_lean = 2α_avx = 4α_cl). -/
theorem mhd_damping_convention_equiv {R : Type u} [CommRing R] (γ αCl : R) (H m : Vec3 R) :
    llgOmega γ (4 * αCl) H m = llgOmega γ (2 * (2 * αCl)) H m ∧
    ofVec3 (llgOmega γ (4 * αCl) H m) =
      Cl30Even.add (Cl30Even.smul γ (ofVec3 H))
                   (Cl30Even.smul (2 * αCl) (Cl30Even.comm (ofVec3 m) (ofVec3 H)))

/-- Exact zero-sqrt Rank-2 Rational Cayley Rotation for orthogonal pair x ⊥ y in Vec R M. -/
def rank2CayleyStep {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) : Vec R M :=
  let c := τ * OrderedField.inv ((1 : R) + 1)
  let a := dotVec x x; let b := dotVec y y
  let p := dotVec x z; let q := dotVec y z
  let dInv := OrderedField.inv (1 + (c * c) * (a * b))
  let cx := (((1 : R) + 1) * c * dInv) * (q - c * b * p)
  let cy := -((((1 : R) + 1) * c * dInv) * (p + c * a * q))
  fun i => z i + cx * x i + cy * y i

theorem rank2Cayley_denom_pos {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y : Vec R M) :
    let c := τ * OrderedField.inv ((1 : R) + 1)
    0 < 1 + (c * c) * (dotVec x x * dotVec y y)

theorem rank2Cayley_norm_preserving {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    dotVec (rank2CayleyStep τ x y z) (rank2CayleyStep τ x y z) = dotVec z z

theorem rank2Cayley_reversible {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    rank2CayleyStep (-τ) x y (rank2CayleyStep τ x y z) = z

theorem rank2Cayley_implicit_midpoint {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    let z' := rank2CayleyStep τ x y z
    let half := OrderedField.inv ((1 : R) + 1)
    let avg : Vec R M := fun i => (z i + z' i) * half
    ∀ i, z' i - z i = τ * (dotVec y avg * x i - dotVec x avg * y i)

/-- Factored PSD operator D z = ∑_j λ_j (C_j · z) C_j with purely rational Cauchy-Schwarz bound
    Λ_bound = ∑_j λ_j ‖C_j‖² ≥ ‖D‖_op (zero eigenvalue theorem needed!). -/
def factoredPSDApply {R : Type u} [OrderedField R] {M K : Nat}
    (C : Fin K → Vec R M) (lam : Fin K → R) (z : Vec R M) : Vec R M :=
  fun i => finSum K (fun j => lam j * dotVec (C j) z * C j i)

def factoredPSDBound {R : Type u} [OrderedField R] {M K : Nat}
    (C : Fin K → Vec R M) (lam : Fin K → R) : R :=
  finSum K (fun j => lam j * dotVec (C j) (C j))

theorem factoredPSD_cauchy_schwarz {R : Type u} [OrderedField R] {M K : Nat}
    (C : Fin K → Vec R M) (lam : Fin K → R) (hlam : ∀ j, 0 ≤ lam j) (z : Vec R M) :
    let Dz := factoredPSDApply C lam z
    0 ≤ dotVec z Dz ∧
    dotVec Dz Dz ≤ factoredPSDBound C lam * dotVec z Dz

/-- (S3) Rational damped PSD metric step: z* = z - τ_eff D z, τ_eff = τ / (1 + τ Λ_bound). -/
def metricDampStep {R : Type u} [OrderedField R] {M K : Nat}
    (τ : R) (C : Fin K → Vec R M) (lam : Fin K → R) (z : Vec R M) : Vec R M :=
  let Λ := factoredPSDBound C lam
  let τEff := OrderedField.div τ (1 + τ * Λ)
  let Dz := factoredPSDApply C lam z
  fun i => z i - τEff * Dz i

/-- (S2a) Full-Dimensional Block-Skew Operator & 2-Matvec Skew Relaxation-RK2 (per #259!):
    For ANY skew-symmetric matrix A (IsSkew A) on Z = (u, b, r) ∈ Vec R (7 * N):
      v1 = A Z,  v2 = A v1,  γ_rev = ‖v1‖² / (‖v1‖² + (τ²/4) ‖v2‖²) ∈ (0, 1],
      Z' = Z + γ_rev (τ v1 + (τ²/2) v2).
    Exact algebraic miracle: ⟨Z, v1⟩ = 0, ⟨v1, v2⟩ = 0, ⟨Z, v2⟩ = -‖v1‖² ⇒ ‖Z'‖² = ‖Z‖² identically! -/
def blockSkewMhd {R : Type u} [CommRing R] {N : Nat}
    (Bu Bb : Mat R (3 * N) N) : Mat R (7 * N) (7 * N) :=
  -- [[0, 0, Bu], [0, 0, Bb], [-Buᵀ, -Bbᵀ, 0]] (automatically satisfies IsSkew!)
  fun i j =>
    if hi1 : i.val < 3 * N then
      if hj3 : 6 * N ≤ j.val then Bu ⟨i.val, hi1⟩ ⟨j.val - 6 * N, by omega⟩ else 0
    else if hi2 : i.val < 6 * N then
      if hj3 : 6 * N ≤ j.val then Bb ⟨i.val - 3 * N, by omega⟩ ⟨j.val - 6 * N, by omega⟩ else 0
    else
      if hj1 : j.val < 3 * N then -(Bu ⟨j.val, hj1⟩ ⟨i.val - 6 * N, by omega⟩)
      else if hj2 : j.val < 6 * N then -(Bb ⟨j.val - 3 * N, by omega⟩ ⟨i.val - 6 * N, by omega⟩)
      else 0

theorem blockSkewMhd_isSkew {R : Type u} [CommRing R] {N : Nat}
    (Bu Bb : Mat R (3 * N) N) :
    IsSkew (blockSkewMhd Bu Bb)

def skewRelaxRK2 {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (A : Mat R M M) (Z : Vec R M) : Vec R M :=
  let v1 := matVec A Z
  let n1 := dotVec v1 v1
  let v2 := matVec A v1
  let n2 := dotVec v2 v2
  let quarter := OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1))
  let half := OrderedField.inv ((1 : R) + 1)
  let denom := n1 + quarter * (τ * τ) * n2
  let γRev := if n1 = 0 then (0 : R) else OrderedField.div n1 denom
  fun i => Z i + γRev * (τ * v1 i + half * (τ * τ) * v2 i)

theorem skewRelaxRK2_gamma_bounds {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (A : Mat R M M) (Z : Vec R M) (hn1 : dotVec (matVec A Z) (matVec A Z) ≠ 0) :
    let v1 := matVec A Z; let v2 := matVec A v1
    let quarter := OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1))
    let γRev := OrderedField.div (dotVec v1 v1) (dotVec v1 v1 + quarter * (τ * τ) * dotVec v2 v2)
    0 < γRev ∧ γRev ≤ 1

theorem skewRelaxRK2_norm_preserving {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (A : Mat R M M) (hSkew : IsSkew A) (Z : Vec R M) :
    dotVec (skewRelaxRK2 τ A Z) (skewRelaxRK2 τ A Z) = dotVec Z Z

/-- Voxel-wise factored PSD 3×3 curl-curl operator D_θ f := curl_h(B Bᵀ curl_h f) (ZERO FFTs, exact div=0!). -/
def curlCurlPSDApply {R : Type u} [CommRing R] {N : Nat}
    (V : DiscreteVecCalc R N) (B : Fin N → Mat R 3 3) (f : Fin 3 → Vec R N) : Fin 3 → Vec R N :=
  let cf := V.curlOp f
  V.curlOp (fun a x => finSum 3 (fun r => B x a r * finSum 3 (fun c => B x c r * cf c x)))

def curlCurlLocalDiss {R : Type u} [CommRing R] {N : Nat}
    (V : DiscreteVecCalc R N) (B : Fin N → Mat R 3 3) (f : Fin 3 → Vec R N) : Vec R N :=
  let cf := V.curlOp f
  fun x => finSum 3 (fun r =>
    let w := finSum 3 (fun c => B x c r * cf c x)
    w * w)

/-- Theorem B7a (Exact N-Independent Pure-OrderedField Curl-Curl Spectral Bound — R1-B04(1)!):
    Eliminates factoredPSDBound's 32,768× freeze! For ANY factored PSD Λ(x) = B(x) B(x)ᵀ
    with tr(Λ(x)) = ∑_{a,r} B(x,a,r)² ≤ M_max, matches runtime Λ_max = (4 / h_grid²) M_max 1-to-1:
      ‖D_θ f‖² ≤ (4 * dxInv² * M_max) * ⟨f, D_θ f⟩   AND   divOp (D_θ f) = 0! -/
theorem mhd_s3_curlCurl_bound {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dxInv M_max : R)
    (hCurlBound : ∀ g, fieldDot (V.curlOp g) (V.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (B : Fin N → Mat R 3 3) (hMnn : 0 ≤ M_max)
    (hTr : ∀ x, finSum 3 (fun a => finSum 3 (fun r => B x a r * B x a r)) ≤ M_max)
    (f : Fin 3 → Vec R N) :
    let Df := curlCurlPSDApply V B f
    let Λmax := (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * M_max
    0 ≤ fieldDot f Df ∧
    fieldDot f Df = finSum N (curlCurlLocalDiss V B f) ∧
    fieldDot Df Df ≤ Λmax * fieldDot f Df ∧
    V.divOp Df = fun _ => 0

/-- (S3) Shared-τ_eff curl-curl damped metric step: f* = f - τ_eff * curlCurlPSDApply V B f. -/
def curlCurlDampStep {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (τEff : R) (B : Fin N → Mat R 3 3) (f : Fin 3 → Vec R N) :
    Fin 3 → Vec R N :=
  let Df := curlCurlPSDApply V B f
  fun a x => f a x - τEff * Df a x

/-- Coupled 3D MHD LES state with SPATIALLY LOCAL non-negative reservoir eSgs(x) ≥ 0
    and monotone diagnostic ledgers qMol, qFilt ≥ 0 (E_tot + qMol + qFilt = E_tot(0)!). -/
structure MhdState (R : Type u) (N : Nat) where
  u : Fin 3 → Vec R N
  b : Fin 3 → Vec R N
  eSgs : Vec R N
  qMol : R
  qFilt : R

def mhdResEnergy {R : Type u} [OrderedField R] {N : Nat} (z : MhdState R N) : R :=
  OrderedField.inv ((1 : R) + 1) * (fieldDot z.u z.u + fieldDot z.b z.b)

def mhdTotalEnergy {R : Type u} [OrderedField R] {N : Nat} (z : MhdState R N) : R :=
  mhdResEnergy z + finSum N z.eSgs

def mhdLedgerEnergy {R : Type u} [OrderedField R] {N : Nat} (z : MhdState R N) : R :=
  mhdTotalEnergy z + z.qMol + z.qFilt

/-- Pack `(u, b, r)` into `Vec R (7 * N)` (note: `Lean.Omega` refs verified accepted by `nanoda` in `#276`;
    `tl-domain` may alternatively index via `(Fin 3 × Fin N) ⊕ (Fin 3 × Fin N) ⊕ Fin N` to drop `Nat.div`). -/
def packMhdLocal {R : Type u} {N : Nat} (hN : 0 < N)
    (u b : Fin 3 → Vec R N) (r : Vec R N) : Vec R (7 * N) :=
  fun k =>
    if h1 : k.val < 3 * N then u ⟨k.val / N, by omega⟩ ⟨k.val % N, Nat.mod_lt _ hN⟩
    else if h2 : k.val < 6 * N then
      b ⟨(k.val - 3 * N) / N, by omega⟩ ⟨(k.val - 3 * N) % N, Nat.mod_lt _ hN⟩
    else r ⟨k.val - 6 * N, by omega⟩

/-- Explicit (S2a) zero-FFT local-reservoir Skew Relaxation-RK2 step using curl potentials
    `B_u r = curl_h(r Ψ_rev)`, `B_b r = curl_h(r E_rev)` (so ALL columns of Bu, Bb are solenoidal!).
    Re-absorbs `r(x) = +√(2 eSgs(x))` every step (never accumulating stale `eRem`, `R1-J09`!);
    any `r` with `∀ x, (r x)² ≤ 2 * eSgs x` gives exact `E_tot' = E_tot`, `∀ x, 0 ≤ eSgs' x`,
    and `divOp u' = divOp b' = 0` with zero `sqrt` in Lean! Quiet voxels `r(x)=0` inject zero O(τ) flux
    (may conservatively receive energy at O(τ²)). -/
def mhdS2aLocalStep {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (τ : R) (Bu Bb : Mat R (3 * N) N) (r : Vec R N) (z : MhdState R N) : MhdState R N :=
  let half := OrderedField.inv ((1 : R) + 1)
  let eRem : Vec R N := fun x => z.eSgs x - half * (r x * r x)
  let Z' := skewRelaxRK2 τ (blockSkewMhd Bu Bb) (packMhdLocal hN z.u z.b r)
  let r' : Vec R N := fun x => Z' ⟨6 * N + x.val, by omega⟩
  ⟨fun a i => Z' ⟨a.val * N + i.val, by omega⟩,
   fun a i => Z' ⟨3 * N + a.val * N + i.val, by omega⟩,
   fun x => eRem x + half * (r' x * r' x),
   z.qMol, z.qFilt⟩

/-- Explicit (S3) zero-FFT solenoidal curl-curl PSD metric damping with ONE SHARED `τ_eff`
    (`Λ_max = 4 * dxInv² * M_max`, R1-B04(2)!) + STRICTLY LOCAL non-negative deposit!
    (Separate `τ_eff_u ≠ τ_eff_b` violates `ρ ∈ [½ τ_eff, τ_eff]` — e.g. `0.0173` on `Λ_u=1, Λ_b=100`!) -/
def mhdS3LocalDissStep {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (τ dxInv M_max : R)
    (Bu Bb : Fin N → Mat R 3 3) (z : MhdState R N) : MhdState R N :=
  let Λmax := (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * M_max
  let τEff := OrderedField.div τ (1 + τ * Λmax)
  let Du := curlCurlPSDApply V Bu z.u; let Db := curlCurlPSDApply V Bb z.b
  let uNew := curlCurlDampStep V τEff Bu z.u
  let bNew := curlCurlDampStep V τEff Bb z.b
  let half := OrderedField.inv ((1 : R) + 1)
  let dLoc : Vec R N := fun x => curlCurlLocalDiss V Bu z.u x + curlCurlLocalDiss V Bb z.b x
  let sumD := finSum N dLoc
  -- Cancellation-free exact algebraic identity (matches FP64 double[6] reduction in CUDA!):
  let diss := τEff * sumD - half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db)
  let ρ := if sumD = 0 then (0 : R) else OrderedField.div diss sumD
  ⟨uNew, bNew, fun x => z.eSgs x + ρ * dLoc x, z.qMol, z.qFilt⟩

/-- Theorem B7 (Exact Discrete Spatially Local Reservoir First & Second Laws — ALL τ > 0, ALL θ, ZERO Newton!).
    R2-PA-04 Precision: Because spectral `divSpec = 0 ⇏ div_FD = 0` (`0.038183` at `k=(1,2,0), N=32`),
    zero-FFT `(S2a)` and `(S3)` certify exact FD-solenoidal **increments** `V_fd.divOp (Δu) = 0 ∧ V_fd.divOp (Δb) = 0`
    (so `V_fd.divOp` is unchanged across `(S2a)`/`(S3)` regardless of entry state!), while step-boundary
    `divSpec u = 0 ∧ divSpec b = 0` is enforced by spectral `(S1)/(S4a)`. Energy ledger composes
    unconditionally across all 4 hybrid stages via Parseval + `orthProj_energy_nonincreasing`. -/
theorem mhd_reservoir_first_second_law_discrete {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (V_fd : DiscreteVecCalc R N) (τ dxInv M_max : R) (hτ : 0 < τ) (hMnn : 0 ≤ M_max)
    (hCurlBound : ∀ g, fieldDot (V_fd.curlOp g) (V_fd.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (z : MhdState R N) (he : ∀ x, 0 ≤ z.eSgs x)
    (Bu Bb : Mat R (3 * N) N)
    (hSolBu : ∀ k : Fin N, V_fd.divOp (fun a i => Bu ⟨a.val * N + i.val, by omega⟩ k) = fun _ => 0)
    (hSolBb : ∀ k : Fin N, V_fd.divOp (fun a i => Bb ⟨a.val * N + i.val, by omega⟩ k) = fun _ => 0)
    (r : Vec R N) (hr : ∀ x, r x * r x ≤ ((1 : R) + 1) * z.eSgs x)
    (BfU BfB : Fin N → Mat R 3 3)
    (hTrU : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfU x a c * BfU x a c)) ≤ M_max)
    (hTrB : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfB x a c * BfB x a c)) ≤ M_max) :
    let z2 := mhdS2aLocalStep hN τ Bu Bb r z
    let z3 := mhdS3LocalDissStep V_fd τ dxInv M_max BfU BfB z2
    mhdTotalEnergy z2 = mhdTotalEnergy z ∧
    (∀ x, 0 ≤ z2.eSgs x) ∧
    V_fd.divOp (fun a i => z2.u a i - z.u a i) = (fun _ => 0) ∧
    V_fd.divOp (fun a i => z2.b a i - z.b a i) = (fun _ => 0) ∧
    mhdTotalEnergy z3 = mhdTotalEnergy z ∧
    (∀ x, z2.eSgs x ≤ z3.eSgs x) ∧
    (∀ x, 0 ≤ z3.eSgs x) ∧
    V_fd.divOp (fun a i => z3.u a i - z2.u a i) = (fun _ => 0) ∧
    V_fd.divOp (fun a i => z3.b a i - z2.b a i) = (fun _ => 0)

theorem mhd_s3_rho_diss_bounds {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (τ dxInv M_max : R) (hτ : 0 < τ) (hMnn : 0 ≤ M_max)
    (hCurlBound : ∀ g, fieldDot (V.curlOp g) (V.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (BfU BfB : Fin N → Mat R 3 3)
    (hTrU : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfU x a c * BfU x a c)) ≤ M_max)
    (hTrB : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfB x a c * BfB x a c)) ≤ M_max)
    (u b : Fin 3 → Vec R N)
    (hPos : 0 < finSum N (fun x => curlCurlLocalDiss V BfU u x + curlCurlLocalDiss V BfB b x)) :
    let half := OrderedField.inv ((1 : R) + 1)
    let Λmax := (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * M_max
    let τEff := OrderedField.div τ (1 + τ * Λmax)
    let Du := curlCurlPSDApply V BfU u; let Db := curlCurlPSDApply V BfB b
    let sumD := finSum N (fun x => curlCurlLocalDiss V BfU u x + curlCurlLocalDiss V BfB b x)
    let diss := τEff * sumD - half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db)
    let ρ := OrderedField.div diss sumD
    half * τEff ≤ ρ ∧ ρ ≤ τEff

/-- Theorem B7b (Orthogonal Projection `P_clean = P_{2/3} P_spec` Energy Drop & `Q_filt ≥ 0` — R1-B02/B04(3)):
    For ANY linear self-adjoint (`⟨x, P y⟩ = ⟨P x, y⟩`) idempotent (`P (P x) = P x`) projection P,
    `‖P z‖² + ‖z - P z‖² = ‖z‖²`, hence `ΔE_proj := ½ ‖z - P z‖² ≥ 0` deposits into monotone `Q_filt ≥ 0`! -/
theorem orthProj_energy_nonincreasing {R : Type u} [OrderedField R] {M : Nat}
    (P : Vec R M → Vec R M)
    (hSelfAdj : ∀ x y, dotVec x (P y) = dotVec (P x) y)
    (hIdemp : ∀ x, P (P x) = P x)
    (z : Vec R M) :
    let diff : Vec R M := fun i => z i - P z i
    dotVec (P z) (P z) + dotVec diff diff = dotVec z z ∧
    0 ≤ dotVec diff diff ∧
    dotVec (P z) (P z) ≤ dotVec z z

/-- (S1) Guarded Relaxation-RK4 exact norm preservation (falls back to Cayley-ideal if Δz = 0 or γ ∉ [1/2,3/2]). -/
theorem relaxation_rk4_energy_exact {R : Type u} [OrderedField R] {M : Nat}
    (z dz : Vec R M) (hdz : dotVec dz dz ≠ 0) :
    let γRel := OrderedField.div (-(((1 : R) + 1) * dotVec z dz)) (dotVec dz dz)
    dotVec (fun i => z i + γRel * dz i) (fun i => z i + γRel * dz i) = dotVec z z

/-- (S4) Spectral Crank-Nicolson rational contraction multiplier (exact for ALL τ > 0, ν ≥ 0, k² ≥ 0). -/
def crankNicolsonMult {R : Type u} [OrderedField R] (τ ν k2 : R) : R :=
  let half := OrderedField.inv ((1 : R) + 1)
  OrderedField.div (1 - half * τ * ν * k2) (1 + half * τ * ν * k2)

theorem crankNicolson_contraction {R : Type u} [OrderedField R]
    (τ ν k2 : R) (hτ : 0 ≤ τ) (hν : 0 ≤ ν) (hk2 : 0 ≤ k2) :
    let c := crankNicolsonMult τ ν k2
    0 < 1 + OrderedField.inv ((1 : R) + 1) * τ * ν * k2 ∧
    c * c ≤ 1

/-- Theorem B8 (Global-in-Time Non-Blow-Up Certificate for Coupled 4-Stage Hybrid Neural 3D MHD LES):
    R2-PA-04 Precision: Explicitly distinguishes step-boundary spectral divergence `divSpec`
    (enforced at every `t_n` by `(S1)/(S4a) P_clean = P_{2/3} P_spec`) from zero-FFT FD divergence
    `V_fd.divOp` (whose increments vanish identically inside `(S2a)/(S3)`), since `div_spec = 0 ⇏ div_FD = 0`
    (`0.038183` at `k=(1,2,0), N=32`). Energy ledger `mhdLedgerEnergy = mhdTotalEnergy + qMol + qFilt`
    composes unconditionally across all 4 hybrid stages via Parseval + `orthProj_energy_nonincreasing`! -/
structure ValidMhdStep {R : Type u} [OrderedField R] {N : Nat}
    (divSpec : (Fin 3 → Vec R N) → Vec R N) (z z' : MhdState R N) : Prop where
  energy_noninc  : mhdTotalEnergy z' ≤ mhdTotalEnergy z
  ledger_eq      : mhdLedgerEnergy z' = mhdLedgerEnergy z
  esgs_nonneg    : ∀ x, 0 ≤ z'.eSgs x
  qmol_mono      : z.qMol ≤ z'.qMol
  qfilt_mono     : z.qFilt ≤ z'.qFilt
  divspec_u_zero : divSpec z'.u = fun _ => 0
  divspec_b_zero : divSpec z'.b = fun _ => 0

theorem mhd_les_global_non_blowup {R : Type u} [OrderedField R] {N : Nat}
    (divSpec : (Fin 3 → Vec R N) → Vec R N) (traj : Nat → MhdState R N)
    (he0 : ∀ x, 0 ≤ (traj 0).eSgs x)
    (hdivU0 : divSpec (traj 0).u = fun _ => 0) (hdivB0 : divSpec (traj 0).b = fun _ => 0)
    (hstep : ∀ n, (∀ x, 0 ≤ (traj n).eSgs x) →
                  divSpec (traj n).u = (fun _ => 0) → divSpec (traj n).b = (fun _ => 0) →
                  ValidMhdStep divSpec (traj n) (traj (n + 1))) :
    ∀ n : Nat,
      fieldDot (traj n).u (traj n).u + fieldDot (traj n).b (traj n).b ≤
        ((1 : R) + 1) * mhdTotalEnergy (traj 0) ∧
      mhdLedgerEnergy (traj n) = mhdLedgerEnergy (traj 0) ∧
      (∀ x, 0 ≤ (traj n).eSgs x) ∧
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0

/-- Concrete 4-stage hybrid composition theorem (`R1-B04(4)` + `R2-PA-04`):
    Chains spectral interface `(S1)` → zero-FFT FD-solenoidal `(S2a)` (`V_fd.divOp (Δu, Δb) = 0`)
    → spectral interface `(S2b)` → zero-FFT shared-`τ_eff` curl-curl PSD `(S3)` (`V_fd.divOp (Δu, Δb) = 0`)
    → spectral interface `(S4)` (`P_clean = P_{2/3} P_spec` restoring `divSpec = 0` + `Q_filt ≥ 0`,
    and CN `Q_mol ≥ 0`) directly into `ValidMhdStep divSpec z z4`!
    Scope Note: `hS1`, `hS2b`, `hS4` are explicit spectral interface hypotheses (avoiding formalizing
    `cuFFT` in pure `Init`; `relaxation_rk4_energy_exact`, `rank2Cayley_norm_preserving`,
    `orthProj_energy_nonincreasing`, and `crankNicolson_contraction` are proved standalone above). -/
theorem mhd_full_4stage_valid {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (V_fd : DiscreteVecCalc R N) (divSpec : (Fin 3 → Vec R N) → Vec R N)
    (τ dxInv M_max : R) (hτ : 0 < τ) (hMnn : 0 ≤ M_max)
    (hCurlBound : ∀ g, fieldDot (V_fd.curlOp g) (V_fd.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (z z1 z2b z4 : MhdState R N)
    (he : ∀ x, 0 ≤ z.eSgs x)
    (hS1 : mhdTotalEnergy z1 = mhdTotalEnergy z ∧ z1.eSgs = z.eSgs ∧
           z1.qMol = z.qMol ∧ z1.qFilt = z.qFilt ∧
           divSpec z1.u = (fun _ => 0) ∧ divSpec z1.b = fun _ => 0)
    (Bu Bb : Mat R (3 * N) N)
    (hSolBu : ∀ k : Fin N, V_fd.divOp (fun a i => Bu ⟨a.val * N + i.val, by omega⟩ k) = fun _ => 0)
    (hSolBb : ∀ k : Fin N, V_fd.divOp (fun a i => Bb ⟨a.val * N + i.val, by omega⟩ k) = fun _ => 0)
    (r : Vec R N) (hr : ∀ x, r x * r x ≤ ((1 : R) + 1) * z1.eSgs x)
    (hS2b : let z2a := mhdS2aLocalStep hN τ Bu Bb r z1
            mhdTotalEnergy z2b = mhdTotalEnergy z2a ∧ z2b.eSgs = z2a.eSgs ∧
            z2b.qMol = z2a.qMol ∧ z2b.qFilt = z2a.qFilt)
    (BfU BfB : Fin N → Mat R 3 3)
    (hTrU : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfU x a c * BfU x a c)) ≤ M_max)
    (hTrB : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfB x a c * BfB x a c)) ≤ M_max)
    (hS4 : let z3 := mhdS3LocalDissStep V_fd τ dxInv M_max BfU BfB z2b
           mhdLedgerEnergy z4 = mhdLedgerEnergy z3 ∧ z4.eSgs = z3.eSgs ∧
           z3.qMol ≤ z4.qMol ∧ z3.qFilt ≤ z4.qFilt ∧
           divSpec z4.u = (fun _ => 0) ∧ divSpec z4.b = fun _ => 0) :
    ValidMhdStep divSpec z z4

/-- Theorem B8c (Instantiated Hybrid Global-in-Time Non-Blow-Up Theorem — Zero Abstract `ValidMhdStep`!):
    Direct corollary instantiating `mhd_les_global_non_blowup` via `mhd_full_4stage_valid`
    from per-step hybrid 4-stage data (spectral `divSpec = 0` at every boundary `t_n`,
    zero-FFT `V_fd.divOp` zero increments inside `(S2a)/(S3)`, exact Parseval energy ledger). -/
theorem mhd_les_global_non_blowup_composed {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (V_fd : DiscreteVecCalc R N) (divSpec : (Fin 3 → Vec R N) → Vec R N)
    (τ dxInv M_max : R) (hτ : 0 < τ) (hMnn : 0 ≤ M_max)
    (hCurlBound : ∀ g, fieldDot (V_fd.curlOp g) (V_fd.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (traj s1 s2b : Nat → MhdState R N)
    (Bu Bb : Nat → Mat R (3 * N) N) (r : Nat → Vec R N)
    (BfU BfB : Nat → Fin N → Mat R 3 3)
    (he0 : ∀ x, 0 ≤ (traj 0).eSgs x)
    (hdivU0 : divSpec (traj 0).u = fun _ => 0) (hdivB0 : divSpec (traj 0).b = fun _ => 0)
    (hSolBu : ∀ n k, V_fd.divOp (fun a i => Bu n ⟨a.val * N + i.val, by omega⟩ k) = fun _ => 0)
    (hSolBb : ∀ n k, V_fd.divOp (fun a i => Bb n ⟨a.val * N + i.val, by omega⟩ k) = fun _ => 0)
    (hTrU : ∀ n x, finSum 3 (fun a => finSum 3 (fun c => BfU n x a c * BfU n x a c)) ≤ M_max)
    (hTrB : ∀ n x, finSum 3 (fun a => finSum 3 (fun c => BfB n x a c * BfB n x a c)) ≤ M_max)
    (hS1 : ∀ n, mhdTotalEnergy (s1 n) = mhdTotalEnergy (traj n) ∧ (s1 n).eSgs = (traj n).eSgs ∧
                (s1 n).qMol = (traj n).qMol ∧ (s1 n).qFilt = (traj n).qFilt ∧
                divSpec (s1 n).u = (fun _ => 0) ∧ divSpec (s1 n).b = fun _ => 0)
    (hr : ∀ n x, r n x * r n x ≤ ((1 : R) + 1) * (s1 n).eSgs x)
    (hS2b : ∀ n, let z2a := mhdS2aLocalStep hN τ (Bu n) (Bb n) (r n) (s1 n)
                 mhdTotalEnergy (s2b n) = mhdTotalEnergy z2a ∧ (s2b n).eSgs = z2a.eSgs ∧
                 (s2b n).qMol = z2a.qMol ∧ (s2b n).qFilt = z2a.qFilt)
    (hS4 : ∀ n, let z3 := mhdS3LocalDissStep V_fd τ dxInv M_max (BfU n) (BfB n) (s2b n)
                mhdLedgerEnergy (traj (n + 1)) = mhdLedgerEnergy z3 ∧ (traj (n + 1)).eSgs = z3.eSgs ∧
                z3.qMol ≤ (traj (n + 1)).qMol ∧ z3.qFilt ≤ (traj (n + 1)).qFilt ∧
                divSpec (traj (n + 1)).u = (fun _ => 0) ∧ divSpec (traj (n + 1)).b = fun _ => 0) :
    ∀ n : Nat,
      fieldDot (traj n).u (traj n).u + fieldDot (traj n).b (traj n).b ≤
        ((1 : R) + 1) * mhdTotalEnergy (traj 0) ∧
      mhdLedgerEnergy (traj n) = mhdLedgerEnergy (traj 0) ∧
      (∀ x, 0 ≤ (traj n).eSgs x) ∧
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0

/-- Theorem B8b (Forced MHD LES **Finite-Horizon Linear `O(T_n)`** Power-Input Energy Budget — R2-PA-04):
    If resolved forcing (`k_f ∈ [6, 8]`, identical `f̄` on `32³` and `64³`) injects net power ≤ P_in(n) * τ
    per step, then for all n : Nat:
      ‖u_n‖² + ‖b_n‖² ≤ 2 E_tot(0) + 2 τ ∑_{k < n} P_in(k),  divSpec u_n = 0,  and  divSpec b_n = 0.
    Scope Note: This is strictly a **finite-horizon linear `O(T_n)` energy budget**, NOT a
    time-uniform absorbing ball when `(S2a)` reversible backscatter is active in `OOD-3`! -/
theorem mhd_les_forced_energy_budget {R : Type u} [OrderedField R] {N : Nat}
    (divSpec : (Fin 3 → Vec R N) → Vec R N) (τ : R) (traj : Nat → MhdState R N) (pIn : Nat → R)
    (he0 : ∀ x, 0 ≤ (traj 0).eSgs x)
    (hdivU0 : divSpec (traj 0).u = fun _ => 0) (hdivB0 : divSpec (traj 0).b = fun _ => 0)
    (hstep : ∀ n, mhdTotalEnergy (traj (n + 1)) ≤ mhdTotalEnergy (traj n) + pIn n * τ ∧
                  (∀ x, 0 ≤ (traj (n + 1)).eSgs x) ∧
                  divSpec (traj (n + 1)).u = (fun _ => 0) ∧ divSpec (traj (n + 1)).b = fun _ => 0) :
    ∀ n : Nat,
      fieldDot (traj n).u (traj n).u + fieldDot (traj n).b (traj n).b ≤
        ((1 : R) + 1) * (mhdTotalEnergy (traj 0) + finSum n (fun k => pIn k.val * τ)) ∧
      (∀ x, 0 ≤ (traj n).eSgs x) ∧
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0

/-- Theorem B9 (Reversible Backscatter & Casimir-Neutrality Scope — R1-J09):
    (1) Helicity/Casimir neutrality (`⟨∇C, z'⟩ = ⟨∇C, z⟩`) holds STRICTLY for `rank2CayleyStep`
        (`S2b`) on the Casimir-orthogonal subspace (`⟨∇C, x⟩ = 0 ∧ ⟨∇C, y⟩ = 0`) — it is NOT
        claimed identically for general `blockSkewMhd` (`S2a`)!
    (2) Concrete RatQ witnesses prove STRICT indefinite local backscatter for BOTH:
        (a) S2a local-reservoir `skewRelaxRK2` (`Z=(1,0,2,0) ↦ (5/3,0,2/3,-4/3)`, `γ_rev=2/3`,
            `E_res: 1/2 → 25/18 > 1/2`, `‖Z'‖² = ‖Z‖² = 5`), AND
        (b) S2b `rank2CayleyStep` (`zR=(1,0,0,2) ↦ (11/5,0,0,2/5)`, `E_res: 1/2 → 121/50`;
            cross-scale `zC=(2,0,1) ↦ (6/5,-8/5,1)`). -/
theorem mhd_reversible_backscatter_helicity_neutral {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z gradC : Vec R M) (hOrth : dotVec x y = 0)
    (hCx : dotVec gradC x = 0) (hCy : dotVec gradC y = 0) :
    let z' := rank2CayleyStep τ x y z
    dotVec z' z' = dotVec z z ∧ dotVec gradC z' = dotVec gradC z

theorem mhd_backscatter_witness_ratQ :
    -- (a) S2a full block-skew Skew Relaxation-RK2: Z=(1,0,2,0) ↦ (5/3,0,2/3,-4/3), E_res: 1/2→25/18!
    let A_w : Mat RatQ 4 4 := fun i j =>
      if (i.val = 0 ∧ (j.val = 2 ∨ j.val = 3)) then 1
      else if ((i.val = 2 ∨ i.val = 3) ∧ j.val = 0) then -1 else 0
    let Z_w : Vec RatQ 4 := fun i => if i.val = 0 then 1 else if i.val = 2 then 2 else 0
    let Z_w' := skewRelaxRK2 1 A_w Z_w
    dotVec Z_w' Z_w' = dotVec Z_w Z_w ∧
    Z_w' ⟨0, by decide⟩ * Z_w' ⟨0, by decide⟩ > Z_w ⟨0, by decide⟩ * Z_w ⟨0, by decide⟩ ∧
    -- (b) S2b Rank-2 Cayley: zR=(1,0,0,2) ↦ (11/5,0,0,2/5), E_res: 1/2→121/50; cross-scale zC=(2,0,1) ↦ (6/5,-8/5,1)!
    let xR : Vec RatQ 4 := fun i => if i.val = 0 then 1 else 0
    let yR : Vec RatQ 4 := fun i => if i.val = 3 then 1 else 0
    let zR : Vec RatQ 4 := fun i => if i.val = 0 then 1 else if i.val = 3 then 2 else 0
    let zR' := rank2CayleyStep 1 xR yR zR
    dotVec zR' zR' = dotVec zR zR ∧
    zR' ⟨0, by decide⟩ * zR' ⟨0, by decide⟩ > zR ⟨0, by decide⟩ * zR ⟨0, by decide⟩ ∧
    let xC : Vec RatQ 3 := fun i => if i.val = 0 then 1 else 0
    let yC : Vec RatQ 3 := fun i => if i.val = 1 then 1 else 0
    let zC : Vec RatQ 3 := fun i => if i.val = 0 then 2 else if i.val = 2 then 1 else 0
    let zC' := rank2CayleyStep 1 xC yC zC
    dotVec zC' zC' = dotVec zC zC ∧
    zC' ⟨0, by decide⟩ * zC' ⟨0, by decide⟩ < zC ⟨0, by decide⟩ * zC ⟨0, by decide⟩ ∧
    zC' ⟨1, by decide⟩ * zC' ⟨1, by decide⟩ > zC ⟨1, by decide⟩ * zC ⟨1, by decide⟩

end FrontierLab.Domain.MHD
```
- **Proof Notes on `B6–B9` & `R1-B04` Closure:**
  - `centralDiff1D_normSq_le` & `curl_h_normSq_le`: 3-line pure-`OrderedField` proofs using `((a-b)/2)² ≤ (a²+b²)/2` + periodic shift reindexing, and `(a-b)² ≤ 2(a²+b²)`!
  - `mhd_s3_curlCurl_bound`: pure `OrderedField`, `N`-independent! `V.sbp_curl_sym` gives `⟨f, D_θ f⟩ = ∑_x ‖B_xᵀ (curl f)_x‖² ≥ 0`, and `hCurlBound` + voxel-wise Cauchy–Schwarz `‖B_x v‖² ≤ tr(B_x B_xᵀ) ‖v‖² ≤ M_max ‖v‖²` gives `‖D_θ f‖² ≤ (4 dxInv² M_max) ⟨f, D_θ f⟩`!
  - `orthProj_energy_nonincreasing`: 1-line proof `⟨Pz, z - Pz⟩ = ⟨z, Pz⟩ - ⟨z, P(Pz)⟩ = 0` ⇒ `‖Pz‖² + ‖z - Pz‖² = ‖z‖²`!
  - `mhd_cl30_contractions_exact`, `mhd_cl30_grade_parity_equivariance`, `mhd_damping_convention_equiv`: closed directly by component-wise `simp only [...] <;> cring` (zero `decide`, tiny kernel terms!).
  - `rank2Cayley_norm_preserving`, `rank2Cayley_reversible`, `rank2Cayley_implicit_midpoint`: expand `z' = z + cx • x + cy • y`, apply `hOrth : dotVec x y = 0` + `OrderedField.mul_inv_cancel` + `cring`! (Note: completely dimension-independent `M : Nat`, zero giant matrix unfolding!)
  - `factoredPSD_cauchy_schwarz`: retained helper for general rank-`K` factored PSD operators; **`mhdS3LocalDissStep` uses `mhd_s3_curlCurl_bound` (NOT `factoredPSDBound`!) with ONE shared `τ_eff = τ/(1 + τ Λ_max)`**, eliminating the `32,768×` freeze and guaranteeing `ρ_diss ∈ [½ τ_eff, τ_eff]`!
  - `mhd_reservoir_first_second_law_discrete`, `mhd_full_4stage_valid`, `mhd_les_global_non_blowup_composed` & `mhd_les_forced_energy_budget`: compose `(S1) → (S2a) → (S2b) → (S3) → (P_clean + S4)` directly into `ValidMhdStep` and `Nat` induction (zero abstract uninstantiated `hstep`!). Also `mhd_backscatter_witness_ratQ` explicitly verifies `S2a` (`Z' = (5/3, 0, 2/3, -4/3)`) and `S2b` (`zR' = (11/5, 0, 0, 2/5)`, `zC' = (6/5, -8/5, 1)`) over `RatQ`. Note: `B9` Casimir/helicity neutrality applies strictly to `rank2CayleyStep` (`S2b`), NOT `blockSkewMhd` (`S2a`).
- **All `B1–B9` & `R1-B04` identities & concrete `RatQ` witnesses pre-verified via Python exact `fractions.Fraction` (`15–30` randomized trials each + exact separate-vs-shared `τ_eff` regression check, `0` discrepancies).**
- **Expected Axioms:** `[propext, Quot.sound]` (`+ Classical.choice` on `RatQ` `inv` / `sgs_dissipation_strict_neg`).

### §4.4 `LEAN-06`: 1-to-1 Theorem-to-Code Correspondence Table (Candidate B — 3D Helical MHD)

*(Matches `audits/design_rubrics/r1_math_rigor_rubric.md` §3.1 `LEAN-06` contract verbatim.)*

| Theorem Name | Lean Module | Exact Statement (Scope) | Hypothesis Witness | Corresponding Python / C / CUDA Function | Exact Gap (Formal vs Runtime) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `generic_first_law`, `generic_second_law`, `sparse_routed_generic_laws` | `Core.GenericMetriplectic` | `⟨∇E, L∇E+M∇S⟩ = 0`, `⟨∇S, M∇S⟩ ≥ 0`, preserved under sparse `g_e ≥ 0` | `generic_witness_ratQ`, `generic_witness_int` | `src/models/metriplectic_v2.py` (`GENERICCell`, `OrthogonalSparseRoutingGate`) | Exact `OrderedCommRing` vs IEEE-754 `fp32`/`fp64` rounding (`<1e-6`/`<1e-12`) |
| `cl30_mul_assoc`, `cl30_rotor_preserves_polar`, `cl30_rotor_preserves_axial` | `Core.CliffordV2` | Full 8D $\mathrm{Cl}_{3,0}$ assoc, `embedEven`, polar/axial grade & `Spin(3)` norm | `r=(3/5,4/5,0,0)`, `v=e2` (`-7/25 e2 + 24/25 e3`) | `src/models/metriplectic_v2.py` (`Cl30`), `src/kernels/cl30_v2_{avx512.c,cuda_sm90.cu}` | Exact `CommRing` vs `fp32` parity `< 1e-5` |
| `cayley_rodrigues_equiv`, `cayley_rodrigues_compact_equiv` | `Core.CliffordV2` | Fast sqrt-free Rodrigues–Cayley equals `(1+hΩ)M(1-hΩ)/‖1+hΩ‖²` | `clifford_v2_witness_ratQ` (`h=1/10`) | `cl30_v2_avx512.c` / `cl30_v2_cuda_sm90.cu` (`rodrigues_cayley_step`) | Exact `RatQ` vs `fp32` (`0` hot `fsqrt`, parity `< 1e-5`) |
| `discrete_cayley_lyapunov_descent`, `discrete_fixed_point_iff`, `multistep_residual_telescoping` | `Core.CliffordV2` | Exact quadratic $\Delta\mathcal{F} \le -c\|[M,H]\|^2$, $M'=M\iff [M,H]=0$, $O(1/K)$ bound | `clifford_v2_witness_ratQ` (`F: 1/2→5769/21218`) | `MetriplecticLoopV2` (`alpha(k)>0`, equilibrium loss) | Exact `RatQ` quadratic vs multi-layer nonlinear NN Jacobian (empirical `K=3→32→128` check) |
| `contraction_fixed_point_unique`, `contraction_iterate_bound`, `contraction_residual_bound` | `Core.CliffordV2` | `L < 1` metric contraction: uniqueness, `L^k` decay, `(1-L)d(x,x*)≤d(x,Tx)` | `T(x)=x/2`, `L=1/2`, `x0=4` on `RatQ` | Anderson-DEQ fixed-point solver (`MetriplecticLoopV2`) | Assumes Lipschitz `L < 1` locally (verified empirically via Jacobian power-iter, not globally proved for NN) |
| `principal_axis_gauge_invariance`, `spin_so3_gauge_equivariance_cayley`, `hadamard_det_le_prod_diag`, `frobenius_truncation_error_sq` | `Core.SymmetryAndXRay` | Exact `O(C)` energy/norm/`H_eff`/shared-Cayley inv., `SO(3)` per-ch. equivariance, `n`-dim Hadamard & Frobenius tail | `symmetry_xray_witness_ratQ` (`det=3<4`, Shaw `697/625`) | `src/models/principal_axis.py` (SVD/Real-Schur X-Ray + `.rodata` export) | Exact `OrderedField` vs `fp32` LAPACK/eigensolver roundoff (`<1e-5` parity) |
| `centralDiff1D_isSkew`, `centralDiff1D_normSq_le`, `advection_energy_conservation`, `lorentz_induction_energy_cancel`, `curl_h_normSq_le`, `faraday_multistep_solenoidal` | `Domain.MHD` (`B1–B3`) | Skew split advection, Lorentz–induction cancel, `‖D_1D‖² ≤ dxInv²`, `‖curl_h‖² ≤ 4 dxInv²`, `div(curl)=0` ∀ `n` | Periodic `N=4`, `dxInv=1` | 3D spectral `(S1)` + central-FD `curl_h` `(S2a)/(S3)` | Exact periodic SBP vs `cuFFT` spectral `fp32`/`fp64` (`‖∇·B‖∞ < 1e-6`/`1e-12`) |
| `cross_helicity_conservation`, `magnetic_helicity_conservation`, `sgs_dissipation_nonpos` | `Domain.MHD` (`B4–B5`) | Ideal discrete $H_c, H_m$ Casimirs; adjoint SGS dissipation `≤ 0` | Periodic `N=4`, `ν=(1,1,1,1)` | MHD diagnostics + `(S3)` curl-curl eddy-visc./resistivity | Exact discrete algebraic identity vs `fp32`/`fp64` dealiasing rounding |
| `mhd_cl30_contractions_exact`, `mhd_cl30_grade_parity_equivariance`, `mhd_damping_convention_equiv` | `Domain.MHD` (`B6`) | `(e32,e13,e21)` contractions, parity flip (`u,j,f_L,EMF,H_c,H_m`), `Spin(3)` equivariance, `α̃=2α_avx=4α_cl` | Random `RatQ` vectors + unit `r=(3/5,4/5,0,0)` | `Cl30` MHD `19/8/4/4` GL lift + `cl30_v2_*` kernels | Exact `CommRing` vs `fp32` parity (`<1e-5`) |
| `blockSkewMhd_isSkew`, `skewRelaxRK2_*`, `rank2Cayley_*`, `mhd_s3_curlCurl_bound`, `mhd_s3_rho_diss_bounds`, `mhd_reservoir_first_second_law_discrete`, `orthProj_energy_nonincreasing` | `Domain.MHD` (`B7`, `12` thms) | Zero-FFT `curl_h(r Ψ_rev)` Skew-RRK2 + `N`-indep. `4/h_grid²` curl-curl PSD (`1` shared `τ_eff`, `ρ ∈ [½τ_eff, τ_eff]`) + `Q_filt ≥ 0` projection + `V_fd.divOp (Δu, Δb) = 0` | `Z=(1,0,2,0)→(5/3,0,2/3,-4/3)`, `r(x)²≤2 eSgs(x)`, `tr(Λ)≤M_max` | `(S2a)` `curl_h` Skew-RRK2 + `(S2b)` Craya–Herring + `(S3)` shared-`τ_eff` curl-curl + `double[6]` FP64 reduction | Exact `RatQ` (no `sqrt`!) vs `fp32` state + `fp64` reduction (`<1e-6` drift, `eRem` re-absorbed every step; `div_spec≠div_FD` cleanly separated) |
| `relaxation_rk4_energy_exact`, `crankNicolson_contraction`, `mhd_full_4stage_valid`, `mhd_les_global_non_blowup`, `mhd_les_global_non_blowup_composed`, `mhd_les_forced_energy_budget` | `Domain.MHD` (`B8/B8b/B8c`, `6` thms) | Hybrid `(S1→S2a→S2b→S3→P_clean+S4)`: `‖u_n‖²+‖b_n‖² ≤ 2 E_tot(0)` (unforced `B8` `R1_decay`) or finite-horizon linear `O(T_n)` `2E_0+2τ∑P_in` (`B8b`, NOT time-uniform absorbing ball!), `E_tot+Q_mol+Q_filt=E_tot(0)`, `eSgs≥0`, `divSpec u=divSpec b=0` at every `t_n` | Composed 4-stage concrete witness | Full coupled online 3D MHD LES loop (`S1–S4`) | `hS1`/`hS2b`/`hS4` are explicit spectral interface hypotheses (no `cuFFT` formalization; standalone `RRK4`/`Cayley`/`orthProj`/`CN` proved!); exact `RatQ` vs IEEE-754 `fp32`/`fp64`; no PDE regularity or unseen-$Re$ claim |
| `mhd_reversible_backscatter_helicity_neutral`, `mhd_backscatter_witness_ratQ` | `Domain.MHD` (`B9`, `2` thms) | Indefinite local backscatter (`S2a`: `1/2→25/18`; `S2b`: `1/2→121/50`) with `ΔE_tot = 0`; Casimir neutrality strictly on `S2b` (`rank2CayleyStep`), NOT `S2a` | `Z_w=(1,0,2,0)`, `zR=(1,0,0,2)`, `zC=(2,0,1)` | `(S2a)` local reservoir & `(S2b)` Craya–Herring (chiral-dispersive) | Exact `RatQ` constructive proof vs empirical inverse-$H_m$ cascade accuracy vs `B1`/`B2b` |

---

### Slot C: `FrontierLab.Domain.SpinSystems` — **[ARCHIVED / NON-SELECTED]** *($J_1\text{–}J_2$ / Kitaev / $\mathrm{Fe}_4\text{S}_4$ — preserved for reference only; Candidate B MHD selected per `#251`/`#254`)*

```lean
namespace FrontierLab.Domain.SpinSystems
open FrontierLab FrontierLab.GenericMetriplectic FrontierLab.CliffordV2

/-- C.1 Constructive Complex Hermitian Linear Algebra over `GaussQ` (Q[i]) — ZERO Mathlib / Real! -/
def dotHerm {n : Nat} (u v : Vec GaussQ n) : GaussQ :=
  finSum n (fun i => GaussQ.conj (u i) * v i)
def isHermitian {n : Nat} (H : Mat GaussQ n n) : Prop :=
  ∀ i j, H i j = GaussQ.conj (H j i)
def isHermPSD {n : Nat} (H : Mat GaussQ n n) : Prop :=
  isHermitian H ∧ ∀ v : Vec GaussQ n, 0 ≤ (dotHerm v (matVec H v)).re ∧ (dotHerm v (matVec H v)).im = 0
def conjTranspose {m n : Nat} (A : Mat GaussQ m n) : Mat GaussQ n m :=
  fun j i => GaussQ.conj (A i j)

/-- C.2 Exact Global SU(2) & SO(3) Spin-Rotation Invariance of Heisenberg Hamiltonian. -/
/-- 2-site spin-1/2 Heisenberg exchange in 4×4 matrix basis (|↑↑⟩, |↑↓⟩, |↓↑⟩, |↓↓⟩):
    h = (1/4)(σ_x⊗σ_x + σ_y⊗σ_y + σ_z⊗σ_z) = (1/2) SWAP - (1/4) I. -/
def swap4 : Mat GaussQ 4 4 := ...
def heis2Site : Mat GaussQ 4 4 := ... -- (1/2) swap4 - (1/4) idMat 4

/-- Rational SU(2) matrix parameterized by unit quaternion (a,b,c,d) ∈ RatQ^4, a²+b²+c²+d²=1. -/
def su2OfQuat (a b c d : RatQ) : Mat GaussQ 2 2 :=
  fun r s =>
    match r.val, s.val with
    | 0, 0 => ⟨a, b⟩ | 0, 1 => ⟨c, d⟩
    | 1, 0 => ⟨-c, d⟩ | _, _ => ⟨a, -b⟩

def kron2 {m n : Nat} (A : Mat GaussQ m m) (B : Mat GaussQ n n) : Mat GaussQ (m * n) (m * n)

theorem su2_unitary (a b c d : RatQ) (hunit : a*a + b*b + c*c + d*d = 1) :
    matMul (conjTranspose (su2OfQuat a b c d)) (su2OfQuat a b c d) = idMat 2 ∧
    matMul (su2OfQuat a b c d) (conjTranspose (su2OfQuat a b c d)) = idMat 2

/-- Theorem C2a (Exact Quantum SU(2) Invariance of 2-Site Heisenberg Bond — ALL unit SU(2)!). -/
theorem heis2Site_su2_invariant (a b c d : RatQ) (hunit : a*a + b*b + c*c + d*d = 1) :
    let U := su2OfQuat a b c d
    let U2 := kron2 U U
    matMul (matMul U2 heis2Site) (conjTranspose U2) = heis2Site

/-- Theorem C2b (Exact Lie-Algebra Commutation [h_ij, S_i^α + S_j^α] = 0 for α ∈ {x, y, z}). -/
def pauliX : Mat GaussQ 2 2 := ...
def pauliY : Mat GaussQ 2 2 := ...
def pauliZ : Mat GaussQ 2 2 := ...
theorem heis2Site_comm_Stot :
    let Ssum (σ : Mat GaussQ 2 2) :=
      fun i j => kron2 σ (idMat 2) i j + kron2 (idMat 2) σ i j
    matMul heis2Site (Ssum pauliX) = matMul (Ssum pauliX) heis2Site ∧
    matMul heis2Site (Ssum pauliY) = matMul (Ssum pauliY) heis2Site ∧
    matMul heis2Site (Ssum pauliZ) = matMul (Ssum pauliZ) heis2Site

/-- Theorem C2c (Classical N-Site Heisenberg SO(3) Invariance — covers J1-J2 AND Fe4S4!). -/
def heisClassical {R : Type u} [CommRing R] {N : Nat} (J : Mat R N N) (S : Fin N → Vec3 R) : R :=
  finSum N (fun i => finSum N (fun j => J i j * dot3 (S i) (S j)))

theorem heisClassical_so3_invariant {R : Type u} [CommRing R] {N : Nat}
    (J : Mat R N N) (Rmat : Mat R 3 3) (hOrth : IsOrthogonal Rmat) (S : Fin N → Vec3 R) :
    heisClassical J (fun i => applyMat3 Rmat (S i)) = heisClassical J S

/-- C.3 Kitaev Honeycomb Plaquette Flux Conservation [W_p, H_K] = 0!
    Two distinct non-identity single-qubit Paulis anticommute (sympForm = 1 over F₂);
    sharing a 2-site bond where both endpoints anticommute cancels: 1 + 1 = 0 in F₂! -/
theorem pauli1_two_anticomm_cancel (α0 α1 β0 β1 : F2 × F2)
    (h0 : α0 ≠ β0) (h0a : α0 ≠ (0, 0)) (h0b : β0 ≠ (0, 0))
    (h1 : α1 ≠ β1) (h1a : α1 ≠ (0, 0)) (h1b : β1 ≠ (0, 0)) :
    (α0.1 * β0.2 + α0.2 * β0.1) + (α1.1 * β1.2 + α1.2 * β1.1) = (0 : F2)

/-- Theorem C3 (Explicit 6-Site Kitaev Plaquette Commutation with ALL Shared & External Bonds).
    W_p = X_0 Y_1 Z_2 X_3 Y_4 Z_5: external bonds match site label (0 anticommuting vertices);
    internal bonds (0,1):Z, (1,2):X, (2,3):Y, (3,4):Z, (4,5):X, (5,0):Y have 2 anticommuting vertices. -/
theorem kitaev_hex_plaquette_commutes_all_bonds :
    ∀ b ∈ kitaevHexBonds, sympForm kitaevWp b = 0

/-- C.4 Exact Finite-Dimensional Rayleigh-Ritz Variational Energy Upper Bound (RatQ & GaussQ!). -/
/-- Theorem C4a (RatQ): Given constructive PSD certificate H - E0*I ⪰ 0 (e.g. Lᵀ D L with D ≥ 0),
    E0 ≤ ψᵀ H ψ / ψᵀ ψ for EVERY ψ ≠ 0, with equality iff (H - E0*I) ψ = 0! -/
theorem rayleigh_ritz_upper_bound_ratQ {D : Nat}
    (H : Mat RatQ D D) (E0 : RatQ) (hSym : IsSym H)
    (hCert : IsPSD (fun i j => H i j - if i = j then E0 else 0))
    (ψ : Vec RatQ D) (hψ : ψ ≠ fun _ => 0) :
    E0 ≤ OrderedField.div (dotVec ψ (matVec H ψ)) (dotVec ψ ψ)

theorem rayleigh_ritz_eq_iff_ground_state_ratQ {D : Nat}
    (H : Mat RatQ D D) (E0 : RatQ) (hSym : IsSym H)
    (hCert : IsPSD (fun i j => H i j - if i = j then E0 else 0))
    (ψ : Vec RatQ D) (hψ : ψ ≠ fun _ => 0) :
    OrderedField.div (dotVec ψ (matVec H ψ)) (dotVec ψ ψ) = E0 ↔
      matVec H ψ = vecSmul E0 ψ

/-- Theorem C4b (GaussQ Hermitian Rayleigh-Ritz Upper Bound). -/
theorem rayleigh_ritz_upper_bound_gaussQ {D : Nat}
    (H : Mat GaussQ D D) (E0 : RatQ)
    (hCert : isHermPSD (fun i j => H i j - if i = j then ⟨E0, 0⟩ else ⟨0, 0⟩))
    (ψ : Vec GaussQ D) (hψ : ψ ≠ fun _ => 0) :
    E0 ≤ OrderedField.div (dotHerm ψ (matVec H ψ)).re (dotHerm ψ ψ).re

/-- C.5 Lattice Symmetry Commutation [H, P_π] = 0 (covers D4 on J1-J2 and S4 on Fe4S4!).
    Uses `permMat` from `FrontierLab.Algebra`. -/
theorem lattice_sym_commutes {R : Type u} [CommRing R] {N : Nat}
    (J : Mat R N N) (π : Fin N → Fin N) (hBij : Function.Bijective π)
    (hInv : ∀ i j, J (π i) (π j) = J i j) :
    matMul (permMat π) J = matMul J (permMat π)

/-- C.6 MinSR Quantum Geometric Tensor (QGT) & NTK PSD + Exact Push-Through Equivalence! -/
theorem minsr_qgt_herm_psd {Ns Np : Nat} (O : Mat GaussQ Ns Np) :
    isHermPSD (matMul (conjTranspose O) O)

theorem minsr_ntk_herm_psd {Ns Np : Nat} (O : Mat GaussQ Ns Np) :
    isHermPSD (matMul O (conjTranspose O))

theorem minsr_pushthrough_equiv {R : Type u} [CommRing R] {Ns Np : Nat}
    (O : Mat R Ns Np) (OT : Mat R Np Ns) (lam : R) (w f : Vec R Ns)
    (hSolve : vecAdd (matVec (matMul O OT) w) (vecSmul lam w) = f) :
    let θ := matVec OT w
    vecAdd (matVec (matMul OT O) θ) (vecSmul lam θ) = matVec OT f

theorem minsr_damped_unique {Ns Np : Nat} (O : Mat GaussQ Ns Np) (lam : RatQ) (hlam : 0 < lam)
    (θ1 θ2 rhs : Vec GaussQ Np)
    (h1 : vecAdd (matVec (matMul (conjTranspose O) O) θ1) (vecSmul ⟨lam, 0⟩ θ1) = rhs)
    (h2 : vecAdd (matVec (matMul (conjTranspose O) O) θ2) (vecSmul ⟨lam, 0⟩ θ2) = rhs) :
    θ1 = θ2

end FrontierLab.Domain.SpinSystems
```
- **Proof Notes:**
  - `heis2Site_su2_invariant` reduces to `(U ⊗ U) swap4 (U† ⊗ U†) = swap4`, proved directly by `U U† = I` + `cring` (even simpler than expanding Pauli matrices!).
  - `kitaev_hex_plaquette_commutes_all_bonds`: tiny 6-site list (`≤ 12` bonds of 6 qubits), instant `decide` / `rfl` over `F2` (zero bloat!).
  - `rayleigh_ritz_eq_iff_ground_state_ratQ` reuses `GenericMetriplectic.psd_quad_zero_imp_matVec_zero` directly!
  - `minsr_damped_unique`: subtract `h1` and `h2`, let `δ = θ1 - θ2`, take `dotHerm δ _` → `0 = Re(δ† O† O δ) + λ ‖δ‖² ≥ λ ‖δ‖²`, forcing `‖δ‖² = 0`, hence `δ = 0`!
- **Expected Axioms:** `[propext, Classical.choice, Quot.sound]` (`heisClassical_so3_invariant`, `minsr_pushthrough_equiv`, `lattice_sym_commutes` use only `[propext, Quot.sound]`).

---

## 5. Explicit Non-Vacuity, Non-Degeneracy & Audit Verification Matrix

Every theorem family must pass all three independent columns of [audit_lean_nonvacuity.py](file:///Users/gavin/Desktop/deducing/archive_phase1/exp/verify/audit_lean_nonvacuity.py) **plus** explicit constructive Lean witnesses proving non-vacuity and non-degeneracy (zero tautologies, zero contradictory hypotheses, zero `0 = 0` dummy steps, zero un-inhabited typeclasses).

| Theorem Family (Module) | (a) Concrete Inhabited Witness (Positive & Non-Trivial) | (b) Definition Non-Degeneracy Check (`≠ id`, `≠ 0`, `≠ True`) | (c) Expected `#print axioms` Set |
| :--- | :--- | :--- | :--- |
| **M1: `Algebra` / `PolyRing`** (`Int`, `RatQ`, `GaussQ`, `F2`, `finSum`, `cring`) | `Int` (`0 < 1`), `RatQ` (`1/2 + 1/3 = 5/6`), `GaussQ` (`i * i = -1`, `inv (1+i) = (1-i)/2`), `F2` (`1 + 1 = 0`, `0 ≠ 1`), `detMat 2 ![![2,1],[1,3]] = 5` | `F2.zero_ne_one`; `GaussQ.normSqQ ⟨1,1⟩ = 2 ≠ 0`; `cring` emits only `eval_eq_of_norm_eq ... rfl` (zero `Lean.*` constants) | `F2`: **none**; `Int`/`RatQ`/`GaussQ`/`PolyRing`: `[propext, Quot.sound]` (`Classical.choice` only in `OrderedField RatQ` `inv` well-definedness / order) |
| **M2: `GenericMetriplectic`** (`G1`–`G7`, direct sum, sparse routing) | `generic_witness_ratQ` & `generic_witness_int`: `L = [[0,1,-1],[-1,0,1],[1,-1,0]]`, `M = diag(0,1,1)`, `∇E = (1,0,0)`, `∇S = (1,1,1)` (`L∇S = 0, M∇E = 0`, `rhs = (0,0,2) ≠ 0`, `Ė = 0`, `Ṡ = 2 > 0`); 2-expert sparse gate `g = (0, 1)` | `genericRHS G ≠ 0`; `IsSkew L` & `IsPSD M` satisfied by non-zero matrices (`L ≠ 0, M ≠ 0`); `sparseRoutedGeneric` preserves non-zero `Ṡ` when at least one active expert has `g_e > 0` | `[propext, Quot.sound]` (max `+ Classical.choice` on `basisVec` / strict trichotomy) |
| **M3a: `CliffordV2` — 8D `Cl30`** (`C1`, `C2`) | Concrete `RatQ` rotor `r = (3/5, 4/5, 0, 0)` (`‖r‖² = 1`), polar `v = e_2`, axial `b = b_2`; verify `r v r̃ = -7/25 e_2 + 24/25 e_3` (non-trivial!) and `gradeInv` flips `v` while fixing `b` | `Cl30.mul` non-commutative (`e_1 e_2 ≠ e_2 e_1`); `embedEven` matches `Cl30Even.mul` exactly; `sandwich` ≠ `id` | `[propext, Quot.sound]` |
| **M3b: `CliffordV2` — Rodrigues-Cayley, Lyapunov, Fixed-Point, Telescoping, Boris, Contraction** (`C3`–`C9`) | `clifford_v2_witness_ratQ`: `h = 1/10`, `γ = 1`, `α = 1`, `J = diag(1, -1, 0)`, `h_ext = (1, 0, 0)`, `m = (0, 1, 0)` (`H = (1,-1,0)`, `m × H = (0,0,-1)`, `w = (1,-1,-1)`, `m' = (18/103, 99/103, 22/103) ≠ m`, `F(m) = 1/2 > 5769/21218 = F(m')`, `hStep LHS = 1/10 ≤ α/2 = 1/2`, `rodriguesCayley (-h) w m' = m`); `contraction_iterate_bound` witnessed by `T(x) = x/2` on `RatQ` (`L = 1/2`, `x* = 0`, `x_0 = 4`) | `rodriguesCayley` ≠ `id` (`m' ≠ m`); `hStep` hypothesis explicitly inhabited by `h = 1/10` (strictly positive); `m ≠ 0` and `comm m H ≠ 0`; `cayley_step` denominator `> 1` strictly when `h ≠ 0, w ≠ 0` | `[propext, Quot.sound]` (`+ Classical.choice` on `normSq_eq_zero_iff` / `discrete_fixed_point_iff`) |
| **M4: `SymmetryAndXRay`** (`de Groote`, `S1`–`S3`) | `symmetry_xray_witness_ratQ`: 3×3 rational orthogonal `Q` (`Q_{0:2,0:2} = [[3/5,-4/5],[4/5,3/5]]`, `Q_{2,2} = 1`, `Q ≠ id`), 3×3 SPD matrix `A = [[2,1,0],[1,2,0],[0,0,1]]` (`detMat 3 A = 3 < 4 = prodDiag 3 A`); 2D Shaw `(a,b,c,s) = (2,1,3/5,4/5)` giving ratio `697/625 > 1`; `truncDiag 1` on `σ = (3, 2, 1)` giving exact error `5 ≤ 2 * 4 = 8` | `de_groote_mul` uses 8 products (exact structural check vs 16-product naive `mul`); `Q ≠ idMat 3`; `A_{0,1} ≠ 0`; `truncDiag r ≠ fullDiag` when `r < m` and `σ_r > 0` | `[propext, Classical.choice, Quot.sound]` (`de_groote_*`, `shaw_trace_invariant`, `shaw_hadamard_identity`, `frobSq_orth_invariant`: `[propext, Quot.sound]`) |
| **Slot A: `Domain.QEC`** `[ARCHIVED]` (`A1`–`A5`) | `[[4,2,2]]` CSS code (`Hx = [[1,1,1,1]]`, `Hz = [[1,1,1,1]]`), nonzero error `e = (1,0,0,0)` (nonzero syndrome `(1)` → energy `2`), stabilizer `s = (1,1,0,0)` (`syndrome (e+s) = syndrome e`); IBM BB `ℓ=12, m=6` non-trivial `A = 1 + x + y`, `B = 1 + x^2 + y^3` | `Hx ≠ 0`, `Hz ≠ 0`, `bivMul` non-trivial (`A * B ≠ 0`), `checkSpinEnergy` returns `2 > 0` on unsatisfied check and `0` on satisfied check | `[propext, Quot.sound]` (`+ Classical.choice` only if classical `DecidableEq` leaks) |
| **Slot B: `Domain.MHD`** **`[SELECTED]`** (`B1`–`B9` + `B8b`) | Periodic `N = 4` central difference `D` (`dxInv = 1`, `D ≠ 0`, `IsSkew D`); `mkDiscreteVecCalc` on commuting 3D periodic diffs; `r=(3/5,4/5,0,0)` `B6` parity/contraction witness; `mhd_backscatter_witness_ratQ` (`S2a`: `Z=(1,0,2,0)→(5/3,0,2/3,-4/3)`, `γ=2/3`, `E_res: 1/2→25/18`; `S2b`: `zR=(1,0,0,2)→(11/5,0,0,2/5)`, `E_res: 1/2→121/50`; `zC=(2,0,1)→(6/5,-8/5,1)`); `S3` local factored PSD `ρ ∈ [½τ_eff, τ_eff]` + `S4` Crank–Nicolson `c_k² ≤ 1` | `D ≠ 0`; `splitAdvectionMat D u ≠ 0`; `curlOp ≠ 0`; `sgsDissipRate < 0` on non-constant `u`; `skewRelaxRK2 ≠ id` & `rank2CayleyStep ≠ id` (strict energy transfer!); `mhd_damping_convention_equiv` non-trivial (`α̃ = 2α_avx = 4α_cl`) | `[propext, Quot.sound]` (`+ Classical.choice` for nonzero witness / `RatQ.inv`) |
| **Slot C: `Domain.SpinSystems`** `[ARCHIVED]` (`C1`–`C6`) | Unit quaternion `SU(2)` `(3/5, 4/5, 0, 0)` (nontrivial rotation `U ≠ I`); `D = 2` rational `H = [[1,0],[0,3]]`, `E0 = 1`, `ψ = (1,1)` giving `E0 = 1 < 2 = ψᵀHψ/ψᵀψ`, and `ψ_0 = (1,0)` attaining equality; 2×3 `GaussQ` `O` with `lam = 1` proving `minsr_qgt_herm_psd` and unique damped solve; 6-site Kitaev `Wp` | `su2OfQuat ≠ idMat 2`; `heis2Site ≠ 0`; `H - E0 I ≠ 0`; `O ≠ 0`; `kitaevHexBonds` non-empty (`length = 12` or `18` distinct edges) | `[propext, Classical.choice, Quot.sound]` (`heisClassical_so3_invariant`, `lattice_sym_commutes`, `minsr_pushthrough_equiv`: `[propext, Quot.sound]`) |

### `audit_lean_nonvacuity.py` Pillar Mapping Update (for `audit-design-lead`)
Extend `PILLAR_SPECS` in `verify/audit_lean_nonvacuity.py` from Phase 1's 6 Othello/`548 B` pillars to **Architecture v2's 7 Core + 1 Selected Domain (`MHD B1–B9`) Pillars** (updating regex patterns without weakening any hard-fail escape-hatch or non-vacuity rule):
1. `G`: Generic two-generator First/Second Laws, Casimirs, strict equilibrium, & sparse-routing gate (`generic_first_law`, `generic_second_law`, `generic_casimir_conservation`, `generic_equilibrium_iff`, `sparse_routed_generic_laws`).
2. `C1-C2`: Full 8D $\mathrm{Cl}_{3,0}$ algebra, polar/axial grade preservation, & `Spin(3)` norm (`cl30_mul_assoc`, `cl30_rotor_preserves_polar`, `cl30_rotor_preserves_axial`).
3. `C3`: Rodrigues-Cayley kernel equivalence & `RatQ` witness (`cayley_rodrigues_equiv`, `cayley_rodrigues_compact_equiv`).
4. `C4-C6`: Discrete quadratic Lyapunov descent, fixed-point equivalence, & multi-step telescoping (`discrete_cayley_lyapunov_descent`, `discrete_fixed_point_iff`, `multistep_residual_telescoping`).
5. `C7-C9`: Routed Cayley preservation, Cayley–Boris reversibility, & Banach contraction (`routed_cayley_norm_preservation`, `cayley_boris_reversible`, `contraction_iterate_bound`).
6. `S1`: de Groote 8-mult & Principal-Axis $O(C)$ / $S_C$ / $SO(3)$ gauge invariance (`de_groote_8mult_exact`, `principal_axis_gauge_invariance`, `spin_so3_gauge_equivariance_cayley`).
7. `S2-S3`: $n$-dim rational Schur-Hadamard, Shaw algebraic ratio, & Frobenius truncation (`hadamard_det_le_prod_diag`, `hadamard_strict_gap_of_offdiag_ne_zero`, `shaw_det_ratio_gt_one`, `frobenius_truncation_error_sq`).
8. `D-MHD` (**SELECTED**): `Domain.MHD` (`B1–B9` + `B8b`: `advection_energy_conservation`, `lorentz_induction_energy_cancel`, `faraday_multistep_solenoidal`, `cross_helicity_conservation`, `magnetic_helicity_conservation`, `sgs_dissipation_nonpos`, `mhd_cl30_grade_parity_equivariance`, `mhd_reservoir_first_second_law_discrete`, `mhd_les_global_non_blowup`, `mhd_les_forced_energy_budget`, `mhd_reversible_backscatter_helicity_neutral`).

---

## 6. Phase 1 Nuance Resolution & Triple-Kernel Acceptance Checklist

| ID | Issue / Nuance | Resolution in v2 Specification |
| :--- | :--- | :--- |
| `L-1` | `import Lean` in `PolyRing.lean` triggered `WARN_PATTERNS` review | Split into pure-`Init` `PolyRing.lean` (exported) and elaboration-only `PolyRingTactic.lean` (never in exported theorem closures) |
| `L-2` | Single-kernel verification (`lean` C++ only) | Upgraded to **Triple-Kernel**: `lean v4.14.0` + `nanoda` (Rust, via `lean4export`) + `lean4checker` / `lean4lean` |
| `L-3` | Single-vector linear `F(M) = ⟨H, M⟩` Lyapunov & continuous-only proof | Upgraded to exact **discrete-time quadratic/bilinear** $\mathcal{F}(M) = -\frac{1}{2}\langle M, JM\rangle - \langle h_{\text{ext}}, M\rangle$ descent, fixed-point equivalence, multi-step telescoping, Cayley–Boris reversibility, and Banach contraction |
| `L-4` | Un-inhabited `OrderedExpField` typeclass in Phase 1 Thms 4 & 6e/6f | **Eliminated completely** from `FrontierLab.Core` & all `FrontierLab.Domain` slots; every Core theorem is constructively witnessed over `Int`, `RatQ`, `GaussQ`, or `F2` |
| `L-5` | Artificial `548 B` handcuff & Othello-only `D4` specialization | Replaced by general `n`-dim GENERIC, full 8D `Cl30`, sparse-routing gate, $O(C)/B_C/SO(3)$ gauge invariance, $n$-dim rational Hadamard, and Frobenius truncation (Phase 1 `548 B`/`D4` preserved in `archive_phase1/`) |
| `L-6` | Sign & dense-`O(C)` equivariance precision hazards | Pre-verified with 50 randomized exact rational trials: `Ω = γ H + α (M × H)` exact sign for `F = -½⟨M,JM⟩ - ⟨h,M⟩`; `Cl30` bivector sign `(e32, e13, e21)` matches `Cl30Even` exactly; channel `O(C)` vs signed-perm `B_C` vs fiber `SO(3)` cleanly separated |

### Quad-Kernel Handoff Checklist for `triple-lean-lead` & `audit-design-lead`
- [ ] `lake clean && lake build` exits `0`, zero warnings, Core wall time `< 20 s`.
- [ ] Comment-accurate escape-hatch scan reports **0** hard-fail tokens and **0** `opaque`/`partial`/`lcProof`/`lcCast`/`initialize` across all files, and **0** `import Lean` / `partial` outside `PolyRingTactic.lean`.
- [ ] Exhaustive `#print axioms` (`AxiomAudit.lean` + `audit_lean.sh`) passes on **100%** of public AND private theorems + public defs/abbrevs/instances: exclusively subsets of `{propext, Classical.choice, Quot.sound}`.
- [ ] Non-vacuity audit passes with `theorem_fail = 0`, `theorem_warn = 0`, `degenerate_def_fails = 0`, and **every concrete witness theorem in §5 compiles with zero `sorry`**.
- [ ] Unified runner `lean/kernels/run_triple_kernel.sh` exits **`0`** across all **4** independent kernels: (1) `lean` v4.14.0 C++ kernel, (2) `lean4export` NDJSON 3.1.0 + `nanoda_bin` Rust kernel (`permitted_axioms = ["propext", "Classical.choice", "Quot.sound"]`, `unpermitted_axiom_hard_error = true`), (3) `lean4checker --fresh`, and (4) `lean4lean --fresh`.
- [ ] Zero references to `OrderedExpField` anywhere inside `FrontierLab/Core` or `FrontierLab/Domain`.
