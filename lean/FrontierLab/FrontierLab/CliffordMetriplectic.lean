import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic
import FrontierLab.Cl30Def

/-!
# Exact Geometric Algebra & Metriplectic Dynamics (`FrontierLab.CliffordMetriplectic`)

Pure Lean 4 (zero Mathlib, zero `sorry`, zero custom axioms, zero `native_decide`)
formalization of:
* Core $\mathrm{Cl}^+_{3,0} \cong \mathbb{H}$ identities (including Euler's 4-square identity
  `normSq_mul` and positive-definiteness over any `OrderedCommRing R`)
* **Theorem 1a** — Continuous-time exact norm conservation (LayerNorm elimination) for
  conservative gyroscopic precession, Gilbert damping, and the full metriplectic RHS
* **Theorem 1b** — Exact discrete Cayley rotor norm & pure-bivector sphere $S^2$ preservation
  over any `OrderedField R` (with zero square roots), plus a concrete `RatQ` instantiation
* **Theorem 1c** — Exact algebraic Lyapunov free-energy descent and equilibrium
  characterization (`[M, H] = 0`)
-/

namespace FrontierLab.CliffordMetriplectic

open FrontierLab
open FrontierLab.Cl30Even

/-! ### Auxiliary Bilinearity & Triple-Product Lemmas -/

section Helpers

variable {R : Type u} [CommRing R]

private theorem ip_eq (a b : Cl30Even R) :
    ip a b = a.s * b.s + a.x * b.x + a.y * b.y + a.z * b.z := by
  simp only [ip, mul, rev]
  cring

private theorem ip_add_right (a b c : Cl30Even R) :
    ip a (add b c) = ip a b + ip a c := by
  simp only [ip_eq, add]
  cring

private theorem ip_smul_right (c : R) (a b : Cl30Even R) :
    ip a (smul c b) = c * ip a b := by
  simp only [ip_eq, smul]
  cring

private theorem comm_eq (a b : Cl30Even R) :
    comm a b =
      ⟨0,
       (1 + 1) * (a.y * b.z - a.z * b.y),
       (1 + 1) * (a.z * b.x - a.x * b.z),
       (1 + 1) * (a.x * b.y - a.y * b.x)⟩ := by
  apply Cl30Even.ext <;> simp only [comm, sub, mul] <;> cring

private theorem ip_comm_skew (a b c : Cl30Even R) :
    ip a (comm b c) = -(ip (comm b a) c) := by
  simp only [ip_eq, comm_eq]
  cring

private theorem ip_comm_self_right (a b : Cl30Even R) :
    ip b (comm a b) = 0 := by
  simp only [ip_eq, comm_eq]
  cring

private theorem ip_comm_self_left (a b : Cl30Even R) :
    ip a (comm a b) = 0 := by
  simp only [ip_eq, comm_eq]
  cring

end Helpers

/-! ### 1. Core $\mathrm{Cl}^+_{3,0}$ Identities -/

section CoreIdentities

variable {R : Type u} [CommRing R]

/-- Associativity of the geometric product in $\mathrm{Cl}^+_{3,0}$. -/
theorem mul_assoc_cl (a b c : Cl30Even R) :
    mul (mul a b) c = mul a (mul b c) := by
  apply Cl30Even.ext <;> simp only [mul] <;> cring

/-- Clifford reversion is an involution: $\tilde{\tilde{a}} = a$. -/
theorem rev_rev (a : Cl30Even R) : rev (rev a) = a := by
  apply Cl30Even.ext <;> simp only [rev] <;> cring

/-- Clifford reversion is an anti-automorphism: $\widetilde{ab} = \tilde{b}\tilde{a}$. -/
theorem rev_mul (a b : Cl30Even R) :
    rev (mul a b) = mul (rev b) (rev a) := by
  apply Cl30Even.ext <;> simp only [rev, mul] <;> cring

/-- Explicit sum-of-squares formula for `normSq`. -/
theorem normSq_eq (a : Cl30Even R) :
    normSq a = a.s * a.s + a.x * a.x + a.y * a.y + a.z * a.z := by
  simp only [normSq, ip, mul, rev]
  cring

/-- Reversion preserves the squared Clifford norm. -/
theorem normSq_rev (a : Cl30Even R) : normSq (rev a) = normSq a := by
  simp only [normSq, ip, mul, rev]
  cring

/-- Quadratic homogeneity of `normSq` under scalar multiplication. -/
theorem normSq_smul (c : R) (a : Cl30Even R) :
    normSq (smul c a) = (c * c) * normSq a := by
  simp only [normSq, ip, smul, mul, rev]
  cring

/-- **Euler's 4-square identity**: `normSq` is strictly multiplicative under geometric product. -/
theorem normSq_mul (a b : Cl30Even R) :
    normSq (mul a b) = normSq a * normSq b := by
  simp only [normSq, ip, mul, rev]
  cring

/-- Every commutator $[a, b] = ab - ba$ is a pure grade-2 bivector. -/
theorem comm_isPureBivector (a b : Cl30Even R) : IsPureBivector (comm a b) := by
  simp only [IsPureBivector, comm, sub, mul]
  cring

/-- Antisymmetry of the commutator: $[a, b] = -[b, a]$. -/
theorem comm_antisymm (a b : Cl30Even R) : comm a b = neg (comm b a) := by
  apply Cl30Even.ext <;> simp only [comm, sub, neg, mul] <;> cring

end CoreIdentities

section CoreOrdered

variable {R : Type u} [OrderedCommRing R]

/-- Non-negativity of the squared Clifford norm over any `OrderedCommRing R`. -/
theorem normSq_nonneg (a : Cl30Even R) : 0 ≤ normSq a := by
  rw [normSq_eq]
  have hs := OrderedCommRing.sq_nonneg a.s
  have hx := OrderedCommRing.sq_nonneg a.x
  have hy := OrderedCommRing.sq_nonneg a.y
  have hz := OrderedCommRing.sq_nonneg a.z
  exact OrderedCommRing.add_nonneg
    (OrderedCommRing.add_nonneg (OrderedCommRing.add_nonneg hs hx) hy) hz

/-- Positive-definiteness of the squared Clifford norm over any `OrderedCommRing R`. -/
theorem normSq_eq_zero_iff (a : Cl30Even R) :
    normSq a = 0 ↔ a = Cl30Even.zero := by
  constructor
  · intro h
    rw [normSq_eq] at h
    have hs := OrderedCommRing.sq_nonneg a.s
    have hx := OrderedCommRing.sq_nonneg a.x
    have hy := OrderedCommRing.sq_nonneg a.y
    have hz := OrderedCommRing.sq_nonneg a.z
    have hsx := OrderedCommRing.add_nonneg hs hx
    have hsxy := OrderedCommRing.add_nonneg hsx hy
    obtain ⟨hsxy0, hz0⟩ := OrderedCommRing.add_eq_zero_of_nonneg hsxy hz h
    obtain ⟨hsx0, hy0⟩ := OrderedCommRing.add_eq_zero_of_nonneg hsx hy hsxy0
    obtain ⟨hs0, hx0⟩ := OrderedCommRing.add_eq_zero_of_nonneg hs hx hsx0
    apply Cl30Even.ext
    · exact OrderedCommRing.sq_eq_zero_iff.mp hs0
    · exact OrderedCommRing.sq_eq_zero_iff.mp hx0
    · exact OrderedCommRing.sq_eq_zero_iff.mp hy0
    · exact OrderedCommRing.sq_eq_zero_iff.mp hz0
  · intro h
    rw [h, normSq_eq]
    simp only [Cl30Even.zero]
    cring

end CoreOrdered

/-! ### 2. Theorem 1a — Continuous-Time Exact Norm Conservation (LayerNorm Elimination) -/

section Theorem1a

variable {R : Type u} [CommRing R]

/-- Gyroscopic precession $[B, M]$ is strictly orthogonal to $M$ (requires only `IsPureBivector B`). -/
theorem norm_conservation_gyro {B M : Cl30Even R} (hB : IsPureBivector B) :
    ip M (comm B M) = 0 := by
  have _ := hB
  exact ip_comm_self_right B M

/-- Gilbert damping $[M, [M, H]]$ is strictly orthogonal to any pure bivector $M$. -/
theorem norm_conservation_gilbert {M H : Cl30Even R} (hM : IsPureBivector M) :
    ip M (comm M (comm M H)) = 0 := by
  have _ := hM
  exact ip_comm_self_left M (comm M H)

/-- Full metriplectic RHS $\gamma [B, M] + \alpha [M, [M, H]]$. -/
def metriplectic_rhs (γ α : R) (B H M : Cl30Even R) : Cl30Even R :=
  add (smul γ (comm B M)) (smul α (comm M (comm M H)))

/-- Exact continuous-time norm conservation for the combined metriplectic dynamics
    identically for all coupling parameters `γ α : R`. -/
theorem norm_conservation_metriplectic (γ α : R) {B H M : Cl30Even R}
    (hB : IsPureBivector B) (hM : IsPureBivector M) :
    ip M (metriplectic_rhs γ α B H M) = 0 := by
  unfold metriplectic_rhs
  rw [ip_add_right, ip_smul_right, ip_smul_right,
      norm_conservation_gyro hB, norm_conservation_gilbert hM]
  cring

/-- The metriplectic vector field is always tangent to the pure-bivector subspace. -/
theorem metriplectic_rhs_isPureBivector (γ α : R) (B H M : Cl30Even R) :
    IsPureBivector (metriplectic_rhs γ α B H M) := by
  show γ * (comm B M).s + α * (comm M (comm M H)).s = 0
  have h1 : (comm B M).s = 0 := comm_isPureBivector B M
  have h2 : (comm M (comm M H)).s = 0 := comm_isPureBivector M (comm M H)
  rw [h1, h2, CommRing.mul_zero, CommRing.mul_zero, CommRing.zero_add]

end Theorem1a

/-! ### 3. Theorem 1b — Exact Discrete Cayley Rotor Norm & Sphere Preservation -/

section Theorem1b

variable {R : Type u} [OrderedField R]

/-- Unnormalized Cayley rotor generator $g = 1 + h B$. -/
def cayley_gen (h : R) (B : Cl30Even R) : Cl30Even R :=
  add one (smul h B)

/-- Exact denominator formula $\|1 + h B\|^2 = 1 + h^2 \|B\|^2$ for any pure bivector $B$. -/
theorem cayley_denom_eq (h : R) {B : Cl30Even R} (hB : IsPureBivector B) :
    normSq (cayley_gen h B) = 1 + (h * h) * normSq B := by
  simp only [IsPureBivector] at hB
  simp only [cayley_gen, normSq, ip, add, one, smul, mul, rev, hB]
  cring

/-- Strict positivity of the Cayley denominator (never divides by zero). -/
theorem cayley_denom_pos (h : R) {B : Cl30Even R} (hB : IsPureBivector B) :
    0 < normSq (cayley_gen h B) := by
  rw [cayley_denom_eq h hB]
  have hnn : 0 ≤ (h * h) * normSq B :=
    OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg h) (normSq_nonneg B)
  exact OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one hnn

/-- Exact square-root-free discrete Cayley rotor sandwich update
    $M \mapsto \|1 + h B\|^{-2} (1 + h B) M \widetilde{(1 + h B)}$. -/
def cayley_step (h : R) (B M : Cl30Even R) : Cl30Even R :=
  smul (OrderedField.inv (normSq (cayley_gen h B)))
    (mul (mul (cayley_gen h B) M) (rev (cayley_gen h B)))

/-- Exact discrete norm preservation $\|M'\|^2 = \|M\|^2$ for all `h : R`, pure bivector `B`,
    and arbitrary even multivector `M`. -/
theorem cayley_rotor_norm_preservation (h : R) {B : Cl30Even R} (M : Cl30Even R)
    (hB : IsPureBivector B) :
    normSq (cayley_step h B M) = normSq M := by
  let g := cayley_gen h B
  let d := normSq g
  have hd_ne : d ≠ 0 := OrderedCommRing.ne_of_gt (cayley_denom_pos h hB)
  have hinv : OrderedField.inv d * d = 1 := OrderedField.inv_mul_cancel hd_ne
  unfold cayley_step
  change normSq (smul (OrderedField.inv d) (mul (mul g M) (rev g))) = normSq M
  rw [normSq_smul, normSq_mul, normSq_mul, normSq_rev]
  calc (OrderedField.inv d * OrderedField.inv d) * ((d * normSq M) * d)
      = ((OrderedField.inv d * d) * (OrderedField.inv d * d)) * normSq M := by cring
    _ = (1 * 1) * normSq M := by rw [hinv]
    _ = normSq M := by cring

/-- The exact Cayley rotor sandwich maps pure bivectors to pure bivectors (preserving $S^2$). -/
theorem cayley_step_isPureBivector (h : R) {B M : Cl30Even R}
    (hB : IsPureBivector B) (hM : IsPureBivector M) :
    IsPureBivector (cayley_step h B M) := by
  simp only [IsPureBivector] at hB hM ⊢
  simp only [cayley_step, cayley_gen, smul, add, one, mul, rev, hB, hM]
  cring

end Theorem1b

/-- Concrete instantiation of Theorem 1b over the constructively inhabited field `RatQ`. -/
theorem cayley_rotor_norm_preservation_ratQ (h : RatQ) {B : Cl30Even RatQ} (M : Cl30Even RatQ)
    (hB : IsPureBivector B) :
    normSq (cayley_step h B M) = normSq M :=
  cayley_rotor_norm_preservation h M hB

/-! ### 4. Theorem 1c — Exact Algebraic Lyapunov Free-Energy Descent -/

section Theorem1c

variable {R : Type u} [CommRing R]

/-- Gyroscopic precession performs strictly zero work on $\mathcal{F}(M) = \langle H, M \rangle$. -/
theorem ip_gyro_work_zero {H M : Cl30Even R} (hH : IsPureBivector H) :
    ip H (comm H M) = 0 := by
  have _ := hH
  exact ip_comm_self_left H M

/-- Exact Gilbert dissipation identity:
    $\langle H, [M, [M, H]] \rangle = -\|[M, H]\|^2$. -/
theorem ip_gilbert_work_eq {H M : Cl30Even R}
    (hH : IsPureBivector H) (hM : IsPureBivector M) :
    ip H (comm M (comm M H)) = -(normSq (comm M H)) := by
  have _ := hH
  have _ := hM
  exact ip_comm_skew H M (comm M H)

/-- Exact rate of change of the Lyapunov functional $\mathcal{F}(M) = \langle H, M \rangle$
    along the metriplectic flow (with $B = H$):
    $\dot{\mathcal{F}} = -\alpha \|[M, H]\|^2$. -/
theorem lyapunov_free_energy_rate (γ α : R) {H M : Cl30Even R}
    (hH : IsPureBivector H) (hM : IsPureBivector M) :
    ip H (metriplectic_rhs γ α H H M) = -(α * normSq (comm M H)) := by
  unfold metriplectic_rhs
  rw [ip_add_right, ip_smul_right, ip_smul_right,
      ip_gyro_work_zero hH, ip_gilbert_work_eq hH hM]
  cring

end Theorem1c

section Theorem1cOrdered

variable {R : Type u} [OrderedCommRing R]

/-- Non-positive Lyapunov free-energy rate whenever $\alpha \ge 0$. -/
theorem lyapunov_free_energy_descent (γ : R) {α : R} {H M : Cl30Even R}
    (hα : 0 ≤ α) (hH : IsPureBivector H) (hM : IsPureBivector M) :
    ip H (metriplectic_rhs γ α H H M) ≤ 0 := by
  rw [lyapunov_free_energy_rate γ α hH hM]
  exact OrderedCommRing.neg_nonpos_of_nonneg
    (OrderedCommRing.mul_nonneg hα (normSq_nonneg (comm M H)))

/-- Exact equilibrium characterization: for $\alpha > 0$, free-energy dissipation vanishes
    if and only if $[M, H] = 0$ ($M$ is aligned/anti-aligned with $H$). -/
theorem lyapunov_equilibrium_iff (γ : R) {α : R} {H M : Cl30Even R}
    (hα : 0 < α) (hH : IsPureBivector H) (hM : IsPureBivector M) :
    ip H (metriplectic_rhs γ α H H M) = 0 ↔ comm M H = Cl30Even.zero := by
  rw [lyapunov_free_energy_rate γ α hH hM]
  constructor
  · intro h
    have hprod : α * normSq (comm M H) = 0 := by
      have hneg := congrArg Neg.neg h
      rw [CommRing.neg_neg, CommRing.neg_zero] at hneg
      exact hneg
    have hns : normSq (comm M H) = 0 := by
      by_cases h0 : normSq (comm M H) = 0
      · exact h0
      · exfalso
        have hpos : 0 < normSq (comm M H) :=
          OrderedCommRing.lt_of_le_of_ne (normSq_nonneg (comm M H)) (fun heq => h0 heq.symm)
        exact OrderedCommRing.ne_of_gt (OrderedCommRing.mul_pos hα hpos) hprod
    exact (normSq_eq_zero_iff (comm M H)).mp hns
  · intro h
    rw [h, (normSq_eq_zero_iff Cl30Even.zero).mpr rfl, CommRing.mul_zero, CommRing.neg_zero]

end Theorem1cOrdered

end FrontierLab.CliffordMetriplectic
