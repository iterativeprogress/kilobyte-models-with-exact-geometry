import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic
import FrontierLab.Cl30Def
import FrontierLab.CliffordMetriplectic

/-!
# Metriplectic Clifford Architecture v2 Core Theorems (`FrontierLab.MetriplecticV2`)

Pure Lean 4 (`leanprover/lean4:v4.14.0`, zero Mathlib, zero external dependencies,
zero custom axioms, zero placeholder tactics) formalizing the five core theorem suites
of Metriplectic Clifford Architecture v2:

* **Theorem V2.1** — Exact GENERIC / Metriplectic bracket degeneracy and the First & Second
  Laws of Thermodynamics (abstract finite-dimensional/algebraic operator formulation,
  3D Landau–Lifshitz–Gilbert realization, and 4D coupled non-diagonal realization).
* **Theorem V2.2** — Multi-step discrete Cayley-rotor exact $S^2$ / norm conservation
  for all depths `K : Nat`, arbitrary effective-field schedules `H : Nat → Vec3 F`, and
  arbitrary damping schedules `α : Nat → F` (zero algebraic drift, zero square roots).
* **Theorem V2.3** — Exact equilibrium fixed-point characterization (`cross m h = 0` implies
  `cayleyStep m h α = m` for every `α`), exact multi-step Lyapunov energy descent telescope
  (constant linear field and symmetric quadratic coupling `F(m) = -⟨h, m⟩ - ½⟨m, J m⟩`),
  and explicit geometric chord-distance contraction `‖m_K - h‖² ≤ ρ^K ‖m_0 - h‖²` with `ρ < 1`.
* **Theorem V2.4** — Full `Cl⁺(3,0)` spinor group `Spin(3) ≅ SU(2)` structure, sandwich
  homomorphism & isometry, double cover `sand (-q) v = sand q v`, rational Cayley spinor
  lift `cayleySpinor ω = (1 + ω)(1 - ω)⁻¹` of exact unit norm, implicit midpoint equation,
  and exact algebraic coincidence with the vector Cayley rotor update.
* **Theorem V2.5** — Concrete non-vacuous witnesses over `Int` and `RatQ` covering every
  custom structure and polymorphic theorem family.
-/

namespace FrontierLab.MetriplecticV2

open FrontierLab
open FrontierLab.Cl30Even
open FrontierLab.CliffordMetriplectic

/-! ### 0. Auxiliary Ring, Power, Finite-Sum, and `Vec3` / `Vec4` Foundations -/

section Helpers

variable {R : Type u}

/-- Natural-number power in any `CommRing R`. -/
def powR [CommRing R] (a : R) : Nat → R
  | 0     => 1
  | n + 1 => powR a n * a

theorem powR_zero [CommRing R] (a : R) : powR a 0 = 1 := rfl
theorem powR_succ [CommRing R] (a : R) (n : Nat) : powR a (n + 1) = powR a n * a := rfl

theorem powR_nonneg [OrderedCommRing R] {a : R} (ha : 0 ≤ a) (n : Nat) : 0 ≤ powR a n := by
  induction n with
  | zero => exact OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_one
  | succ k ih => exact OrderedCommRing.mul_nonneg ih ha

theorem geometric_bound_of_step [OrderedCommRing R] {e : Nat → R} {ρ : R}
    (hρ : 0 ≤ ρ) (hstep : ∀ k : Nat, e (k + 1) ≤ ρ * e k) (K : Nat) :
    e K ≤ powR ρ K * e 0 := by
  induction K with
  | zero =>
    rw [powR_zero, CommRing.one_mul]
    exact OrderedCommRing.le_refl (e 0)
  | succ k ih =>
    have h1 : e (k + 1) ≤ ρ * e k := hstep k
    have h2 : ρ * e k ≤ ρ * (powR ρ k * e 0) :=
      OrderedCommRing.mul_le_mul_of_nonneg_left ih hρ
    have h3 : ρ * (powR ρ k * e 0) = powR ρ (k + 1) * e 0 := by
      rw [powR_succ]
      cring
    rw [h3] at h2
    exact OrderedCommRing.le_trans h1 h2

/-- Finite sum `∑_{k=0}^{n-1} f k` in any `CommRing R`. -/
def finSum [CommRing R] : Nat → (Nat → R) → R
  | 0,     _ => 0
  | n + 1, f => finSum n f + f n

theorem finSum_zero [CommRing R] (f : Nat → R) : finSum 0 f = 0 := rfl
theorem finSum_succ [CommRing R] (n : Nat) (f : Nat → R) :
    finSum (n + 1) f = finSum n f + f n := rfl

theorem finSum_nonneg [OrderedCommRing R] {n : Nat} {f : Nat → R}
    (hf : ∀ k : Nat, k < n → 0 ≤ f k) : 0 ≤ finSum n f := by
  induction n with
  | zero => exact OrderedCommRing.le_refl 0
  | succ m ih =>
    rw [finSum_succ]
    apply OrderedCommRing.add_nonneg
    · exact ih (fun k hk => hf k (Nat.lt_trans hk (Nat.lt_succ_self m)))
    · exact hf m (Nat.lt_succ_self m)

theorem finSum_telescope [CommRing R] (g : Nat → R) (K : Nat) :
    finSum K (fun k => g k - g (k + 1)) = g 0 - g K := by
  induction K with
  | zero =>
    rw [finSum_zero, CommRing.sub_self]
  | succ m ih =>
    rw [finSum_succ, ih]
    cring

theorem finSum_congr [CommRing R] {n : Nat} {f g : Nat → R}
    (h : ∀ k : Nat, k < n → f k = g k) : finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    rw [finSum_succ, finSum_succ,
        ih (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self m))),
        h m (Nat.lt_succ_self m)]

/-- In any `OrderedCommRing R`, `a = -a` forces `a = 0` (no 2-torsion). -/
theorem eq_zero_of_eq_neg [OrderedCommRing R] {a : R} (h : a = -a) : a = 0 := by
  rcases OrderedCommRing.le_total 0 a with hge | hle
  · have hneg : -a ≤ 0 := OrderedCommRing.neg_nonpos_of_nonneg hge
    rw [← h] at hneg
    exact OrderedCommRing.le_antisymm hneg hge
  · have hpos : 0 ≤ -a := OrderedCommRing.neg_nonneg_of_nonpos hle
    rw [← h] at hpos
    exact OrderedCommRing.le_antisymm hle hpos

theorem two_mul_eq_zero_iff [OrderedCommRing R] {a : R} :
    CommRing.two R * a = 0 ↔ a = 0 := by
  constructor
  · intro h
    have hpos : (0 : R) < CommRing.two R := OrderedCommRing.zero_lt_two
    by_cases ha : a = 0
    · exact ha
    · exfalso
      rcases OrderedCommRing.le_total 0 a with hge | hle
      · have hapos : 0 < a := OrderedCommRing.lt_of_le_of_ne hge (fun heq => ha heq.symm)
        exact OrderedCommRing.ne_of_gt (OrderedCommRing.mul_pos hpos hapos) h
      · have haneg : a < 0 := OrderedCommRing.lt_of_le_of_ne hle ha
        have hnapos : 0 < -a := OrderedCommRing.sub_pos.mpr haneg |> fun hp => by
          have hs : (0 : R) - a = -a := by cring
          rwa [hs] at hp
        have hmul : 0 < CommRing.two R * (-a) := OrderedCommRing.mul_pos hpos hnapos
        rw [CommRing.mul_neg, h, CommRing.neg_zero] at hmul
        exact OrderedCommRing.ne_of_lt hmul rfl
  · intro h
    rw [h, CommRing.mul_zero]

theorem one_le_one_add_of_nonneg [OrderedCommRing R] {a : R} (ha : 0 ≤ a) :
    (1 : R) ≤ 1 + a := by
  have h := OrderedCommRing.add_le_add_left ha (1 : R)
  rwa [CommRing.add_zero] at h

theorem zero_lt_one_add_of_nonneg [OrderedCommRing R] {a : R} (ha : 0 ≤ a) :
    (0 : R) < 1 + a :=
  OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one ha

theorem inv_two_mul_two [OrderedField R] :
    OrderedField.inv (CommRing.two R) * CommRing.two R = 1 :=
  OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two)

theorem inv_two_pos [OrderedField R] : (0 : R) < OrderedField.inv (CommRing.two R) :=
  OrderedField.inv_pos OrderedCommRing.zero_lt_two

end Helpers

/-- 3-component vector over `R`, canonically identified with pure grade-2 bivectors in `Cl⁺(3,0)`. -/
@[ext]
structure Vec3 (R : Type u) where
  x : R
  y : R
  z : R

namespace Vec3

section Ring

variable {R : Type u} [CommRing R]

def zero : Vec3 R := ⟨0, 0, 0⟩
def add (u v : Vec3 R) : Vec3 R := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩
def sub (u v : Vec3 R) : Vec3 R := ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩
def neg (u : Vec3 R) : Vec3 R := ⟨-u.x, -u.y, -u.z⟩
def smul (c : R) (u : Vec3 R) : Vec3 R := ⟨c * u.x, c * u.y, c * u.z⟩
def dot (u v : Vec3 R) : R := u.x * v.x + u.y * v.y + u.z * v.z
def normSq (u : Vec3 R) : R := dot u u
def cross (u v : Vec3 R) : Vec3 R :=
  ⟨u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x⟩

/-- Embed `Vec3 R` as a pure grade-2 bivector in `Cl⁺(3,0)(R)`. -/
def toBiv (u : Vec3 R) : Cl30Even R := ⟨0, u.x, u.y, u.z⟩

/-- Extract the pure grade-2 bivector components of `Cl⁺(3,0)(R)`. -/
def ofBiv (q : Cl30Even R) : Vec3 R := ⟨q.x, q.y, q.z⟩

theorem toBiv_isPureBivector (u : Vec3 R) : IsPureBivector (toBiv u) := rfl
theorem ofBiv_toBiv (u : Vec3 R) : ofBiv (toBiv u) = u := rfl
theorem toBiv_ofBiv {q : Cl30Even R} (hq : IsPureBivector q) : toBiv (ofBiv q) = q := by
  apply Cl30Even.ext
  · exact hq.symm
  · rfl
  · rfl
  · rfl

theorem ip_toBiv (u v : Vec3 R) : ip (toBiv u) (toBiv v) = dot u v := by
  simp only [ip, mul, rev, toBiv, dot]
  cring

theorem normSq_toBiv (u : Vec3 R) : Cl30Even.normSq (toBiv u) = normSq u := by
  simp only [Cl30Even.normSq, normSq, ip_toBiv]

theorem dot_comm (u v : Vec3 R) : dot u v = dot v u := by
  simp only [dot]; cring

theorem dot_zero_right (u : Vec3 R) : dot u zero = 0 := by
  simp only [dot, zero]; cring

theorem dot_neg_left (u v : Vec3 R) : dot (neg u) v = -(dot u v) := by
  simp only [dot, neg]; cring

theorem dot_neg_right (u v : Vec3 R) : dot u (neg v) = -(dot u v) := by
  simp only [dot, neg]; cring

theorem dot_add_left (u v w : Vec3 R) : dot (add u v) w = dot u w + dot v w := by
  simp only [dot, add]; cring

theorem dot_add_right (u v w : Vec3 R) : dot u (add v w) = dot u v + dot u w := by
  simp only [dot, add]; cring

theorem dot_sub_right (u v w : Vec3 R) : dot u (sub v w) = dot u v - dot u w := by
  simp only [dot, sub]; cring

theorem dot_smul_left (c : R) (u v : Vec3 R) : dot (smul c u) v = c * dot u v := by
  simp only [dot, smul]; cring

theorem dot_smul_right (c : R) (u v : Vec3 R) : dot u (smul c v) = c * dot u v := by
  simp only [dot, smul]; cring

theorem cross_antisymm (u v : Vec3 R) : cross u v = neg (cross v u) := by
  apply Vec3.ext <;> simp only [cross, neg] <;> cring

theorem cross_self (u : Vec3 R) : cross u u = zero := by
  apply Vec3.ext <;> simp only [cross, zero] <;> cring

theorem cross_zero_right (u : Vec3 R) : cross u zero = zero := by
  apply Vec3.ext <;> simp only [cross, zero] <;> cring

theorem cross_add_right (u v w : Vec3 R) :
    cross u (add v w) = add (cross u v) (cross u w) := by
  apply Vec3.ext <;> simp only [cross, add] <;> cring

theorem cross_smul_right (c : R) (u v : Vec3 R) :
    cross u (smul c v) = smul c (cross u v) := by
  apply Vec3.ext <;> simp only [cross, smul] <;> cring

theorem dot_cross_left (u v : Vec3 R) : dot u (cross u v) = 0 := by
  simp only [dot, cross]; cring

theorem dot_cross_right (u v : Vec3 R) : dot v (cross u v) = 0 := by
  simp only [dot, cross]; cring

theorem dot_cross_skew (u v w : Vec3 R) : dot u (cross v w) = -(dot (cross v u) w) := by
  simp only [dot, cross]; cring

/-- BAC–CAB vector triple product identity over any `CommRing R`. -/
theorem cross_triple (u v w : Vec3 R) :
    cross u (cross v w) = sub (smul (dot u w) v) (smul (dot u v) w) := by
  apply Vec3.ext <;> simp only [cross, sub, smul, dot] <;> cring

/-- Lagrange's identity: `‖u × v‖² = ‖u‖² ‖v‖² - ⟨u, v⟩²`. -/
theorem lagrange_identity (u v : Vec3 R) :
    normSq (cross u v) = normSq u * normSq v - dot u v * dot u v := by
  simp only [normSq, dot, cross]; cring

theorem normSq_sub (u v : Vec3 R) :
    normSq (sub u v) = normSq u - CommRing.two R * dot u v + normSq v := by
  simp only [normSq, dot, sub, CommRing.two]; cring

theorem normSq_eq_zero_of_eq (u : Vec3 R) (h : u = zero) : normSq u = 0 := by
  rw [h]; simp only [normSq, dot, zero]; cring

theorem chord_eq_of_unit {u v : Vec3 R} (hu : normSq u = 1) (hv : normSq v = 1) :
    normSq (sub u v) = CommRing.two R * (1 - dot u v) := by
  rw [normSq_sub, hu, hv]
  simp only [CommRing.two]; cring

theorem cross_normSq_of_unit {u v : Vec3 R} (hu : normSq u = 1) (hv : normSq v = 1) :
    normSq (cross u v) = (1 - dot u v) * (1 + dot u v) := by
  rw [lagrange_identity, hu, hv]
  cring

end Ring

section Ordered

variable {R : Type u} [OrderedCommRing R]

theorem normSq_nonneg (u : Vec3 R) : 0 ≤ normSq u := by
  unfold normSq dot
  exact OrderedCommRing.add_nonneg
    (OrderedCommRing.add_nonneg (OrderedCommRing.sq_nonneg u.x) (OrderedCommRing.sq_nonneg u.y))
    (OrderedCommRing.sq_nonneg u.z)

theorem normSq_eq_zero_iff (u : Vec3 R) : normSq u = 0 ↔ u = zero := by
  constructor
  · intro h
    unfold normSq dot at h
    have hx := OrderedCommRing.sq_nonneg u.x
    have hy := OrderedCommRing.sq_nonneg u.y
    have hz := OrderedCommRing.sq_nonneg u.z
    have hxy := OrderedCommRing.add_nonneg hx hy
    obtain ⟨hxy0, hz0⟩ := OrderedCommRing.add_eq_zero_of_nonneg hxy hz h
    obtain ⟨hx0, hy0⟩ := OrderedCommRing.add_eq_zero_of_nonneg hx hy hxy0
    apply Vec3.ext
    · exact OrderedCommRing.sq_eq_zero_iff.mp hx0
    · exact OrderedCommRing.sq_eq_zero_iff.mp hy0
    · exact OrderedCommRing.sq_eq_zero_iff.mp hz0
  · exact normSq_eq_zero_of_eq u

/-- Algebraic Cauchy–Schwarz inequality proved directly from Lagrange's identity. -/
theorem cauchy_schwarz_sq (u v : Vec3 R) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  rw [← OrderedCommRing.sub_nonneg, ← lagrange_identity]
  exact normSq_nonneg (cross u v)

/-- For unit vectors `‖u‖² = ‖v‖² = 1`, we have `⟨u, v⟩ ≤ 1`. -/
theorem dot_le_one_of_unit {u v : Vec3 R} (hu : normSq u = 1) (hv : normSq v = 1) :
    dot u v ≤ 1 := by
  have h : 0 ≤ normSq (sub u v) := normSq_nonneg (sub u v)
  rw [chord_eq_of_unit hu hv] at h
  by_cases hle : dot u v ≤ 1
  · exact hle
  · exfalso
    have hlt : 1 < dot u v := by
      rcases OrderedCommRing.le_total (dot u v) 1 with h1 | h1
      · exact absurd h1 hle
      · exact OrderedCommRing.lt_of_le_of_ne h1 (fun heq => hle (heq ▸ OrderedCommRing.le_refl 1))
    have hneg : 0 < dot u v - 1 := OrderedCommRing.sub_pos.mpr hlt
    have hprod : 0 < CommRing.two R * (dot u v - 1) :=
      OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two hneg
    have hrew : CommRing.two R * (dot u v - 1) = -(CommRing.two R * (1 - dot u v)) := by
      simp only [CommRing.two]; cring
    rw [hrew] at hprod
    have hnp : -(CommRing.two R * (1 - dot u v)) ≤ 0 := OrderedCommRing.neg_nonpos_of_nonneg h
    exact OrderedCommRing.not_le_of_lt hprod hnp

/-- For unit vectors `‖u‖² = ‖v‖² = 1`, we have `-1 ≤ ⟨u, v⟩`. -/
theorem neg_one_le_dot_of_unit {u v : Vec3 R} (hu : normSq u = 1) (hv : normSq v = 1) :
    (-1 : R) ≤ dot u v := by
  have hneg_u : normSq (neg u) = 1 := by
    simp only [normSq, dot, neg] at hu ⊢
    rw [← hu]; cring
  have h : dot (neg u) v ≤ 1 := dot_le_one_of_unit hneg_u hv
  rw [dot_neg_left] at h
  have h1 := OrderedCommRing.neg_le_neg h
  rwa [CommRing.neg_neg] at h1

end Ordered

end Vec3

/-- 4-component vector over `R` for explicit 4D coupled GENERIC system witnesses. -/
@[ext]
structure Vec4 (R : Type u) where
  a : R
  b : R
  c : R
  d : R

namespace Vec4

variable {R : Type u} [CommRing R]

def zero : Vec4 R := ⟨0, 0, 0, 0⟩
def add (u v : Vec4 R) : Vec4 R := ⟨u.a + v.a, u.b + v.b, u.c + v.c, u.d + v.d⟩
def neg (u : Vec4 R) : Vec4 R := ⟨-u.a, -u.b, -u.c, -u.d⟩
def dot (u v : Vec4 R) : R := u.a * v.a + u.b * v.b + u.c * v.c + u.d * v.d

theorem dot_comm (u v : Vec4 R) : dot u v = dot v u := by
  simp only [dot]; cring

theorem dot_add_left (u v w : Vec4 R) : dot (add u v) w = dot u w + dot v w := by
  simp only [dot, add]; cring

theorem dot_add_right (u v w : Vec4 R) : dot u (add v w) = dot u v + dot u w := by
  simp only [dot, add]; cring

theorem dot_neg_left (u v : Vec4 R) : dot (neg u) v = -(dot u v) := by
  simp only [dot, neg]; cring

theorem dot_zero_right (u : Vec4 R) : dot u zero = 0 := by
  simp only [dot, zero]; cring

end Vec4

/-! ### 1. Theorem V2.1 — Exact GENERIC / Metriplectic Bracket Degeneracy & Laws of Thermodynamics -/

/-- Abstract finite-dimensional / algebraic GENERIC (General Equation for
    Non-Equilibrium Reversible–Irreversible Coupling) system `(L, M, ∇E, ∇S)` over `R`. -/
structure GenericSystem (R : Type u) (V : Type v) [CommRing R] where
  zero : V
  add : V → V → V
  neg : V → V
  ip : V → V → R
  ip_symm : ∀ u v : V, ip u v = ip v u
  ip_add_left : ∀ u v w : V, ip (add u v) w = ip u w + ip v w
  ip_add_right : ∀ u v w : V, ip u (add v w) = ip u v + ip u w
  ip_neg_left : ∀ u v : V, ip (neg u) v = -(ip u v)
  ip_zero_right : ∀ u : V, ip u zero = 0
  /-- Skew-symmetric Poisson operator `L`. -/
  L : V → V
  L_skew : ∀ u v : V, ip u (L v) = -(ip (L u) v)
  /-- Symmetric dissipative metric operator `M`. -/
  M : V → V
  M_symm : ∀ u v : V, ip u (M v) = ip (M u) v
  /-- Energy gradient `∇E`. -/
  gradE : V
  /-- Entropy gradient `∇S`. -/
  gradS : V
  /-- First GENERIC degeneracy condition: `L(∇S) = 0`. -/
  degen_L_gradS : L gradS = zero
  /-- Second GENERIC degeneracy condition: `M(∇E) = 0`. -/
  degen_M_gradE : M gradE = zero

namespace GenericSystem

section Ring

variable {R : Type u} {V : Type v} [CommRing R] (sys : GenericSystem R V)

/-- Full metriplectic / GENERIC vector field `ż = L(∇E) + M(∇S)`. -/
def zDot : V := sys.add (sys.L sys.gradE) (sys.M sys.gradS)

/-- `⟨∇E, L(∇S)⟩ = 0` from degeneracy `L(∇S) = 0`. -/
theorem rev_entropy_E_zero : sys.ip sys.gradE (sys.L sys.gradS) = 0 := by
  rw [sys.degen_L_gradS, sys.ip_zero_right]

/-- `⟨∇S, L(∇E)⟩ = 0` from skew-symmetry of `L` and degeneracy `L(∇S) = 0`. -/
theorem rev_entropy_S_zero : sys.ip sys.gradS (sys.L sys.gradE) = 0 := by
  rw [sys.L_skew, sys.degen_L_gradS, sys.ip_symm, sys.ip_zero_right, CommRing.neg_zero]

/-- `⟨∇E, M(∇S)⟩ = 0` from symmetry of `M` and degeneracy `M(∇E) = 0`. -/
theorem irrev_energy_zero : sys.ip sys.gradE (sys.M sys.gradS) = 0 := by
  rw [sys.M_symm, sys.degen_M_gradE, sys.ip_symm, sys.ip_zero_right]

/-- Over any `CommRing R`, `2 * ⟨u, L u⟩ = 0` by skew-symmetry of `L`. -/
theorem two_mul_ip_L_self_zero (u : V) :
    CommRing.two R * sys.ip u (sys.L u) = 0 := by
  have h : sys.ip u (sys.L u) = -(sys.ip u (sys.L u)) := by
    calc sys.ip u (sys.L u)
        = -(sys.ip (sys.L u) u) := sys.L_skew u u
      _ = -(sys.ip u (sys.L u)) := by rw [sys.ip_symm]
  simp only [CommRing.two]
  rw [CommRing.right_distrib, CommRing.one_mul]
  calc sys.ip u (sys.L u) + sys.ip u (sys.L u)
      = sys.ip u (sys.L u) + -(sys.ip u (sys.L u)) := by rw [← h]
    _ = 0 := CommRing.add_right_neg _

/-- Exact entropy production rate `⟨∇S, ż⟩ = ⟨∇S, M(∇S)⟩`. -/
theorem entropy_rate_eq :
    sys.ip sys.gradS sys.zDot = sys.ip sys.gradS (sys.M sys.gradS) := by
  unfold zDot
  rw [sys.ip_add_right, sys.rev_entropy_S_zero, CommRing.zero_add]

end Ring

section Ordered

variable {R : Type u} {V : Type v} [OrderedCommRing R] (sys : GenericSystem R V)

/-- **Theorem V2.1(a)** — Reversible energy conservation: `⟨u, L u⟩ = 0` for all `u`. -/
theorem ip_L_self_zero (u : V) : sys.ip u (sys.L u) = 0 :=
  two_mul_eq_zero_iff.mp (sys.two_mul_ip_L_self_zero u)

/-- **Theorem V2.1(a)** — Reversible energy conservation along `∇E`: `⟨∇E, L(∇E)⟩ = 0`. -/
theorem rev_energy_zero : sys.ip sys.gradE (sys.L sys.gradE) = 0 :=
  sys.ip_L_self_zero sys.gradE

/-- **Theorem V2.1(b) (First Law of Thermodynamics)** — Exact energy conservation
    `⟨∇E, ż⟩ = 0` for the full metriplectic flow `ż = L(∇E) + M(∇S)`. -/
theorem first_law : sys.ip sys.gradE sys.zDot = 0 := by
  unfold zDot
  rw [sys.ip_add_right, sys.rev_energy_zero, sys.irrev_energy_zero, CommRing.zero_add]

/-- **Theorem V2.1(c) (Second Law of Thermodynamics)** — Non-negative entropy production
    `⟨∇S, ż⟩ = ⟨∇S, M(∇S)⟩ ≥ 0` whenever `M` is positive semidefinite. -/
theorem second_law (hpsd : ∀ u : V, 0 ≤ sys.ip u (sys.M u)) :
    0 ≤ sys.ip sys.gradS sys.zDot := by
  rw [sys.entropy_rate_eq]
  exact hpsd sys.gradS

/-- **Theorem V2.1(c) (Strict Second Law, PD Case)** — Strict entropy production `⟨∇S, ż⟩ > 0`
    when `M` is strictly positive definite and `∇S ≠ 0`. -/
theorem second_law_strict
    (hpd : ∀ u : V, u ≠ sys.zero → 0 < sys.ip u (sys.M u))
    (hS : sys.gradS ≠ sys.zero) :
    0 < sys.ip sys.gradS sys.zDot := by
  rw [sys.entropy_rate_eq]
  exact hpd sys.gradS hS

/-- **Theorem V2.1(c) (Strict Second Law, Degenerate-Kernel Case)** — Strict entropy
    production `⟨∇S, ż⟩ > 0` when `M` is strictly positive on non-kernel vectors
    (compatible with non-trivial `∇E ≠ 0` satisfying `M(∇E) = 0`!) and `M(∇S) ≠ 0`. -/
theorem second_law_strict_on_range
    (hpd : ∀ u : V, sys.M u ≠ sys.zero → 0 < sys.ip u (sys.M u))
    (hMS : sys.M sys.gradS ≠ sys.zero) :
    0 < sys.ip sys.gradS sys.zDot := by
  rw [sys.entropy_rate_eq]
  exact hpd sys.gradS hMS

end Ordered

end GenericSystem

/-- **3D Landau–Lifshitz–Gilbert / Metriplectic GENERIC Realization** on `Vec3 R`:
    `∇E = m` (Casimir `½‖m‖²`), `∇S = h` (negative free energy `⟨h, m⟩`),
    `L u = γ (h × u)` (gyroscopic precession), and `M u = -α (m × (m × u))` (Gilbert metric). -/
def genericLLG {R : Type u} [CommRing R] (γ α : R) (m h : Vec3 R) :
    GenericSystem R (Vec3 R) where
  zero := Vec3.zero
  add := Vec3.add
  neg := Vec3.neg
  ip := Vec3.dot
  ip_symm := Vec3.dot_comm
  ip_add_left := Vec3.dot_add_left
  ip_add_right := Vec3.dot_add_right
  ip_neg_left := Vec3.dot_neg_left
  ip_zero_right := Vec3.dot_zero_right
  L := fun u => Vec3.smul γ (Vec3.cross h u)
  L_skew := fun u v => by
    simp only [Vec3.dot_smul_right, Vec3.dot_smul_left]
    rw [Vec3.dot_cross_skew]; cring
  M := fun u => Vec3.smul α (Vec3.neg (Vec3.cross m (Vec3.cross m u)))
  M_symm := fun u v => by
    simp only [Vec3.dot, Vec3.smul, Vec3.neg, Vec3.cross]; cring
  gradE := m
  gradS := h
  degen_L_gradS := by
    dsimp only
    rw [Vec3.cross_self]; apply Vec3.ext <;> simp only [Vec3.smul, Vec3.zero] <;> cring
  degen_M_gradE := by
    dsimp only
    rw [Vec3.cross_self, Vec3.cross_zero_right]
    apply Vec3.ext <;> simp only [Vec3.smul, Vec3.neg, Vec3.zero] <;> cring

/-- Quadratic form of the Gilbert metric operator: `⟨u, M u⟩ = α ‖m × u‖²`. -/
theorem genericLLG_M_quad {R : Type u} [CommRing R] (γ α : R) (m h u : Vec3 R) :
    (genericLLG γ α m h).ip u ((genericLLG γ α m h).M u) =
      α * Vec3.normSq (Vec3.cross m u) := by
  show Vec3.dot u (Vec3.smul α (Vec3.neg (Vec3.cross m (Vec3.cross m u)))) =
       α * Vec3.normSq (Vec3.cross m u)
  simp only [Vec3.dot, Vec3.smul, Vec3.neg, Vec3.cross, Vec3.normSq]; cring

/-- The Gilbert metric operator is PSD for every `α ≥ 0`. -/
theorem genericLLG_M_psd {R : Type u} [OrderedCommRing R] {γ α : R}
    (hα : 0 ≤ α) (m h : Vec3 R) :
    ∀ u : Vec3 R, 0 ≤ (genericLLG γ α m h).ip u ((genericLLG γ α m h).M u) := by
  intro u
  rw [genericLLG_M_quad]
  exact OrderedCommRing.mul_nonneg hα (Vec3.normSq_nonneg (Vec3.cross m u))

/-- Exact First Law for 3D LLG / Metriplectic dynamics: `⟨m, ż⟩ = 0` for all `γ, α, m, h`. -/
theorem genericLLG_first_law {R : Type u} [OrderedCommRing R] (γ α : R) (m h : Vec3 R) :
    (genericLLG γ α m h).ip (genericLLG γ α m h).gradE (genericLLG γ α m h).zDot = 0 :=
  (genericLLG γ α m h).first_law

/-- Exact Second Law for 3D LLG / Metriplectic dynamics: `⟨h, ż⟩ = α ‖m × h‖² ≥ 0`. -/
theorem genericLLG_second_law {R : Type u} [OrderedCommRing R] {γ α : R}
    (hα : 0 ≤ α) (m h : Vec3 R) :
    0 ≤ (genericLLG γ α m h).ip (genericLLG γ α m h).gradS (genericLLG γ α m h).zDot :=
  (genericLLG γ α m h).second_law (genericLLG_M_psd hα m h)

/-- Strict Second Law for 3D LLG when `α > 0` and torque `m × h ≠ 0`. -/
theorem genericLLG_second_law_strict {R : Type u} [OrderedCommRing R] {γ α : R}
    (hα : 0 < α) {m h : Vec3 R} (htorque : Vec3.cross m h ≠ Vec3.zero) :
    0 < (genericLLG γ α m h).ip (genericLLG γ α m h).gradS (genericLLG γ α m h).zDot := by
  rw [(genericLLG γ α m h).entropy_rate_eq, genericLLG_M_quad]
  have hns_pos : 0 < Vec3.normSq (Vec3.cross m h) :=
    OrderedCommRing.lt_of_le_of_ne (Vec3.normSq_nonneg (Vec3.cross m h))
      (fun heq => htorque ((Vec3.normSq_eq_zero_iff (Vec3.cross m h)).mp heq.symm))
  exact OrderedCommRing.mul_pos hα hns_pos

/-- **4D Coupled Non-Diagonal GENERIC System** over any `CommRing R` with
    `∇E = (1, 1, 1, 1)`, `∇S = (0, 1, -1, 0)`, skew-symmetric `L(a,b,c,d) = (-d, 0, 0, a)`,
    and symmetric coupled PSD `M(a,b,c,d) = (0, b - c, c - b, 0)`. -/
def genericCoupled4D {R : Type u} [CommRing R] : GenericSystem R (Vec4 R) where
  zero := Vec4.zero
  add := Vec4.add
  neg := Vec4.neg
  ip := Vec4.dot
  ip_symm := Vec4.dot_comm
  ip_add_left := Vec4.dot_add_left
  ip_add_right := Vec4.dot_add_right
  ip_neg_left := Vec4.dot_neg_left
  ip_zero_right := Vec4.dot_zero_right
  L := fun u => ⟨-u.d, 0, 0, u.a⟩
  L_skew := fun u v => by simp only [Vec4.dot]; cring
  M := fun u => ⟨0, u.b - u.c, u.c - u.b, 0⟩
  M_symm := fun u v => by simp only [Vec4.dot]; cring
  gradE := ⟨1, 1, 1, 1⟩
  gradS := ⟨0, 1, -1, 0⟩
  degen_L_gradS := by apply Vec4.ext <;> simp only [Vec4.zero] <;> cring
  degen_M_gradE := by apply Vec4.ext <;> simp only [Vec4.zero] <;> cring

theorem genericCoupled4D_M_psd {R : Type u} [OrderedCommRing R] :
    ∀ u : Vec4 R, 0 ≤ genericCoupled4D.ip u (genericCoupled4D.M u) := by
  intro u
  have heq : genericCoupled4D.ip u (genericCoupled4D.M u) = (u.b - u.c) * (u.b - u.c) := by
    simp only [genericCoupled4D, Vec4.dot]; cring
  rw [heq]
  exact OrderedCommRing.sq_nonneg (u.b - u.c)

theorem genericCoupled4D_first_law {R : Type u} [OrderedCommRing R] :
    (genericCoupled4D (R := R)).ip genericCoupled4D.gradE genericCoupled4D.zDot = 0 :=
  genericCoupled4D.first_law

theorem genericCoupled4D_second_law_eq {R : Type u} [CommRing R] :
    (genericCoupled4D (R := R)).ip genericCoupled4D.gradS genericCoupled4D.zDot =
      CommRing.two R * CommRing.two R := by
  rw [genericCoupled4D.entropy_rate_eq]
  simp only [genericCoupled4D, Vec4.dot, CommRing.two]; cring

theorem genericCoupled4D_second_law_pos {R : Type u} [OrderedCommRing R] :
    0 < (genericCoupled4D (R := R)).ip genericCoupled4D.gradS genericCoupled4D.zDot := by
  rw [genericCoupled4D_second_law_eq]
  exact OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two OrderedCommRing.zero_lt_two

/-! ### 2. Theorem V2.2 — Multi-Step Discrete Cayley-Rotor Exact `S²` / Norm Conservation -/

section CayleyMultiStep

variable {F : Type u} [OrderedField F]

/-- Rational Cayley denominator `1 + ‖ω‖²`. -/
def cayleyVecDenom (ω : Vec3 F) : F := 1 + Vec3.normSq ω

/-- Unnormalized rational Cayley-Rodrigues numerator
    `(1 - ‖ω‖²) m + 2 (ω × m) + 2 ⟨ω, m⟩ ω`. -/
def cayleyVecNum (m ω : Vec3 F) : Vec3 F :=
  Vec3.add
    (Vec3.add (Vec3.smul (1 - Vec3.normSq ω) m)
              (Vec3.smul (CommRing.two F) (Vec3.cross ω m)))
    (Vec3.smul (CommRing.two F * Vec3.dot ω m) ω)

/-- Exact square-root-free vector Cayley rotor update for arbitrary generator `ω : Vec3 F`. -/
def cayleyVecFromOmega (m ω : Vec3 F) : Vec3 F :=
  Vec3.smul (OrderedField.inv (cayleyVecDenom ω)) (cayleyVecNum m ω)

/-- Metriplectic Cayley generator `ω = γ h + α (m × h)`. -/
def cayleyOmega (γ α : F) (m h : Vec3 F) : Vec3 F :=
  Vec3.add (Vec3.smul γ h) (Vec3.smul α (Vec3.cross m h))

/-- Generalized discrete Cayley rotor step with gyroscopic weight `γ` and damping `α`. -/
def cayleyStepGamma (γ α : F) (m h : Vec3 F) : Vec3 F :=
  cayleyVecFromOmega m (cayleyOmega γ α m h)

/-- Canonical discrete Cayley rotor step with `ω = h + α (m × h)` (`γ = 1`). -/
def cayleyStep (m h : Vec3 F) (α : F) : Vec3 F :=
  cayleyStepGamma 1 α m h

/-- Exact positivity of the rational Cayley denominator `1 + ‖ω‖² > 0`. -/
theorem cayleyVecDenom_pos (ω : Vec3 F) : 0 < cayleyVecDenom ω :=
  zero_lt_one_add_of_nonneg (Vec3.normSq_nonneg ω)

theorem cayleyVecDenom_ne_zero (ω : Vec3 F) : cayleyVecDenom ω ≠ 0 :=
  OrderedCommRing.ne_of_gt (cayleyVecDenom_pos ω)

/-- Numerator norm identity: `‖cayleyVecNum m ω‖² = (1 + ‖ω‖²)² ‖m‖²`. -/
theorem normSq_cayleyVecNum (m ω : Vec3 F) :
    Vec3.normSq (cayleyVecNum m ω) =
      (cayleyVecDenom ω * cayleyVecDenom ω) * Vec3.normSq m := by
  simp only [cayleyVecNum, cayleyVecDenom, Vec3.normSq, Vec3.dot, Vec3.add,
             Vec3.smul, Vec3.cross, CommRing.two]
  cring

/-- Exact single-step norm conservation for any generator `ω : Vec3 F`. -/
theorem cayleyVecFromOmega_normSq (m ω : Vec3 F) :
    Vec3.normSq (cayleyVecFromOmega m ω) = Vec3.normSq m := by
  let d := cayleyVecDenom ω
  have hinv : OrderedField.inv d * d = 1 := OrderedField.inv_mul_cancel (cayleyVecDenom_ne_zero ω)
  unfold cayleyVecFromOmega
  have hsc : ∀ (c : F) (u : Vec3 F), Vec3.normSq (Vec3.smul c u) = (c * c) * Vec3.normSq u := by
    intro c u; simp only [Vec3.normSq, Vec3.dot, Vec3.smul]; cring
  rw [hsc, normSq_cayleyVecNum]
  change (OrderedField.inv d * OrderedField.inv d) * ((d * d) * Vec3.normSq m) = Vec3.normSq m
  calc (OrderedField.inv d * OrderedField.inv d) * ((d * d) * Vec3.normSq m)
      = ((OrderedField.inv d * d) * (OrderedField.inv d * d)) * Vec3.normSq m := by cring
    _ = (1 * 1) * Vec3.normSq m := by rw [hinv]
    _ = Vec3.normSq m := by cring

/-- Exact single-step norm conservation for `cayleyStepGamma`. -/
theorem cayleyStepGamma_normSq (γ α : F) (m h : Vec3 F) :
    Vec3.normSq (cayleyStepGamma γ α m h) = Vec3.normSq m :=
  cayleyVecFromOmega_normSq m (cayleyOmega γ α m h)

/-- Exact single-step norm conservation for `cayleyStep`. -/
theorem cayleyStep_normSq (m h : Vec3 F) (α : F) :
    Vec3.normSq (cayleyStep m h α) = Vec3.normSq m :=
  cayleyStepGamma_normSq 1 α m h

/-- **Implicit Midpoint Equation** — `m' = cayleyVecFromOmega m ω` is the exact solution
    to `(I - [ω]×) m' = (I + [ω]×) m`, i.e., `m' - ω × m' = m + ω × m`. -/
theorem cayleyVecFromOmega_implicit_midpoint (m ω : Vec3 F) :
    Vec3.sub (cayleyVecFromOmega m ω) (Vec3.cross ω (cayleyVecFromOmega m ω)) =
      Vec3.add m (Vec3.cross ω m) := by
  let d := cayleyVecDenom ω
  have hinv : OrderedField.inv d * d = 1 := OrderedField.inv_mul_cancel (cayleyVecDenom_ne_zero ω)
  have hnum : Vec3.sub (cayleyVecNum m ω) (Vec3.cross ω (cayleyVecNum m ω)) =
      Vec3.smul (cayleyVecDenom ω) (Vec3.add m (Vec3.cross ω m)) := by
    apply Vec3.ext <;>
      simp only [cayleyVecNum, cayleyVecDenom, Vec3.sub, Vec3.add, Vec3.smul,
                 Vec3.cross, Vec3.dot, Vec3.normSq, CommRing.two] <;> cring
  unfold cayleyVecFromOmega
  rw [Vec3.cross_smul_right]
  have hsub : ∀ (c : F) (u v : Vec3 F),
      Vec3.sub (Vec3.smul c u) (Vec3.smul c v) = Vec3.smul c (Vec3.sub u v) := by
    intro c u v; apply Vec3.ext <;> simp only [Vec3.sub, Vec3.smul] <;> cring
  rw [hsub, hnum]
  apply Vec3.ext <;> simp only [Vec3.smul] <;>
    rw [← CommRing.mul_assoc, hinv, CommRing.one_mul]

/-- Multi-step iterated Cayley-rotor trajectory with arbitrary effective-field schedule
    `H : Nat → Vec3 F` and arbitrary damping schedule `α : Nat → F`. -/
def traj (m₀ : Vec3 F) (H : Nat → Vec3 F) (α : Nat → F) : Nat → Vec3 F
  | 0     => m₀
  | k + 1 => cayleyStep (traj m₀ H α k) (H k) (α k)

/-- **Theorem V2.2 (Multi-Step Exact `S²` / Norm Conservation)** — For ANY initial state `m₀`,
    ANY effective-field schedule `H : Nat → Vec3 F`, ANY damping schedule `α : Nat → F`,
    and ANY depth `K : Nat`, the iterated trajectory preserves `normSq` with ZERO drift. -/
theorem traj_normSq_eq (m₀ : Vec3 F) (H : Nat → Vec3 F) (α : Nat → F) (K : Nat) :
    Vec3.normSq (traj m₀ H α K) = Vec3.normSq m₀ := by
  induction K with
  | zero => rfl
  | succ k ih =>
    change Vec3.normSq (cayleyStep (traj m₀ H α k) (H k) (α k)) = Vec3.normSq m₀
    rw [cayleyStep_normSq, ih]

/-- **Theorem V2.2 (Unit-Sphere `S²` Corollary)** — Unit norm is preserved for all `K : Nat`. -/
theorem traj_stays_on_S2 {m₀ : Vec3 F} (hm₀ : Vec3.normSq m₀ = 1)
    (H : Nat → Vec3 F) (α : Nat → F) (K : Nat) :
    Vec3.normSq (traj m₀ H α K) = 1 := by
  rw [traj_normSq_eq, hm₀]

/-- Pure-bivector embedding of `traj` lies on the exact same `Cl⁺(3,0)` unit sphere for all `K`. -/
theorem traj_toBiv_normSq_eq (m₀ : Vec3 F) (H : Nat → Vec3 F) (α : Nat → F) (K : Nat) :
    Cl30Even.normSq (Vec3.toBiv (traj m₀ H α K)) = Cl30Even.normSq (Vec3.toBiv m₀) := by
  rw [Vec3.normSq_toBiv, Vec3.normSq_toBiv, traj_normSq_eq]

/-- Multi-step trajectory for general gyroscopic weight `γ : Nat → F`. -/
def trajGamma (m₀ : Vec3 F) (H : Nat → Vec3 F) (γ α : Nat → F) : Nat → Vec3 F
  | 0     => m₀
  | k + 1 => cayleyStepGamma (γ k) (α k) (trajGamma m₀ H γ α k) (H k)

theorem trajGamma_normSq_eq (m₀ : Vec3 F) (H : Nat → Vec3 F) (γ α : Nat → F) (K : Nat) :
    Vec3.normSq (trajGamma m₀ H γ α K) = Vec3.normSq m₀ := by
  induction K with
  | zero => rfl
  | succ k ih =>
    change Vec3.normSq (cayleyStepGamma (γ k) (α k) (trajGamma m₀ H γ α k) (H k)) =
           Vec3.normSq m₀
    rw [cayleyStepGamma_normSq, ih]

/-! ### 3. Theorem V2.3 — Equilibrium Fixed Points, Lyapunov Telescope & Contraction -/

/-- **Theorem V2.3(a) (Generator Parallelism)** — If `cross m h = 0`, then for every `γ, α`,
    the Cayley generator `ω = γ h + α (m × h)` satisfies `cross m ω = 0`. -/
theorem cross_omega_zero_of_cross_zero (γ α : F) {m h : Vec3 F}
    (htorque : Vec3.cross m h = Vec3.zero) :
    Vec3.cross m (cayleyOmega γ α m h) = Vec3.zero := by
  unfold cayleyOmega
  rw [htorque, Vec3.cross_add_right, Vec3.cross_smul_right, Vec3.cross_smul_right,
      htorque, Vec3.cross_zero_right]
  apply Vec3.ext <;> simp only [Vec3.add, Vec3.smul, Vec3.zero] <;> cring

/-- Whenever `cross m ω = 0`, the rational Cayley step fixes `m` identically. -/
theorem cayleyVecFromOmega_fixed_of_cross_zero {m ω : Vec3 F}
    (hcross : Vec3.cross m ω = Vec3.zero) :
    cayleyVecFromOmega m ω = m := by
  have hωm : Vec3.cross ω m = Vec3.zero := by
    rw [Vec3.cross_antisymm, hcross]
    apply Vec3.ext <;> simp only [Vec3.neg, Vec3.zero] <;> cring
  have htriple : Vec3.cross ω (Vec3.cross ω m) = Vec3.zero := by
    rw [hωm, Vec3.cross_zero_right]
  have hbac : Vec3.smul (Vec3.dot ω m) ω = Vec3.smul (Vec3.normSq ω) m := by
    rw [Vec3.cross_triple] at htriple
    apply Vec3.ext
    · have := congrArg Vec3.x htriple; simp only [Vec3.sub, Vec3.smul, Vec3.zero, Vec3.normSq] at this ⊢
      exact CommRing.sub_eq_zero.mp this
    · have := congrArg Vec3.y htriple; simp only [Vec3.sub, Vec3.smul, Vec3.zero, Vec3.normSq] at this ⊢
      exact CommRing.sub_eq_zero.mp this
    · have := congrArg Vec3.z htriple; simp only [Vec3.sub, Vec3.smul, Vec3.zero, Vec3.normSq] at this ⊢
      exact CommRing.sub_eq_zero.mp this
  have hnum : cayleyVecNum m ω = Vec3.smul (cayleyVecDenom ω) m := by
    unfold cayleyVecNum cayleyVecDenom
    rw [hωm]
    have hsm : Vec3.smul (CommRing.two F * Vec3.dot ω m) ω =
               Vec3.smul (CommRing.two F) (Vec3.smul (Vec3.dot ω m) ω) := by
      apply Vec3.ext <;> simp only [Vec3.smul] <;> cring
    rw [hsm, hbac]
    apply Vec3.ext <;> simp only [Vec3.add, Vec3.smul, Vec3.zero, CommRing.two] <;> cring
  unfold cayleyVecFromOmega
  rw [hnum]
  have hinv : OrderedField.inv (cayleyVecDenom ω) * cayleyVecDenom ω = 1 :=
    OrderedField.inv_mul_cancel (cayleyVecDenom_ne_zero ω)
  apply Vec3.ext <;> simp only [Vec3.smul] <;>
    rw [← CommRing.mul_assoc, hinv, CommRing.one_mul]

/-- **Theorem V2.3(a) (Exact Fixed Point)** — Vanishing torque `cross m h = 0` implies
    `cayleyStepGamma γ α m h = m` for ALL `γ, α : F`. -/
theorem cayleyStepGamma_fixed_of_cross_zero (γ α : F) {m h : Vec3 F}
    (htorque : Vec3.cross m h = Vec3.zero) :
    cayleyStepGamma γ α m h = m :=
  cayleyVecFromOmega_fixed_of_cross_zero (cross_omega_zero_of_cross_zero γ α htorque)

/-- **Theorem V2.3(a) (Exact Fixed Point, Canonical `γ = 1`)** — If `cross m h = 0`, then
    `cayleyStep m h α = m` for EVERY damping parameter `α : F`. -/
theorem cayleyStep_fixed_of_cross_zero {m h : Vec3 F}
    (htorque : Vec3.cross m h = Vec3.zero) (α : F) :
    cayleyStep m h α = m :=
  cayleyStepGamma_fixed_of_cross_zero 1 α htorque

/-- Converse equilibrium characterization: if `α ≠ 0` and `α * ⟨m, h⟩ ≠ 1` and
    `cayleyStepGamma γ α m h = m`, then the torque `cross m h` MUST vanish! -/
theorem cross_zero_of_cayleyStepGamma_fixed {γ α : F} {m h : Vec3 F}
    (hα : α ≠ 0) (hcfl : (1 : F) - α * Vec3.dot m h ≠ 0)
    (hfix : cayleyStepGamma γ α m h = m) :
    Vec3.cross m h = Vec3.zero := by
  have hd_pos : 0 < cayleyVecDenom (cayleyOmega γ α m h) :=
    cayleyVecDenom_pos (cayleyOmega γ α m h)
  have hgain_zero : Vec3.dot h (Vec3.sub (cayleyStepGamma γ α m h) m) = 0 := by
    rw [hfix]; simp only [Vec3.dot, Vec3.sub]; cring
  have hgain_eq :
      cayleyVecDenom (cayleyOmega γ α m h) *
        Vec3.dot h (Vec3.sub (cayleyStepGamma γ α m h) m) =
      CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * Vec3.dot m h) := by
    let ω := cayleyOmega γ α m h
    let d := cayleyVecDenom ω
    have hinv : d * OrderedField.inv d = 1 :=
      OrderedField.mul_inv_cancel (cayleyVecDenom_ne_zero ω)
    have hscale : Vec3.dot h (Vec3.sub (cayleyVecFromOmega m ω) m) =
        OrderedField.inv d * (Vec3.dot h (cayleyVecNum m ω) - d * Vec3.dot h m) := by
      unfold cayleyVecFromOmega
      rw [Vec3.dot_sub_right, Vec3.dot_smul_right]
      calc OrderedField.inv d * Vec3.dot h (cayleyVecNum m ω) - Vec3.dot h m
          = OrderedField.inv d * Vec3.dot h (cayleyVecNum m ω) -
              (d * OrderedField.inv d) * Vec3.dot h m := by rw [hinv, CommRing.one_mul]
        _ = OrderedField.inv d * (Vec3.dot h (cayleyVecNum m ω) - d * Vec3.dot h m) := by cring
    change d * Vec3.dot h (Vec3.sub (cayleyVecFromOmega m ω) m) = _
    rw [hscale, ← CommRing.mul_assoc, hinv, CommRing.one_mul]
    simp only [d, ω, cayleyVecDenom, cayleyVecNum, cayleyOmega, Vec3.dot, Vec3.add,
               Vec3.smul, Vec3.cross, Vec3.normSq, CommRing.two]
    cring
  rw [hgain_zero, CommRing.mul_zero] at hgain_eq
  have hprod0 : CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * Vec3.dot m h) = 0 :=
    hgain_eq.symm
  have hzero_mul : ∀ {x y : F}, x * y = 0 → x = 0 ∨ y = 0 := by
    intro x y hxy
    by_cases hx : x = 0
    · exact Or.inl hx
    · right
      have := congrArg (OrderedField.inv x * ·) hxy
      dsimp only at this
      rw [← CommRing.mul_assoc, OrderedField.inv_mul_cancel hx, CommRing.one_mul,
          CommRing.mul_zero] at this
      exact this
  rcases hzero_mul hprod0 with h1 | h2
  · rcases hzero_mul h1 with h3 | hns0
    · rcases hzero_mul h3 with h20 | hα0
      · exact absurd h20 (OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two)
      · exact absurd hα0 hα
    · exact (Vec3.normSq_eq_zero_iff (Vec3.cross m h)).mp hns0
  · exact absurd h2 hcfl

/-- Linear free energy `F(m) = -⟨h, m⟩`. -/
def energy (h m : Vec3 F) : F := -(Vec3.dot h m)

/-- Exact single-step dissipation term
    `diss(γ, α, m, h) = (2 α ‖m × h‖² (1 - α ⟨m, h⟩)) / (1 + ‖γ h + α (m × h)‖²)`. -/
def stepDissGamma (γ α : F) (m h : Vec3 F) : F :=
  OrderedField.div
    (CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * Vec3.dot m h))
    (cayleyVecDenom (cayleyOmega γ α m h))

/-- Canonical (`γ = 1`) single-step dissipation term. -/
def stepDiss (m h : Vec3 F) (α : F) : F := stepDissGamma 1 α m h

/-- **Exact Single-Step Energy Drop Identity**:
    `F(m) - F(m') = 2 α ‖m × h‖² (1 - α ⟨m, h⟩) / (1 + ‖γ h + α (m × h)‖²)`
    holding identically for ALL `γ, α : F` and ALL `m, h : Vec3 F` (with zero unit-norm assumption). -/
theorem energy_drop_eq_stepDissGamma (γ α : F) (m h : Vec3 F) :
    energy h m - energy h (cayleyStepGamma γ α m h) = stepDissGamma γ α m h := by
  let ω := cayleyOmega γ α m h
  let d := cayleyVecDenom ω
  have hinv : d * OrderedField.inv d = 1 :=
    OrderedField.mul_inv_cancel (cayleyVecDenom_ne_zero ω)
  have hnum : Vec3.dot h (cayleyVecNum m ω) - d * Vec3.dot h m =
      CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * Vec3.dot m h) := by
    simp only [d, ω, cayleyVecDenom, cayleyVecNum, cayleyOmega, Vec3.dot, Vec3.add,
               Vec3.smul, Vec3.cross, Vec3.normSq, CommRing.two]
    cring
  unfold energy stepDissGamma cayleyStepGamma cayleyVecFromOmega OrderedField.div
  rw [Vec3.dot_smul_right]
  change -(Vec3.dot h m) - -(OrderedField.inv d * Vec3.dot h (cayleyVecNum m ω)) =
         (CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * Vec3.dot m h)) *
           OrderedField.inv d
  rw [← hnum]
  calc -(Vec3.dot h m) - -(OrderedField.inv d * Vec3.dot h (cayleyVecNum m ω))
      = OrderedField.inv d * Vec3.dot h (cayleyVecNum m ω) -
          (d * OrderedField.inv d) * Vec3.dot h m := by rw [hinv, CommRing.one_mul]; cring
    _ = (Vec3.dot h (cayleyVecNum m ω) - d * Vec3.dot h m) * OrderedField.inv d := by cring

/-- Exact conservative invariance of pure gyroscopic Cayley steps (`α = 0`). -/
theorem energy_conserved_gyro (γ : F) (m h : Vec3 F) :
    energy h (cayleyStepGamma γ 0 m h) = energy h m := by
  have hd := energy_drop_eq_stepDissGamma γ 0 m h
  have h0 : stepDissGamma γ 0 m h = 0 := by
    unfold stepDissGamma OrderedField.div; cring
  rw [h0] at hd
  exact (CommRing.sub_eq_zero.mp hd).symm

/-- Non-negativity of `stepDissGamma` under `α ≥ 0` and the exact Cayley CFL condition
    `α ⟨m, h⟩ ≤ 1`. -/
theorem stepDissGamma_nonneg {γ α : F} {m h : Vec3 F}
    (hα : 0 ≤ α) (hcfl : α * Vec3.dot m h ≤ 1) :
    0 ≤ stepDissGamma γ α m h := by
  unfold stepDissGamma OrderedField.div
  have h2α : 0 ≤ CommRing.two F * α :=
    OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two) hα
  have hnum : 0 ≤ CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * Vec3.dot m h) :=
    OrderedCommRing.mul_nonneg
      (OrderedCommRing.mul_nonneg h2α (Vec3.normSq_nonneg (Vec3.cross m h)))
      (OrderedCommRing.sub_nonneg.mpr hcfl)
  exact OrderedCommRing.mul_nonneg hnum
    (OrderedCommRing.le_of_lt (OrderedField.inv_pos (cayleyVecDenom_pos (cayleyOmega γ α m h))))

/-- **Theorem V2.3(b) (Exact Multi-Step Lyapunov Dissipation Telescope)** —
    For constant field `h` and arbitrary schedule `α : Nat → F`,
    `F(m_0) - F(m_K) = ∑_{k=0}^{K-1} diss_k` holds identically. -/
theorem traj_energy_telescope (m₀ h : Vec3 F) (α : Nat → F) (K : Nat) :
    energy h (traj m₀ (fun _ => h) α 0) - energy h (traj m₀ (fun _ => h) α K) =
      finSum K (fun k => stepDiss (traj m₀ (fun _ => h) α k) h (α k)) := by
  rw [← finSum_telescope (fun k => energy h (traj m₀ (fun _ => h) α k)) K]
  apply finSum_congr
  intro k _
  exact energy_drop_eq_stepDissGamma 1 (α k) (traj m₀ (fun _ => h) α k) h

/-- **Theorem V2.3(b) (Multi-Step Lyapunov Energy Descent, State-Independent CFL Bound)** —
    Under `0 ≤ α k` and `α_k² ‖m₀‖² ‖h‖² ≤ 1` for all `k < K` (automatically implied by
    `0 ≤ α k ≤ 1` when `‖m₀‖² = ‖h‖² = 1`), `F(m_K) ≤ F(m_0)` AND every `diss_k ≥ 0`. -/
theorem traj_energy_descent_of_cfl (m₀ h : Vec3 F) (α : Nat → F) (K : Nat)
    (hα : ∀ k : Nat, k < K → 0 ≤ α k)
    (hcfl : ∀ k : Nat, k < K → (α k * α k) * (Vec3.normSq m₀ * Vec3.normSq h) ≤ 1) :
    energy h (traj m₀ (fun _ => h) α K) ≤ energy h m₀ := by
  have hdiss_nn : ∀ k : Nat, k < K →
      0 ≤ stepDiss (traj m₀ (fun _ => h) α k) h (α k) := by
    intro k hk
    apply stepDissGamma_nonneg (hα k hk)
    let mk := traj m₀ (fun _ => h) α k
    have hns : Vec3.normSq mk = Vec3.normSq m₀ := traj_normSq_eq m₀ (fun _ => h) α k
    have hcs : Vec3.dot mk h * Vec3.dot mk h ≤ Vec3.normSq m₀ * Vec3.normSq h := by
      rw [← hns]; exact Vec3.cauchy_schwarz_sq mk h
    have hsq_le : (α k * Vec3.dot mk h) * (α k * Vec3.dot mk h) ≤ 1 := by
      have heq : (α k * Vec3.dot mk h) * (α k * Vec3.dot mk h) =
                 (α k * α k) * (Vec3.dot mk h * Vec3.dot mk h) := by cring
      rw [heq]
      exact OrderedCommRing.le_trans
        (OrderedCommRing.mul_le_mul_of_nonneg_left hcs (OrderedCommRing.sq_nonneg (α k)))
        (hcfl k hk)
    by_cases hle : α k * Vec3.dot mk h ≤ 1
    · exact hle
    · exfalso
      have hgt : 1 < α k * Vec3.dot mk h := by
        rcases OrderedCommRing.le_total (α k * Vec3.dot mk h) 1 with h1 | h1
        · exact absurd h1 hle
        · exact OrderedCommRing.lt_of_le_of_ne h1
            (fun heq => hle (heq ▸ OrderedCommRing.le_refl 1))
      have hsq_gt : 1 < (α k * Vec3.dot mk h) * (α k * Vec3.dot mk h) := by
        have h1 : 1 * (α k * Vec3.dot mk h) <
                  (α k * Vec3.dot mk h) * (α k * Vec3.dot mk h) :=
          OrderedCommRing.mul_lt_mul_of_pos_right hgt
            (OrderedCommRing.lt_trans OrderedCommRing.zero_lt_one hgt)
        rw [CommRing.one_mul] at h1
        exact OrderedCommRing.lt_trans hgt h1
      exact OrderedCommRing.not_le_of_lt hsq_gt hsq_le
  have hsum_nn : 0 ≤ energy h m₀ - energy h (traj m₀ (fun _ => h) α K) := by
    have ht := traj_energy_telescope m₀ h α K
    change energy h m₀ - energy h (traj m₀ (fun _ => h) α K) = _ at ht
    rw [ht]
    exact finSum_nonneg hdiss_nn
  exact OrderedCommRing.sub_nonneg.mp hsum_nn

/-- Unit-sphere corollary: for `‖m₀‖² = ‖h‖² = 1` and `0 ≤ α k ≤ 1`,
    every step decreases free energy monotonically and `F(m_K) ≤ F(m_0)`. -/
theorem traj_energy_step_mono_unit {m₀ h : Vec3 F} {α : Nat → F}
    (hm₀ : Vec3.normSq m₀ = 1) (hh : Vec3.normSq h = 1)
    (hα0 : ∀ k : Nat, 0 ≤ α k) (hα1 : ∀ k : Nat, α k ≤ 1) (k : Nat) :
    energy h (traj m₀ (fun _ => h) α (k + 1)) ≤ energy h (traj m₀ (fun _ => h) α k) := by
  have hd := energy_drop_eq_stepDissGamma 1 (α k) (traj m₀ (fun _ => h) α k) h
  have hdot_le : Vec3.dot (traj m₀ (fun _ => h) α k) h ≤ 1 :=
    Vec3.dot_le_one_of_unit (traj_stays_on_S2 hm₀ (fun _ => h) α k) hh
  have hcfl : α k * Vec3.dot (traj m₀ (fun _ => h) α k) h ≤ 1 := by
    have h1 := OrderedCommRing.mul_le_mul_of_nonneg_left hdot_le (hα0 k)
    rw [CommRing.mul_one] at h1
    exact OrderedCommRing.le_trans h1 (hα1 k)
  have hnn : 0 ≤ stepDiss (traj m₀ (fun _ => h) α k) h (α k) :=
    stepDissGamma_nonneg (hα0 k) hcfl
  have hd' : energy h (traj m₀ (fun _ => h) α k) -
             energy h (traj m₀ (fun _ => h) α (k + 1)) =
             stepDiss (traj m₀ (fun _ => h) α k) h (α k) := hd
  rw [← hd'] at hnn
  exact OrderedCommRing.sub_nonneg.mp hnn

/-- Unit-sphere multi-step Lyapunov descent `∀ K, F(m_K) ≤ F(m_0)`. -/
theorem traj_energy_descent_unit {m₀ h : Vec3 F} {α : Nat → F}
    (hm₀ : Vec3.normSq m₀ = 1) (hh : Vec3.normSq h = 1)
    (hα0 : ∀ k : Nat, 0 ≤ α k) (hα1 : ∀ k : Nat, α k ≤ 1) (K : Nat) :
    energy h (traj m₀ (fun _ => h) α K) ≤ energy h m₀ := by
  induction K with
  | zero => exact OrderedCommRing.le_refl _
  | succ k ih =>
    exact OrderedCommRing.le_trans (traj_energy_step_mono_unit hm₀ hh hα0 hα1 k) ih

/-- Explicit rational contraction factor for constant damping `α` and initial alignment `c₀`:
    `ρ(γ, α, c₀) = 1 - 2 α (1 + c₀) (1 - α) / (1 + γ² + α²)`. -/
def contractionRate (γ α c₀ : F) : F :=
  1 - OrderedField.div
    (CommRing.two F * α * (1 + c₀) * (1 - α))
    (1 + γ * γ + α * α)

/-- Strict upper bound `ρ(γ, α, c₀) < 1` whenever `0 < α < 1` and `c₀ > -1`. -/
theorem contractionRate_lt_one {γ α c₀ : F}
    (hα0 : 0 < α) (hα1 : α < 1) (hc₀ : (-1 : F) < c₀) :
    contractionRate γ α c₀ < 1 := by
  unfold contractionRate OrderedField.div
  have h1c : 0 < 1 + c₀ := by
    have h := OrderedCommRing.sub_pos.mpr hc₀
    have heq : c₀ - (-1 : F) = 1 + c₀ := by cring
    rwa [heq] at h
  have h1α : 0 < 1 - α := OrderedCommRing.sub_pos.mpr hα1
  have hnum : 0 < CommRing.two F * α * (1 + c₀) * (1 - α) :=
    OrderedCommRing.mul_pos
      (OrderedCommRing.mul_pos (OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two hα0) h1c) h1α
  have hden : 0 < 1 + γ * γ + α * α :=
    OrderedCommRing.add_pos_of_pos_of_nonneg
      (OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
        (OrderedCommRing.sq_nonneg γ))
      (OrderedCommRing.sq_nonneg α)
  have hfrac : 0 < (CommRing.two F * α * (1 + c₀) * (1 - α)) *
                   OrderedField.inv (1 + γ * γ + α * α) :=
    OrderedCommRing.mul_pos hnum (OrderedField.inv_pos hden)
  have hsub := OrderedCommRing.sub_pos.mpr hfrac
  rw [← OrderedCommRing.sub_pos]
  have heq : 1 - (1 - (CommRing.two F * α * (1 + c₀) * (1 - α)) *
      OrderedField.inv (1 + γ * γ + α * α)) =
      (CommRing.two F * α * (1 + c₀) * (1 - α)) *
        OrderedField.inv (1 + γ * γ + α * α) := by cring
  rw [heq]
  exact hfrac

/-- Exact denominator identity on the unit sphere `‖m‖² = ‖h‖² = 1`:
    `1 + ‖γ h + α (m × h)‖² = 1 + γ² + α² (1 - ⟨m, h⟩²)`. -/
theorem cayleyOmega_denom_unit (γ α : F) {m h : Vec3 F}
    (hm : Vec3.normSq m = 1) (hh : Vec3.normSq h = 1) :
    cayleyVecDenom (cayleyOmega γ α m h) =
      1 + γ * γ + (α * α) * (1 - Vec3.dot m h * Vec3.dot m h) := by
  have hns : Vec3.normSq (cayleyOmega γ α m h) =
      (γ * γ) * Vec3.normSq h + (α * α) * Vec3.normSq (Vec3.cross m h) := by
    simp only [cayleyOmega, Vec3.normSq, Vec3.dot, Vec3.add, Vec3.smul, Vec3.cross]
    cring
  unfold cayleyVecDenom
  rw [hns, hh, Vec3.lagrange_identity, hm, hh]
  rw [CommRing.mul_one, CommRing.mul_one, CommRing.add_assoc]

/-- Exact single-step misalignment contraction factor on the unit sphere:
    `1 - ⟨h, m'⟩ = (1 - c) * (γ² + (1 - α (1 + c))²) / (1 + γ² + α² (1 - c²))`
    where `c = ⟨m, h⟩`. -/
theorem misalignment_step_exact (γ α : F) {m h : Vec3 F}
    (hm : Vec3.normSq m = 1) (hh : Vec3.normSq h = 1) :
    1 - Vec3.dot h (cayleyStepGamma γ α m h) =
      (1 - Vec3.dot m h) *
        OrderedField.div
          (γ * γ + (1 - α * (1 + Vec3.dot m h)) * (1 - α * (1 + Vec3.dot m h)))
          (cayleyVecDenom (cayleyOmega γ α m h)) := by
  let c := Vec3.dot m h
  let d := cayleyVecDenom (cayleyOmega γ α m h)
  have hd_unit : d = 1 + γ * γ + (α * α) * (1 - c * c) :=
    cayleyOmega_denom_unit γ α hm hh
  have hd_ne : d ≠ 0 := cayleyVecDenom_ne_zero (cayleyOmega γ α m h)
  have hdrop := energy_drop_eq_stepDissGamma γ α m h
  unfold energy stepDissGamma at hdrop
  have h1 : 1 - Vec3.dot h (cayleyStepGamma γ α m h) =
      (1 - c) - OrderedField.div
        (CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * c)) d := by
    have hc_comm : Vec3.dot h m = c := Vec3.dot_comm h m
    calc 1 - Vec3.dot h (cayleyStepGamma γ α m h)
        = (1 - c) - (-(Vec3.dot h m) - -(Vec3.dot h (cayleyStepGamma γ α m h))) := by
            rw [hc_comm]; cring
      _ = (1 - c) - OrderedField.div
            (CommRing.two F * α * Vec3.normSq (Vec3.cross m h) * (1 - α * c)) d := by
            rw [hdrop]
  rw [h1, Vec3.cross_normSq_of_unit hm hh]
  change (1 - c) - (CommRing.two F * α * ((1 - c) * (1 + c)) * (1 - α * c)) *
      OrderedField.inv d =
      (1 - c) * ((γ * γ + (1 - α * (1 + c)) * (1 - α * (1 + c))) * OrderedField.inv d)
  have hinv : d * OrderedField.inv d = 1 := OrderedField.mul_inv_cancel hd_ne
  calc (1 - c) - (CommRing.two F * α * ((1 - c) * (1 + c)) * (1 - α * c)) *
          OrderedField.inv d
      = (1 - c) * ((d * OrderedField.inv d) -
          (CommRing.two F * α * (1 + c) * (1 - α * c)) * OrderedField.inv d) := by
          rw [hinv]; cring
    _ = (1 - c) * ((d - CommRing.two F * α * (1 + c) * (1 - α * c)) *
          OrderedField.inv d) := by cring
    _ = (1 - c) * ((γ * γ + (1 - α * (1 + c)) * (1 - α * (1 + c))) *
          OrderedField.inv d) := by
          rw [hd_unit]
          congr 2
          simp only [CommRing.two]; cring

/-- Non-negativity of `contractionRate γ α c₀` for `0 < α < 1` and `-1 < c₀ ≤ 1`. -/
theorem contractionRate_nonneg {γ α c₀ : F}
    (hα0 : 0 < α) (hα1 : α < 1) (hc₀_lo : (-1 : F) < c₀) (hc₀_hi : c₀ ≤ 1) :
    0 ≤ contractionRate γ α c₀ := by
  have _ := hα1
  have hden0 : 0 < 1 + γ * γ + α * α :=
    OrderedCommRing.add_pos_of_pos_of_nonneg
      (OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
        (OrderedCommRing.sq_nonneg γ))
      (OrderedCommRing.sq_nonneg α)
  have hnum_le : CommRing.two F * α * (1 + c₀) * (1 - α) ≤ 1 + γ * γ + α * α := by
    have hdiff : (1 + γ * γ + α * α) - CommRing.two F * α * (1 + c₀) * (1 - α) =
        γ * γ + (α * α) * (c₀ * c₀) +
        (1 - α * (1 + c₀)) * (1 - α * (1 + c₀)) +
        CommRing.two F * α * (1 + c₀) * (α * (1 - c₀)) := by
      simp only [CommRing.two]; cring
    rw [← OrderedCommRing.sub_nonneg, hdiff]
    have h1c : 0 ≤ 1 + c₀ := OrderedCommRing.le_of_lt (by
      have h := OrderedCommRing.sub_pos.mpr hc₀_lo
      have heq : c₀ - (-1 : F) = 1 + c₀ := by cring
      rwa [heq] at h)
    have h1mc : 0 ≤ 1 - c₀ := OrderedCommRing.sub_nonneg.mpr hc₀_hi
    have hα_nn : 0 ≤ α := OrderedCommRing.le_of_lt hα0
    exact OrderedCommRing.add_nonneg
      (OrderedCommRing.add_nonneg
        (OrderedCommRing.add_nonneg
          (OrderedCommRing.sq_nonneg γ)
          (OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg α) (OrderedCommRing.sq_nonneg c₀)))
        (OrderedCommRing.sq_nonneg (1 - α * (1 + c₀))))
      (OrderedCommRing.mul_nonneg
        (OrderedCommRing.mul_nonneg
          (OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two) hα_nn)
          h1c)
        (OrderedCommRing.mul_nonneg hα_nn h1mc))
  unfold contractionRate
  rw [OrderedCommRing.sub_nonneg, OrderedField.div_le_iff hden0, CommRing.one_mul]
  exact hnum_le

/-- Single-step geometric contraction bound for chord distance `‖m' - h‖²` when
    `‖m‖² = ‖h‖² = 1`, `0 < α < 1`, and `-1 < c₀ ≤ ⟨m, h⟩`. -/
theorem chord_step_contraction {γ α c₀ : F} {m h : Vec3 F}
    (hm : Vec3.normSq m = 1) (hh : Vec3.normSq h = 1)
    (hα0 : 0 < α) (hα1 : α < 1) (hc₀_lo : (-1 : F) < c₀) (hc₀_le : c₀ ≤ Vec3.dot m h) :
    Vec3.normSq (Vec3.sub (cayleyStepGamma γ α m h) h) ≤
      contractionRate γ α c₀ * Vec3.normSq (Vec3.sub m h) := by
  let c := Vec3.dot m h
  let m' := cayleyStepGamma γ α m h
  have hm' : Vec3.normSq m' = 1 := by
    rw [cayleyStepGamma_normSq, hm]
  have h1mc_nn : 0 ≤ 1 - c := OrderedCommRing.sub_nonneg.mpr (Vec3.dot_le_one_of_unit hm hh)
  have h1mc_eq : 1 - Vec3.dot h m' =
      (1 - c) - stepDissGamma γ α m h := by
    have hdrop := energy_drop_eq_stepDissGamma γ α m h
    unfold energy at hdrop
    have hc_comm : Vec3.dot h m = c := Vec3.dot_comm h m
    calc 1 - Vec3.dot h m'
        = (1 - c) - (-(Vec3.dot h m) - -(Vec3.dot h m')) := by rw [hc_comm]; cring
      _ = (1 - c) - stepDissGamma γ α m h := by rw [hdrop]
  have hfrac_le :
      OrderedField.div (CommRing.two F * α * (1 + c₀) * (1 - α)) (1 + γ * γ + α * α) * (1 - c) ≤
        stepDissGamma γ α m h := by
    let D := 1 + γ * γ + α * α
    let d := cayleyVecDenom (cayleyOmega γ α m h)
    have hD_pos : 0 < D :=
      OrderedCommRing.add_pos_of_pos_of_nonneg
        (OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
          (OrderedCommRing.sq_nonneg γ))
        (OrderedCommRing.sq_nonneg α)
    have hd_pos : 0 < d := cayleyVecDenom_pos (cayleyOmega γ α m h)
    have hd_le_D : d ≤ D := by
      change cayleyVecDenom (cayleyOmega γ α m h) ≤ 1 + γ * γ + α * α
      rw [cayleyOmega_denom_unit γ α hm hh]
      change 1 + γ * γ + (α * α) * (1 - c * c) ≤ 1 + γ * γ + α * α
      have hsub : (1 + γ * γ + α * α) - (1 + γ * γ + (α * α) * (1 - c * c)) =
          (α * α) * (c * c) := by cring
      rw [← OrderedCommRing.sub_nonneg, hsub]
      exact OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg α) (OrderedCommRing.sq_nonneg c)
    have hinv_le : OrderedField.inv D ≤ OrderedField.inv d := by
      have h1 : OrderedField.inv D * d ≤ OrderedField.inv D * D :=
        OrderedCommRing.mul_le_mul_of_nonneg_left hd_le_D
          (OrderedCommRing.le_of_lt (OrderedField.inv_pos hD_pos))
      rw [OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt hD_pos)] at h1
      have h2 := OrderedCommRing.mul_le_mul_of_nonneg_right h1
        (OrderedCommRing.le_of_lt (OrderedField.inv_pos hd_pos))
      rw [CommRing.mul_assoc, OrderedField.mul_inv_cancel (OrderedCommRing.ne_of_gt hd_pos),
          CommRing.mul_one, CommRing.one_mul] at h2
      exact h2
    have h1c₀_pos : 0 < 1 + c₀ := by
      have h := OrderedCommRing.sub_pos.mpr hc₀_lo
      have heq : c₀ - (-1 : F) = 1 + c₀ := by cring
      rwa [heq] at h
    have h1c₀_le : 1 + c₀ ≤ 1 + c := OrderedCommRing.add_le_add_left hc₀_le 1
    have h1α_pos : 0 < 1 - α := OrderedCommRing.sub_pos.mpr hα1
    have h1α_le : 1 - α ≤ 1 - α * c := by
      have h := OrderedCommRing.mul_le_mul_of_nonneg_left (Vec3.dot_le_one_of_unit hm hh)
        (OrderedCommRing.le_of_lt hα0)
      rw [CommRing.mul_one] at h
      have hneg := OrderedCommRing.neg_le_neg h
      have hadd := OrderedCommRing.add_le_add_left hneg 1
      have eL : 1 + -α = 1 - α := (CommRing.sub_eq_add_neg _ _).symm
      have eR : 1 + -(α * c) = 1 - α * c := (CommRing.sub_eq_add_neg _ _).symm
      rwa [eL, eR] at hadd
    have hnum_le : CommRing.two F * α * (1 + c₀) * (1 - α) ≤
        CommRing.two F * α * (1 + c) * (1 - α * c) := by
      have h2α_nn : 0 ≤ CommRing.two F * α :=
        OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
          (OrderedCommRing.le_of_lt hα0)
      have hprod1 : (1 + c₀) * (1 - α) ≤ (1 + c) * (1 - α * c) :=
        OrderedCommRing.le_trans
          (OrderedCommRing.mul_le_mul_of_nonneg_right h1c₀_le (OrderedCommRing.le_of_lt h1α_pos))
          (OrderedCommRing.mul_le_mul_of_nonneg_left h1α_le
            (OrderedCommRing.le_trans (OrderedCommRing.le_of_lt h1c₀_pos) h1c₀_le))
      have hmul := OrderedCommRing.mul_le_mul_of_nonneg_left hprod1 h2α_nn
      have eL : (CommRing.two F * α) * ((1 + c₀) * (1 - α)) =
                CommRing.two F * α * (1 + c₀) * (1 - α) := by cring
      have eR : (CommRing.two F * α) * ((1 + c) * (1 - α * c)) =
                CommRing.two F * α * (1 + c) * (1 - α * c) := by cring
      rwa [eL, eR] at hmul
    have hnum_nn : 0 ≤ CommRing.two F * α * (1 + c₀) * (1 - α) :=
      OrderedCommRing.mul_nonneg
        (OrderedCommRing.mul_nonneg
          (OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
            (OrderedCommRing.le_of_lt hα0))
          (OrderedCommRing.le_of_lt h1c₀_pos))
        (OrderedCommRing.le_of_lt h1α_pos)
    have hq_le :
        (CommRing.two F * α * (1 + c₀) * (1 - α)) * OrderedField.inv D ≤
        (CommRing.two F * α * (1 + c) * (1 - α * c)) * OrderedField.inv d :=
      OrderedCommRing.le_trans
        (OrderedCommRing.mul_le_mul_of_nonneg_left hinv_le hnum_nn)
        (OrderedCommRing.mul_le_mul_of_nonneg_right hnum_le
          (OrderedCommRing.le_of_lt (OrderedField.inv_pos hd_pos)))
    have hmul_c := OrderedCommRing.mul_le_mul_of_nonneg_right hq_le h1mc_nn
    unfold stepDissGamma OrderedField.div
    rw [Vec3.cross_normSq_of_unit hm hh]
    have eR : ((CommRing.two F * α * (1 + c) * (1 - α * c)) * OrderedField.inv d) * (1 - c) =
              (CommRing.two F * α * ((1 - c) * (1 + c)) * (1 - α * c)) * OrderedField.inv d := by
      cring
    rwa [eR] at hmul_c
  have hmis : 1 - Vec3.dot h m' ≤ contractionRate γ α c₀ * (1 - c) := by
    rw [h1mc_eq]
    unfold contractionRate
    have heq : (1 - OrderedField.div (CommRing.two F * α * (1 + c₀) * (1 - α))
                  (1 + γ * γ + α * α)) * (1 - c) =
               (1 - c) - OrderedField.div (CommRing.two F * α * (1 + c₀) * (1 - α))
                  (1 + γ * γ + α * α) * (1 - c) := by cring
    rw [heq]
    have hneg := OrderedCommRing.neg_le_neg hfrac_le
    have hadd := OrderedCommRing.add_le_add_left hneg (1 - c)
    have eL : (1 - c) + -stepDissGamma γ α m h = (1 - c) - stepDissGamma γ α m h :=
      (CommRing.sub_eq_add_neg _ _).symm
    have eR : (1 - c) + -(OrderedField.div (CommRing.two F * α * (1 + c₀) * (1 - α))
                (1 + γ * γ + α * α) * (1 - c)) =
              (1 - c) - OrderedField.div (CommRing.two F * α * (1 + c₀) * (1 - α))
                (1 + γ * γ + α * α) * (1 - c) :=
      (CommRing.sub_eq_add_neg _ _).symm
    rwa [eL, eR] at hadd
  rw [Vec3.chord_eq_of_unit hm' hh, Vec3.chord_eq_of_unit hm hh, Vec3.dot_comm m' h,
      Vec3.dot_comm m h]
  have h2 := OrderedCommRing.mul_le_mul_of_nonneg_left hmis
    (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
  have eR : CommRing.two F * (contractionRate γ α c₀ * (1 - c)) =
            contractionRate γ α c₀ * (CommRing.two F * (1 - c)) := by cring
  rw [eR] at h2
  have hc_comm : Vec3.dot h m = c := Vec3.dot_comm h m
  rw [hc_comm]
  exact h2

/-- **Theorem V2.3(b) (Multi-Step Geometric Chord-Distance Contraction)** —
    For unit vectors `‖m₀‖² = ‖h‖² = 1` with `⟨m₀, h⟩ > -1`, constant field `h`, and
    constant damping `0 < α < 1`, there is an explicit rational contraction factor
    `ρ = contractionRate 1 α ⟨m₀, h⟩` satisfying `0 ≤ ρ < 1` and
    `∀ K : Nat, ‖m_K - h‖² ≤ ρ^K * ‖m₀ - h‖²`! -/
theorem traj_chord_geometric_contraction {m₀ h : Vec3 F} {α : F}
    (hm₀ : Vec3.normSq m₀ = 1) (hh : Vec3.normSq h = 1)
    (hα0 : 0 < α) (hα1 : α < 1) (halign : (-1 : F) < Vec3.dot m₀ h) (K : Nat) :
    Vec3.normSq (Vec3.sub (traj m₀ (fun _ => h) (fun _ => α) K) h) ≤
      powR (contractionRate 1 α (Vec3.dot m₀ h)) K * Vec3.normSq (Vec3.sub m₀ h) := by
  let t := traj m₀ (fun _ => h) (fun _ => α)
  let c₀ := Vec3.dot m₀ h
  let ρ := contractionRate 1 α c₀
  have hρ_nn : 0 ≤ ρ :=
    contractionRate_nonneg hα0 hα1 halign (Vec3.dot_le_one_of_unit hm₀ hh)
  have hmono_dot : ∀ k : Nat, c₀ ≤ Vec3.dot (t k) h := by
    intro k
    have he := traj_energy_descent_unit hm₀ hh
      (fun _ => OrderedCommRing.le_of_lt hα0) (fun _ => OrderedCommRing.le_of_lt hα1) k
    unfold energy at he
    have hneg := OrderedCommRing.neg_le_neg he
    rw [CommRing.neg_neg, CommRing.neg_neg, Vec3.dot_comm h (t k), Vec3.dot_comm h m₀] at hneg
    exact hneg
  exact geometric_bound_of_step (e := fun k => Vec3.normSq (Vec3.sub (t k) h)) hρ_nn
    (fun k => chord_step_contraction (γ := 1) (traj_stays_on_S2 hm₀ (fun _ => h) (fun _ => α) k) hh
      hα0 hα1 halign (hmono_dot k)) K

/-- Symmetric linear coupling operator `J : Vec3 F → Vec3 F` for quadratic free energy
    `F_quad(m) = -⟨h, m⟩ - (1/2) ⟨m, J m⟩`. -/
structure SymQuadOperator (F : Type u) [OrderedField F] where
  J : Vec3 F → Vec3 F
  J_add : ∀ u v : Vec3 F, J (Vec3.add u v) = Vec3.add (J u) (J v)
  J_neg : ∀ u : Vec3 F, J (Vec3.neg u) = Vec3.neg (J u)
  J_symm : ∀ u v : Vec3 F, Vec3.dot u (J v) = Vec3.dot (J u) v

namespace SymQuadOperator

/-- Quadratic free energy `F_quad(m) = -⟨h, m⟩ - (1/2) ⟨m, J m⟩`. -/
def energyQuad (op : SymQuadOperator F) (h m : Vec3 F) : F :=
  -(Vec3.dot h m) - OrderedField.inv (CommRing.two F) * Vec3.dot m (op.J m)

/-- Effective field `h_eff(m) = h + J m = -∇F_quad(m)`. -/
def effField (op : SymQuadOperator F) (h m : Vec3 F) : Vec3 F :=
  Vec3.add h (op.J m)

/-- Exact discrete quadratic energy change identity for ANY step `m → m'` with `Δ = m' - m`:
    `F_quad(m) - F_quad(m') = ⟨h_eff(m), Δ⟩ + (1/2) ⟨Δ, J Δ⟩`. -/
theorem energyQuad_diff_eq (op : SymQuadOperator F) (h m m' : Vec3 F) :
    op.energyQuad h m - op.energyQuad h m' =
      Vec3.dot (op.effField h m) (Vec3.sub m' m) +
        OrderedField.inv (CommRing.two F) * Vec3.dot (Vec3.sub m' m) (op.J (Vec3.sub m' m)) := by
  let Δ := Vec3.sub m' m
  have hm' : m' = Vec3.add m Δ := by
    apply Vec3.ext <;> simp only [Δ, Vec3.add, Vec3.sub] <;> cring
  have hsub_J : op.J Δ = Vec3.add (op.J m') (Vec3.neg (op.J m)) := by
    have hd : Δ = Vec3.add m' (Vec3.neg m) := by
      apply Vec3.ext <;> simp only [Δ, Vec3.add, Vec3.sub, Vec3.neg] <;> cring
    rw [hd, op.J_add, op.J_neg]
  have hJm' : op.J m' = Vec3.add (op.J m) (op.J Δ) := by
    rw [hm', op.J_add]
  have hquad : Vec3.dot m' (op.J m') =
      Vec3.dot m (op.J m) + CommRing.two F * Vec3.dot (op.J m) Δ + Vec3.dot Δ (op.J Δ) := by
    rw [hJm', hm', Vec3.dot_add_left, Vec3.dot_add_right, Vec3.dot_add_right]
    have hs1 : Vec3.dot m (op.J Δ) = Vec3.dot (op.J m) Δ := by
      rw [op.J_symm]
    have hs2 : Vec3.dot Δ (op.J m) = Vec3.dot (op.J m) Δ := Vec3.dot_comm _ _
    rw [hs1, hs2]
    show Vec3.dot m (op.J m) + Vec3.dot (op.J m) Δ + (Vec3.dot (op.J m) Δ + Vec3.dot Δ (op.J Δ)) =
         Vec3.dot m (op.J m) + CommRing.two F * Vec3.dot (op.J m) Δ + Vec3.dot Δ (op.J Δ)
    simp only [CommRing.two]
    rw [CommRing.right_distrib, CommRing.one_mul]
    simp only [CommRing.add_assoc]
  have hlin : Vec3.dot h m' = Vec3.dot h m + Vec3.dot h Δ := by
    rw [hm', Vec3.dot_add_right]
  have heff : Vec3.dot (op.effField h m) Δ = Vec3.dot h Δ + Vec3.dot (op.J m) Δ :=
    Vec3.dot_add_left h (op.J m) Δ
  have h2 : OrderedField.inv (CommRing.two F) * CommRing.two F = 1 := inv_two_mul_two
  unfold energyQuad
  rw [hlin, hquad, heff]
  calc -(Vec3.dot h m) - OrderedField.inv (CommRing.two F) * Vec3.dot m (op.J m) -
        (-(Vec3.dot h m + Vec3.dot h Δ) -
          OrderedField.inv (CommRing.two F) *
            (Vec3.dot m (op.J m) + CommRing.two F * Vec3.dot (op.J m) Δ + Vec3.dot Δ (op.J Δ)))
      = Vec3.dot h Δ +
          (OrderedField.inv (CommRing.two F) * CommRing.two F) * Vec3.dot (op.J m) Δ +
          OrderedField.inv (CommRing.two F) * Vec3.dot Δ (op.J Δ) := by cring
    _ = Vec3.dot h Δ + Vec3.dot (op.J m) Δ +
          OrderedField.inv (CommRing.two F) * Vec3.dot Δ (op.J Δ) := by
          rw [h2, CommRing.one_mul]

/-- Coupled multi-step trajectory with self-consistent effective field `h_eff(m) = h + J m`. -/
def trajQuad (op : SymQuadOperator F) (m₀ h : Vec3 F) (α : Nat → F) : Nat → Vec3 F
  | 0     => m₀
  | k + 1 => cayleyStep (op.trajQuad m₀ h α k) (op.effField h (op.trajQuad m₀ h α k)) (α k)

/-- Exact norm conservation for the self-consistent quadratically coupled Cayley trajectory. -/
theorem trajQuad_normSq_eq (op : SymQuadOperator F) (m₀ h : Vec3 F) (α : Nat → F) (K : Nat) :
    Vec3.normSq (op.trajQuad m₀ h α K) = Vec3.normSq m₀ := by
  induction K with
  | zero => rfl
  | succ k ih =>
    change Vec3.normSq
      (cayleyStep (op.trajQuad m₀ h α k) (op.effField h (op.trajQuad m₀ h α k)) (α k)) =
      Vec3.normSq m₀
    rw [cayleyStep_normSq, ih]

/-- **Theorem V2.3(b) (Quadratic Coupling Lyapunov Descent Telescope)** —
    When `J` is symmetric PSD (`∀ u, 0 ≤ ⟨u, J u⟩`) and `0 ≤ α k`, `α k ⟨m_k, h_eff(m_k)⟩ ≤ 1`,
    every step strictly satisfies `F_quad(m_{k+1}) ≤ F_quad(m_k)` with exact cumulative
    dissipation telescope `F_quad(m_0) - F_quad(m_K) = ∑_{k=0}^{K-1} dissQuad_k`. -/
theorem trajQuad_energy_descent_psd (op : SymQuadOperator F)
    (hpsd : ∀ u : Vec3 F, 0 ≤ Vec3.dot u (op.J u))
    (m₀ h : Vec3 F) (α : Nat → F) (K : Nat)
    (hα : ∀ k : Nat, k < K → 0 ≤ α k)
    (hcfl : ∀ k : Nat, k < K →
      α k * Vec3.dot (op.trajQuad m₀ h α k) (op.effField h (op.trajQuad m₀ h α k)) ≤ 1) :
    op.energyQuad h (op.trajQuad m₀ h α K) ≤ op.energyQuad h m₀ ∧
      op.energyQuad h m₀ - op.energyQuad h (op.trajQuad m₀ h α K) =
        finSum K (fun k =>
          stepDiss (op.trajQuad m₀ h α k) (op.effField h (op.trajQuad m₀ h α k)) (α k) +
            OrderedField.inv (CommRing.two F) *
              Vec3.dot (Vec3.sub (op.trajQuad m₀ h α (k + 1)) (op.trajQuad m₀ h α k))
                       (op.J (Vec3.sub (op.trajQuad m₀ h α (k + 1)) (op.trajQuad m₀ h α k)))) := by
  have htel :
      op.energyQuad h m₀ - op.energyQuad h (op.trajQuad m₀ h α K) =
        finSum K (fun k =>
          stepDiss (op.trajQuad m₀ h α k) (op.effField h (op.trajQuad m₀ h α k)) (α k) +
            OrderedField.inv (CommRing.two F) *
              Vec3.dot (Vec3.sub (op.trajQuad m₀ h α (k + 1)) (op.trajQuad m₀ h α k))
                       (op.J (Vec3.sub (op.trajQuad m₀ h α (k + 1)) (op.trajQuad m₀ h α k)))) := by
    have ht := finSum_telescope (fun k => op.energyQuad h (op.trajQuad m₀ h α k)) K
    change finSum K _ = op.energyQuad h m₀ - op.energyQuad h (op.trajQuad m₀ h α K) at ht
    rw [← ht]
    apply finSum_congr
    intro k _
    let mk := op.trajQuad m₀ h α k
    let hk := op.effField h mk
    let mk1 := op.trajQuad m₀ h α (k + 1)
    have hd := op.energyQuad_diff_eq h mk mk1
    have hlin : Vec3.dot hk (Vec3.sub mk1 mk) = stepDiss mk hk (α k) := by
      have he := energy_drop_eq_stepDissGamma 1 (α k) mk hk
      unfold energy at he
      unfold stepDiss
      rw [← he, Vec3.dot_sub_right]
      simp only [CommRing.sub_eq_add_neg, CommRing.neg_neg, CommRing.add_comm]
      rfl
    rw [hd, hlin]
  refine ⟨?_, htel⟩
  rw [← OrderedCommRing.sub_nonneg, htel]
  apply finSum_nonneg
  intro k hk
  apply OrderedCommRing.add_nonneg
  · exact stepDissGamma_nonneg (hα k hk) (hcfl k hk)
  · exact OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt inv_two_pos) (hpsd _)

/-- **Quadratic Coupling with Bounded Negative Curvature** (`-μ ‖u‖² ≤ ⟨u, J u⟩`) under
    pure damping `ω = α (m × h_eff)`: single-step descent holds whenever `α ≥ 0` and
    `α (⟨m, h_eff⟩ + μ ‖m‖²) ≤ 1`. -/
theorem energyQuad_step_descent_bounded (op : SymQuadOperator F) {μ α : F}
    (hbound : ∀ u : Vec3 F, -(μ * Vec3.normSq u) ≤ Vec3.dot u (op.J u))
    (h m : Vec3 F) (hα : 0 ≤ α)
    (hcfl : α * (Vec3.dot m (op.effField h m) + μ * Vec3.normSq m) ≤ 1) :
    op.energyQuad h (cayleyStepGamma 0 α m (op.effField h m)) ≤ op.energyQuad h m := by
  let he := op.effField h m
  let m' := cayleyStepGamma 0 α m he
  let Δ := Vec3.sub m' m
  let d := cayleyVecDenom (cayleyOmega 0 α m he)
  have hd_pos : 0 < d := cayleyVecDenom_pos (cayleyOmega 0 α m he)
  have hinv : d * OrderedField.inv d = 1 :=
    OrderedField.mul_inv_cancel (cayleyVecDenom_ne_zero (cayleyOmega 0 α m he))
  have hlin : Vec3.dot he Δ = stepDissGamma 0 α m he := by
    have hd := energy_drop_eq_stepDissGamma 0 α m he
    unfold energy at hd
    rw [← hd, Vec3.dot_sub_right]
    simp only [CommRing.sub_eq_add_neg, CommRing.neg_neg, CommRing.add_comm]
  have hΔ_sq : Vec3.normSq Δ =
      OrderedField.div (CommRing.two F * CommRing.two F * (α * α) * Vec3.normSq m *
        Vec3.normSq (Vec3.cross m he)) d := by
    have hm' : Vec3.normSq m' = Vec3.normSq m := cayleyStepGamma_normSq 0 α m he
    have hnum : d * Vec3.normSq Δ =
        CommRing.two F * CommRing.two F * (α * α) * Vec3.normSq m *
          Vec3.normSq (Vec3.cross m he) := by
      have hdot : Vec3.dot m Δ =
          OrderedField.inv d * (Vec3.dot m (cayleyVecNum m (cayleyOmega 0 α m he)) -
            d * Vec3.normSq m) := by
        unfold Δ m' cayleyStepGamma cayleyVecFromOmega
        rw [Vec3.dot_sub_right, Vec3.dot_smul_right]
        calc OrderedField.inv d * Vec3.dot m (cayleyVecNum m (cayleyOmega 0 α m he)) -
              Vec3.normSq m
            = OrderedField.inv d * Vec3.dot m (cayleyVecNum m (cayleyOmega 0 α m he)) -
                (d * OrderedField.inv d) * Vec3.normSq m := by rw [hinv, CommRing.one_mul]
          _ = OrderedField.inv d * (Vec3.dot m (cayleyVecNum m (cayleyOmega 0 α m he)) -
                d * Vec3.normSq m) := by cring
      have hsub : Vec3.normSq Δ = -(CommRing.two F * Vec3.dot m Δ) := by
        unfold Δ
        rw [Vec3.normSq_sub, hm', Vec3.dot_comm m' m]
        have hdm : Vec3.dot m (Vec3.sub m' m) = Vec3.dot m m' - Vec3.normSq m := by
          rw [Vec3.dot_sub_right]; rfl
        rw [hdm]
        have haux : ∀ (a b : F),
            a - CommRing.two F * b + a = -(CommRing.two F * (b - a)) := by
          intro a b; simp only [CommRing.two]; cring
        exact haux (Vec3.normSq m) (Vec3.dot m m')
      rw [hsub, hdot]
      have hcancel : d * (-(CommRing.two F * (OrderedField.inv d *
          (Vec3.dot m (cayleyVecNum m (cayleyOmega 0 α m he)) - d * Vec3.normSq m)))) =
          -(CommRing.two F * ((d * OrderedField.inv d) *
            (Vec3.dot m (cayleyVecNum m (cayleyOmega 0 α m he)) - d * Vec3.normSq m))) := by cring
      rw [hcancel, hinv, CommRing.one_mul]
      have hpoly : ∀ (α₀ : F) (m₀ he₀ : Vec3 F),
          -(CommRing.two F * (Vec3.dot m₀ (cayleyVecNum m₀ (cayleyOmega 0 α₀ m₀ he₀)) -
              cayleyVecDenom (cayleyOmega 0 α₀ m₀ he₀) * Vec3.normSq m₀)) =
          CommRing.two F * CommRing.two F * (α₀ * α₀) * Vec3.normSq m₀ *
            Vec3.normSq (Vec3.cross m₀ he₀) := by
        intro α₀ m₀ he₀
        simp only [cayleyVecDenom, cayleyVecNum, cayleyOmega, Vec3.normSq, Vec3.dot,
                   Vec3.add, Vec3.smul, Vec3.cross, CommRing.two]
        cring
      exact hpoly α m he
    unfold OrderedField.div
    rw [← hnum]
    calc Vec3.normSq Δ
        = (d * OrderedField.inv d) * Vec3.normSq Δ := by rw [hinv, CommRing.one_mul]
      _ = (d * Vec3.normSq Δ) * OrderedField.inv d := by cring
  have hcurv : -(OrderedField.inv (CommRing.two F) * (μ * Vec3.normSq Δ)) ≤
      OrderedField.inv (CommRing.two F) * Vec3.dot Δ (op.J Δ) := by
    have hmul := OrderedCommRing.mul_le_mul_of_nonneg_left (hbound Δ)
      (OrderedCommRing.le_of_lt inv_two_pos)
    rwa [CommRing.mul_neg] at hmul
  have hlower :
      OrderedField.div
        (CommRing.two F * α * Vec3.normSq (Vec3.cross m he) *
          (1 - α * (Vec3.dot m he + μ * Vec3.normSq m))) d ≤
      op.energyQuad h m - op.energyQuad h m' := by
    rw [op.energyQuad_diff_eq, hlin]
    have hsum := OrderedCommRing.add_le_add_left hcurv (stepDissGamma 0 α m he)
    have hcomb : stepDissGamma 0 α m he + -(OrderedField.inv (CommRing.two F) *
        (μ * Vec3.normSq Δ)) =
        OrderedField.div
          (CommRing.two F * α * Vec3.normSq (Vec3.cross m he) *
            (1 - α * (Vec3.dot m he + μ * Vec3.normSq m))) d := by
      unfold stepDissGamma OrderedField.div
      rw [hΔ_sq]
      unfold OrderedField.div
      have h2 : OrderedField.inv (CommRing.two F) * CommRing.two F = 1 := inv_two_mul_two
      calc (CommRing.two F * α * Vec3.normSq (Vec3.cross m he) * (1 - α * Vec3.dot m he)) *
              OrderedField.inv d +
            -(OrderedField.inv (CommRing.two F) * (μ *
              ((CommRing.two F * CommRing.two F * (α * α) * Vec3.normSq m *
                Vec3.normSq (Vec3.cross m he)) * OrderedField.inv d)))
          = (CommRing.two F * α * Vec3.normSq (Vec3.cross m he) * (1 - α * Vec3.dot m he)) *
              OrderedField.inv d -
            ((OrderedField.inv (CommRing.two F) * CommRing.two F) *
              (CommRing.two F * α * Vec3.normSq (Vec3.cross m he) *
                (α * (μ * Vec3.normSq m)))) * OrderedField.inv d := by cring
        _ = (CommRing.two F * α * Vec3.normSq (Vec3.cross m he) *
              (1 - α * (Vec3.dot m he + μ * Vec3.normSq m))) * OrderedField.inv d := by
              rw [h2, CommRing.one_mul]; cring
    rwa [hcomb] at hsum
  rw [← OrderedCommRing.sub_nonneg]
  refine OrderedCommRing.le_trans ?_ hlower
  unfold OrderedField.div
  have hnum : 0 ≤ CommRing.two F * α * Vec3.normSq (Vec3.cross m he) *
      (1 - α * (Vec3.dot m he + μ * Vec3.normSq m)) :=
    OrderedCommRing.mul_nonneg
      (OrderedCommRing.mul_nonneg
        (OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two) hα)
        (Vec3.normSq_nonneg (Vec3.cross m he)))
      (OrderedCommRing.sub_nonneg.mpr hcfl)
  exact OrderedCommRing.mul_nonneg hnum (OrderedCommRing.le_of_lt (OrderedField.inv_pos hd_pos))

end SymQuadOperator

end CayleyMultiStep

/-! ### 4. Theorem V2.4 — Full `Cl⁺(3,0)` Spinor Group `Spin(3) ≅ SU(2)` & Cayley Spinor Lift -/

section Spin3Ring

variable {R : Type u} [CommRing R]

theorem one_mul_cl (q : Cl30Even R) : Cl30Even.mul Cl30Even.one q = q := by
  apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.one] <;> cring

theorem mul_one_cl (q : Cl30Even R) : Cl30Even.mul q Cl30Even.one = q := by
  apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.one] <;> cring

theorem normSq_one_cl : Cl30Even.normSq (Cl30Even.one : Cl30Even R) = 1 := by
  simp only [Cl30Even.normSq, Cl30Even.ip, Cl30Even.mul, Cl30Even.rev, Cl30Even.one]; cring

/-- Exact spinor norm-conjugate identity: `q * conj(q) = N(q) • 1`. -/
theorem mul_rev_eq_normSq_smul (q : Cl30Even R) :
    Cl30Even.mul q (Cl30Even.rev q) = Cl30Even.smul (Cl30Even.normSq q) Cl30Even.one := by
  apply Cl30Even.ext <;>
    simp only [Cl30Even.mul, Cl30Even.rev, Cl30Even.smul, Cl30Even.one,
               Cl30Even.normSq, Cl30Even.ip] <;> cring

/-- Exact left spinor norm-conjugate identity: `conj(q) * q = N(q) • 1`. -/
theorem rev_mul_eq_normSq_smul (q : Cl30Even R) :
    Cl30Even.mul (Cl30Even.rev q) q = Cl30Even.smul (Cl30Even.normSq q) Cl30Even.one := by
  apply Cl30Even.ext <;>
    simp only [Cl30Even.mul, Cl30Even.rev, Cl30Even.smul, Cl30Even.one,
               Cl30Even.normSq, Cl30Even.ip] <;> cring

/-- Unit spinor group predicate `Spin(3) = { q ∈ Cl⁺(3,0) | N(q) = 1 }`. -/
def IsUnitSpinor (q : Cl30Even R) : Prop := Cl30Even.normSq q = 1

theorem one_isUnitSpinor : IsUnitSpinor (Cl30Even.one : Cl30Even R) := normSq_one_cl

/-- Closure of `Spin(3)` under geometric multiplication (from Euler's 4-square identity). -/
theorem mul_isUnitSpinor {q₁ q₂ : Cl30Even R}
    (h1 : IsUnitSpinor q₁) (h2 : IsUnitSpinor q₂) :
    IsUnitSpinor (Cl30Even.mul q₁ q₂) := by
  unfold IsUnitSpinor at *
  rw [normSq_mul, h1, h2, CommRing.one_mul]

/-- Closure of `Spin(3)` under Clifford reversion (group inverse). -/
theorem rev_isUnitSpinor {q : Cl30Even R} (hq : IsUnitSpinor q) :
    IsUnitSpinor (Cl30Even.rev q) := by
  unfold IsUnitSpinor at *
  rwa [normSq_rev]

theorem unit_mul_rev {q : Cl30Even R} (hq : IsUnitSpinor q) :
    Cl30Even.mul q (Cl30Even.rev q) = Cl30Even.one := by
  rw [mul_rev_eq_normSq_smul, hq]
  apply Cl30Even.ext <;> simp only [Cl30Even.smul, Cl30Even.one] <;> cring

theorem unit_rev_mul {q : Cl30Even R} (hq : IsUnitSpinor q) :
    Cl30Even.mul (Cl30Even.rev q) q = Cl30Even.one := by
  rw [rev_mul_eq_normSq_smul, hq]
  apply Cl30Even.ext <;> simp only [Cl30Even.smul, Cl30Even.one] <;> cring

/-- Spinor sandwich action `sand q v = q * v * conj(q)`. -/
def sand (q v : Cl30Even R) : Cl30Even R :=
  Cl30Even.mul (Cl30Even.mul q v) (Cl30Even.rev q)

theorem sand_one (v : Cl30Even R) : sand Cl30Even.one v = v := by
  unfold sand
  rw [one_mul_cl, show Cl30Even.rev (Cl30Even.one : Cl30Even R) = Cl30Even.one from by
    apply Cl30Even.ext <;> simp only [Cl30Even.rev, Cl30Even.one] <;> cring, mul_one_cl]

/-- Group action homomorphism `Spin(3) → SO(3)`: `sand (q₁ q₂) v = sand q₁ (sand q₂ v)`. -/
theorem sand_mul (q₁ q₂ v : Cl30Even R) :
    sand (Cl30Even.mul q₁ q₂) v = sand q₁ (sand q₂ v) := by
  unfold sand
  rw [rev_mul, ← mul_assoc_cl, mul_assoc_cl q₁ q₂ v,
      mul_assoc_cl q₁ (Cl30Even.mul q₂ v) (Cl30Even.rev q₂)]

/-- Exact 2-to-1 double cover: `q` and `-q` induce the identical rotation. -/
theorem sand_neg (q v : Cl30Even R) : sand (Cl30Even.neg q) v = sand q v := by
  apply Cl30Even.ext <;> simp only [sand, Cl30Even.mul, Cl30Even.rev, Cl30Even.neg] <;> cring

/-- **Theorem V2.4(b)** — The sandwich action preserves the pure-bivector (`s = 0`) subspace
    for EVERY `q : Cl30Even R`. -/
theorem sand_isPureBivector (q : Cl30Even R) {v : Cl30Even R} (hv : IsPureBivector v) :
    IsPureBivector (sand q v) := by
  simp only [IsPureBivector] at hv ⊢
  simp only [sand, Cl30Even.mul, Cl30Even.rev, hv]
  cring

/-- **Theorem V2.4(b)** — Exact norm scaling `N(sand q v) = N(q)² * N(v)`. -/
theorem normSq_sand (q v : Cl30Even R) :
    Cl30Even.normSq (sand q v) =
      (Cl30Even.normSq q * Cl30Even.normSq q) * Cl30Even.normSq v := by
  unfold sand
  rw [normSq_mul, normSq_mul, normSq_rev]
  cring

/-- **Theorem V2.4(b)** — Exact isometry `N(sand q v) = N(v)` for every unit spinor `q ∈ Spin(3)`. -/
theorem sand_isometry_of_unit {q : Cl30Even R} (hq : IsUnitSpinor q) (v : Cl30Even R) :
    Cl30Even.normSq (sand q v) = Cl30Even.normSq v := by
  rw [normSq_sand, hq]; cring

/-- Exact inner-product preservation for unit spinors `q ∈ Spin(3)`. -/
theorem ip_sand_of_unit {q : Cl30Even R} (hq : IsUnitSpinor q) (u v : Cl30Even R) :
    Cl30Even.ip (sand q u) (sand q v) = Cl30Even.ip u v := by
  have hip : ∀ a b : Cl30Even R, Cl30Even.ip (sand q a) (sand q b) =
      (Cl30Even.normSq q * Cl30Even.normSq q) * Cl30Even.ip a b := by
    intro a b
    simp only [sand, Cl30Even.ip, Cl30Even.normSq, Cl30Even.mul, Cl30Even.rev]; cring
  rw [hip, hq, CommRing.one_mul, CommRing.one_mul]

end Spin3Ring

section CayleySpinorField

variable {F : Type u} [OrderedField F]

/-- Multiplicative inverse in `Cl⁺(3,0)(F)`: `q⁻¹ = N(q)⁻¹ • conj(q)`. -/
def clInv (q : Cl30Even F) : Cl30Even F :=
  Cl30Even.smul (OrderedField.inv (Cl30Even.normSq q)) (Cl30Even.rev q)

theorem mul_clInv {q : Cl30Even F} (hq : Cl30Even.normSq q ≠ 0) :
    Cl30Even.mul q (clInv q) = Cl30Even.one := by
  have hsm : ∀ (c : F) (a b : Cl30Even F),
      Cl30Even.mul a (Cl30Even.smul c b) = Cl30Even.smul c (Cl30Even.mul a b) := by
    intro c a b; apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.smul] <;> cring
  unfold clInv
  rw [hsm, mul_rev_eq_normSq_smul]
  have hinv := OrderedField.inv_mul_cancel hq
  apply Cl30Even.ext <;> simp only [Cl30Even.smul, Cl30Even.one] <;>
    rw [← CommRing.mul_assoc, hinv, CommRing.one_mul]

theorem clInv_mul {q : Cl30Even F} (hq : Cl30Even.normSq q ≠ 0) :
    Cl30Even.mul (clInv q) q = Cl30Even.one := by
  have hsm : ∀ (c : F) (a b : Cl30Even F),
      Cl30Even.mul (Cl30Even.smul c a) b = Cl30Even.smul c (Cl30Even.mul a b) := by
    intro c a b; apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.smul] <;> cring
  unfold clInv
  rw [hsm, rev_mul_eq_normSq_smul]
  have hinv := OrderedField.inv_mul_cancel hq
  apply Cl30Even.ext <;> simp only [Cl30Even.smul, Cl30Even.one] <;>
    rw [← CommRing.mul_assoc, hinv, CommRing.one_mul]

/-- Rational Cayley spinor lift `cayleySpinor ω = (1 + ω) * (1 - ω)⁻¹`. -/
def cayleySpinor (ω : Cl30Even F) : Cl30Even F :=
  Cl30Even.mul (Cl30Even.add Cl30Even.one ω) (clInv (Cl30Even.sub Cl30Even.one ω))

theorem normSq_add_one_pure {ω : Cl30Even F} (hω : IsPureBivector ω) :
    Cl30Even.normSq (Cl30Even.add Cl30Even.one ω) = 1 + Cl30Even.normSq ω := by
  simp only [IsPureBivector] at hω
  simp only [Cl30Even.normSq, Cl30Even.ip, Cl30Even.add, Cl30Even.one,
             Cl30Even.mul, Cl30Even.rev, hω]
  cring

theorem normSq_sub_one_pure {ω : Cl30Even F} (hω : IsPureBivector ω) :
    Cl30Even.normSq (Cl30Even.sub Cl30Even.one ω) = 1 + Cl30Even.normSq ω := by
  simp only [IsPureBivector] at hω
  simp only [Cl30Even.normSq, Cl30Even.ip, Cl30Even.sub, Cl30Even.one,
             Cl30Even.mul, Cl30Even.rev, hω]
  cring

/-- **Theorem V2.4(c)** — For any pure bivector `ω` with `1 + N(ω) ≠ 0`,
    `cayleySpinor ω = (1 + ω)(1 - ω)⁻¹` has exact unit spinor norm `N(cayleySpinor ω) = 1`. -/
theorem cayleySpinor_isUnit {ω : Cl30Even F}
    (hω : IsPureBivector ω) (hne : 1 + Cl30Even.normSq ω ≠ 0) :
    IsUnitSpinor (cayleySpinor ω) := by
  unfold IsUnitSpinor cayleySpinor clInv
  rw [normSq_mul, normSq_smul, normSq_rev, normSq_add_one_pure hω, normSq_sub_one_pure hω]
  have hinv := OrderedField.inv_mul_cancel hne
  let d := 1 + Cl30Even.normSq ω
  change d * ((OrderedField.inv d * OrderedField.inv d) * d) = 1
  calc d * ((OrderedField.inv d * OrderedField.inv d) * d)
      = (OrderedField.inv d * d) * (OrderedField.inv d * d) := by cring
    _ = 1 * 1 := by rw [hinv]
    _ = 1 := by cring

/-- Over any `OrderedField F`, `1 + N(ω) > 0` holds unconditionally, so `cayleySpinor ω ∈ Spin(3)`
    for EVERY pure bivector `ω`. -/
theorem cayleySpinor_isUnit_auto {ω : Cl30Even F} (hω : IsPureBivector ω) :
    IsUnitSpinor (cayleySpinor ω) :=
  cayleySpinor_isUnit hω (OrderedCommRing.ne_of_gt (zero_lt_one_add_of_nonneg (normSq_nonneg ω)))

/-- Exact inverse property for the rational Cayley spinor lift. -/
theorem cayleySpinor_mul_rev {ω : Cl30Even F} (hω : IsPureBivector ω) :
    Cl30Even.mul (cayleySpinor ω) (Cl30Even.rev (cayleySpinor ω)) = Cl30Even.one :=
  unit_mul_rev (cayleySpinor_isUnit_auto hω)

/-- **Theorem V2.4(c) (Coincidence of Half-Angle Rotor Sandwich & Vector Cayley Update)** —
    The normalized sandwich of `g = 1 + toBiv ω` equals BOTH `CliffordMetriplectic.cayley_step 1`
    AND `Vec3.toBiv (cayleyVecFromOmega m ω)`. -/
theorem sand_cayley_gen_eq_cayleyVecFromOmega (m ω : Vec3 F) :
    Cl30Even.smul (OrderedField.inv (Cl30Even.normSq (cayley_gen 1 (Vec3.toBiv ω))))
      (sand (cayley_gen 1 (Vec3.toBiv ω)) (Vec3.toBiv m)) =
      Vec3.toBiv (cayleyVecFromOmega m ω) := by
  have hd : Cl30Even.normSq (cayley_gen 1 (Vec3.toBiv ω)) = cayleyVecDenom ω := by
    rw [cayley_denom_eq 1 (Vec3.toBiv_isPureBivector ω), Vec3.normSq_toBiv]
    unfold cayleyVecDenom; cring
  rw [hd]
  apply Cl30Even.ext <;>
    simp only [sand, cayley_gen, cayleyVecFromOmega, cayleyVecNum, Vec3.toBiv,
               Cl30Even.smul, Cl30Even.add, Cl30Even.one, Cl30Even.mul, Cl30Even.rev,
               Vec3.add, Vec3.smul, Vec3.cross, Vec3.dot, Vec3.normSq, CommRing.two] <;>
    cring

theorem cayley_step_eq_cayleyVecFromOmega (m ω : Vec3 F) :
    cayley_step 1 (Vec3.toBiv ω) (Vec3.toBiv m) = Vec3.toBiv (cayleyVecFromOmega m ω) :=
  sand_cayley_gen_eq_cayleyVecFromOmega m ω

/-- **Theorem V2.4(c) (Coincidence of Full Rational Cayley Spinor Lift with Double Vector Step)** —
    Because `cayleySpinor ω = (1 + ω)(1 - ω)⁻¹ = ((1 + ω) / √(1 + ‖ω‖²))²`, its exact
    unit-spinor sandwich `sand (cayleySpinor ω) (toBiv m)` coincides algebraically with
    two applications of the rational vector Cayley rotor update `cayleyVecFromOmega`! -/
theorem sand_cayleySpinor_eq_double_cayleyVecFromOmega (m ω : Vec3 F) :
    sand (cayleySpinor (Vec3.toBiv ω)) (Vec3.toBiv m) =
      Vec3.toBiv (cayleyVecFromOmega (cayleyVecFromOmega m ω) ω) := by
  have hω : IsPureBivector (Vec3.toBiv ω) := Vec3.toBiv_isPureBivector ω
  have hrev_sub : Cl30Even.rev (Cl30Even.sub Cl30Even.one (Vec3.toBiv ω)) =
      cayley_gen 1 (Vec3.toBiv ω) := by
    apply Cl30Even.ext <;>
      simp only [Cl30Even.rev, Cl30Even.sub, Cl30Even.one, cayley_gen,
                 Cl30Even.add, Cl30Even.smul, Vec3.toBiv] <;> cring
  have hg_eq : Cl30Even.add Cl30Even.one (Vec3.toBiv ω) = cayley_gen 1 (Vec3.toBiv ω) := by
    apply Cl30Even.ext <;>
      simp only [cayley_gen, Cl30Even.add, Cl30Even.one, Cl30Even.smul] <;> cring
  have hcs_eq : cayleySpinor (Vec3.toBiv ω) =
      Cl30Even.smul (OrderedField.inv (Cl30Even.normSq (cayley_gen 1 (Vec3.toBiv ω))))
        (Cl30Even.mul (cayley_gen 1 (Vec3.toBiv ω)) (cayley_gen 1 (Vec3.toBiv ω))) := by
    unfold cayleySpinor clInv
    rw [hrev_sub, hg_eq, normSq_sub_one_pure hω, cayley_denom_eq 1 hω]
    apply Cl30Even.ext <;>
      simp only [Cl30Even.mul, Cl30Even.smul] <;>
      (try rw [show (1 : F) + (1 * 1) * Cl30Even.normSq (Vec3.toBiv ω) =
                    1 + Cl30Even.normSq (Vec3.toBiv ω) by cring]) <;>
      cring
  have hstep : ∀ v : Cl30Even F,
      cayley_step 1 (Vec3.toBiv ω) v =
        Cl30Even.smul (OrderedField.inv (Cl30Even.normSq (cayley_gen 1 (Vec3.toBiv ω))))
          (sand (cayley_gen 1 (Vec3.toBiv ω)) v) := fun _ => rfl
  let g := cayley_gen 1 (Vec3.toBiv ω)
  let invD := OrderedField.inv (Cl30Even.normSq g)
  have hsand_smul : ∀ (c : F) (q v : Cl30Even F),
      sand (Cl30Even.smul c q) v = Cl30Even.smul (c * c) (sand q v) := by
    intro c q v
    apply Cl30Even.ext <;> simp only [sand, Cl30Even.mul, Cl30Even.rev, Cl30Even.smul] <;> cring
  have hsand_rhs_smul : ∀ (c : F) (q v : Cl30Even F),
      sand q (Cl30Even.smul c v) = Cl30Even.smul c (sand q v) := by
    intro c q v
    apply Cl30Even.ext <;> simp only [sand, Cl30Even.mul, Cl30Even.rev, Cl30Even.smul] <;> cring
  rw [← cayley_step_eq_cayleyVecFromOmega (cayleyVecFromOmega m ω) ω,
      ← cayley_step_eq_cayleyVecFromOmega m ω, hstep, hstep, hsand_rhs_smul,
      hcs_eq, hsand_smul, sand_mul]
  apply Cl30Even.ext <;> simp only [Cl30Even.smul] <;> cring

/-- Direct `Vec3` norm preservation induced by the `Spin(3)` Cayley spinor lift. -/
theorem sand_cayleySpinor_isometry (m ω : Vec3 F) :
    Cl30Even.normSq (sand (cayleySpinor (Vec3.toBiv ω)) (Vec3.toBiv m)) =
      Vec3.normSq m := by
  rw [sand_isometry_of_unit (cayleySpinor_isUnit_auto (Vec3.toBiv_isPureBivector ω)),
      Vec3.normSq_toBiv]

end CayleySpinorField

/-! ### 5. Theorem V2.5 — Concrete Non-Vacuous Witnesses over `Int` and `RatQ` -/

/-- Concrete `RatQ` helper constant `1/2`. -/
def halfQ : RatQ := OrderedField.inv (CommRing.two RatQ)

/-- Concrete `Int` 3D LLG / Metriplectic witness (`m = (1,0,0), h = (0,1,0), γ = 1, α = 1`). -/
def witnessLLG_Int : GenericSystem Int (Vec3 Int) :=
  genericLLG 1 1 ⟨1, 0, 0⟩ ⟨0, 1, 0⟩

theorem witnessLLG_Int_laws :
    witnessLLG_Int.ip witnessLLG_Int.gradE witnessLLG_Int.zDot = 0 ∧
    0 < witnessLLG_Int.ip witnessLLG_Int.gradS witnessLLG_Int.zDot := by
  constructor
  · exact genericLLG_first_law 1 1 ⟨1, 0, 0⟩ ⟨0, 1, 0⟩
  · apply genericLLG_second_law_strict OrderedCommRing.zero_lt_one
    intro h
    have hz := congrArg Vec3.z h
    simp only [Vec3.cross, Vec3.zero] at hz
    omega

/-- Concrete `RatQ` 3D LLG / Metriplectic witness (`m = (1,0,0), h = (0,1,0), γ = 1, α = 1/2`). -/
def witnessLLG_RatQ : GenericSystem RatQ (Vec3 RatQ) :=
  genericLLG 1 halfQ ⟨1, 0, 0⟩ ⟨0, 1, 0⟩

theorem witnessLLG_RatQ_laws :
    witnessLLG_RatQ.ip witnessLLG_RatQ.gradE witnessLLG_RatQ.zDot = 0 ∧
    0 < witnessLLG_RatQ.ip witnessLLG_RatQ.gradS witnessLLG_RatQ.zDot := by
  constructor
  · exact genericLLG_first_law 1 halfQ ⟨1, 0, 0⟩ ⟨0, 1, 0⟩
  · apply genericLLG_second_law_strict inv_two_pos
    intro h
    have hz := congrArg Vec3.z h
    simp only [Vec3.cross, Vec3.zero] at hz
    have h10 : (1 : RatQ) = 0 := by
      have : (1 : RatQ) * 1 - 0 * 0 = 0 := hz
      rwa [show (1 : RatQ) * 1 - 0 * 0 = 1 by cring] at this
    exact OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_one h10

/-- Concrete `Int` 4D non-diagonal coupled GENERIC witness. -/
def witness4D_Int : GenericSystem Int (Vec4 Int) := genericCoupled4D

theorem witness4D_Int_laws :
    witness4D_Int.ip witness4D_Int.gradE witness4D_Int.zDot = 0 ∧
    0 < witness4D_Int.ip witness4D_Int.gradS witness4D_Int.zDot :=
  ⟨genericCoupled4D_first_law, genericCoupled4D_second_law_pos⟩

/-- Concrete `RatQ` 4D non-diagonal coupled GENERIC witness. -/
def witness4D_RatQ : GenericSystem RatQ (Vec4 RatQ) := genericCoupled4D

theorem witness4D_RatQ_laws :
    witness4D_RatQ.ip witness4D_RatQ.gradE witness4D_RatQ.zDot = 0 ∧
    0 < witness4D_RatQ.ip witness4D_RatQ.gradS witness4D_RatQ.zDot :=
  ⟨genericCoupled4D_first_law, genericCoupled4D_second_law_pos⟩

/-- Concrete `RatQ` multi-step Cayley trajectory witness (`m₀ = (1,0,0), h = (0,1,0), α = 1/2`),
    simultaneously witnessing exact `S²` preservation, monotonic Lyapunov descent, and
    strict geometric chord-distance contraction `ρ = contractionRate 1 (1/2) 0 < 1` for ALL `K`. -/
theorem witnessCayleyTraj_RatQ (K : Nat) :
    let m₀ : Vec3 RatQ := ⟨1, 0, 0⟩
    let h  : Vec3 RatQ := ⟨0, 1, 0⟩
    let α  : RatQ := halfQ
    Vec3.normSq (traj m₀ (fun _ => h) (fun _ => α) K) = 1 ∧
    energy h (traj m₀ (fun _ => h) (fun _ => α) K) ≤ energy h m₀ ∧
    contractionRate 1 α (Vec3.dot m₀ h) < 1 ∧
    Vec3.normSq (Vec3.sub (traj m₀ (fun _ => h) (fun _ => α) K) h) ≤
      powR (contractionRate 1 α (Vec3.dot m₀ h)) K * Vec3.normSq (Vec3.sub m₀ h) := by
  have hm₀ : Vec3.normSq (⟨1, 0, 0⟩ : Vec3 RatQ) = 1 := by
    simp only [Vec3.normSq, Vec3.dot]; cring
  have hh : Vec3.normSq (⟨0, 1, 0⟩ : Vec3 RatQ) = 1 := by
    simp only [Vec3.normSq, Vec3.dot]; cring
  have hα0 : (0 : RatQ) < halfQ := inv_two_pos
  have hα1 : halfQ < 1 := by
    have hmul : halfQ * CommRing.two RatQ = 1 := inv_two_mul_two
    have h2 : halfQ < halfQ + halfQ := by
      have h := OrderedCommRing.add_lt_add_left hα0 halfQ
      rwa [CommRing.add_zero] at h
    have hsum : halfQ + halfQ = 1 := by
      calc halfQ + halfQ = halfQ * CommRing.two RatQ := by simp only [CommRing.two]; cring
        _ = 1 := hmul
    rwa [hsum] at h2
  have hdot0 : Vec3.dot (⟨1, 0, 0⟩ : Vec3 RatQ) ⟨0, 1, 0⟩ = 0 := by
    simp only [Vec3.dot]; cring
  have halign : (-1 : RatQ) < Vec3.dot (⟨1, 0, 0⟩ : Vec3 RatQ) ⟨0, 1, 0⟩ := by
    rw [hdot0]
    have h := OrderedCommRing.add_lt_add_left OrderedCommRing.zero_lt_one (-1 : RatQ)
    rwa [CommRing.add_zero, CommRing.add_left_neg] at h
  exact ⟨traj_stays_on_S2 hm₀ _ _ K,
         traj_energy_descent_unit hm₀ hh
           (fun _ => OrderedCommRing.le_of_lt hα0) (fun _ => OrderedCommRing.le_of_lt hα1) K,
         contractionRate_lt_one hα0 hα1 halign,
         traj_chord_geometric_contraction hm₀ hh hα0 hα1 halign K⟩

/-- Concrete `RatQ` fixed-point witness (`m = (0,1,0), h = (0,1,0)`, arbitrary `α`). -/
theorem witnessFixedPoint_RatQ (α : RatQ) :
    cayleyStep (⟨0, 1, 0⟩ : Vec3 RatQ) ⟨0, 1, 0⟩ α = ⟨0, 1, 0⟩ :=
  cayleyStep_fixed_of_cross_zero (Vec3.cross_self ⟨0, 1, 0⟩) α

/-- Concrete `RatQ` symmetric PSD quadratic coupling operator witness
    (`J(x, y, z) = (x + y, x + y, z)`, non-diagonal and PSD). -/
def witnessQuadOp_RatQ : SymQuadOperator RatQ where
  J := fun u => ⟨u.x + u.y, u.x + u.y, u.z⟩
  J_add := fun u v => by apply Vec3.ext <;> simp only [Vec3.add] <;> cring
  J_neg := fun u => by apply Vec3.ext <;> simp only [Vec3.neg] <;> cring
  J_symm := fun u v => by simp only [Vec3.dot]; cring

theorem witnessQuadOp_RatQ_psd :
    ∀ u : Vec3 RatQ, 0 ≤ Vec3.dot u (witnessQuadOp_RatQ.J u) := by
  intro u
  have heq : Vec3.dot u (witnessQuadOp_RatQ.J u) =
      (u.x + u.y) * (u.x + u.y) + u.z * u.z := by
    simp only [witnessQuadOp_RatQ, Vec3.dot]; cring
  rw [heq]
  exact OrderedCommRing.add_nonneg
    (OrderedCommRing.sq_nonneg (u.x + u.y)) (OrderedCommRing.sq_nonneg u.z)

/-- Concrete `RatQ` `Spin(3)` Cayley spinor lift witness (`ω = (0, 1/2, 1/2)`, `m = (1, 0, 0)`). -/
theorem witnessSpinorLift_RatQ :
    let ω : Vec3 RatQ := ⟨0, halfQ, halfQ⟩
    let m : Vec3 RatQ := ⟨1, 0, 0⟩
    IsUnitSpinor (cayleySpinor (Vec3.toBiv ω)) ∧
    Cl30Even.normSq (sand (cayleySpinor (Vec3.toBiv ω)) (Vec3.toBiv m)) = 1 ∧
    sand (cayleySpinor (Vec3.toBiv ω)) (Vec3.toBiv m) =
      Vec3.toBiv (cayleyVecFromOmega (cayleyVecFromOmega m ω) ω) := by
  have hm : Vec3.normSq (⟨1, 0, 0⟩ : Vec3 RatQ) = 1 := by
    simp only [Vec3.normSq, Vec3.dot]; cring
  exact ⟨cayleySpinor_isUnit_auto (Vec3.toBiv_isPureBivector _),
         by rw [sand_cayleySpinor_isometry, hm],
         sand_cayleySpinor_eq_double_cayleyVecFromOmega _ _⟩

end FrontierLab.MetriplecticV2
