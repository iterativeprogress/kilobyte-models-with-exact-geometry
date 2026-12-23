import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic
import FrontierLab.Cl30Def
import FrontierLab.CliffordMetriplectic
import FrontierLab.GenericMetriplectic

/-!
# Full 8D $\mathrm{Cl}_{3,0}$, Rodrigues–Cayley, Discrete Lyapunov, Cayley–Boris & Contraction
(`FrontierLab.CliffordV2`)

Core Architecture v2 Module 3 (pure Lean 4 `v4.14.0`, zero Mathlib, zero custom axioms).
Covers all 34 theorems specified in `src/lean_theorem_spec.md` §3 (`C1`–`C9` plus `RatQ` witness):
* **C1** — Full 8D $\mathrm{Cl}_{3,0}(R) \cong \mathbb{H}(R[I])$ algebraic laws & exact `Cl30Even` embedding
  via Hamilton dual bivectors `(b1, b2, b3) = (e32, e13, e21)` (fast isomorphism proof — zero 64-term `cring`!)
* **C2** — Grade-1 polar vector & grade-2 axial bivector preservation + parity commutation under `Spin(3)`
* **C3** — Exact Rodrigues–Cayley bare-metal kernel equivalence & step-displacement squared norm
* **C4** — Exact discrete-time quadratic Lyapunov descent, commutator-norm rate & strict inequality
* **C5** — Exact discrete–continuous fixed-point equivalence (`rodriguesCayley h Ω m = m ↔ [m, H] = 0`)
* **C6** — Multi-step telescoping energy bound & `O(1/K)` stationarity guarantee
* **C7** — Conservation-preserving `Operator ⊥ Sparse-Routing` routed Cayley update
* **C8** — Discrete Cayley–Boris time-reversibility, implicit midpoint form, and linear energy conservation
* **C9** — Algebraic Banach fixed-point uniqueness, iterate rate, and residual bound (zero completeness axiom)
* Concrete `RatQ` non-vacuity witness
-/

namespace FrontierLab.CliffordV2

open FrontierLab
open FrontierLab.Cl30Even
open FrontierLab.CliffordMetriplectic
open FrontierLab.GenericMetriplectic

/-! ### C1: Full 8D $\mathrm{Cl}_{3,0}(R)$ via Fast Isomorphism with $\mathbb{H}(R[I])$ -/

/-- Full 8D Clifford algebra `Cl_{3,0}(R)` with oriented bivectors `(e32, e13, e21)`. -/
@[ext]
structure Cl30 (R : Type u) where
  s : R
  v1 : R
  v2 : R
  v3 : R
  b1 : R
  b2 : R
  b3 : R
  p : R

/-- Internal `R[I]` ring (`I² = -1`) turning 8D `Cl30 R` into 4D `Cl30Even (RI R)` so
    associativity, reversion, and grade involution are proved in 1 line with zero 64-term `cring`. -/
private structure RI (R : Type u) where
  re : R
  im : R

private instance RI.instCommRing {R : Type u} [CommRing R] : CommRing (RI R) where
  zero := ⟨0, 0⟩
  one := ⟨1, 0⟩
  add a b := ⟨a.re + b.re, a.im + b.im⟩
  sub a b := ⟨a.re - b.re, a.im - b.im⟩
  neg a := ⟨-a.re, -a.im⟩
  mul a b := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
  add_assoc a b c := by
    show RI.mk ((a.re + b.re) + c.re) ((a.im + b.im) + c.im) =
         RI.mk (a.re + (b.re + c.re)) (a.im + (b.im + c.im))
    congr 1 <;> cring
  add_comm a b := by
    show RI.mk (a.re + b.re) (a.im + b.im) = RI.mk (b.re + a.re) (b.im + a.im)
    congr 1 <;> cring
  zero_add a := by
    show RI.mk (0 + a.re) (0 + a.im) = RI.mk a.re a.im
    congr 1 <;> cring
  add_left_neg a := by
    show RI.mk (-a.re + a.re) (-a.im + a.im) = RI.mk 0 0
    congr 1 <;> cring
  sub_eq_add_neg a b := by
    show RI.mk (a.re - b.re) (a.im - b.im) = RI.mk (a.re + -b.re) (a.im + -b.im)
    congr 1 <;> cring
  mul_assoc a b c := by
    show RI.mk
      ((a.re * b.re - a.im * b.im) * c.re - (a.re * b.im + a.im * b.re) * c.im)
      ((a.re * b.re - a.im * b.im) * c.im + (a.re * b.im + a.im * b.re) * c.re) =
      RI.mk
      (a.re * (b.re * c.re - b.im * c.im) - a.im * (b.re * c.im + b.im * c.re))
      (a.re * (b.re * c.im + b.im * c.re) + a.im * (b.re * c.re - b.im * c.im))
    congr 1 <;> cring
  mul_comm a b := by
    show RI.mk (a.re * b.re - a.im * b.im) (a.re * b.im + a.im * b.re) =
         RI.mk (b.re * a.re - b.im * a.im) (b.re * a.im + b.im * a.re)
    congr 1 <;> cring
  one_mul a := by
    show RI.mk (1 * a.re - 0 * a.im) (1 * a.im + 0 * a.re) = RI.mk a.re a.im
    congr 1 <;> cring
  left_distrib a b c := by
    show RI.mk (a.re * (b.re + c.re) - a.im * (b.im + c.im))
               (a.re * (b.im + c.im) + a.im * (b.re + c.re)) =
         RI.mk ((a.re * b.re - a.im * b.im) + (a.re * c.re - a.im * c.im))
               ((a.re * b.im + a.im * b.re) + (a.re * c.im + a.im * c.re))
    congr 1 <;> cring

namespace Cl30

section Ring

variable {R : Type u} [CommRing R]

/-- Exact 8D geometric product in `Cl_{3,0}(R)` matching §3.1 basis conventions. -/
def mul (a b : Cl30 R) : Cl30 R :=
  ⟨a.s * b.s + a.v1 * b.v1 + a.v2 * b.v2 + a.v3 * b.v3 -
     a.b1 * b.b1 - a.b2 * b.b2 - a.b3 * b.b3 - a.p * b.p,
   a.s * b.v1 + a.v1 * b.s + a.v2 * b.b3 - a.v3 * b.b2 +
     a.b1 * b.p + a.b2 * b.v3 - a.b3 * b.v2 + a.p * b.b1,
   a.s * b.v2 - a.v1 * b.b3 + a.v2 * b.s + a.v3 * b.b1 -
     a.b1 * b.v3 + a.b2 * b.p + a.b3 * b.v1 + a.p * b.b2,
   a.s * b.v3 + a.v1 * b.b2 - a.v2 * b.b1 + a.v3 * b.s +
     a.b1 * b.v2 - a.b2 * b.v1 + a.b3 * b.p + a.p * b.b3,
   a.s * b.b1 - a.v1 * b.p - a.v2 * b.v3 + a.v3 * b.v2 +
     a.b1 * b.s + a.b2 * b.b3 - a.b3 * b.b2 - a.p * b.v1,
   a.s * b.b2 + a.v1 * b.v3 - a.v2 * b.p - a.v3 * b.v1 -
     a.b1 * b.b3 + a.b2 * b.s + a.b3 * b.b1 - a.p * b.v2,
   a.s * b.b3 - a.v1 * b.v2 + a.v2 * b.v1 - a.v3 * b.p +
     a.b1 * b.b2 - a.b2 * b.b1 + a.b3 * b.s - a.p * b.v3,
   a.s * b.p - a.v1 * b.b1 - a.v2 * b.b2 - a.v3 * b.b3 -
     a.b1 * b.v1 - a.b2 * b.v2 - a.b3 * b.v3 + a.p * b.s⟩

def rev (a : Cl30 R) : Cl30 R :=
  ⟨a.s, a.v1, a.v2, a.v3, -a.b1, -a.b2, -a.b3, -a.p⟩

def gradeInv (a : Cl30 R) : Cl30 R :=
  ⟨a.s, -a.v1, -a.v2, -a.v3, a.b1, a.b2, a.b3, -a.p⟩

def embedEven (q : Cl30Even R) : Cl30 R :=
  ⟨q.s, 0, 0, 0, q.x, q.y, q.z, 0⟩

def IsPolarVec (a : Cl30 R) : Prop :=
  a.s = 0 ∧ a.b1 = 0 ∧ a.b2 = 0 ∧ a.b3 = 0 ∧ a.p = 0

def IsAxialBivec (a : Cl30 R) : Prop :=
  a.s = 0 ∧ a.v1 = 0 ∧ a.v2 = 0 ∧ a.v3 = 0 ∧ a.p = 0

def vecNormSq (a : Cl30 R) : R :=
  a.v1 * a.v1 + a.v2 * a.v2 + a.v3 * a.v3

def bivecNormSq (a : Cl30 R) : R :=
  a.b1 * a.b1 + a.b2 * a.b2 + a.b3 * a.b3

def pseudoscalar : Cl30 R :=
  ⟨0, 0, 0, 0, 0, 0, 0, 1⟩

def sandwich (r x : Cl30 R) : Cl30 R :=
  mul (mul r x) (rev r)

private def toHQ (a : Cl30 R) : Cl30Even (RI R) :=
  ⟨⟨a.s, a.p⟩, ⟨a.b1, a.v1⟩, ⟨a.b2, a.v2⟩, ⟨a.b3, a.v3⟩⟩

private def ofHQ (q : Cl30Even (RI R)) : Cl30 R :=
  ⟨q.s.re, q.x.im, q.y.im, q.z.im, q.x.re, q.y.re, q.z.re, q.s.im⟩

private theorem ofHQ_toHQ {S : Type u} (a : Cl30 S) : ofHQ (toHQ a) = a := rfl

private theorem toHQ_mul (a b : Cl30 R) :
    toHQ (mul a b) = Cl30Even.mul (toHQ a) (toHQ b) := by
  apply Cl30Even.ext <;>
    (show RI.mk _ _ = RI.mk _ _; congr 1 <;>
      dsimp only [toHQ, mul, Cl30Even.mul, HAdd.hAdd, HSub.hSub, HMul.hMul,
                  Add.add, Sub.sub, Mul.mul, RI.instCommRing] <;> cring)

private theorem toHQ_rev (a : Cl30 R) :
    toHQ (rev a) =
      let q := Cl30Even.rev (toHQ a)
      ⟨⟨q.s.re, -q.s.im⟩, ⟨q.x.re, -q.x.im⟩, ⟨q.y.re, -q.y.im⟩, ⟨q.z.re, -q.z.im⟩⟩ := by
  apply Cl30Even.ext <;>
    (show RI.mk _ _ = RI.mk _ _; congr 1 <;>
      dsimp only [toHQ, rev, Cl30Even.rev, Neg.neg, RI.instCommRing] <;> cring)

private theorem toHQ_gradeInv (a : Cl30 R) :
    toHQ (gradeInv a) =
      let q := toHQ a
      ⟨⟨q.s.re, -q.s.im⟩, ⟨q.x.re, -q.x.im⟩, ⟨q.y.re, -q.y.im⟩, ⟨q.z.re, -q.z.im⟩⟩ := rfl

end Ring

end Cl30

/-- **Theorem C1**: Full 8D `Cl_{3,0}` associativity (1-line proof via `H(R[I])` isomorphism!). -/
theorem cl30_mul_assoc {R : Type u} [CommRing R] (a b c : Cl30 R) :
    Cl30.mul (Cl30.mul a b) c = Cl30.mul a (Cl30.mul b c) := by
  have h : Cl30.toHQ (Cl30.mul (Cl30.mul a b) c) =
           Cl30.toHQ (Cl30.mul a (Cl30.mul b c)) := by
    rw [Cl30.toHQ_mul, Cl30.toHQ_mul, Cl30.toHQ_mul, Cl30.toHQ_mul]
    exact mul_assoc_cl (Cl30.toHQ a) (Cl30.toHQ b) (Cl30.toHQ c)
  have := congrArg Cl30.ofHQ h
  simpa only [Cl30.ofHQ_toHQ] using this

/-- **Theorem C1**: Reversion is an anti-automorphism of full 8D `Cl_{3,0}(R)`. -/
theorem cl30_rev_mul {R : Type u} [CommRing R] (a b : Cl30 R) :
    Cl30.rev (Cl30.mul a b) = Cl30.mul (Cl30.rev b) (Cl30.rev a) := by
  let conjQ : Cl30Even (RI R) → Cl30Even (RI R) := fun q =>
    ⟨⟨q.s.re, -q.s.im⟩, ⟨q.x.re, -q.x.im⟩, ⟨q.y.re, -q.y.im⟩, ⟨q.z.re, -q.z.im⟩⟩
  have hconj_mul : ∀ x y : Cl30Even (RI R),
      conjQ (Cl30Even.mul x y) = Cl30Even.mul (conjQ x) (conjQ y) := by
    intro x y
    apply Cl30Even.ext <;>
      (show RI.mk _ _ = RI.mk _ _; congr 1 <;>
        dsimp only [conjQ, Cl30Even.mul, HAdd.hAdd, HSub.hSub, HMul.hMul,
                    Add.add, Sub.sub, Mul.mul, RI.instCommRing] <;> cring)
  have h : Cl30.toHQ (Cl30.rev (Cl30.mul a b)) =
           Cl30.toHQ (Cl30.mul (Cl30.rev b) (Cl30.rev a)) := by
    rw [Cl30.toHQ_rev, Cl30.toHQ_mul, Cl30.toHQ_mul, Cl30.toHQ_rev, Cl30.toHQ_rev]
    show conjQ (Cl30Even.rev (Cl30Even.mul (Cl30.toHQ a) (Cl30.toHQ b))) =
         Cl30Even.mul (conjQ (Cl30Even.rev (Cl30.toHQ b))) (conjQ (Cl30Even.rev (Cl30.toHQ a)))
    rw [rev_mul, hconj_mul]
  have := congrArg Cl30.ofHQ h
  simpa only [Cl30.ofHQ_toHQ] using this

/-- **Theorem C1**: Grade involution is an automorphism of full 8D `Cl_{3,0}(R)`. -/
theorem cl30_gradeInv_mul {R : Type u} [CommRing R] (a b : Cl30 R) :
    Cl30.gradeInv (Cl30.mul a b) = Cl30.mul (Cl30.gradeInv a) (Cl30.gradeInv b) := by
  let conjQ : Cl30Even (RI R) → Cl30Even (RI R) := fun q =>
    ⟨⟨q.s.re, -q.s.im⟩, ⟨q.x.re, -q.x.im⟩, ⟨q.y.re, -q.y.im⟩, ⟨q.z.re, -q.z.im⟩⟩
  have hconj_mul : ∀ x y : Cl30Even (RI R),
      conjQ (Cl30Even.mul x y) = Cl30Even.mul (conjQ x) (conjQ y) := by
    intro x y
    apply Cl30Even.ext <;>
      (show RI.mk _ _ = RI.mk _ _; congr 1 <;>
        dsimp only [conjQ, Cl30Even.mul, HAdd.hAdd, HSub.hSub, HMul.hMul,
                    Add.add, Sub.sub, Mul.mul, RI.instCommRing] <;> cring)
  have h : Cl30.toHQ (Cl30.gradeInv (Cl30.mul a b)) =
           Cl30.toHQ (Cl30.mul (Cl30.gradeInv a) (Cl30.gradeInv b)) := by
    rw [Cl30.toHQ_gradeInv, Cl30.toHQ_mul, Cl30.toHQ_mul,
        Cl30.toHQ_gradeInv, Cl30.toHQ_gradeInv]
    exact hconj_mul (Cl30.toHQ a) (Cl30.toHQ b)
  have := congrArg Cl30.ofHQ h
  simpa only [Cl30.ofHQ_toHQ] using this

theorem cl30_pseudoscalar_sq {R : Type u} [CommRing R] :
    Cl30.mul (Cl30.pseudoscalar : Cl30 R) Cl30.pseudoscalar = ⟨-1, 0, 0, 0, 0, 0, 0, 0⟩ := by
  apply Cl30.ext <;> simp only [Cl30.mul, Cl30.pseudoscalar] <;> cring

theorem cl30_pseudoscalar_central {R : Type u} [CommRing R] (a : Cl30 R) :
    Cl30.mul Cl30.pseudoscalar a = Cl30.mul a Cl30.pseudoscalar := by
  apply Cl30.ext <;> simp only [Cl30.mul, Cl30.pseudoscalar] <;> cring

theorem cl30_embedEven_mul {R : Type u} [CommRing R] (a b : Cl30Even R) :
    Cl30.mul (Cl30.embedEven a) (Cl30.embedEven b) = Cl30.embedEven (Cl30Even.mul a b) := by
  apply Cl30.ext <;> simp only [Cl30.mul, Cl30.embedEven, Cl30Even.mul] <;> cring

theorem cl30_embedEven_rev {R : Type u} [CommRing R] (a : Cl30Even R) :
    Cl30.rev (Cl30.embedEven a) = Cl30.embedEven (Cl30Even.rev a) := by
  apply Cl30.ext <;> simp only [Cl30.rev, Cl30.embedEven, Cl30Even.rev] <;> cring

/-! ### C2: Polar Vector & Axial Bivector Preservation + Parity Commutation -/

/-- **Theorem C2**: `Spin(3)` rotor sandwich preserves grade-1 polar vectors and scales norm by `‖r‖⁴`. -/
theorem cl30_rotor_preserves_polar {R : Type u} [CommRing R] (r : Cl30Even R) {v : Cl30 R}
    (hv : Cl30.IsPolarVec v) :
    Cl30.IsPolarVec (Cl30.sandwich (Cl30.embedEven r) v) ∧
    Cl30.vecNormSq (Cl30.sandwich (Cl30.embedEven r) v) =
      (Cl30Even.normSq r * Cl30Even.normSq r) * Cl30.vecNormSq v := by
  obtain ⟨hs, hb1, hb2, hb3, hp⟩ := hv
  let rRe : Cl30Even R := r
  let vVec : Cl30Even R := ⟨0, v.v1, v.v2, v.v3⟩
  let q := Cl30Even.mul (Cl30Even.mul rRe vVec) (Cl30Even.rev rRe)
  have hres : Cl30.sandwich (Cl30.embedEven r) v = ⟨0, q.x, q.y, q.z, 0, 0, 0, 0⟩ := by
    apply Cl30.ext <;>
      simp only [Cl30.sandwich, Cl30.mul, Cl30.embedEven, Cl30.rev,
                 q, rRe, vVec, Cl30Even.mul, Cl30Even.rev, hs, hb1, hb2, hb3, hp] <;> cring
  rw [hres]
  refine ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, ?_⟩
  have hqs : q.s = 0 := by
    simp only [q, rRe, vVec, Cl30Even.mul, Cl30Even.rev]; cring
  have hnorm : Cl30Even.normSq q = (Cl30Even.normSq r * Cl30Even.normSq r) * Cl30Even.normSq vVec := by
    unfold q
    rw [normSq_mul, normSq_mul, normSq_rev]
    cring
  rw [normSq_eq q, hqs, normSq_eq vVec] at hnorm
  simp only [vVec, CommRing.zero_mul, CommRing.zero_add] at hnorm
  simpa only [Cl30.vecNormSq] using hnorm

/-- **Theorem C2**: `Spin(3)` rotor sandwich preserves grade-2 axial bivectors and scales norm by `‖r‖⁴`. -/
theorem cl30_rotor_preserves_axial {R : Type u} [CommRing R] (r : Cl30Even R) {b : Cl30 R}
    (hb : Cl30.IsAxialBivec b) :
    Cl30.IsAxialBivec (Cl30.sandwich (Cl30.embedEven r) b) ∧
    Cl30.bivecNormSq (Cl30.sandwich (Cl30.embedEven r) b) =
      (Cl30Even.normSq r * Cl30Even.normSq r) * Cl30.bivecNormSq b := by
  obtain ⟨hs, hv1, hv2, hv3, hp⟩ := hb
  let bEven : Cl30Even R := ⟨0, b.b1, b.b2, b.b3⟩
  let q := Cl30Even.mul (Cl30Even.mul r bEven) (Cl30Even.rev r)
  have hres : Cl30.sandwich (Cl30.embedEven r) b = Cl30.embedEven q := by
    apply Cl30.ext <;>
      simp only [Cl30.sandwich, Cl30.mul, Cl30.embedEven, Cl30.rev,
                 q, bEven, Cl30Even.mul, Cl30Even.rev, hs, hv1, hv2, hv3, hp] <;> cring
  rw [hres]
  have hqs : q.s = 0 := by
    simp only [q, bEven, Cl30Even.mul, Cl30Even.rev]; cring
  refine ⟨⟨hqs, rfl, rfl, rfl, rfl⟩, ?_⟩
  have hnorm : Cl30Even.normSq q = (Cl30Even.normSq r * Cl30Even.normSq r) * Cl30Even.normSq bEven := by
    unfold q
    rw [normSq_mul, normSq_mul, normSq_rev]
    cring
  rw [normSq_eq q, hqs, normSq_eq bEven] at hnorm
  simp only [bEven, CommRing.zero_mul, CommRing.zero_add] at hnorm
  simpa only [Cl30.bivecNormSq, Cl30.embedEven] using hnorm

theorem cl30_rotor_unit_norm_polar_axial {R : Type u} [CommRing R] (r : Cl30Even R)
    (hr : Cl30Even.normSq r = 1) {v b : Cl30 R}
    (hv : Cl30.IsPolarVec v) (hb : Cl30.IsAxialBivec b) :
    Cl30.vecNormSq (Cl30.sandwich (Cl30.embedEven r) v) = Cl30.vecNormSq v ∧
    Cl30.bivecNormSq (Cl30.sandwich (Cl30.embedEven r) b) = Cl30.bivecNormSq b := by
  refine ⟨?_, ?_⟩
  · rw [(cl30_rotor_preserves_polar r hv).2, hr, CommRing.one_mul, CommRing.one_mul]
  · rw [(cl30_rotor_preserves_axial r hb).2, hr, CommRing.one_mul, CommRing.one_mul]

theorem cl30_parity_commutes_rotor {R : Type u} [CommRing R] (r : Cl30Even R) (x : Cl30 R) :
    Cl30.gradeInv (Cl30.sandwich (Cl30.embedEven r) x) =
    Cl30.sandwich (Cl30.embedEven r) (Cl30.gradeInv x) := by
  unfold Cl30.sandwich
  rw [cl30_gradeInv_mul, cl30_gradeInv_mul]
  have h1 : Cl30.gradeInv (Cl30.embedEven r) = Cl30.embedEven r := by
    apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.embedEven] <;> cring
  have h2 : Cl30.gradeInv (Cl30.rev (Cl30.embedEven r)) = Cl30.rev (Cl30.embedEven r) := by
    apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.rev, Cl30.embedEven] <;> cring
  rw [h1, h2]

/-! ### C3: Fast Square-Root-Free Rodrigues–Cayley Kernel Equivalence -/

/-- 3D vector representation `R × R × R` corresponding to pure bivectors `(0, x, y, z)`. -/
abbrev Vec3 (R : Type u) := R × R × R

def cross3 {R : Type u} [CommRing R] (u v : Vec3 R) : Vec3 R :=
  (u.2.1 * v.2.2 - u.2.2 * v.2.1,
   u.2.2 * v.1 - u.1 * v.2.2,
   u.1 * v.2.1 - u.2.1 * v.1)

def dot3 {R : Type u} [CommRing R] (u v : Vec3 R) : R :=
  u.1 * v.1 + u.2.1 * v.2.1 + u.2.2 * v.2.2

def ofVec3 {R : Type u} [CommRing R] (v : Vec3 R) : Cl30Even R := ⟨0, v.1, v.2.1, v.2.2⟩
def toVec3 {R : Type u} (a : Cl30Even R) : Vec3 R := (a.x, a.y, a.z)

def applyMat3 {R : Type u} [CommRing R] (J : Mat R 3 3) (v : Vec3 R) : Vec3 R :=
  let u : Vec R 3 := fun i =>
    match i.val with | 0 => v.1 | 1 => v.2.1 | _ => v.2.2
  let w := matVec J u
  (w ⟨0, by omega⟩, w ⟨1, by omega⟩, w ⟨2, by omega⟩)

def effField {R : Type u} [CommRing R] (J : Mat R 3 3) (hext m : Vec3 R) : Vec3 R :=
  let jm := applyMat3 J m
  (jm.1 + hext.1, jm.2.1 + hext.2.1, jm.2.2 + hext.2.2)

/-- Fast square-root-free Rodrigues–Cayley step. -/
def rodriguesCayley {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) : Vec3 R :=
  let dInv := OrderedField.inv (1 + (h * h) * dot3 w w)
  let c := ((1 : R) + 1) * h * dInv
  let wxm := cross3 w m
  let wxwxm := cross3 w wxm
  (m.1 + c * (wxm.1 + h * wxwxm.1),
   m.2.1 + c * (wxm.2.1 + h * wxwxm.2.1),
   m.2.2 + c * (wxm.2.2 + h * wxwxm.2.2))

/-- Compact 18-mul fused Rodrigues–Cayley form. -/
def rodriguesCayleyCompact {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) : Vec3 R :=
  let dInv := OrderedField.inv (1 + (h * h) * dot3 w w)
  let a := 1 - (h * h) * dot3 w w
  let b := ((1 : R) + 1) * (h * h) * dot3 w m
  let g := ((1 : R) + 1) * h
  let wxm := cross3 w m
  ((a * m.1 + b * w.1 + g * wxm.1) * dInv,
   (a * m.2.1 + b * w.2.1 + g * wxm.2.1) * dInv,
   (a * m.2.2 + b * w.2.2 + g * wxm.2.2) * dInv)

private theorem dot3_nonneg {R : Type u} [OrderedCommRing R] (u : Vec3 R) : 0 ≤ dot3 u u :=
  OrderedCommRing.add_nonneg
    (OrderedCommRing.add_nonneg (OrderedCommRing.sq_nonneg u.1) (OrderedCommRing.sq_nonneg u.2.1))
    (OrderedCommRing.sq_nonneg u.2.2)

private theorem dot3_eq_zero_iff {R : Type u} [OrderedCommRing R] (u : Vec3 R) :
    dot3 u u = 0 ↔ u = (0, 0, 0) := by
  constructor
  · intro h
    unfold dot3 at h
    have h1 := OrderedCommRing.sq_nonneg u.1
    have h2 := OrderedCommRing.sq_nonneg u.2.1
    have h3 := OrderedCommRing.sq_nonneg u.2.2
    obtain ⟨h12, h30⟩ := OrderedCommRing.add_eq_zero_of_nonneg (OrderedCommRing.add_nonneg h1 h2) h3 h
    obtain ⟨h10, h20⟩ := OrderedCommRing.add_eq_zero_of_nonneg h1 h2 h12
    rcases u with ⟨x, y, z⟩
    dsimp only at h10 h20 h30
    rw [OrderedCommRing.sq_eq_zero_iff.mp h10, OrderedCommRing.sq_eq_zero_iff.mp h20,
        OrderedCommRing.sq_eq_zero_iff.mp h30]
  · intro h; rw [h]; simp only [dot3]; cring

private theorem cayley_d_pos {R : Type u} [OrderedField R] (h : R) (w : Vec3 R) :
    0 < 1 + (h * h) * dot3 w w :=
  OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
    (OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg h) (dot3_nonneg w))

private theorem cayley_d_ne_zero {R : Type u} [OrderedField R] (h : R) (w : Vec3 R) :
    1 + (h * h) * dot3 w w ≠ 0 :=
  OrderedCommRing.ne_of_gt (cayley_d_pos h w)

/-- **Theorem C3**: Exact equivalence between `Cl⁺(3,0)` Cayley rotor sandwich and
    square-root-free `rodriguesCayley`. -/
theorem cayley_rodrigues_equiv {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    cayley_step h (ofVec3 w) (ofVec3 m) = ofVec3 (rodriguesCayley h w m) := by
  have hd_eq : Cl30Even.normSq (cayley_gen h (ofVec3 w)) = 1 + (h * h) * dot3 w w := by
    rw [cayley_denom_eq h (show IsPureBivector (ofVec3 w) from rfl), normSq_eq]
    simp only [ofVec3, dot3]; cring
  have hinv : OrderedField.inv (1 + (h * h) * dot3 w w) * (1 + (h * h) * dot3 w w) = 1 :=
    OrderedField.inv_mul_cancel (cayley_d_ne_zero h w)
  have hcomp : ∀ (x y : R), x + ((1 : R) + 1) * h * OrderedField.inv (1 + (h * h) * dot3 w w) * y =
      OrderedField.inv (1 + (h * h) * dot3 w w) *
        ((1 + (h * h) * dot3 w w) * x + ((1 : R) + 1) * h * y) := by
    intro x y
    calc x + ((1 : R) + 1) * h * OrderedField.inv (1 + (h * h) * dot3 w w) * y
        = (OrderedField.inv (1 + (h * h) * dot3 w w) * (1 + (h * h) * dot3 w w)) * x +
            OrderedField.inv (1 + (h * h) * dot3 w w) * (((1 : R) + 1) * h * y) := by
            rw [hinv, CommRing.one_mul]; cring
      _ = OrderedField.inv (1 + (h * h) * dot3 w w) *
            ((1 + (h * h) * dot3 w w) * x + ((1 : R) + 1) * h * y) := by cring
  unfold cayley_step
  rw [hd_eq]
  apply Cl30Even.ext
  · simp only [cayley_gen, ofVec3, Cl30Even.smul, Cl30Even.add, Cl30Even.one,
               Cl30Even.mul, Cl30Even.rev]; cring
  · dsimp only [rodriguesCayley, ofVec3, Cl30Even.smul, Cl30Even.add, Cl30Even.one,
                Cl30Even.mul, Cl30Even.rev, cayley_gen]
    rw [hcomp]
    congr 1
    simp only [dot3, cross3]; cring
  · dsimp only [rodriguesCayley, ofVec3, Cl30Even.smul, Cl30Even.add, Cl30Even.one,
                Cl30Even.mul, Cl30Even.rev, cayley_gen]
    rw [hcomp]
    congr 1
    simp only [dot3, cross3]; cring
  · dsimp only [rodriguesCayley, ofVec3, Cl30Even.smul, Cl30Even.add, Cl30Even.one,
                Cl30Even.mul, Cl30Even.rev, cayley_gen]
    rw [hcomp]
    congr 1
    simp only [dot3, cross3]; cring

/-- **Theorem C3**: Exact equivalence of the two fused Rodrigues–Cayley formulations. -/
theorem cayley_rodrigues_compact_equiv {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    rodriguesCayley h w m = rodriguesCayleyCompact h w m := by
  have hinv : OrderedField.inv (1 + (h * h) * dot3 w w) * (1 + (h * h) * dot3 w w) = 1 :=
    OrderedField.inv_mul_cancel (cayley_d_ne_zero h w)
  have hcomp : ∀ (x y z : R),
      x + ((1 : R) + 1) * h * OrderedField.inv (1 + (h * h) * dot3 w w) * y =
      z * OrderedField.inv (1 + (h * h) * dot3 w w) ↔
      (1 + (h * h) * dot3 w w) * x + ((1 : R) + 1) * h * y = z := by
    intro x y z
    constructor
    · intro hEq
      have h1 := congrArg ((1 + (h * h) * dot3 w w) * ·) hEq
      dsimp only at h1
      have hinvR : (1 + (h * h) * dot3 w w) * OrderedField.inv (1 + (h * h) * dot3 w w) = 1 :=
        OrderedField.mul_inv_cancel (cayley_d_ne_zero h w)
      have hL : (1 + (h * h) * dot3 w w) *
          (x + ((1 : R) + 1) * h * OrderedField.inv (1 + (h * h) * dot3 w w) * y) =
          (1 + (h * h) * dot3 w w) * x + ((1 : R) + 1) * h * y := by
        calc (1 + (h * h) * dot3 w w) *
              (x + ((1 : R) + 1) * h * OrderedField.inv (1 + (h * h) * dot3 w w) * y)
            = (1 + (h * h) * dot3 w w) * x +
                ((1 + (h * h) * dot3 w w) * OrderedField.inv (1 + (h * h) * dot3 w w)) *
                (((1 : R) + 1) * h * y) := by cring
          _ = _ := by rw [hinvR, CommRing.one_mul]
      have hR : (1 + (h * h) * dot3 w w) * (z * OrderedField.inv (1 + (h * h) * dot3 w w)) = z := by
        calc _ = ((1 + (h * h) * dot3 w w) * OrderedField.inv (1 + (h * h) * dot3 w w)) * z := by cring
          _ = z := by rw [hinvR, CommRing.one_mul]
      rwa [hL, hR] at h1
    · intro hEq
      rw [← hEq]
      calc x + ((1 : R) + 1) * h * OrderedField.inv (1 + (h * h) * dot3 w w) * y
          = (OrderedField.inv (1 + (h * h) * dot3 w w) * (1 + (h * h) * dot3 w w)) * x +
              OrderedField.inv (1 + (h * h) * dot3 w w) * (((1 : R) + 1) * h * y) := by
              rw [hinv, CommRing.one_mul]; cring
        _ = ((1 + (h * h) * dot3 w w) * x + ((1 : R) + 1) * h * y) *
              OrderedField.inv (1 + (h * h) * dot3 w w) := by cring
  rcases m with ⟨mx, my, mz⟩
  apply Prod.ext
  · exact (hcomp mx _ _).mpr (by simp only [dot3, cross3]; cring)
  · apply Prod.ext
    · exact (hcomp my _ _).mpr (by simp only [dot3, cross3]; cring)
    · exact (hcomp mz _ _).mpr (by simp only [dot3, cross3]; cring)

theorem cayley_rodrigues_equiv_ratQ (h : RatQ) (w m : Vec3 RatQ) :
    cayley_step h (ofVec3 w) (ofVec3 m) = ofVec3 (rodriguesCayley h w m) ∧
    rodriguesCayley h w m = rodriguesCayleyCompact h w m :=
  ⟨cayley_rodrigues_equiv h w m, cayley_rodrigues_compact_equiv h w m⟩

/-- Exact step-displacement squared norm (denominator to power 1, not 2!). -/
theorem cayley_step_diff_normSq {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    let m' := rodriguesCayley h w m
    let Δ := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
    dot3 Δ Δ = OrderedField.div
      ((((1 : R) + 1) * ((1 : R) + 1)) * (h * h) * dot3 (cross3 w m) (cross3 w m))
      (1 + (h * h) * dot3 w w) := by
  let d := 1 + (h * h) * dot3 w w
  let dInv := OrderedField.inv d
  let wxm := cross3 w m
  let wxwxm := cross3 w wxm
  have hinv : d * dInv = 1 := OrderedField.mul_inv_cancel (cayley_d_ne_zero h w)
  have hnorm_sum : dot3 wxm wxm + (h * h) * dot3 wxwxm wxwxm = d * dot3 wxm wxm := by
    have hperp : dot3 wxwxm wxwxm = dot3 w w * dot3 wxm wxm := by
      simp only [wxwxm, wxm, dot3, cross3]; cring
    rw [hperp]
    have hd := CommRing.right_distrib (1 : R) ((h * h) * dot3 w w) (dot3 wxm wxm)
    rw [CommRing.one_mul] at hd
    rw [← CommRing.mul_assoc]
    exact hd.symm
  have horth : dot3 wxm wxwxm = 0 := by
    simp only [wxwxm, dot3, cross3]; cring
  have hsq : dot3 (wxm.1 + h * wxwxm.1, wxm.2.1 + h * wxwxm.2.1, wxm.2.2 + h * wxwxm.2.2)
                  (wxm.1 + h * wxwxm.1, wxm.2.1 + h * wxwxm.2.1, wxm.2.2 + h * wxwxm.2.2) =
      d * dot3 wxm wxm := by
    have hexp : ∀ (a b : Vec3 R),
        dot3 (a.1 + h * b.1, a.2.1 + h * b.2.1, a.2.2 + h * b.2.2)
             (a.1 + h * b.1, a.2.1 + h * b.2.1, a.2.2 + h * b.2.2) =
        dot3 a a + ((1 : R) + 1) * h * dot3 a b + (h * h) * dot3 b b := by
      intro a b; simp only [dot3]; cring
    rw [hexp, horth, CommRing.mul_zero, CommRing.add_zero, hnorm_sum]
  dsimp only [rodriguesCayley, OrderedField.div]
  have hsub : ∀ (a b : R), (a + b) - a = b := fun a b => by cring
  simp only [hsub]
  have hfac : ∀ (c x y z : R),
      dot3 (c * x, c * y, c * z) (c * x, c * y, c * z) = (c * c) * dot3 (x, y, z) (x, y, z) := by
    intro c x y z; simp only [dot3]; cring
  rw [hfac]
  have hsq' : dot3 ((cross3 w m).1 + h * (cross3 w (cross3 w m)).1,
                    (cross3 w m).2.1 + h * (cross3 w (cross3 w m)).2.1,
                    (cross3 w m).2.2 + h * (cross3 w (cross3 w m)).2.2)
                   ((cross3 w m).1 + h * (cross3 w (cross3 w m)).1,
                    (cross3 w m).2.1 + h * (cross3 w (cross3 w m)).2.1,
                    (cross3 w m).2.2 + h * (cross3 w (cross3 w m)).2.2) =
      d * dot3 wxm wxm := hsq
  rw [hsq']
  change ((((1 : R) + 1) * h * dInv) * (((1 : R) + 1) * h * dInv)) * (d * dot3 wxm wxm) =
         ((((1 : R) + 1) * ((1 : R) + 1)) * (h * h) * dot3 wxm wxm) * dInv
  calc ((((1 : R) + 1) * h * dInv) * (((1 : R) + 1) * h * dInv)) * (d * dot3 wxm wxm)
      = (d * dInv) * (((((1 : R) + 1) * ((1 : R) + 1)) * (h * h) * dot3 wxm wxm) * dInv) := by cring
    _ = _ := by rw [hinv, CommRing.one_mul]

/-! ### C4: Discrete-Time Quadratic Lyapunov Descent -/

/-- Combined gyro + Gilbert bivector generator `Ω = γ H + α (M × H)`. -/
def llgOmega {R : Type u} [CommRing R] (γ α : R) (H m : Vec3 R) : Vec3 R :=
  let mxh := cross3 m H
  (γ * H.1 + α * mxh.1, γ * H.2.1 + α * mxh.2.1, γ * H.2.2 + α * mxh.2.2)

theorem normSq_comm_eq_four_cross {R : Type u} [CommRing R] (m H : Vec3 R) :
    Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 H)) =
      ((1 : R) + 1) * ((1 : R) + 1) * dot3 (cross3 m H) (cross3 m H) := by
  simp only [Cl30Even.normSq, Cl30Even.ip, Cl30Even.comm, Cl30Even.sub, Cl30Even.mul,
             Cl30Even.rev, ofVec3, dot3, cross3]
  cring

theorem llgOmega_cross_normSq {R : Type u} [CommRing R] (γ α : R) (H m : Vec3 R) :
    dot3 (cross3 (llgOmega γ α H m) m) (cross3 (llgOmega γ α H m) m) =
      (γ * γ + α * α * dot3 m m) * dot3 (cross3 m H) (cross3 m H) := by
  simp only [llgOmega, dot3, cross3]
  cring

/-- Exact discrete work identity (gyro parameter `γ` cancels out identically!). -/
theorem cayley_llg_linear_work_eq {R : Type u} [OrderedField R] (h γ α : R) (H m : Vec3 R) :
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    let Δ := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
    dot3 H Δ =
      OrderedField.div
        (((1 : R) + 1) * h * α * (1 - h * α * dot3 m H) * dot3 (cross3 m H) (cross3 m H))
        (1 + (h * h) * dot3 w w) := by
  let w := llgOmega γ α H m
  let wxm := cross3 w m
  let wxwxm := cross3 w wxm
  have h1 : dot3 H wxm = α * dot3 (cross3 m H) (cross3 m H) := by
    have hp : ∀ (γ₀ α₀ : R) (H₀ m₀ : Vec3 R),
        dot3 H₀ (cross3 (llgOmega γ₀ α₀ H₀ m₀) m₀) = α₀ * dot3 (cross3 m₀ H₀) (cross3 m₀ H₀) := by
      intro γ₀ α₀ H₀ m₀; simp only [llgOmega, dot3, cross3]; cring
    exact hp γ α H m
  have h2 : dot3 H wxwxm = -(α * α * dot3 m H * dot3 (cross3 m H) (cross3 m H)) := by
    have hp : ∀ (γ₀ α₀ : R) (H₀ m₀ : Vec3 R),
        dot3 H₀ (cross3 (llgOmega γ₀ α₀ H₀ m₀) (cross3 (llgOmega γ₀ α₀ H₀ m₀) m₀)) =
          -(α₀ * α₀ * dot3 m₀ H₀ * dot3 (cross3 m₀ H₀) (cross3 m₀ H₀)) := by
      intro γ₀ α₀ H₀ m₀; simp only [llgOmega, dot3, cross3]; cring
    exact hp γ α H m
  dsimp only [rodriguesCayley, OrderedField.div]
  have hsub : ∀ (a b : R), (a + b) - a = b := fun a b => by cring
  simp only [hsub]
  have hlin : ∀ (c : R) (a b : Vec3 R),
      dot3 H (c * (a.1 + h * b.1), c * (a.2.1 + h * b.2.1), c * (a.2.2 + h * b.2.2)) =
        c * (dot3 H a + h * dot3 H b) := by
    intro c a b; simp only [dot3]; cring
  rw [hlin, show dot3 H (cross3 w m) = α * dot3 (cross3 m H) (cross3 m H) from h1,
      show dot3 H (cross3 w (cross3 w m)) = -(α * α * dot3 m H * dot3 (cross3 m H) (cross3 m H)) from h2]
  have hfin : ∀ (A B C D E : R),
      ((1 + 1) * A * E) * (B * C + A * -(B * B * D * C)) =
        ((1 + 1) * A * B * (1 - A * B * D) * C) * E := fun _ _ _ _ _ => by cring
  exact hfin h α (dot3 (cross3 m H) (cross3 m H)) (dot3 m H) (OrderedField.inv (1 + (h * h) * dot3 w w))

/-- Quadratic free energy `F(m) = -(1/2) ⟨m, J m⟩ - ⟨h_ext, m⟩`. -/
def freeEnergyQuad {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hext m : Vec3 R) : R :=
  let half := OrderedField.inv ((1 : R) + 1)
  (-(half * dot3 m (applyMat3 J m))) - dot3 hext m

private theorem dot3_applyMat3_eq {R : Type u} [CommRing R] (J : Mat R 3 3) (u v : Vec3 R) :
    dot3 u (applyMat3 J v) =
      dotVec (fun i : Fin 3 => match i.val with | 0 => u.1 | 1 => u.2.1 | _ => u.2.2)
        (matVec J (fun i : Fin 3 => match i.val with | 0 => v.1 | 1 => v.2.1 | _ => v.2.2)) := by
  simp only [dot3, applyMat3, dotVec, finSum, Fin.succ]
  cring

private theorem freeEnergyQuad_diff {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m m' : Vec3 R) :
    let Δ := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
    freeEnergyQuad J hext m' - freeEnergyQuad J hext m =
      -(dot3 (effField J hext m) Δ) - OrderedField.inv ((1 : R) + 1) * dot3 Δ (applyMat3 J Δ) := by
  have htwo : OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1) = 1 :=
    OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two)
  have hsym_pair : ∀ (u v : Vec3 R), dot3 u (applyMat3 J v) = dot3 v (applyMat3 J u) := by
    intro u v
    rw [dot3_applyMat3_eq, dot3_applyMat3_eq, dotVec_matVec_transpose, dotVec_comm]
    have ht : transpose J = J := by funext i j; exact (hSym i j).symm
    rw [ht]
  have hadd : ∀ (a b : Vec3 R),
      applyMat3 J (a.1 + b.1, a.2.1 + b.2.1, a.2.2 + b.2.2) =
        ((applyMat3 J a).1 + (applyMat3 J b).1,
         (applyMat3 J a).2.1 + (applyMat3 J b).2.1,
         (applyMat3 J a).2.2 + (applyMat3 J b).2.2) := by
    intro a b
    simp only [applyMat3, matVec, finSum, Fin.succ]
    apply Prod.ext
    · cring
    · apply Prod.ext <;> cring
  let Δ : Vec3 R := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
  have hm' : m' = (m.1 + Δ.1, m.2.1 + Δ.2.1, m.2.2 + Δ.2.2) := by
    apply Prod.ext
    · dsimp only [Δ]; cring
    · apply Prod.ext <;> (dsimp only [Δ]; cring)
  have hquad : dot3 m' (applyMat3 J m') =
      dot3 m (applyMat3 J m) + ((1 : R) + 1) * dot3 (applyMat3 J m) Δ + dot3 Δ (applyMat3 J Δ) := by
    have hs := hsym_pair m Δ
    have hc : dot3 Δ (applyMat3 J m) = dot3 (applyMat3 J m) Δ := by simp only [dot3]; cring
    calc dot3 m' (applyMat3 J m')
        = dot3 (m.1 + Δ.1, m.2.1 + Δ.2.1, m.2.2 + Δ.2.2)
               (applyMat3 J (m.1 + Δ.1, m.2.1 + Δ.2.1, m.2.2 + Δ.2.2)) := by rw [← hm']
      _ = dot3 (m.1 + Δ.1, m.2.1 + Δ.2.1, m.2.2 + Δ.2.2)
               ((applyMat3 J m).1 + (applyMat3 J Δ).1,
                (applyMat3 J m).2.1 + (applyMat3 J Δ).2.1,
                (applyMat3 J m).2.2 + (applyMat3 J Δ).2.2) := by rw [hadd m Δ]
      _ = dot3 m (applyMat3 J m) + dot3 m (applyMat3 J Δ) +
            dot3 Δ (applyMat3 J m) + dot3 Δ (applyMat3 J Δ) := by simp only [dot3]; cring
      _ = dot3 m (applyMat3 J m) + dot3 Δ (applyMat3 J m) +
            dot3 Δ (applyMat3 J m) + dot3 Δ (applyMat3 J Δ) := by rw [hs]
      _ = dot3 m (applyMat3 J m) + ((1 : R) + 1) * dot3 (applyMat3 J m) Δ +
            dot3 Δ (applyMat3 J Δ) := by rw [hc]; cring
  have hlin : dot3 hext m' = dot3 hext m + dot3 hext Δ := by
    rw [hm']; simp only [dot3]; cring
  have heff : dot3 (effField J hext m) Δ = dot3 (applyMat3 J m) Δ + dot3 hext Δ := by
    simp only [effField, dot3]; cring
  unfold freeEnergyQuad
  dsimp only
  rw [hquad, hlin, heff]
  calc -(OrderedField.inv ((1 : R) + 1) *
          (dot3 m (applyMat3 J m) + ((1 : R) + 1) * dot3 (applyMat3 J m) Δ +
            dot3 Δ (applyMat3 J Δ))) - (dot3 hext m + dot3 hext Δ) -
        (-(OrderedField.inv ((1 : R) + 1) * dot3 m (applyMat3 J m)) - dot3 hext m)
      = -((OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1)) * dot3 (applyMat3 J m) Δ) -
          dot3 hext Δ - OrderedField.inv ((1 : R) + 1) * dot3 Δ (applyMat3 J Δ) := by cring
    _ = -(dot3 (applyMat3 J m) Δ + dot3 hext Δ) -
          OrderedField.inv ((1 : R) + 1) * dot3 Δ (applyMat3 J Δ) := by
          rw [htwo, CommRing.one_mul]; cring

private theorem discrete_lyapunov_aux {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v) :
    let H := effField J hext m
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    let d := 1 + (h * h) * dot3 w w
    freeEnergyQuad J hext m' - freeEnergyQuad J hext m ≤
      OrderedField.div (((1 : R) + 1) * h * dot3 (cross3 m H) (cross3 m H)) d *
        (h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) - α) := by
  have _ := hh
  let H := effField J hext m
  let w := llgOmega γ α H m
  let m' := rodriguesCayley h w m
  let Δ : Vec3 R := (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2)
  let d := 1 + (h * h) * dot3 w w
  have hd_pos : 0 < d := cayley_d_pos h w
  have htwo_inv_nn : (0 : R) ≤ OrderedField.inv ((1 : R) + 1) :=
    OrderedCommRing.le_of_lt (OrderedField.inv_pos OrderedCommRing.zero_lt_two)
  have htwo_cancel : OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1) = 1 :=
    OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two)
  have hcurv : -(OrderedField.inv ((1 : R) + 1) * dot3 Δ (applyMat3 J Δ)) ≤
      OrderedField.inv ((1 : R) + 1) * (L_J * dot3 Δ Δ) := by
    have hm := OrderedCommRing.mul_le_mul_of_nonneg_left (hBound Δ) htwo_inv_nn
    rwa [CommRing.mul_neg] at hm
  have h1 : freeEnergyQuad J hext m' - freeEnergyQuad J hext m ≤
      -(dot3 H Δ) + OrderedField.inv ((1 : R) + 1) * (L_J * dot3 Δ Δ) := by
    rw [freeEnergyQuad_diff J hSym hext m m']
    have hs := OrderedCommRing.add_le_add_left hcurv (-(dot3 H Δ))
    rwa [← CommRing.sub_eq_add_neg] at hs
  have hwork : dot3 H Δ =
      OrderedField.div (((1 : R) + 1) * h * α * (1 - h * α * dot3 m H) *
        dot3 (cross3 m H) (cross3 m H)) d :=
    cayley_llg_linear_work_eq h γ α H m
  have hdsq : dot3 Δ Δ =
      OrderedField.div ((((1 : R) + 1) * ((1 : R) + 1)) * (h * h) *
        (γ * γ + α * α * dot3 m m) * dot3 (cross3 m H) (cross3 m H)) d := by
    rw [cayley_step_diff_normSq h w m, llgOmega_cross_normSq γ α H m]
    unfold OrderedField.div; cring
  have hrhs : -(dot3 H Δ) + OrderedField.inv ((1 : R) + 1) * (L_J * dot3 Δ Δ) =
      OrderedField.div (((1 : R) + 1) * h * dot3 (cross3 m H) (cross3 m H)) d *
        (h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) - α) := by
    rw [hwork, hdsq]
    unfold OrderedField.div
    calc -((((1 : R) + 1) * h * α * (1 - h * α * dot3 m H) * dot3 (cross3 m H) (cross3 m H)) *
            OrderedField.inv d) +
          OrderedField.inv ((1 : R) + 1) *
            (L_J * (((((1 : R) + 1) * ((1 : R) + 1)) * (h * h) *
              (γ * γ + α * α * dot3 m m) * dot3 (cross3 m H) (cross3 m H)) *
              OrderedField.inv d))
        = ((((1 : R) + 1) * h * dot3 (cross3 m H) (cross3 m H)) * OrderedField.inv d) *
            (h * (α * α * dot3 m H +
              (OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1)) *
              (L_J * (γ * γ + α * α * dot3 m m))) - α) := by cring
      _ = _ := by rw [htwo_cancel, CommRing.one_mul]
  rwa [hrhs] at h1

/-- **Theorem C4a** (Exact Discrete-Time Lyapunov Descent). -/
theorem discrete_cayley_lyapunov_descent {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h) (hα : 0 ≤ α) (hLJ : 0 ≤ L_J)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v)
    (hStep : let H := effField J hext m
             h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) ≤ α) :
    let H := effField J hext m
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    freeEnergyQuad J hext m' ≤ freeEnergyQuad J hext m := by
  have _ := hα; have _ := hLJ
  have haux := discrete_lyapunov_aux J hSym hext m h γ α L_J hh hBound
  have hbr : h * (α * α * dot3 m (effField J hext m) +
      L_J * (γ * γ + α * α * dot3 m m)) - α ≤ 0 := by
    have hneg := OrderedCommRing.sub_nonneg.mpr hStep
    have hn := OrderedCommRing.neg_nonpos_of_nonneg hneg
    rwa [CommRing.neg_sub] at hn
  have hpref : 0 ≤ OrderedField.div
      (((1 : R) + 1) * h * dot3 (cross3 m (effField J hext m)) (cross3 m (effField J hext m)))
      (1 + (h * h) * dot3 (llgOmega γ α (effField J hext m) m)
                           (llgOmega γ α (effField J hext m) m)) := by
    unfold OrderedField.div
    exact OrderedCommRing.mul_nonneg
      (OrderedCommRing.mul_nonneg
        (OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
          (OrderedCommRing.le_of_lt hh))
        (dot3_nonneg _))
      (OrderedCommRing.le_of_lt (OrderedField.inv_pos (cayley_d_pos h _)))
  have hprod : OrderedField.div
      (((1 : R) + 1) * h * dot3 (cross3 m (effField J hext m)) (cross3 m (effField J hext m)))
      (1 + (h * h) * dot3 (llgOmega γ α (effField J hext m) m)
                           (llgOmega γ α (effField J hext m) m)) *
      (h * (α * α * dot3 m (effField J hext m) +
        L_J * (γ * γ + α * α * dot3 m m)) - α) ≤ 0 := by
    have hm := OrderedCommRing.mul_le_mul_of_nonneg_left hbr hpref
    rwa [CommRing.mul_zero] at hm
  have hdiff_le := OrderedCommRing.le_trans haux hprod
  have hsub := OrderedCommRing.neg_nonneg_of_nonpos hdiff_le
  rw [CommRing.neg_sub] at hsub
  exact OrderedCommRing.sub_nonneg.mp hsub

/-- **Theorem C4b** (Sharp Quantitative Descent Rate in Commutator Norm). -/
theorem discrete_cayley_lyapunov_rate {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h) (hα : 0 < α) (hLJ : 0 ≤ L_J)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v)
    (hStep : let H := effField J hext m
             h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) ≤
               α * OrderedField.inv ((1 : R) + 1)) :
    let H := effField J hext m
    let w := llgOmega γ α H m
    let m' := rodriguesCayley h w m
    let c := OrderedField.div (h * α) (((1 : R) + 1) * ((1 : R) + 1) * (1 + (h * h) * dot3 w w))
    freeEnergyQuad J hext m' - freeEnergyQuad J hext m ≤
      -(c * Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 H))) := by
  have _ := hα; have _ := hLJ
  let H := effField J hext m
  let w := llgOmega γ α H m
  let d := 1 + (h * h) * dot3 w w
  have haux := discrete_lyapunov_aux J hSym hext m h γ α L_J hh hBound
  have htwo_ne : ((1 : R) + 1) ≠ 0 := OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two
  have hfour_ne : ((1 : R) + 1) * ((1 : R) + 1) ≠ 0 :=
    OrderedCommRing.ne_of_gt (OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two OrderedCommRing.zero_lt_two)
  have hd_ne : d ≠ 0 := cayley_d_ne_zero h w
  have hbr : h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) - α ≤
      -(α * OrderedField.inv ((1 : R) + 1)) := by
    have h1 := OrderedCommRing.add_le_add_right hStep (-α)
    rw [← CommRing.sub_eq_add_neg] at h1
    have htwo_c := OrderedField.inv_mul_cancel htwo_ne
    have hR : α * OrderedField.inv ((1 : R) + 1) + -α = -(α * OrderedField.inv ((1 : R) + 1)) := by
      calc α * OrderedField.inv ((1 : R) + 1) + -α
          = α * OrderedField.inv ((1 : R) + 1) -
              (OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1)) * α := by
              rw [htwo_c, CommRing.one_mul, CommRing.sub_eq_add_neg]
        _ = -(α * OrderedField.inv ((1 : R) + 1)) := by cring
    rwa [hR] at h1
  have hpref : 0 ≤ OrderedField.div (((1 : R) + 1) * h * dot3 (cross3 m H) (cross3 m H)) d := by
    unfold OrderedField.div
    exact OrderedCommRing.mul_nonneg
      (OrderedCommRing.mul_nonneg
        (OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
          (OrderedCommRing.le_of_lt hh))
        (dot3_nonneg _))
      (OrderedCommRing.le_of_lt (OrderedField.inv_pos (cayley_d_pos h w)))
  have hle := OrderedCommRing.le_trans haux (OrderedCommRing.mul_le_mul_of_nonneg_left hbr hpref)
  dsimp only
  rw [normSq_comm_eq_four_cross]
  have hmatch :
      OrderedField.div (((1 : R) + 1) * h * dot3 (cross3 m H) (cross3 m H)) d *
        -(α * OrderedField.inv ((1 : R) + 1)) =
      -(OrderedField.div (h * α) (((1 : R) + 1) * ((1 : R) + 1) * d) *
        (((1 : R) + 1) * ((1 : R) + 1) * dot3 (cross3 m H) (cross3 m H))) := by
    unfold OrderedField.div
    rw [OrderedField.inv_mul_mul_inv (((1 : R) + 1) * ((1 : R) + 1)) d hfour_ne hd_ne]
    have h2c : OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1) = 1 :=
      OrderedField.inv_mul_cancel htwo_ne
    have h4c : OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1)) *
        (((1 : R) + 1) * ((1 : R) + 1)) = 1 :=
      OrderedField.inv_mul_cancel hfour_ne
    calc ((((1 : R) + 1) * h * dot3 (cross3 m H) (cross3 m H)) * OrderedField.inv d) *
            -(α * OrderedField.inv ((1 : R) + 1))
        = -((OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1)) *
            ((h * α * dot3 (cross3 m H) (cross3 m H)) * OrderedField.inv d)) := by cring
      _ = -((h * α * dot3 (cross3 m H) (cross3 m H)) * OrderedField.inv d) := by
            rw [h2c, CommRing.one_mul]
      _ = -((OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1)) *
              (((1 : R) + 1) * ((1 : R) + 1))) *
            ((h * α * dot3 (cross3 m H) (cross3 m H)) * OrderedField.inv d)) := by
            rw [h4c, CommRing.one_mul]
      _ = -((h * α * (OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1)) * OrderedField.inv d)) *
            (((1 : R) + 1) * ((1 : R) + 1) * dot3 (cross3 m H) (cross3 m H))) := by cring
  rwa [hmatch] at hle

theorem discrete_cayley_lyapunov_strict_descent {R : Type u} [OrderedField R]
    (J : Mat R 3 3) (hSym : IsSym J) (hext m : Vec3 R) (h γ α L_J : R)
    (hh : 0 < h) (hα : 0 < α) (hLJ : 0 ≤ L_J)
    (hBound : ∀ v : Vec3 R, -(dot3 v (applyMat3 J v)) ≤ L_J * dot3 v v)
    (hStep : let H := effField J hext m
             h * (α * α * dot3 m H + L_J * (γ * γ + α * α * dot3 m m)) ≤
               α * OrderedField.inv ((1 : R) + 1))
    (hne : Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m)) ≠ Cl30Even.zero) :
    freeEnergyQuad J hext (rodriguesCayley h (llgOmega γ α (effField J hext m) m) m) <
      freeEnergyQuad J hext m := by
  have hrate := discrete_cayley_lyapunov_rate J hSym hext m h γ α L_J hh hα hLJ hBound hStep
  dsimp only at hrate
  have hns_pos : 0 < Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m))) :=
    OrderedCommRing.lt_of_le_of_ne (normSq_nonneg _)
      (fun heq => hne ((normSq_eq_zero_iff _).mp heq.symm))
  have hc_pos : 0 < OrderedField.div (h * α)
      (((1 : R) + 1) * ((1 : R) + 1) *
        (1 + (h * h) * dot3 (llgOmega γ α (effField J hext m) m)
                             (llgOmega γ α (effField J hext m) m))) := by
    unfold OrderedField.div
    exact OrderedCommRing.mul_pos (OrderedCommRing.mul_pos hh hα)
      (OrderedField.inv_pos (OrderedCommRing.mul_pos
        (OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two OrderedCommRing.zero_lt_two)
        (cayley_d_pos h _)))
  have hprod_pos : 0 < OrderedField.div (h * α)
      (((1 : R) + 1) * ((1 : R) + 1) *
        (1 + (h * h) * dot3 (llgOmega γ α (effField J hext m) m)
                             (llgOmega γ α (effField J hext m) m))) *
      Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m))) :=
    OrderedCommRing.mul_pos hc_pos hns_pos
  have hneg_lt : -(OrderedField.div (h * α)
      (((1 : R) + 1) * ((1 : R) + 1) *
        (1 + (h * h) * dot3 (llgOmega γ α (effField J hext m) m)
                             (llgOmega γ α (effField J hext m) m))) *
      Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m)))) < 0 := by
    have h1 := OrderedCommRing.add_lt_add_left hprod_pos
      (-(OrderedField.div (h * α)
        (((1 : R) + 1) * ((1 : R) + 1) *
          (1 + (h * h) * dot3 (llgOmega γ α (effField J hext m) m)
                               (llgOmega γ α (effField J hext m) m))) *
        Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m)))))
    rwa [CommRing.add_zero, CommRing.add_left_neg] at h1
  have hdiff_lt := OrderedCommRing.lt_of_le_of_lt hrate hneg_lt
  have hsub_pos := OrderedCommRing.sub_pos.mpr hdiff_lt
  rw [CommRing.sub_eq_add_neg, CommRing.zero_add, CommRing.neg_sub] at hsub_pos
  exact OrderedCommRing.sub_pos.mp hsub_pos

/-! ### C5: Exact Discrete–Continuous Fixed-Point Equivalence -/

/-- **Theorem C5** (General): `rodriguesCayley h w m = m ↔ w × m = 0` for any `h ≠ 0`. -/
theorem discrete_fixed_point_iff_general {R : Type u} [OrderedField R] {h : R}
    (hh : h ≠ 0) (w m : Vec3 R) :
    rodriguesCayley h w m = m ↔ cross3 w m = (0, 0, 0) := by
  constructor
  · intro hfix
    have hdsq := cayley_step_diff_normSq h w m
    dsimp only at hdsq
    have hΔ0 : (m.1 - m.1, m.2.1 - m.2.1, m.2.2 - m.2.2) = (0, 0, 0) := by
      apply Prod.ext
      · exact CommRing.sub_self m.1
      · apply Prod.ext <;> exact CommRing.sub_self _
    rw [hfix, hΔ0] at hdsq
    have hl0 : dot3 ((0 : R), 0, 0) (0, 0, 0) = 0 := by simp only [dot3]; cring
    rw [hl0] at hdsq
    have hd_ne := cayley_d_ne_zero h w
    have hmul := congrArg (· * (1 + (h * h) * dot3 w w)) hdsq.symm
    dsimp only at hmul
    rw [OrderedField.div_mul_cancel hd_ne, CommRing.zero_mul] at hmul
    have h4_ne : ((1 : R) + 1) * ((1 : R) + 1) ≠ 0 :=
      OrderedCommRing.ne_of_gt (OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two OrderedCommRing.zero_lt_two)
    have hhh_ne : h * h ≠ 0 := OrderedCommRing.ne_of_gt (OrderedCommRing.sq_pos_of_ne_zero hh)
    have hcoef_ne : ((1 : R) + 1) * ((1 : R) + 1) * (h * h) ≠ 0 := by
      intro h0
      have := congrArg (OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1)) * ·) h0
      dsimp only at this
      rw [← CommRing.mul_assoc, OrderedField.inv_mul_cancel h4_ne, CommRing.one_mul,
          CommRing.mul_zero] at this
      exact hhh_ne this
    have hns0 : dot3 (cross3 w m) (cross3 w m) = 0 := by
      have := congrArg (OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1) * (h * h)) * ·) hmul
      dsimp only at this
      rw [← CommRing.mul_assoc, OrderedField.inv_mul_cancel hcoef_ne, CommRing.one_mul,
          CommRing.mul_zero] at this
      exact this
    exact (dot3_eq_zero_iff (cross3 w m)).mp hns0
  · intro hwxm
    have hwxwxm : cross3 w (cross3 w m) = (0, 0, 0) := by
      rw [hwxm]; apply Prod.ext
      · simp only [cross3]; cring
      · apply Prod.ext <;> (simp only [cross3]; cring)
    unfold rodriguesCayley
    rw [hwxm]
    simp only [cross3, CommRing.mul_zero, CommRing.sub_self, CommRing.add_zero]

/-- **Theorem C5** (Metriplectic LLG): exact equivalence with `[m, H] = 0`. -/
theorem discrete_fixed_point_iff {R : Type u} [OrderedField R] {h γ α : R}
    (hh : h ≠ 0) (H m : Vec3 R)
    (hNondeg : γ ≠ 0 ∨ (α ≠ 0 ∧ m ≠ (0, 0, 0))) :
    rodriguesCayley h (llgOmega γ α H m) m = m ↔
      Cl30Even.comm (ofVec3 m) (ofVec3 H) = Cl30Even.zero := by
  rw [discrete_fixed_point_iff_general hh]
  constructor
  · intro hw0
    have hns : dot3 (cross3 (llgOmega γ α H m) m) (cross3 (llgOmega γ α H m) m) = 0 :=
      (dot3_eq_zero_iff _).mpr hw0
    rw [llgOmega_cross_normSq] at hns
    have hfac_pos : 0 < γ * γ + α * α * dot3 m m := by
      rcases hNondeg with hγ | ⟨hα, hm⟩
      · exact OrderedCommRing.add_pos_of_pos_of_nonneg (OrderedCommRing.sq_pos_of_ne_zero hγ)
          (OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg α) (dot3_nonneg m))
      · have hm_pos : 0 < dot3 m m :=
          OrderedCommRing.lt_of_le_of_ne (dot3_nonneg m)
            (fun heq => hm ((dot3_eq_zero_iff m).mp heq.symm))
        exact OrderedCommRing.add_pos_of_nonneg_of_pos (OrderedCommRing.sq_nonneg γ)
          (OrderedCommRing.mul_pos (OrderedCommRing.sq_pos_of_ne_zero hα) hm_pos)
    have hcross_ns0 : dot3 (cross3 m H) (cross3 m H) = 0 := by
      have := congrArg (OrderedField.inv (γ * γ + α * α * dot3 m m) * ·) hns
      dsimp only at this
      rw [← CommRing.mul_assoc,
          OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt hfac_pos),
          CommRing.one_mul, CommRing.mul_zero] at this
      exact this
    have hcomm_ns0 : Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 H)) = 0 := by
      rw [normSq_comm_eq_four_cross, hcross_ns0, CommRing.mul_zero]
    exact (normSq_eq_zero_iff _).mp hcomm_ns0
  · intro hc0
    have hns0 : Cl30Even.normSq (Cl30Even.comm (ofVec3 m) (ofVec3 H)) = 0 :=
      (normSq_eq_zero_iff _).mpr hc0
    rw [normSq_comm_eq_four_cross] at hns0
    have h4_ne : ((1 : R) + 1) * ((1 : R) + 1) ≠ 0 :=
      OrderedCommRing.ne_of_gt (OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two OrderedCommRing.zero_lt_two)
    have hcross_ns0 : dot3 (cross3 m H) (cross3 m H) = 0 := by
      have := congrArg (OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1)) * ·) hns0
      dsimp only at this
      rw [← CommRing.mul_assoc, OrderedField.inv_mul_cancel h4_ne,
          CommRing.one_mul, CommRing.mul_zero] at this
      exact this
    apply (dot3_eq_zero_iff _).mp
    rw [llgOmega_cross_normSq, hcross_ns0, CommRing.mul_zero]

/-! ### C6: Multi-Step Telescoping Bound & `O(1/K)` Stationarity Guarantee -/

theorem multistep_residual_telescoping {R : Type u} [OrderedCommRing R]
    (K : Nat) (F : Nat → R) (c res : Nat → R)
    (hstep : ∀ k, k < K → F (k + 1) - F k ≤ -(c k * res k)) :
    finSum K (fun k => c k.val * res k.val) ≤ F 0 - F K := by
  induction K with
  | zero =>
    simp only [finSum, CommRing.sub_self]
    exact OrderedCommRing.le_refl 0
  | succ m ih =>
    have hsplit : finSum (m + 1) (fun k : Fin (m + 1) => c k.val * res k.val) =
        finSum m (fun k : Fin m => c k.val * res k.val) + c m * res m := by
      clear ih hstep
      induction m generalizing c res with
      | zero => simp only [finSum, CommRing.zero_add, CommRing.add_zero]
      | succ p ihp =>
        change c 0 * res 0 + finSum (p + 1) (fun k : Fin (p + 1) => c (k.val + 1) * res (k.val + 1)) =
               (c 0 * res 0 + finSum p (fun k : Fin p => c (k.val + 1) * res (k.val + 1))) +
               c (p + 1) * res (p + 1)
        rw [ihp (fun k => c (k + 1)) (fun k => res (k + 1)), CommRing.add_assoc]
    rw [hsplit]
    have ihm := ih (fun k hk => hstep k (Nat.lt_trans hk (Nat.lt_succ_self m)))
    have hlast := hstep m (Nat.lt_succ_self m)
    have hlast' : c m * res m ≤ F m - F (m + 1) := by
      have hn := OrderedCommRing.neg_le_neg hlast
      rw [CommRing.neg_neg, CommRing.neg_sub] at hn
      exact hn
    have hadd := OrderedCommRing.add_le_add ihm hlast'
    have htel : (F 0 - F m) + (F m - F (m + 1)) = F 0 - F (m + 1) := by cring
    rwa [htel] at hadd

theorem multistep_min_commutator_bound {R : Type u} [OrderedField R]
    (K : Nat) (hK : 0 < K) (F : Nat → R) (c res : Nat → R) (cMin FMin : R)
    (hcMin : 0 < cMin)
    (hc : ∀ k, k < K → cMin ≤ c k)
    (hres : ∀ k, k < K → 0 ≤ res k)
    (hlow : FMin ≤ F K)
    (hstep : ∀ k, k < K → F (k + 1) - F k ≤ -(c k * res k)) :
    ∃ k : Fin K, res k.val ≤ OrderedField.div (F 0 - FMin) (CommRing.ofNat K * cMin) := by
  have htel := multistep_residual_telescoping K F c res hstep
  have hbound : F 0 - F K ≤ F 0 - FMin := by
    have hn := OrderedCommRing.neg_le_neg hlow
    have ha := OrderedCommRing.add_le_add_left hn (F 0)
    rwa [← CommRing.sub_eq_add_neg, ← CommRing.sub_eq_add_neg] at ha
  have hsum_le : finSum K (fun k => cMin * res k.val) ≤ F 0 - FMin := by
    refine OrderedCommRing.le_trans ?_ (OrderedCommRing.le_trans htel hbound)
    have hmon : ∀ (n : Nat) (f g : Fin n → R),
        (∀ i, f i ≤ g i) → finSum n f ≤ finSum n g := by
      intro n f g hfg
      induction n with
      | zero => exact OrderedCommRing.le_refl 0
      | succ p ihp =>
        exact OrderedCommRing.add_le_add (hfg ⟨0, Nat.zero_lt_succ p⟩)
          (ihp (fun i => f i.succ) (fun i => g i.succ) (fun i => hfg i.succ))
    exact hmon K _ _ (fun i => OrderedCommRing.mul_le_mul_of_nonneg_right (hc i.val i.isLt) (hres i.val i.isLt))
  have hofNat_pos : ∀ n : Nat, 0 < n → (0 : R) < CommRing.ofNat n := by
    intro n hn
    induction n with
    | zero => omega
    | succ p ihp =>
      cases p with
      | zero =>
        change (0 : R) < 0 + 1
        rw [CommRing.zero_add]; exact OrderedCommRing.zero_lt_one
      | succ q =>
        change (0 : R) < CommRing.ofNat (q + 1) + 1
        exact OrderedCommRing.add_pos (ihp (Nat.succ_pos q)) OrderedCommRing.zero_lt_one
  have hden_pos : 0 < CommRing.ofNat K * cMin :=
    OrderedCommRing.mul_pos (hofNat_pos K hK) hcMin
  let B := OrderedField.div (F 0 - FMin) (CommRing.ofNat K * cMin)
  by_cases hex : ∃ k : Fin K, res k.val ≤ B
  · exact hex
  · exfalso
    have hall : ∀ k : Fin K, B < res k.val := by
      intro k
      rcases OrderedCommRing.le_total (res k.val) B with hle | hge
      · exact absurd ⟨k, hle⟩ hex
      · exact OrderedCommRing.lt_of_le_of_ne hge (fun heq => hex ⟨k, heq ▸ OrderedCommRing.le_refl B⟩)
    have hsum_const : ∀ (n : Nat) (x : R), finSum n (fun _ : Fin n => x) = CommRing.ofNat n * x := by
      intro n x
      induction n with
      | zero => simp only [finSum, CommRing.ofNat, CommRing.zero_mul]
      | succ p ihp =>
        simp only [finSum, CommRing.ofNat, ihp, CommRing.right_distrib, CommRing.one_mul]
        exact CommRing.add_comm _ _
    have hsum_lt : ∀ (n : Nat) (f g : Fin n → R),
        0 < n → (∀ i, f i < g i) → finSum n f < finSum n g := by
      intro n f g hn hfg
      induction n with
      | zero => omega
      | succ p ihp =>
        simp only [finSum]
        cases p with
        | zero =>
          simp only [finSum, CommRing.add_zero]
          exact hfg ⟨0, Nat.zero_lt_succ 0⟩
        | succ q =>
          have h0 := hfg ⟨0, by omega⟩
          have hr := ihp (fun i => f i.succ) (fun i => g i.succ) (Nat.succ_pos q) (fun i => hfg i.succ)
          exact OrderedCommRing.lt_trans
            (OrderedCommRing.add_lt_add_right h0 _)
            (OrderedCommRing.add_lt_add_left hr _)
    have hstrict := hsum_lt K (fun _ => cMin * B) (fun k => cMin * res k.val) hK
      (fun k => OrderedCommRing.mul_lt_mul_of_pos_left (hall k) hcMin)
    rw [hsum_const] at hstrict
    have hlhs : CommRing.ofNat K * (cMin * B) = F 0 - FMin := by
      rw [← CommRing.mul_assoc]
      exact OrderedField.mul_div_cancel (OrderedCommRing.ne_of_gt hden_pos)
    rw [hlhs] at hstrict
    exact OrderedCommRing.not_le_of_lt hstrict hsum_le

/-! ### C7: `Operator ⊥ Sparse-Routing` Discrete Cayley Preservation & Equivalence -/

def routedOmega {R : Type u} [CommRing R] {E : Nat} (g : Fin E → R) (ws : Fin E → Vec3 R) : Vec3 R :=
  (finSum E (fun e => g e * (ws e).1),
   finSum E (fun e => g e * (ws e).2.1),
   finSum E (fun e => g e * (ws e).2.2))

theorem routed_cayley_norm_preservation {R : Type u} [OrderedField R] {E : Nat}
    (h : R) (g : Fin E → R) (ws : Fin E → Vec3 R) (m : Vec3 R) :
    Cl30Even.normSq (cayley_step h (ofVec3 (routedOmega g ws)) (ofVec3 m)) =
      Cl30Even.normSq (ofVec3 m) :=
  cayley_rotor_norm_preservation h (ofVec3 m) (show IsPureBivector _ from rfl)

theorem routed_cayley_llg_equiv {R : Type u} [CommRing R] {E : Nat}
    (g γs αs : Fin E → R) (H m : Vec3 R) :
    routedOmega g (fun e => llgOmega (γs e) (αs e) H m) =
      llgOmega (finSum E (fun e => g e * γs e)) (finSum E (fun e => g e * αs e)) H m := by
  have hcomp : ∀ (a b : R),
      finSum E (fun e => g e * (γs e * a + αs e * b)) =
        finSum E (fun e => g e * γs e) * a + finSum E (fun e => g e * αs e) * b := by
    intro a b
    rw [← finSum_mul_right, ← finSum_mul_right, ← finSum_add]
    apply finSum_congr; intro e; cring
  apply Prod.ext
  · exact hcomp H.1 (cross3 m H).1
  · apply Prod.ext
    · exact hcomp H.2.1 (cross3 m H).2.1
    · exact hcomp H.2.2 (cross3 m H).2.2

/-! ### C8: Discrete Cayley–Boris Integrator (Reversible, Midpoint, Energy-Conserving) -/

theorem cayley_boris_implicit_midpoint {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    let m' := rodriguesCayley h w m
    let half := OrderedField.inv ((1 : R) + 1)
    let avg := ((m.1 + m'.1) * half, (m.2.1 + m'.2.1) * half, (m.2.2 + m'.2.2) * half)
    let c := ((1 : R) + 1) * h
    let wxavg := cross3 w avg
    (m'.1 - m.1, m'.2.1 - m.2.1, m'.2.2 - m.2.2) = (c * wxavg.1, c * wxavg.2.1, c * wxavg.2.2) := by
  have h2_ne : ((1 : R) + 1) ≠ 0 := OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two
  have h2c : ((1 : R) + 1) * OrderedField.inv ((1 : R) + 1) = 1 :=
    OrderedField.mul_inv_cancel h2_ne
  let d := 1 + (h * h) * dot3 w w
  have hd_ne : d ≠ 0 := cayley_d_ne_zero h w
  have hdc : d * OrderedField.inv d = 1 := OrderedField.mul_inv_cancel hd_ne
  have hcomp : ∀ (a b : R),
      a = ((1 : R) + 1) * h * (b * OrderedField.inv ((1 : R) + 1)) ↔ d * a = h * (d * b) := by
    intro a b
    have hrhs : ((1 : R) + 1) * h * (b * OrderedField.inv ((1 : R) + 1)) = h * b := by
      calc ((1 : R) + 1) * h * (b * OrderedField.inv ((1 : R) + 1))
          = (((1 : R) + 1) * OrderedField.inv ((1 : R) + 1)) * (h * b) := by cring
        _ = h * b := by rw [h2c, CommRing.one_mul]
    rw [hrhs]
    constructor
    · intro he; rw [he]; cring
    · intro he
      have := congrArg (OrderedField.inv d * ·) he
      dsimp only at this
      have hinvL : OrderedField.inv d * d = 1 := OrderedField.inv_mul_cancel hd_ne
      calc a = (OrderedField.inv d * d) * a := by rw [hinvL, CommRing.one_mul]
        _ = OrderedField.inv d * (d * a) := by cring
        _ = OrderedField.inv d * (h * (d * b)) := by rw [he]
        _ = (OrderedField.inv d * d) * (h * b) := by cring
        _ = h * b := by rw [hinvL, CommRing.one_mul]
  have hdiff : ∀ (u v : R),
      d * (u + ((1 : R) + 1) * h * OrderedField.inv d * v - u) = ((1 : R) + 1) * h * v := by
    intro u v
    calc d * (u + ((1 : R) + 1) * h * OrderedField.inv d * v - u)
        = (d * OrderedField.inv d) * (((1 : R) + 1) * h * v) := by cring
      _ = ((1 : R) + 1) * h * v := by rw [hdc, CommRing.one_mul]
  have hsum : ∀ (u v : R),
      d * (u + (u + ((1 : R) + 1) * h * OrderedField.inv d * v)) =
        ((1 : R) + 1) * (d * u + h * v) := by
    intro u v
    calc d * (u + (u + ((1 : R) + 1) * h * OrderedField.inv d * v))
        = ((1 : R) + 1) * (d * u) + (d * OrderedField.inv d) * (((1 : R) + 1) * h * v) := by cring
      _ = ((1 : R) + 1) * (d * u + h * v) := by rw [hdc, CommRing.one_mul]; cring
  have hnum_mid : ∀ (a b : Vec3 R),
      let d0 := 1 + (h * h) * dot3 a a
      let wxm := cross3 a b
      let wxwxm := cross3 a wxm
      let rhs := (a.2.1 * (d0 * b.2.2 + h * (wxm.2.2 + h * wxwxm.2.2)) -
                  a.2.2 * (d0 * b.2.1 + h * (wxm.2.1 + h * wxwxm.2.1)),
                  a.2.2 * (d0 * b.1 + h * (wxm.1 + h * wxwxm.1)) -
                  a.1 * (d0 * b.2.2 + h * (wxm.2.2 + h * wxwxm.2.2)),
                  a.1 * (d0 * b.2.1 + h * (wxm.2.1 + h * wxwxm.2.1)) -
                  a.2.1 * (d0 * b.1 + h * (wxm.1 + h * wxwxm.1)))
      (wxm.1 + h * wxwxm.1, wxm.2.1 + h * wxwxm.2.1, wxm.2.2 + h * wxwxm.2.2) = rhs := by
    intro a b
    apply Prod.ext
    · simp only [dot3, cross3]; cring
    · apply Prod.ext <;> (simp only [dot3, cross3]; cring)
  have hm_id := hnum_mid w m
  have hRHS_eq : ∀ (a1 a2 b1 b2 : R),
      h * (d * (a1 * b1 - a2 * b2)) = h * (a1 * (d * b1) - a2 * (d * b2)) :=
    fun _ _ _ _ => by cring
  dsimp only [rodriguesCayley]
  have hcross_eq : ∀ (x y z : R),
      cross3 w (x, y, z) = (w.2.1 * z - w.2.2 * y, w.2.2 * x - w.1 * z, w.1 * y - w.2.1 * x) :=
    fun _ _ _ => rfl
  simp only [hcross_eq]
  have hfac2 : ∀ (a1 a2 b1 b2 k : R), a1 * (b1 * k) - a2 * (b2 * k) = (a1 * b1 - a2 * b2) * k :=
    fun _ _ _ _ _ => by cring
  apply Prod.ext
  · dsimp only
    rw [hfac2, hcomp, hdiff, hRHS_eq, hsum, hsum]
    have hx := congrArg Prod.fst hm_id
    dsimp only at hx
    calc ((1 : R) + 1) * h * ((cross3 w m).1 + h * (cross3 w (cross3 w m)).1)
        = ((1 : R) + 1) * h * _ := by rw [hx]
      _ = h * (w.2.1 * (((1 : R) + 1) * (d * m.2.2 + h * ((cross3 w m).2.2 + h * (cross3 w (cross3 w m)).2.2))) -
               w.2.2 * (((1 : R) + 1) * (d * m.2.1 + h * ((cross3 w m).2.1 + h * (cross3 w (cross3 w m)).2.1)))) := by
            cring
  · apply Prod.ext
    · dsimp only
      rw [hfac2, hcomp, hdiff, hRHS_eq, hsum, hsum]
      have hy := congrArg (fun p => p.2.1) hm_id
      dsimp only at hy
      calc ((1 : R) + 1) * h * ((cross3 w m).2.1 + h * (cross3 w (cross3 w m)).2.1)
          = ((1 : R) + 1) * h * _ := by rw [hy]
        _ = h * (w.2.2 * (((1 : R) + 1) * (d * m.1 + h * ((cross3 w m).1 + h * (cross3 w (cross3 w m)).1))) -
                 w.1 * (((1 : R) + 1) * (d * m.2.2 + h * ((cross3 w m).2.2 + h * (cross3 w (cross3 w m)).2.2)))) := by
              cring
    · dsimp only
      rw [hfac2, hcomp, hdiff, hRHS_eq, hsum, hsum]
      have hz := congrArg (fun p => p.2.2) hm_id
      dsimp only at hz
      calc ((1 : R) + 1) * h * ((cross3 w m).2.2 + h * (cross3 w (cross3 w m)).2.2)
          = ((1 : R) + 1) * h * _ := by rw [hz]
        _ = h * (w.1 * (((1 : R) + 1) * (d * m.2.1 + h * ((cross3 w m).2.1 + h * (cross3 w (cross3 w m)).2.1))) -
                 w.2.1 * (((1 : R) + 1) * (d * m.1 + h * ((cross3 w m).1 + h * (cross3 w (cross3 w m)).1)))) := by
              cring

theorem cayley_boris_reversible {R : Type u} [OrderedField R] (h : R) (w m : Vec3 R) :
    rodriguesCayley (-h) w (rodriguesCayley h w m) = m := by
  have h1 := cayley_rodrigues_equiv h w m
  have h2 := cayley_rodrigues_equiv (-h) w (rodriguesCayley h w m)
  suffices hcl : cayley_step (-h) (ofVec3 w) (cayley_step h (ofVec3 w) (ofVec3 m)) = ofVec3 m by
    rw [h1] at hcl
    rw [h2] at hcl
    exact congrArg toVec3 hcl
  let g := cayley_gen h (ofVec3 w)
  let gm := cayley_gen (-h) (ofVec3 w)
  let d := Cl30Even.normSq g
  have hgm : gm = Cl30Even.rev g := by
    apply Cl30Even.ext <;>
      simp only [gm, g, cayley_gen, Cl30Even.add, Cl30Even.one, Cl30Even.smul,
                 Cl30Even.rev, ofVec3] <;> cring
  have hdm : Cl30Even.normSq gm = d := by rw [hgm, normSq_rev]
  have hd_ne : d ≠ 0 := OrderedCommRing.ne_of_gt (cayley_denom_pos h (show IsPureBivector (ofVec3 w) from rfl))
  have hinv : OrderedField.inv d * d = 1 := OrderedField.inv_mul_cancel hd_ne
  unfold cayley_step
  change Cl30Even.smul (OrderedField.inv (Cl30Even.normSq gm))
    (Cl30Even.mul (Cl30Even.mul gm (Cl30Even.smul (OrderedField.inv d)
      (Cl30Even.mul (Cl30Even.mul g (ofVec3 m)) (Cl30Even.rev g)))) (Cl30Even.rev gm)) = ofVec3 m
  rw [hdm, hgm, rev_rev]
  have hsmL : ∀ (c : R) (a b : Cl30Even R),
      Cl30Even.mul a (Cl30Even.smul c b) = Cl30Even.smul c (Cl30Even.mul a b) := by
    intro c a b; apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.smul] <;> cring
  have hsmR : ∀ (c : R) (a b : Cl30Even R),
      Cl30Even.mul (Cl30Even.smul c a) b = Cl30Even.smul c (Cl30Even.mul a b) := by
    intro c a b; apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.smul] <;> cring
  have hrg : Cl30Even.mul (Cl30Even.rev g) g = Cl30Even.smul d Cl30Even.one := by
    apply Cl30Even.ext <;>
      simp only [Cl30Even.mul, Cl30Even.rev, Cl30Even.smul, Cl30Even.one, d,
                 Cl30Even.normSq, Cl30Even.ip] <;> cring
  rw [hsmL, hsmR]
  rw [← mul_assoc_cl (Cl30Even.rev g) (Cl30Even.mul g (ofVec3 m)) (Cl30Even.rev g),
      ← mul_assoc_cl (Cl30Even.rev g) g (ofVec3 m), hrg, hsmR,
      show Cl30Even.mul Cl30Even.one (ofVec3 m) = ofVec3 m from by
        apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.one] <;> cring]
  rw [mul_assoc_cl (Cl30Even.smul d (ofVec3 m)) (Cl30Even.rev g) g, hrg, hsmL, hsmR,
      show Cl30Even.mul (ofVec3 m) Cl30Even.one = ofVec3 m from by
        apply Cl30Even.ext <;> simp only [Cl30Even.mul, Cl30Even.one] <;> cring]
  have hcancel4 : ∀ x : R, OrderedField.inv d * (OrderedField.inv d * (d * (d * x))) = x := by
    intro x
    calc OrderedField.inv d * (OrderedField.inv d * (d * (d * x)))
        = ((OrderedField.inv d * d) * (OrderedField.inv d * d)) * x := by cring
      _ = x := by rw [hinv, CommRing.one_mul, CommRing.one_mul]
  apply Cl30Even.ext <;> simp only [Cl30Even.smul] <;> exact hcancel4 _

theorem cayley_boris_linear_energy_conserving {R : Type u} [OrderedField R] (h : R) (B m : Vec3 R) :
    dot3 B (rodriguesCayley h B m) = dot3 B m := by
  have hw := cayley_llg_linear_work_eq h 1 0 B m
  have hΩ : llgOmega 1 0 B m = B := by
    apply Prod.ext
    · simp only [llgOmega]; cring
    · apply Prod.ext <;> (simp only [llgOmega]; cring)
  rw [hΩ] at hw
  have h0 : OrderedField.div (((1 : R) + 1) * h * 0 * (1 - h * 0 * dot3 m B) *
      dot3 (cross3 m B) (cross3 m B)) (1 + (h * h) * dot3 B B) = 0 := by
    unfold OrderedField.div; cring
  dsimp only at hw
  rw [h0] at hw
  have hsub : dot3 B (rodriguesCayley h B m) - dot3 B m = 0 := by
    have he : dot3 B ((rodriguesCayley h B m).1 - m.1,
                      (rodriguesCayley h B m).2.1 - m.2.1,
                      (rodriguesCayley h B m).2.2 - m.2.2) =
              dot3 B (rodriguesCayley h B m) - dot3 B m := by
      simp only [dot3]; cring
    rwa [← he]
  exact CommRing.sub_eq_zero.mp hsub

/-! ### C9: Algebraic Fixed-Point Contraction (Zero Completeness Axiom) -/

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
    {x y : α} (hx : T x = x) (hy : T y = y) : x = y := by
  have hd : dist x y ≤ L * dist x y := by
    have h := hLip x y
    rwa [hx, hy] at h
  have hnn : 0 ≤ dist x y := hNonneg x y
  by_cases h0 : dist x y = 0
  · exact hDef x y h0
  · exfalso
    have hpos : 0 < dist x y := OrderedCommRing.lt_of_le_of_ne hnn (fun heq => h0 heq.symm)
    have hlt := OrderedCommRing.mul_lt_mul_of_pos_right hLlt hpos
    rw [CommRing.one_mul] at hlt
    exact OrderedCommRing.not_le_of_lt hlt hd

theorem contraction_iterate_bound {R : Type u} [OrderedCommRing R] {α : Type u}
    (dist : α → α → R) (T : α → α) (L : R)
    (hLnn : 0 ≤ L) (hLip : ∀ x y, dist (T x) (T y) ≤ L * dist x y)
    {xStar : α} (hFix : T xStar = xStar) (x0 : α) (k : Nat) :
    dist (iterateN T k x0) xStar ≤ powR L k * dist x0 xStar := by
  induction k with
  | zero =>
    simp only [iterateN, powR, CommRing.one_mul]
    exact OrderedCommRing.le_refl _
  | succ m ih =>
    simp only [iterateN, powR]
    have h1 := hLip (iterateN T m x0) xStar
    rw [hFix] at h1
    have h2 := OrderedCommRing.mul_le_mul_of_nonneg_left ih hLnn
    rw [← CommRing.mul_assoc] at h2
    exact OrderedCommRing.le_trans h1 h2

theorem contraction_residual_bound {R : Type u} [OrderedCommRing R] {α : Type u}
    (dist : α → α → R) (T : α → α) (L : R)
    (hTri : ∀ x y z, dist x z ≤ dist x y + dist y z)
    (hLip : ∀ x y, dist (T x) (T y) ≤ L * dist x y)
    {xStar : α} (hFix : T xStar = xStar) (x : α) :
    (1 - L) * dist x xStar ≤ dist x (T x) := by
  have ht := hTri x (T x) xStar
  have hl := hLip x xStar
  rw [hFix] at hl
  have h1 := OrderedCommRing.le_trans ht (OrderedCommRing.add_le_add_left hl (dist x (T x)))
  have h2 := OrderedCommRing.add_le_add_right h1 (-(L * dist x xStar))
  rw [CommRing.add_assoc, CommRing.add_right_neg, CommRing.add_zero] at h2
  have hL : dist x xStar + -(L * dist x xStar) = (1 - L) * dist x xStar := by cring
  rwa [hL] at h2

/-! ### Concrete `RatQ` Non-Vacuity Witness -/

theorem clifford_v2_witness_ratQ : ∃ (h γ α : RatQ) (J : Mat RatQ 3 3) (hext m : Vec3 RatQ),
    0 < h ∧ 0 < α ∧
    rodriguesCayley h (llgOmega γ α (effField J hext m) m) m ≠ m ∧
    freeEnergyQuad J hext (rodriguesCayley h (llgOmega γ α (effField J hext m) m) m) <
      freeEnergyQuad J hext m := by
  let half : RatQ := OrderedField.inv ((1 : RatQ) + 1)
  let h : RatQ := half
  let γ : RatQ := 1
  let α : RatQ := 1
  let J : Mat RatQ 3 3 := fun _ _ => 0
  let hext : Vec3 RatQ := (0, 1, 0)
  let m : Vec3 RatQ := (1, 0, 0)
  have hh_pos : (0 : RatQ) < half := OrderedField.inv_pos OrderedCommRing.zero_lt_two
  have hSym : IsSym J := fun _ _ => rfl
  have hBound : ∀ v : Vec3 RatQ, -(dot3 v (applyMat3 J v)) ≤ 0 * dot3 v v := by
    intro v
    have h0 : -(dot3 v (applyMat3 J v)) = 0 := by
      simp only [J, applyMat3, matVec, dot3, finSum, Fin.succ]; cring
    rw [h0, CommRing.zero_mul]; exact OrderedCommRing.le_refl 0
  have hdot_mH : dot3 m (effField J hext m) = 0 := by
    simp only [m, J, hext, effField, applyMat3, matVec, dot3, finSum, Fin.succ]; cring
  have hStep : h * (α * α * dot3 m (effField J hext m) + 0 * (γ * γ + α * α * dot3 m m)) ≤
      α * OrderedField.inv ((1 : RatQ) + 1) := by
    rw [hdot_mH]
    have h0 : h * (α * α * 0 + 0 * (γ * γ + α * α * dot3 m m)) = 0 := by cring
    rw [h0, show α * OrderedField.inv ((1 : RatQ) + 1) = half by
      simp only [α]; exact CommRing.one_mul _]
    exact OrderedCommRing.le_of_lt hh_pos
  have hcomm_ne : Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m)) ≠ Cl30Even.zero := by
    intro heq
    have hz := congrArg Cl30Even.z heq
    have hzv : (Cl30Even.comm (ofVec3 m) (ofVec3 (effField J hext m))).z = (1 : RatQ) + 1 := by
      simp only [m, J, hext, effField, applyMat3, matVec, ofVec3, Cl30Even.comm,
                 Cl30Even.sub, Cl30Even.mul, finSum, Fin.succ]; cring
    rw [hzv] at hz
    exact OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two hz
  have hfix_ne : rodriguesCayley h (llgOmega γ α (effField J hext m) m) m ≠ m := by
    intro hf
    exact hcomm_ne ((discrete_fixed_point_iff (OrderedCommRing.ne_of_gt hh_pos)
      (effField J hext m) m (Or.inl (OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_one))).mp hf)
  refine ⟨h, γ, α, J, hext, m, hh_pos, OrderedCommRing.zero_lt_one, hfix_ne,
    discrete_cayley_lyapunov_strict_descent J hSym hext m h γ α 0
      hh_pos OrderedCommRing.zero_lt_one (OrderedCommRing.le_refl 0) hBound hStep hcomm_ne⟩

end FrontierLab.CliffordV2
