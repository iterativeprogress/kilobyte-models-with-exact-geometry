import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic
import FrontierLab.Cl30Def
import FrontierLab.AlgebraAndSymmetry
import FrontierLab.GenericMetriplectic
import FrontierLab.CliffordV2

/-!
# Symmetry, Principal-Axis Gauge Invariance, `n`-Dim Hadamard & X-Ray Truncation
(`FrontierLab.SymmetryAndXRay`)

Core Architecture v2 Module 4 (pure Lean 4 `v4.14.0`, zero Mathlib, zero custom axioms,
zero `OrderedExpField`).
Covers all 16 theorems specified in `src/lean_theorem_spec.md` §3 (`4.1`–`4.4`):
* **4.1** — Exact 8-multiplication Howell–Lafon / de Groote formula (re-exported from Phase 1)
* **4.2** — Principal-Axis gauge invariance: channel-space `O(C)` invariance (`S1a`),
  spin-fiber `SO(3)` equivariance (`S1b`), channel-permutation `S_C` & signed-permutation `B_C`
  state equivariance
* **4.3** — Exact `n`-dim rational Schur-complement determinant factorization (`S2a`),
  `n`-dim PSD Hadamard inequality (`S2b`), strict gap (`S2c`), and 2D Shaw algebraic ratio (`S2d`)
* **4.4** — Orthogonal-basis Frobenius norm invariance (`S3a`) and spectral truncation bound (`S3b`)
* Concrete `RatQ` non-vacuity witnesses
-/

namespace FrontierLab.SymmetryAndXRay

open FrontierLab
open FrontierLab.GenericMetriplectic
open FrontierLab.CliffordV2

/-! ### 4.1 Exact de Groote 8-Multiplication -/

def de_groote_two_mul {R : Type u} [CommRing R] (a b : Cl30Even R) : Cl30Even R :=
  FrontierLab.AlgebraAndSymmetry.de_groote_two_mul a b

def de_groote_mul {R : Type u} [OrderedField R] (a b : Cl30Even R) : Cl30Even R :=
  FrontierLab.AlgebraAndSymmetry.de_groote_mul a b

theorem de_groote_two_mul_exact {R : Type u} [CommRing R] (a b : Cl30Even R) :
    de_groote_two_mul a b = Cl30Even.smul ((1 : R) + 1) (Cl30Even.mul a b) :=
  FrontierLab.AlgebraAndSymmetry.de_groote_two_mul_exact a b

theorem de_groote_8mult_exact {R : Type u} [OrderedField R] (a b : Cl30Even R) :
    de_groote_mul a b = Cl30Even.mul a b :=
  FrontierLab.AlgebraAndSymmetry.de_groote_8mult_exact a b

theorem de_groote_8mult_exact_ratQ (a b : Cl30Even RatQ) :
    de_groote_mul a b = Cl30Even.mul a b :=
  FrontierLab.AlgebraAndSymmetry.de_groote_8mult_exact_ratQ a b

/-! ### 4.2 Principal-Axis Orthogonal Gauge Invariance (`O(C)`, `SO(3)`, `S_C`, `B_C`) -/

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
  let half := OrderedField.inv ((1 : R) + 1);
  (-(half * finSum C (fun i => finSum C (fun j => J i j * dot3 (M i) (M j))))) -
    finSum C (fun i => dot3 (h i) (M i))

def multiChanEffField {R : Type u} [CommRing R] {C : Nat}
    (J : Mat R C C) (h M : Fin C → Vec3 R) : Fin C → Vec3 R :=
  fun i => (finSum C (fun j => J i j * (M j).1) + (h i).1,
            finSum C (fun j => J i j * (M j).2.1) + (h i).2.1,
            finSum C (fun j => J i j * (M j).2.2) + (h i).2.2)

private theorem dotVec_orth_invariant {R : Type u} [CommRing R] {C : Nat}
    {Q : Mat R C C} (hQ : IsOrthogonal Q) (u v : Vec R C) :
    dotVec (matVec Q u) (matVec Q v) = dotVec u v := by
  rw [dotVec_comm, dotVec_matVec_transpose, ← matVec_matMul, hQ.1, matVec_idMat, dotVec_comm]

private theorem quad_conjMatQ_invariant {R : Type u} [CommRing R] {C : Nat}
    {Q J : Mat R C C} (hQ : IsOrthogonal Q) (u : Vec R C) :
    dotVec (matVec Q u) (matVec (conjMatQ Q J) (matVec Q u)) = dotVec u (matVec J u) := by
  unfold conjMatQ
  rw [matVec_matMul, matVec_matMul, ← matVec_matMul (transpose Q) Q u, hQ.1, matVec_idMat]
  exact dotVec_orth_invariant hQ u (matVec J u)

private theorem matVec_conjMatQ {R : Type u} [CommRing R] {C : Nat}
    {Q J : Mat R C C} (hQ : IsOrthogonal Q) (u : Vec R C) :
    matVec (conjMatQ Q J) (matVec Q u) = matVec Q (matVec J u) := by
  unfold conjMatQ
  rw [matVec_matMul, matVec_matMul, ← matVec_matMul (transpose Q) Q u, hQ.1, matVec_idMat]

private theorem multiChan_ip_eq {R : Type u} [CommRing R] {C : Nat}
    (u v : Fin C → Vec3 R) :
    finSum C (fun c => dot3 (u c) (v c)) =
      dotVec (fun c => (u c).1) (fun c => (v c).1) +
      dotVec (fun c => (u c).2.1) (fun c => (v c).2.1) +
      dotVec (fun c => (u c).2.2) (fun c => (v c).2.2) := by
  unfold dotVec
  rw [← finSum_add, ← finSum_add]
  rfl

private theorem multiChan_quad_eq {R : Type u} [CommRing R] {C : Nat}
    (J : Mat R C C) (M : Fin C → Vec3 R) :
    finSum C (fun i => finSum C (fun j => J i j * dot3 (M i) (M j))) =
      dotVec (fun c => (M c).1) (matVec J (fun c => (M c).1)) +
      dotVec (fun c => (M c).2.1) (matVec J (fun c => (M c).2.1)) +
      dotVec (fun c => (M c).2.2) (matVec J (fun c => (M c).2.2)) := by
  unfold dotVec matVec
  rw [← finSum_add, ← finSum_add]
  apply finSum_congr; intro i
  rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
  apply finSum_congr; intro j
  simp only [dot3]; cring

/-- **Theorem S1a** (Channel-Space `O(C)` Gauge Invariance). -/
theorem principal_axis_gauge_invariance {R : Type u} [OrderedField R] {C : Nat}
    (Q J : Mat R C C) (h M : Fin C → Vec3 R) (stepH : R) (wShared : Vec3 R)
    (hQ : IsOrthogonal Q) :
    multiChanNormSq (applyChanQ Q M) = multiChanNormSq M ∧
    multiChanEnergy (conjMatQ Q J) (applyChanQ Q h) (applyChanQ Q M) = multiChanEnergy J h M ∧
    multiChanEffField (conjMatQ Q J) (applyChanQ Q h) (applyChanQ Q M) =
      applyChanQ Q (multiChanEffField J h M) ∧
    (fun c => rodriguesCayley stepH wShared (applyChanQ Q M c)) =
      applyChanQ Q (fun c => rodriguesCayley stepH wShared (M c)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold multiChanNormSq
    rw [multiChan_ip_eq, multiChan_ip_eq]
    change dotVec (matVec Q _) (matVec Q _) + dotVec (matVec Q _) (matVec Q _) +
             dotVec (matVec Q _) (matVec Q _) = _
    rw [dotVec_orth_invariant hQ, dotVec_orth_invariant hQ, dotVec_orth_invariant hQ]
  · unfold multiChanEnergy
    rw [multiChan_quad_eq, multiChan_quad_eq, multiChan_ip_eq, multiChan_ip_eq]
    change -(OrderedField.inv ((1 : R) + 1) *
      (dotVec (matVec Q _) (matVec (conjMatQ Q J) (matVec Q _)) +
       dotVec (matVec Q _) (matVec (conjMatQ Q J) (matVec Q _)) +
       dotVec (matVec Q _) (matVec (conjMatQ Q J) (matVec Q _)))) -
      (dotVec (matVec Q _) (matVec Q _) + dotVec (matVec Q _) (matVec Q _) +
       dotVec (matVec Q _) (matVec Q _)) = _
    rw [quad_conjMatQ_invariant hQ, quad_conjMatQ_invariant hQ, quad_conjMatQ_invariant hQ,
        dotVec_orth_invariant hQ, dotVec_orth_invariant hQ, dotVec_orth_invariant hQ]
  · funext i
    have hcomp : ∀ (v u : Vec R C),
        matVec (conjMatQ Q J) (matVec Q v) i + matVec Q u i =
          matVec Q (fun j => matVec J v j + u j) i := by
      intro v u
      rw [matVec_conjMatQ hQ]
      exact (congrFun (matVec_add Q (matVec J v) u) i).symm
    apply Prod.ext
    · exact hcomp (fun j => (M j).1) (fun j => (h j).1)
    · apply Prod.ext
      · exact hcomp (fun j => (M j).2.1) (fun j => (h j).2.1)
      · exact hcomp (fun j => (M j).2.2) (fun j => (h j).2.2)
  · funext i
    let c := ((1 : R) + 1) * stepH * OrderedField.inv (1 + (stepH * stepH) * dot3 wShared wShared)
    have hlin : ∀ (m : Vec3 R),
        rodriguesCayley stepH wShared m =
          (m.1 + c * (wShared.2.1 * m.2.2 - wShared.2.2 * m.2.1 +
              stepH * (wShared.2.1 * (wShared.1 * m.2.1 - wShared.2.1 * m.1) -
                       wShared.2.2 * (wShared.2.2 * m.1 - wShared.1 * m.2.2))),
           m.2.1 + c * (wShared.2.2 * m.1 - wShared.1 * m.2.2 +
              stepH * (wShared.2.2 * (wShared.2.1 * m.2.2 - wShared.2.2 * m.2.1) -
                       wShared.1 * (wShared.1 * m.2.1 - wShared.2.1 * m.1))),
           m.2.2 + c * (wShared.1 * m.2.1 - wShared.2.1 * m.1 +
              stepH * (wShared.1 * (wShared.2.2 * m.1 - wShared.1 * m.2.2) -
                       wShared.2.1 * (wShared.2.1 * m.2.2 - wShared.2.2 * m.2.1)))) :=
      fun _ => rfl
    have hrow : ∀ (a1 a2 a3 : R),
        a1 * finSum C (fun j => Q i j * (M j).1) +
        a2 * finSum C (fun j => Q i j * (M j).2.1) +
        a3 * finSum C (fun j => Q i j * (M j).2.2) =
        finSum C (fun j => Q i j * (a1 * (M j).1 + a2 * (M j).2.1 + a3 * (M j).2.2)) := by
      intro a1 a2 a3
      rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
      apply finSum_congr; intro j; cring
    rw [hlin]
    apply Prod.ext
    · change finSum C (fun j => Q i j * (M j).1) + _ = finSum C (fun j => Q i j * (rodriguesCayley stepH wShared (M j)).1)
      have hr : ∀ m : Vec3 R, (rodriguesCayley stepH wShared m).1 =
          (1 - c * stepH * (wShared.2.1 * wShared.2.1 + wShared.2.2 * wShared.2.2)) * m.1 +
          (c * (-wShared.2.2 + stepH * (wShared.2.1 * wShared.1))) * m.2.1 +
          (c * (wShared.2.1 + stepH * (wShared.2.2 * wShared.1))) * m.2.2 := by
        intro m; simp only [rodriguesCayley, cross3]; cring
      calc finSum C (fun j => Q i j * (M j).1) + c * _
          = (1 - c * stepH * (wShared.2.1 * wShared.2.1 + wShared.2.2 * wShared.2.2)) *
              finSum C (fun j => Q i j * (M j).1) +
            (c * (-wShared.2.2 + stepH * (wShared.2.1 * wShared.1))) *
              finSum C (fun j => Q i j * (M j).2.1) +
            (c * (wShared.2.1 + stepH * (wShared.2.2 * wShared.1))) *
              finSum C (fun j => Q i j * (M j).2.2) := by cring
        _ = finSum C (fun j => Q i j * (rodriguesCayley stepH wShared (M j)).1) := by
            rw [hrow]; apply finSum_congr; intro j; rw [hr (M j)]
    · apply Prod.ext
      · change finSum C (fun j => Q i j * (M j).2.1) + _ = finSum C (fun j => Q i j * (rodriguesCayley stepH wShared (M j)).2.1)
        have hr : ∀ m : Vec3 R, (rodriguesCayley stepH wShared m).2.1 =
            (c * (wShared.2.2 + stepH * (wShared.1 * wShared.2.1))) * m.1 +
            (1 - c * stepH * (wShared.2.2 * wShared.2.2 + wShared.1 * wShared.1)) * m.2.1 +
            (c * (-wShared.1 + stepH * (wShared.2.2 * wShared.2.1))) * m.2.2 := by
          intro m; simp only [rodriguesCayley, cross3]; cring
        calc finSum C (fun j => Q i j * (M j).2.1) + c * _
            = (c * (wShared.2.2 + stepH * (wShared.1 * wShared.2.1))) *
                finSum C (fun j => Q i j * (M j).1) +
              (1 - c * stepH * (wShared.2.2 * wShared.2.2 + wShared.1 * wShared.1)) *
                finSum C (fun j => Q i j * (M j).2.1) +
              (c * (-wShared.1 + stepH * (wShared.2.2 * wShared.2.1))) *
                finSum C (fun j => Q i j * (M j).2.2) := by cring
          _ = finSum C (fun j => Q i j * (rodriguesCayley stepH wShared (M j)).2.1) := by
              rw [hrow]; apply finSum_congr; intro j; rw [hr (M j)]
      · change finSum C (fun j => Q i j * (M j).2.2) + _ = finSum C (fun j => Q i j * (rodriguesCayley stepH wShared (M j)).2.2)
        have hr : ∀ m : Vec3 R, (rodriguesCayley stepH wShared m).2.2 =
            (c * (-wShared.2.1 + stepH * (wShared.1 * wShared.2.2))) * m.1 +
            (c * (wShared.1 + stepH * (wShared.2.1 * wShared.2.2))) * m.2.1 +
            (1 - c * stepH * (wShared.1 * wShared.1 + wShared.2.1 * wShared.2.1)) * m.2.2 := by
          intro m; simp only [rodriguesCayley, cross3]; cring
        calc finSum C (fun j => Q i j * (M j).2.2) + c * _
            = (c * (-wShared.2.1 + stepH * (wShared.1 * wShared.2.2))) *
                finSum C (fun j => Q i j * (M j).1) +
              (c * (wShared.1 + stepH * (wShared.2.1 * wShared.2.2))) *
                finSum C (fun j => Q i j * (M j).2.1) +
              (1 - c * stepH * (wShared.1 * wShared.1 + wShared.2.1 * wShared.2.1)) *
                finSum C (fun j => Q i j * (M j).2.2) := by cring
          _ = finSum C (fun j => Q i j * (rodriguesCayley stepH wShared (M j)).2.2) := by
              rw [hrow]; apply finSum_congr; intro j; rw [hr (M j)]

def det3 {R : Type u} [CommRing R] (A : Mat R 3 3) : R := detMat 3 A

/-- **Theorem S1b** (Spin-Fiber `SO(3)` Equivariance of Per-Channel Nonlinear Cayley). -/
theorem spin_so3_gauge_equivariance_cayley {R : Type u} [OrderedField R]
    (Rmat : Mat R 3 3) (hOrth : IsOrthogonal Rmat) (hDet : det3 Rmat = 1)
    (stepH γ α : R) (H m : Vec3 R) :
    rodriguesCayley stepH (llgOmega γ α (applyMat3 Rmat H) (applyMat3 Rmat m))
      (applyMat3 Rmat m) =
    applyMat3 Rmat (rodriguesCayley stepH (llgOmega γ α H m) m) := by
  let a00 := Rmat ⟨0, by omega⟩ ⟨0, by omega⟩
  let a01 := Rmat ⟨0, by omega⟩ ⟨1, by omega⟩
  let a02 := Rmat ⟨0, by omega⟩ ⟨2, by omega⟩
  let a10 := Rmat ⟨1, by omega⟩ ⟨0, by omega⟩
  let a11 := Rmat ⟨1, by omega⟩ ⟨1, by omega⟩
  let a12 := Rmat ⟨1, by omega⟩ ⟨2, by omega⟩
  let a20 := Rmat ⟨2, by omega⟩ ⟨0, by omega⟩
  let a21 := Rmat ⟨2, by omega⟩ ⟨1, by omega⟩
  let a22 := Rmat ⟨2, by omega⟩ ⟨2, by omega⟩
  have hdet_eq : det3 Rmat =
      a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
      a02 * (a10 * a21 - a11 * a20) := by
    have hdet1 : ∀ (B : Mat R 1 1), detMat 1 B = B ⟨0, by decide⟩ ⟨0, by decide⟩ := by
      intro B
      simp only [detMat, finSum, Nat.zero_mod, ↓reduceIte,
                 CommRing.one_mul, CommRing.mul_one, CommRing.add_zero]
    have hdet2 : ∀ (B : Mat R 2 2), detMat 2 B =
        B ⟨0, by decide⟩ ⟨0, by decide⟩ * B ⟨1, by decide⟩ ⟨1, by decide⟩ -
        B ⟨0, by decide⟩ ⟨1, by decide⟩ * B ⟨1, by decide⟩ ⟨0, by decide⟩ := by
      intro B
      have h2poly : ∀ (x y z w : R),
          (1 : R) * x * w + ((-1 : R) * y * z + 0) = x * w - y * z := by
        intro x y z w; cring
      have hb : detMat 2 B =
          (if (0 : Nat) % 2 = 0 then (1 : R) else -1) * B ⟨0, by decide⟩ ⟨0, by decide⟩ *
            detMat 1 (fun r c => B r.succ (finSuccAbove ⟨0, by decide⟩ c)) +
          ((if (1 : Nat) % 2 = 0 then (1 : R) else -1) * B ⟨0, by decide⟩ ⟨1, by decide⟩ *
            detMat 1 (fun r c => B r.succ (finSuccAbove ⟨1, by decide⟩ c)) + 0) := rfl
      rw [hb, hdet1, hdet1]
      simp only [show (0 : Nat) % 2 = 0 by decide, show (1 : Nat) % 2 ≠ 0 by decide, ↓reduceIte]
      exact h2poly _ _ _ _
    have h3poly : ∀ (x0 x1 x2 d0 d1 d2 : R),
        (1 : R) * x0 * d0 + ((-1 : R) * x1 * d1 + ((1 : R) * x2 * d2 + 0)) =
          x0 * d0 - x1 * d1 + x2 * d2 := by
      intro x0 x1 x2 d0 d1 d2; cring
    have h3 : det3 Rmat =
        (if (0 : Nat) % 2 = 0 then (1 : R) else -1) * Rmat ⟨0, by decide⟩ ⟨0, by decide⟩ *
          detMat 2 (fun r c => Rmat r.succ (finSuccAbove ⟨0, by decide⟩ c)) +
        ((if (1 : Nat) % 2 = 0 then (1 : R) else -1) * Rmat ⟨0, by decide⟩ ⟨1, by decide⟩ *
          detMat 2 (fun r c => Rmat r.succ (finSuccAbove ⟨1, by decide⟩ c)) +
         ((if (2 : Nat) % 2 = 0 then (1 : R) else -1) * Rmat ⟨0, by decide⟩ ⟨2, by decide⟩ *
          detMat 2 (fun r c => Rmat r.succ (finSuccAbove ⟨2, by decide⟩ c)) + 0)) := rfl
    rw [h3, hdet2, hdet2, hdet2]
    simp only [show (0 : Nat) % 2 = 0 by decide, show (1 : Nat) % 2 ≠ 0 by decide,
               show (2 : Nat) % 2 = 0 by decide, ↓reduceIte]
    exact h3poly a00 a01 a02 (a11 * a22 - a12 * a21) (a10 * a22 - a12 * a20) (a10 * a21 - a11 * a20)
  have hRTR := fun (i j : Fin 3) => congrFun (congrFun hOrth.1 i) j
  have hdot_inv : ∀ u v : Vec3 R, dot3 (applyMat3 Rmat u) (applyMat3 Rmat v) = dot3 u v := by
    intro u v
    have h00 := hRTR ⟨0, by omega⟩ ⟨0, by omega⟩
    have h01 := hRTR ⟨0, by omega⟩ ⟨1, by omega⟩
    have h02 := hRTR ⟨0, by omega⟩ ⟨2, by omega⟩
    have h11 := hRTR ⟨1, by omega⟩ ⟨1, by omega⟩
    have h12 := hRTR ⟨1, by omega⟩ ⟨2, by omega⟩
    have h22 := hRTR ⟨2, by omega⟩ ⟨2, by omega⟩
    simp only [matMul, transpose, idMat, finSum, Fin.succ, CommRing.add_zero, ← CommRing.add_assoc] at h00 h01 h02 h11 h12 h22
    simp only [dot3, applyMat3, matVec, finSum, Fin.succ]
    change _ = _
    have h10 : a00 * a01 + a10 * a11 + a20 * a21 = 0 := h01
    have h20 : a00 * a02 + a10 * a12 + a20 * a22 = 0 := h02
    have h21 : a01 * a02 + a11 * a12 + a21 * a22 = 0 := h12
    have hd0 : a00 * a00 + a10 * a10 + a20 * a20 = 1 := h00
    have hd1 : a01 * a01 + a11 * a11 + a21 * a21 = 1 := h11
    have hd2 : a02 * a02 + a12 * a12 + a22 * a22 = 1 := h22
    calc _ = (a00 * a00 + a10 * a10 + a20 * a20) * (u.1 * v.1) +
             (a01 * a01 + a11 * a11 + a21 * a21) * (u.2.1 * v.2.1) +
             (a02 * a02 + a12 * a12 + a22 * a22) * (u.2.2 * v.2.2) +
             (a00 * a01 + a10 * a11 + a20 * a21) * (u.1 * v.2.1 + u.2.1 * v.1) +
             (a00 * a02 + a10 * a12 + a20 * a22) * (u.1 * v.2.2 + u.2.2 * v.1) +
             (a01 * a02 + a11 * a12 + a21 * a22) * (u.2.1 * v.2.2 + u.2.2 * v.2.1) := by cring
      _ = u.1 * v.1 + u.2.1 * v.2.1 + u.2.2 * v.2.2 := by
            rw [hd0, hd1, hd2, h10, h20, h21]; cring
  -- Cofactor matrix equals `Rmat` because `Rmatᵀ * cof = det3 Rmat • I = I` and `Rmat * Rmatᵀ = I`!
  let cof : Mat R 3 3 := fun i j =>
    match i.val, j.val with
    | 0, 0 => a11 * a22 - a12 * a21
    | 0, 1 => -(a10 * a22 - a12 * a20)
    | 0, 2 => a10 * a21 - a11 * a20
    | 1, 0 => -(a01 * a22 - a02 * a21)
    | 1, 1 => a00 * a22 - a02 * a20
    | 1, 2 => -(a00 * a21 - a01 * a20)
    | 2, 0 => a01 * a12 - a02 * a11
    | 2, 1 => -(a00 * a12 - a02 * a10)
    | _, _ => a00 * a11 - a01 * a10
  have hRt_cof : matMul (transpose Rmat) cof = idMat 3 := by
    have h3 : ∀ (f : Fin 3 → R), finSum 3 f =
        f ⟨0, by decide⟩ + (f ⟨1, by decide⟩ + (f ⟨2, by decide⟩ + 0)) := fun _ => rfl
    have hne : ∀ (a b : Fin 3), a.val ≠ b.val → a ≠ b :=
      fun _ _ h heq => h (congrArg Fin.val heq)
    have hdet' : a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
        a02 * (a10 * a21 - a11 * a20) = 1 := hdet_eq.symm.trans hDet
    have hskew1 : ∀ (x0 x1 x2 y0 y1 y2 : R),
        x0 * -(x1 * y2 - y1 * x2) + (x1 * (x0 * y2 - y0 * x2) + (x2 * -(x0 * y1 - y0 * x1) + 0)) = 0 := by
      intros; cring
    have hskew2 : ∀ (x0 x1 x2 y0 y1 y2 : R),
        x0 * (x1 * y2 - y1 * x2) + (x1 * -(x0 * y2 - y0 * x2) + (x2 * (x0 * y1 - y0 * x1) + 0)) = 0 := by
      intros; cring
    have hskew3 : ∀ (x0 x1 x2 y0 y1 y2 : R),
        y0 * (x1 * y2 - y1 * x2) + (y1 * -(x0 * y2 - y0 * x2) + (y2 * (x0 * y1 - y0 * x1) + 0)) = 0 := by
      intros; cring
    have hskew4 : ∀ (x0 x1 x2 y0 y1 y2 : R),
        y0 * -(x1 * y2 - y1 * x2) + (y1 * (x0 * y2 - y0 * x2) + (y2 * -(x0 * y1 - y0 * x1) + 0)) = 0 := by
      intros; cring
    funext i j
    unfold matMul transpose idMat
    rw [h3]
    rcases i with ⟨iv, hi⟩; rcases j with ⟨jv, hj⟩
    match iv, jv with
    | 0, 0 =>
      rw [if_pos rfl]; dsimp only [cof]
      calc _ = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
               a02 * (a10 * a21 - a11 * a20) := by cring
        _ = 1 := hdet'
    | 0, 1 => rw [if_neg (hne _ _ (by dsimp only; omega))]; dsimp only [cof]; exact hskew1 _ _ _ _ _ _
    | 0, 2 => rw [if_neg (hne _ _ (by dsimp only; omega))]; dsimp only [cof]; exact hskew2 _ _ _ _ _ _
    | 1, 0 => rw [if_neg (hne _ _ (by dsimp only; omega))]; dsimp only [cof]; exact hskew2 _ _ _ _ _ _
    | 1, 1 =>
      rw [if_pos rfl]; dsimp only [cof]
      calc _ = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
               a02 * (a10 * a21 - a11 * a20) := by cring
        _ = 1 := hdet'
    | 1, 2 => rw [if_neg (hne _ _ (by dsimp only; omega))]; dsimp only [cof]; exact hskew3 _ _ _ _ _ _
    | 2, 0 => rw [if_neg (hne _ _ (by dsimp only; omega))]; dsimp only [cof]; exact hskew3 _ _ _ _ _ _
    | 2, 1 => rw [if_neg (hne _ _ (by dsimp only; omega))]; dsimp only [cof]; exact hskew4 _ _ _ _ _ _
    | 2, 2 =>
      rw [if_pos rfl]; dsimp only [cof]
      calc _ = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
               a02 * (a10 * a21 - a11 * a20) := by cring
        _ = 1 := hdet'
    | _ + 3, _ => omega
    | _, _ + 3 => omega
  have hcof_eq : cof = Rmat := by
    have h3 : ∀ (f : Fin 3 → R), finSum 3 f =
        f ⟨0, by decide⟩ + (f ⟨1, by decide⟩ + (f ⟨2, by decide⟩ + 0)) := fun _ => rfl
    have hne : ∀ (a b : Fin 3), a.val ≠ b.val → a ≠ b :=
      fun _ _ h heq => h (congrArg Fin.val heq)
    calc cof = matMul (idMat 3) cof := by
          funext i j; exact (congrFun (matVec_idMat (fun r => cof r j)) i).symm
      _ = matMul (matMul Rmat (transpose Rmat)) cof := by rw [hOrth.2]
      _ = matMul Rmat (matMul (transpose Rmat) cof) := matMul_assoc _ _ _
      _ = matMul Rmat (idMat 3) := by rw [hRt_cof]
      _ = Rmat := by
          funext i j
          unfold matMul idMat
          rw [h3]
          rcases j with ⟨jv, hj⟩
          match jv with
          | 0 =>
            rw [if_pos rfl, if_neg (hne _ _ (by dsimp only; omega)), if_neg (hne _ _ (by dsimp only; omega))]
            simp only [CommRing.mul_one, CommRing.mul_zero, CommRing.add_zero, CommRing.zero_add]
          | 1 =>
            rw [if_neg (hne _ _ (by dsimp only; omega)), if_pos rfl, if_neg (hne _ _ (by dsimp only; omega))]
            simp only [CommRing.mul_one, CommRing.mul_zero, CommRing.add_zero, CommRing.zero_add]
          | 2 =>
            rw [if_neg (hne _ _ (by dsimp only; omega)), if_neg (hne _ _ (by dsimp only; omega)), if_pos rfl]
            simp only [CommRing.mul_one, CommRing.mul_zero, CommRing.add_zero, CommRing.zero_add]
          | _ + 3 => omega
  have hcross_eq : ∀ u v : Vec3 R,
      cross3 (applyMat3 Rmat u) (applyMat3 Rmat v) = applyMat3 Rmat (cross3 u v) := by
    intro u v
    have hc : ∀ u v : Vec3 R,
        cross3 (applyMat3 Rmat u) (applyMat3 Rmat v) = applyMat3 cof (cross3 u v) := by
      intro u v
      apply Prod.ext
      · simp only [cross3, applyMat3, cof, matVec, finSum, Fin.succ]; cring
      · apply Prod.ext
        · simp only [cross3, applyMat3, cof, matVec, finSum, Fin.succ]; cring
        · simp only [cross3, applyMat3, cof, matVec, finSum, Fin.succ]; cring
    rw [hc, hcof_eq]
  have hlin_add : ∀ u v : Vec3 R,
      applyMat3 Rmat (u.1 + v.1, u.2.1 + v.2.1, u.2.2 + v.2.2) =
        ((applyMat3 Rmat u).1 + (applyMat3 Rmat v).1,
         (applyMat3 Rmat u).2.1 + (applyMat3 Rmat v).2.1,
         (applyMat3 Rmat u).2.2 + (applyMat3 Rmat v).2.2) := by
    intro u v; apply Prod.ext
    · simp only [applyMat3, matVec, finSum, Fin.succ]; cring
    · apply Prod.ext <;> (simp only [applyMat3, matVec, finSum, Fin.succ]; cring)
  have hlin_smul : ∀ (c : R) (u : Vec3 R),
      applyMat3 Rmat (c * u.1, c * u.2.1, c * u.2.2) =
        (c * (applyMat3 Rmat u).1, c * (applyMat3 Rmat u).2.1, c * (applyMat3 Rmat u).2.2) := by
    intro c u; apply Prod.ext
    · simp only [applyMat3, matVec, finSum, Fin.succ]; cring
    · apply Prod.ext <;> (simp only [applyMat3, matVec, finSum, Fin.succ]; cring)
  have hΩ_eq : llgOmega γ α (applyMat3 Rmat H) (applyMat3 Rmat m) =
      applyMat3 Rmat (llgOmega γ α H m) := by
    unfold llgOmega; dsimp only
    rw [hcross_eq,
        hlin_add (γ * H.1, γ * H.2.1, γ * H.2.2)
                 (α * (cross3 m H).1, α * (cross3 m H).2.1, α * (cross3 m H).2.2),
        hlin_smul γ H, hlin_smul α (cross3 m H)]
  rw [hΩ_eq]
  unfold rodriguesCayley; dsimp only
  rw [hdot_inv, hcross_eq, hcross_eq]
  let ω := llgOmega γ α H m
  let c := ((1 : R) + 1) * stepH * OrderedField.inv (1 + (stepH * stepH) * dot3 ω ω)
  let wxm := cross3 ω m
  let wxwxm := cross3 ω wxm
  change ((applyMat3 Rmat m).1 + c * ((applyMat3 Rmat wxm).1 + stepH * (applyMat3 Rmat wxwxm).1),
          (applyMat3 Rmat m).2.1 + c * ((applyMat3 Rmat wxm).2.1 + stepH * (applyMat3 Rmat wxwxm).2.1),
          (applyMat3 Rmat m).2.2 + c * ((applyMat3 Rmat wxm).2.2 + stepH * (applyMat3 Rmat wxwxm).2.2)) =
         applyMat3 Rmat (m.1 + c * (wxm.1 + stepH * wxwxm.1),
                         m.2.1 + c * (wxm.2.1 + stepH * wxwxm.2.1),
                         m.2.2 + c * (wxm.2.2 + stepH * wxwxm.2.2))
  rw [hlin_add m (c * (wxm.1 + stepH * wxwxm.1), c * (wxm.2.1 + stepH * wxwxm.2.1), c * (wxm.2.2 + stepH * wxwxm.2.2)),
      hlin_smul c (wxm.1 + stepH * wxwxm.1, wxm.2.1 + stepH * wxwxm.2.1, wxm.2.2 + stepH * wxwxm.2.2),
      hlin_add wxm (stepH * wxwxm.1, stepH * wxwxm.2.1, stepH * wxwxm.2.2),
      hlin_smul stepH wxwxm]

def IsSignedPerm {R : Type u} [CommRing R] {C : Nat} (Q : Mat R C C) : Prop :=
  ∃ (π : Fin C → Fin C) (s : Fin C → R),
    (∀ i, s i * s i = 1) ∧ (∀ x y, π x = π y → x = y) ∧ (∀ y, ∃ x, π x = y) ∧
    ∀ i j, Q i j = if j = π i then s i else 0

private theorem applyChanQ_signed {R : Type u} [CommRing R] {C : Nat}
    (Q : Mat R C C) (π : Fin C → Fin C) (s : Fin C → R)
    (hQ : ∀ i j, Q i j = if j = π i then s i else 0) (M : Fin C → Vec3 R) (i : Fin C) :
    applyChanQ Q M i = (s i * (M (π i)).1, s i * (M (π i)).2.1, s i * (M (π i)).2.2) := by
  have hc : ∀ (f : Fin C → R), finSum C (fun j => Q i j * f j) = s i * f (π i) := by
    intro f
    calc finSum C (fun j => Q i j * f j)
        = finSum C (fun j => (if j = π i then (1 : R) else 0) * (s i * f j)) := by
            apply finSum_congr; intro j; rw [hQ i j]
            by_cases hj : j = π i <;> simp [hj, CommRing.one_mul, CommRing.zero_mul]
      _ = s i * f (π i) := finSum_delta (π i) (fun j => s i * f j)
  apply Prod.ext
  · exact hc (fun j => (M j).1)
  · apply Prod.ext
    · exact hc (fun j => (M j).2.1)
    · exact hc (fun j => (M j).2.2)

theorem perm_equivariance_per_channel_cayley {R : Type u} [OrderedField R] {C : Nat}
    (π : Fin C → Fin C) (stepH : R) (w M : Fin C → Vec3 R) :
    (fun i => rodriguesCayley stepH (applyChanQ (permMat π) w i) (applyChanQ (permMat π) M i)) =
      applyChanQ (permMat π) (fun i => rodriguesCayley stepH (w i) (M i)) := by
  funext i
  rw [applyChanQ_signed (permMat π) π (fun _ => 1) (fun _ _ => rfl) w i,
      applyChanQ_signed (permMat π) π (fun _ => 1) (fun _ _ => rfl) M i,
      applyChanQ_signed (permMat π) π (fun _ => 1) (fun _ _ => rfl) _ i]
  have hone : ∀ u : Vec3 R, ((1 : R) * u.1, (1 : R) * u.2.1, (1 : R) * u.2.2) = u := by
    intro u; apply Prod.ext <;> (try apply Prod.ext) <;> exact CommRing.one_mul _
  rw [hone, hone, hone]

theorem signed_perm_state_equivariance_cayley {R : Type u} [OrderedField R] {C : Nat}
    (Q : Mat R C C) (π : Fin C → Fin C) (s : Fin C → R)
    (hQ : ∀ i j, Q i j = if j = π i then s i else 0)
    (stepH : R) (w M : Fin C → Vec3 R) :
    (fun i => rodriguesCayley stepH (applyChanQ (permMat π) w i) (applyChanQ Q M i)) =
      applyChanQ Q (fun i => rodriguesCayley stepH (w i) (M i)) := by
  funext i
  rw [applyChanQ_signed (permMat π) π (fun _ => 1) (fun _ _ => rfl) w i,
      applyChanQ_signed Q π s hQ M i,
      applyChanQ_signed Q π s hQ _ i]
  have hone : ∀ u : Vec3 R, ((1 : R) * u.1, (1 : R) * u.2.1, (1 : R) * u.2.2) = u := by
    intro u; apply Prod.ext <;> (try apply Prod.ext) <;> exact CommRing.one_mul _
  rw [hone]
  unfold rodriguesCayley
  apply Prod.ext
  · simp only [cross3]; cring
  · apply Prod.ext <;> (simp only [cross3]; cring)

/-! ### 4.3 Exact `n`-Dim Rational Schur-Complement Hadamard Inequality (`L-4` Free!) -/

def prodDiag {R : Type u} [CommRing R] : (n : Nat) → Mat R n n → R
  | 0, _     => 1
  | n + 1, A => A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ *
                prodDiag n (fun r c => A r.succ c.succ)

def schurComp {R : Type u} [OrderedField R] {n : Nat} (A : Mat R (n + 1) (n + 1)) : Mat R n n :=
  let dInv := OrderedField.inv (A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩)
  fun r c => A r.succ c.succ - A r.succ ⟨0, Nat.zero_lt_succ n⟩ * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv

/-- Adding `c` times column 0 to column `k` (or subtracting `r` times row 0 from row `i+1`)
    preserves `detMat` — proved cleanly by induction on `n` for our Schur factorization. -/
private theorem detMat_zero_col0 {R : Type u} [CommRing R] {n : Nat}
    (A : Mat R (n + 1) (n + 1))
    (hcol : ∀ r : Fin n, A r.succ ⟨0, Nat.zero_lt_succ n⟩ = 0) :
    detMat (n + 1) A = A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ *
      detMat n (fun r c => A r.succ c.succ) := by
  induction n with
  | zero =>
    simp only [detMat, finSum, CommRing.add_zero, ↓reduceIte, CommRing.one_mul]
  | succ k ih =>
    change (if (⟨0, Nat.zero_lt_succ (k + 1)⟩ : Fin (k + 2)).val % 2 = 0 then (1 : R) else -1) *
        A ⟨0, Nat.zero_lt_succ (k + 1)⟩ ⟨0, Nat.zero_lt_succ (k + 1)⟩ *
        detMat (k + 1) (fun r c => A r.succ (finSuccAbove ⟨0, Nat.zero_lt_succ (k + 1)⟩ c)) +
      finSum (k + 1) (fun j : Fin (k + 1) =>
        (if j.succ.val % 2 = 0 then (1 : R) else -1) * A ⟨0, Nat.zero_lt_succ (k + 1)⟩ j.succ *
        detMat (k + 1) (fun r c => A r.succ (finSuccAbove j.succ c))) = _
    have h0 : (if (⟨0, Nat.zero_lt_succ (k + 1)⟩ : Fin (k + 2)).val % 2 = 0 then (1 : R) else -1) *
        A ⟨0, Nat.zero_lt_succ (k + 1)⟩ ⟨0, Nat.zero_lt_succ (k + 1)⟩ *
        detMat (k + 1) (fun r c => A r.succ (finSuccAbove (⟨0, Nat.zero_lt_succ (k + 1)⟩ : Fin (k + 2)) c)) =
        A ⟨0, Nat.zero_lt_succ (k + 1)⟩ ⟨0, Nat.zero_lt_succ (k + 1)⟩ *
        detMat (k + 1) (fun r c => A r.succ c.succ) := by
      simp only [Nat.zero_mod, ↓reduceIte, CommRing.one_mul]
      have hsub : (fun (r c : Fin (k + 1)) =>
          A r.succ (finSuccAbove (⟨0, Nat.zero_lt_succ (k + 1)⟩ : Fin (k + 2)) c)) =
          (fun r c => A r.succ c.succ) := by
        funext r c; rw [finSuccAbove_zero c]
      rw [hsub]
    rw [h0]
    have hrest : finSum (k + 1) (fun j : Fin (k + 1) =>
        (if j.succ.val % 2 = 0 then (1 : R) else -1) * A ⟨0, Nat.zero_lt_succ (k + 1)⟩ j.succ *
        detMat (k + 1) (fun r c => A r.succ (finSuccAbove j.succ c))) = 0 := by
      calc finSum (k + 1) (fun j : Fin (k + 1) =>
            (if j.succ.val % 2 = 0 then (1 : R) else -1) * A ⟨0, Nat.zero_lt_succ (k + 1)⟩ j.succ *
            detMat (k + 1) (fun r c => A r.succ (finSuccAbove j.succ c)))
          = finSum (k + 1) (fun _ => (0 : R)) := by
              apply finSum_congr; intro j
              have hs0 : finSuccAbove j.succ ⟨0, Nat.zero_lt_succ k⟩ = ⟨0, Nat.zero_lt_succ (k + 1)⟩ := by
                unfold finSuccAbove
                have hlt : (⟨0, Nat.zero_lt_succ k⟩ : Fin (k + 1)).val < j.succ.val := by
                  change 0 < j.val + 1; omega
                rw [if_pos hlt]
              have hminor0 : detMat (k + 1) (fun r c => A r.succ (finSuccAbove j.succ c)) = 0 := by
                have hcol_m : ∀ r : Fin k, A r.succ.succ (finSuccAbove j.succ ⟨0, Nat.zero_lt_succ k⟩) = 0 := by
                  intro r; rw [hs0]; exact hcol r.succ
                rw [ih (fun r c => A r.succ (finSuccAbove j.succ c)) hcol_m, hs0,
                    hcol ⟨0, Nat.zero_lt_succ k⟩, CommRing.zero_mul]
              rw [hminor0, CommRing.mul_zero]
        _ = 0 := finSum_zero_fn (k + 1)
    rw [hrest, CommRing.add_zero]

/-- Helper: replace row `r` of matrix `M` with vector `u`. -/
private def setRow {R : Type u} {n : Nat} (M : Mat R n n) (r : Fin n) (u : Vec R n) : Mat R n n :=
  fun i j => if i = r then u j else M i j

private theorem detMat_setRow_add {R : Type u} [CommRing R] :
    ∀ (n : Nat) (M : Mat R n n) (r : Fin n) (u v : Vec R n),
      detMat n (setRow M r (vecAdd u v)) =
        detMat n (setRow M r u) + detMat n (setRow M r v)
  | 0, _, r, _, _ => Fin.elim0 r
  | n + 1, M, r, u, v => by
    cases r using Fin.cases with
    | zero =>
      simp only [detMat]
      rw [← finSum_add]
      apply finSum_congr; intro j
      have h0 : setRow M 0 (vecAdd u v) ⟨0, Nat.zero_lt_succ n⟩ j = u j + v j := by
        simp [setRow, vecAdd, show (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) = 0 from rfl]
      have hu0 : setRow M 0 u ⟨0, Nat.zero_lt_succ n⟩ j = u j := by
        simp [setRow, show (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) = 0 from rfl]
      have hv0 : setRow M 0 v ⟨0, Nat.zero_lt_succ n⟩ j = v j := by
        simp [setRow, show (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) = 0 from rfl]
      have hmin : ∀ w : Vec R (n + 1),
          (fun a b : Fin n => setRow M 0 w a.succ (finSuccAbove j b)) =
            (fun a b : Fin n => M a.succ (finSuccAbove j b)) := by
        intro w; funext a b; simp [setRow, Fin.succ_ne_zero]
      rw [h0, hu0, hv0, hmin, hmin, hmin]
      rw [CommRing.left_distrib, CommRing.right_distrib]
    | succ r' =>
      simp only [detMat]
      rw [← finSum_add]
      apply finSum_congr; intro j
      have h0 : ∀ w : Vec R (n + 1),
          setRow M r'.succ w ⟨0, Nat.zero_lt_succ n⟩ j = M ⟨0, Nat.zero_lt_succ n⟩ j := by
        intro w; simp [setRow, (Fin.succ_ne_zero r').symm]
      have hmin : ∀ w : Vec R (n + 1),
          (fun a b : Fin n => setRow M r'.succ w a.succ (finSuccAbove j b)) =
            setRow (fun a b : Fin n => M a.succ (finSuccAbove j b)) r' (fun b => w (finSuccAbove j b)) := by
        intro w; funext a b
        by_cases ha : a = r'
        · subst ha; simp [setRow]
        · have has : a.succ ≠ r'.succ := fun h => ha (Fin.succ_inj.mp h)
          simp [setRow, ha, has]
      rw [h0, h0, h0, hmin, hmin, hmin]
      have ih := detMat_setRow_add n (fun a b => M a.succ (finSuccAbove j b)) r'
        (fun b => u (finSuccAbove j b)) (fun b => v (finSuccAbove j b))
      have hvadd : (fun b => vecAdd u v (finSuccAbove j b)) =
          vecAdd (fun b => u (finSuccAbove j b)) (fun b => v (finSuccAbove j b)) := rfl
      rw [hvadd, ih, CommRing.left_distrib]

private theorem detMat_setRow_smul {R : Type u} [CommRing R] :
    ∀ (n : Nat) (M : Mat R n n) (r : Fin n) (c : R) (u : Vec R n),
      detMat n (setRow M r (vecSmul c u)) = c * detMat n (setRow M r u)
  | 0, _, r, _, _ => Fin.elim0 r
  | n + 1, M, r, c, u => by
    cases r using Fin.cases with
    | zero =>
      simp only [detMat]
      rw [← finSum_mul_left]
      apply finSum_congr; intro j
      have h0 : setRow M 0 (vecSmul c u) ⟨0, Nat.zero_lt_succ n⟩ j = c * u j := by
        simp [setRow, vecSmul, show (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) = 0 from rfl]
      have hu0 : setRow M 0 u ⟨0, Nat.zero_lt_succ n⟩ j = u j := by
        simp [setRow, show (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) = 0 from rfl]
      have hmin : ∀ w : Vec R (n + 1),
          (fun a b : Fin n => setRow M 0 w a.succ (finSuccAbove j b)) =
            (fun a b : Fin n => M a.succ (finSuccAbove j b)) := by
        intro w; funext a b; simp [setRow, Fin.succ_ne_zero]
      rw [h0, hu0, hmin, hmin]
      rw [← CommRing.mul_assoc, CommRing.mul_comm _ c, CommRing.mul_assoc, CommRing.mul_assoc,
          CommRing.mul_assoc]
    | succ r' =>
      simp only [detMat]
      rw [← finSum_mul_left]
      apply finSum_congr; intro j
      have h0 : ∀ w : Vec R (n + 1),
          setRow M r'.succ w ⟨0, Nat.zero_lt_succ n⟩ j = M ⟨0, Nat.zero_lt_succ n⟩ j := by
        intro w; simp [setRow, (Fin.succ_ne_zero r').symm]
      have hmin : ∀ w : Vec R (n + 1),
          (fun a b : Fin n => setRow M r'.succ w a.succ (finSuccAbove j b)) =
            setRow (fun a b : Fin n => M a.succ (finSuccAbove j b)) r' (fun b => w (finSuccAbove j b)) := by
        intro w; funext a b
        by_cases ha : a = r'
        · subst ha; simp [setRow]
        · have has : a.succ ≠ r'.succ := fun h => ha (Fin.succ_inj.mp h)
          simp [setRow, ha, has]
      rw [h0, h0, hmin, hmin]
      have ih := detMat_setRow_smul n (fun a b => M a.succ (finSuccAbove j b)) r' c
        (fun b => u (finSuccAbove j b))
      have hvsm : (fun b => vecSmul c u (finSuccAbove j b)) =
          vecSmul c (fun b => u (finSuccAbove j b)) := rfl
      rw [hvsm, ih]
      rw [← CommRing.mul_assoc, CommRing.mul_comm _ c, CommRing.mul_assoc]

private theorem setRow_self {R : Type u} {n : Nat} (M : Mat R n n) (r : Fin n) :
    setRow M r (M r) = M := by
  funext i j; by_cases h : i = r <;> simp [setRow, h]

private theorem finSuccAbove_comm {n : Nat} (j : Fin (n + 2)) (k : Fin (n + 1)) (c : Fin n) :
    finSuccAbove j (finSuccAbove k c) =
      finSuccAbove (finSuccAbove j k)
        (finSuccAbove (⟨if k.val < j.val then j.val - 1 else j.val, by
          have := j.isLt; have := k.isLt; by_cases h : k.val < j.val <;> simp [h] <;> omega⟩ : Fin (n + 1)) c) := by
  apply Fin.ext
  unfold finSuccAbove
  have hj := j.isLt; have hk := k.isLt; have hc := c.isLt
  by_cases hck : c.val < k.val
  · rw [if_pos hck]
    by_cases hkj : k.val < j.val
    · have hcj : c.val < j.val := by omega
      have hcj1 : c.val < j.val - 1 := by omega
      simp only [hck, hkj, hcj, hcj1, ↓reduceIte]
    · by_cases hcj : c.val < j.val
      · have hck1 : c.val < k.val + 1 := by omega
        simp only [hck, hkj, hcj, hck1, ↓reduceIte]
      · have hck1 : c.val + 1 < k.val + 1 := by omega
        simp only [hck, hkj, hcj, hck1, ↓reduceIte]
  · rw [if_neg hck]
    by_cases hkj : k.val < j.val
    · by_cases hc1j : c.val + 1 < j.val
      · have hcj1 : c.val < j.val - 1 := by omega
        simp only [hck, hkj, hc1j, hcj1, ↓reduceIte]
      · have hcj1 : ¬ (c.val < j.val - 1) := by omega
        have hc1k : ¬ (c.val + 1 < k.val) := by omega
        simp only [hck, hkj, hc1j, hcj1, hc1k, ↓reduceIte]
    · have hc1j : ¬ (c.val + 1 < j.val) := by omega
      have hcj : ¬ (c.val < j.val) := by omega
      have hc1k : ¬ (c.val + 1 < k.val + 1) := by omega
      simp only [hck, hkj, hc1j, hcj, hc1k, ↓reduceIte]

/-- Double-Laplace cancellation: any `(n+2) × (n+2)` matrix with row 0 = row 1 has `detMat = 0`. -/
private theorem detMat_row0_eq_row1_zero {R : Type u} [CommRing R] {n : Nat}
    (M : Mat R (n + 2) (n + 2))
    (heq : ∀ j : Fin (n + 2), M ⟨1, by omega⟩ j = M ⟨0, by omega⟩ j) :
    detMat (n + 2) M = 0 := by
  let sgn : Nat → R := fun t => if t % 2 = 0 then 1 else -1
  let minor2 : Fin (n + 2) → Fin (n + 1) → R := fun j k =>
    detMat n (fun r c => M r.succ.succ (finSuccAbove j (finSuccAbove k c)))
  have hexp : detMat (n + 2) M =
      finSum (n + 2) (fun j => finSum (n + 1) (fun k =>
        sgn j.val * sgn k.val * M ⟨0, by omega⟩ j * M ⟨0, by omega⟩ (finSuccAbove j k) *
          minor2 j k)) := by
    simp only [detMat]
    apply finSum_congr; intro j
    rw [← finSum_mul_left]
    apply finSum_congr; intro k
    have hr : M (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)).succ (finSuccAbove j k) =
        M ⟨0, by omega⟩ (finSuccAbove j k) := heq (finSuccAbove j k)
    rw [hr]
    change sgn j.val * M ⟨0, by omega⟩ j * (sgn k.val * M ⟨0, by omega⟩ (finSuccAbove j k) * minor2 j k) = _
    have hp : ∀ (a b c d e : R), a * c * (b * d * e) = a * b * c * d * e := by
      intro a b c d e; cring
    exact hp _ _ _ _ _
  rw [hexp]
  -- Pair each `(j, k)` with `(j', k')` where `j' = finSuccAbove j k` and `finSuccAbove j' k' = j`!
  let T : Fin (n + 2) → Fin (n + 2) → R := fun j l =>
    if hjl : j.val < l.val then
      sgn j.val * sgn (l.val - 1) * M ⟨0, by omega⟩ j * M ⟨0, by omega⟩ l *
        minor2 j ⟨l.val - 1, by have := l.isLt; omega⟩
    else if hlj : l.val < j.val then
      sgn j.val * sgn l.val * M ⟨0, by omega⟩ j * M ⟨0, by omega⟩ l *
        minor2 j ⟨l.val, by have := j.isLt; omega⟩
    else 0
  have hrow_eq : ∀ j : Fin (n + 2),
      finSum (n + 1) (fun k => sgn j.val * sgn k.val * M ⟨0, by omega⟩ j *
        M ⟨0, by omega⟩ (finSuccAbove j k) * minor2 j k) =
      finSum (n + 2) (fun l => T j l) := by
    intro j
    have hsplit : ∀ (m : Nat) (f : Fin (m + 1) → R) (p : Fin (m + 1)),
        f p = 0 → finSum (m + 1) f = finSum m (fun k => f (finSuccAbove p k)) := by
      intro m
      induction m with
      | zero =>
        intro f p hp
        have hp0 : p = ⟨0, Nat.zero_lt_succ 0⟩ := Fin.ext (by have := p.isLt; omega)
        subst hp0
        change f ⟨0, Nat.zero_lt_succ 0⟩ + 0 = 0
        rw [hp, CommRing.add_zero]
      | succ q ihq =>
        intro f p hp
        cases p using Fin.cases with
        | zero =>
          change f ⟨0, Nat.zero_lt_succ (q + 1)⟩ + finSum (q + 1) (fun i => f i.succ) = _
          rw [show (⟨0, Nat.zero_lt_succ (q + 1)⟩ : Fin (q + 2)) = 0 from rfl, hp, CommRing.zero_add]
          apply finSum_congr; intro k
          rw [show (0 : Fin (q + 2)) = ⟨0, Nat.zero_lt_succ (q + 1)⟩ from rfl, finSuccAbove_zero k]
        | succ p' =>
          change f ⟨0, Nat.zero_lt_succ (q + 1)⟩ + finSum (q + 1) (fun i => f i.succ) =
                 f (finSuccAbove p'.succ ⟨0, Nat.zero_lt_succ q⟩) +
                 finSum q (fun k => f (finSuccAbove p'.succ k.succ))
          have h0 : (⟨0, Nat.zero_lt_succ (q + 1)⟩ : Fin (q + 2)) =
              finSuccAbove p'.succ ⟨0, Nat.zero_lt_succ q⟩ := by
            unfold finSuccAbove
            have hlt : (⟨0, Nat.zero_lt_succ q⟩ : Fin (q + 1)).val < p'.succ.val := by
              change 0 < p'.val + 1; omega
            rw [if_pos hlt]
          rw [h0]; congr 1
          have hrec := ihq (fun t => f t.succ) p' hp
          rw [hrec]
          apply finSum_congr; intro k
          congr 1
          unfold finSuccAbove
          by_cases hk : k.val < p'.val
          · have h2 : k.succ.val < p'.succ.val := by change k.val + 1 < p'.val + 1; omega
            rw [if_pos hk, if_pos h2]; rfl
          · have h2 : ¬ (k.succ.val < p'.succ.val) := by change ¬ (k.val + 1 < p'.val + 1); omega
            rw [if_neg hk, if_neg h2]; rfl
    rw [hsplit (n + 1) (fun l => T j l) j (by simp [T])]
    apply finSum_congr; intro k
    unfold T
    by_cases hlt : k.val < j.val
    · have ha : finSuccAbove j k = ⟨k.val, by have := k.isLt; omega⟩ := by
        unfold finSuccAbove; rw [if_pos hlt]
      rw [ha]
      have hn : ¬ (j.val < k.val) := by omega
      simp only [hn, hlt, ↓reduceDIte]
    · have ha : finSuccAbove j k = ⟨k.val + 1, by have := k.isLt; omega⟩ := by
        unfold finSuccAbove; rw [if_neg hlt]
      rw [ha]
      have hgt : j.val < k.val + 1 := by omega
      simp only [hgt, ↓reduceDIte, Nat.add_sub_cancel]
  have hT_skew : ∀ j l : Fin (n + 2), T j l = -(T l j) := by
    intro j l
    have hsgn_step : ∀ a : Nat, sgn (a + 1) = -(sgn a) := by
      intro a; unfold sgn
      by_cases h : a % 2 = 0
      · have h1 : (a + 1) % 2 ≠ 0 := by omega
        simp [h, h1]
      · have h1 : (a + 1) % 2 = 0 := by omega
        simp [h, h1, CommRing.neg_neg]
    unfold T
    by_cases h1 : j.val < l.val
    · have h2 : ¬ (l.val < j.val) := by omega
      simp only [h1, h2, ↓reduceDIte]
      have hmin_eq : minor2 j ⟨l.val - 1, by have := l.isLt; omega⟩ =
          minor2 l ⟨j.val, by have := l.isLt; omega⟩ := by
        unfold minor2
        congr 1; funext r c; congr 1
        have hcomm := finSuccAbove_comm j ⟨l.val - 1, by have := l.isLt; omega⟩ c
        have hja : finSuccAbove j ⟨l.val - 1, by have := l.isLt; omega⟩ = l := by
          unfold finSuccAbove
          have hn : ¬ (l.val - 1 < j.val) := by omega
          rw [if_neg hn]; apply Fin.ext; dsimp only; omega
        rw [hja] at hcomm
        have hidx : (⟨if (⟨l.val - 1, by have := l.isLt; omega⟩ : Fin (n + 1)).val < j.val
            then j.val - 1 else j.val, by
            dsimp only; have := j.isLt; have := l.isLt; by_cases h : l.val - 1 < j.val <;> simp [h] <;> omega⟩ : Fin (n + 1)) =
            ⟨j.val, by have := l.isLt; omega⟩ := by
          apply Fin.ext; dsimp only; exact if_neg (show ¬ (l.val - 1 < j.val) by omega)
        rw [hidx] at hcomm
        exact hcomm
      have hls : l.val - 1 + 1 = l.val := by omega
      have hs : sgn l.val = -(sgn (l.val - 1)) := by
        have ht := hsgn_step (l.val - 1); rwa [hls] at ht
      rw [hmin_eq, hs]
      have hq : ∀ (a b c d e : R), a * b * c * d * e = -((-b) * a * d * c * e) := by
        intro a b c d e; cring
      exact hq (sgn j.val) (sgn (l.val - 1)) (M ⟨0, by omega⟩ j) (M ⟨0, by omega⟩ l)
        (minor2 l ⟨j.val, by have := l.isLt; omega⟩)
    · by_cases h2 : l.val < j.val
      · simp only [h1, h2, ↓reduceDIte]
        have hmin_eq : minor2 j ⟨l.val, by have := j.isLt; omega⟩ =
            minor2 l ⟨j.val - 1, by have := j.isLt; omega⟩ := by
          unfold minor2
          congr 1; funext r c; congr 1
          have hcomm := finSuccAbove_comm l ⟨j.val - 1, by have := j.isLt; omega⟩ c
          have hla : finSuccAbove l ⟨j.val - 1, by have := j.isLt; omega⟩ = j := by
            unfold finSuccAbove
            have hn : ¬ (j.val - 1 < l.val) := by omega
            rw [if_neg hn]; apply Fin.ext; dsimp only; omega
          rw [hla] at hcomm
          have hidx : (⟨if (⟨j.val - 1, by have := j.isLt; omega⟩ : Fin (n + 1)).val < l.val
              then l.val - 1 else l.val, by
              dsimp only; have := j.isLt; have := l.isLt; by_cases h : j.val - 1 < l.val <;> simp [h] <;> omega⟩ : Fin (n + 1)) =
              ⟨l.val, by have := j.isLt; omega⟩ := by
            apply Fin.ext; dsimp only; exact if_neg (show ¬ (j.val - 1 < l.val) by omega)
          rw [hidx] at hcomm
          exact hcomm.symm
        have hjs : j.val - 1 + 1 = j.val := by omega
        have hs : sgn j.val = -(sgn (j.val - 1)) := by
          have ht := hsgn_step (j.val - 1); rwa [hjs] at ht
        rw [hmin_eq, hs]
        have hq : ∀ (a b c d e : R), (-a) * b * c * d * e = -(b * a * d * c * e) := by
          intro a b c d e; cring
        exact hq (sgn (j.val - 1)) (sgn l.val) (M ⟨0, by omega⟩ j) (M ⟨0, by omega⟩ l)
          (minor2 l ⟨j.val - 1, by have := j.isLt; omega⟩)
      · simp only [h1, h2, ↓reduceDIte, CommRing.neg_zero]
  -- Wait: in general `CommRing R` we need `2`-cancellation OR direct upper-triangle sum!
  -- Notice our caller `det_eq_pivot_mul_schur` works over `[OrderedField R]`, which has NO 2-torsion!
  -- Actually we can cancel `(j, l)` with `(l, j)` directly in ANY `CommRing R` with `j < l`!
  have hsum_zero : ∀ (m : Nat) (U : Fin m → Fin m → R),
      (∀ i : Fin m, U i i = 0) → (∀ i j : Fin m, U i j = -(U j i)) →
      finSum m (fun i => finSum m (fun j => U i j)) = 0 := by
    intro m
    induction m with
    | zero => intro _ _ _; rfl
    | succ q ihq =>
      intro U hdiag hsk
      simp only [finSum]
      rw [hdiag ⟨0, Nat.zero_lt_succ q⟩, CommRing.zero_add]
      have hr : finSum q (fun i : Fin q => U i.succ ⟨0, Nat.zero_lt_succ q⟩ +
          finSum q (fun j : Fin q => U i.succ j.succ)) =
          finSum q (fun i : Fin q => U i.succ ⟨0, Nat.zero_lt_succ q⟩) +
          finSum q (fun i : Fin q => finSum q (fun j : Fin q => U i.succ j.succ)) :=
        finSum_add q _ _
      rw [hr, ihq (fun i j => U i.succ j.succ) (fun i => hdiag i.succ) (fun i j => hsk i.succ j.succ),
          CommRing.add_zero]
      have hneg : finSum q (fun i : Fin q => U i.succ ⟨0, Nat.zero_lt_succ q⟩) =
          -(finSum q (fun j : Fin q => U ⟨0, Nat.zero_lt_succ q⟩ j.succ)) := by
        rw [← finSum_neg]; apply finSum_congr; intro i; exact hsk i.succ ⟨0, Nat.zero_lt_succ q⟩
      rw [hneg, CommRing.add_right_neg]
  have hdiag0 : ∀ i : Fin (n + 2), T i i = 0 := by intro i; simp [T]
  calc finSum (n + 2) (fun j => finSum (n + 1) (fun k =>
          sgn j.val * sgn k.val * M ⟨0, by omega⟩ j * M ⟨0, by omega⟩ (finSuccAbove j k) *
            minor2 j k))
      = finSum (n + 2) (fun j => finSum (n + 2) (fun l => T j l)) := by
          apply finSum_congr; exact hrow_eq
    _ = 0 := hsum_zero (n + 2) T hdiag0 hT_skew

private theorem detMat_swap_adj {R : Type u} [CommRing R] :
    ∀ (n : Nat) (M : Mat R n n) (r : Nat) (hr : r + 1 < n),
      detMat n (fun i j =>
        if i.val = r then M ⟨r + 1, hr⟩ j
        else if i.val = r + 1 then M ⟨r, by omega⟩ j
        else M i j) = -(detMat n M)
  | 0, _, _, hr => by omega
  | 1, _, _, hr => by omega
  | n + 2, M, 0, hr => by
    let r0 : Fin (n + 2) := ⟨0, Nat.zero_lt_succ (n + 1)⟩
    let r1 : Fin (n + 2) := ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ n)⟩
    have hr01 : r0 ≠ r1 := fun h => by have := congrArg Fin.val h; exact Nat.zero_ne_one this
    have hr10 : r1 ≠ r0 := hr01.symm
    let u : Vec R (n + 2) := M r0
    let v : Vec R (n + 2) := M r1
    let base : Mat R (n + 2) (n + 2) := M
    have hM_uv : ∀ x y : Vec R (n + 2),
        setRow (setRow base r0 x) r1 y =
        (fun i j => if i.val = 0 then x j else if i.val = 1 then y j else M i j) := by
      intro x y; funext i j
      by_cases h0 : i.val = 0
      · have h0' : i = r0 := Fin.ext h0
        have h1 : i ≠ r1 := fun h => hr01 (h0'.symm.trans h)
        simp only [setRow, h0, h1, h0', hr01, ↓reduceIte]
      · by_cases h1 : i.val = 1
        · have h1' : i = r1 := Fin.ext h1
          simp only [setRow, h0, h1, h1', Nat.one_ne_zero, ↓reduceIte]
        · have h0' : i ≠ r0 := fun h => h0 (congrArg Fin.val h)
          have h1' : i ≠ r1 := fun h => h1 (congrArg Fin.val h)
          simp only [setRow, h0, h1, h0', h1', ↓reduceIte]
    have hswap : detMat (n + 2) (setRow (setRow base r0 v) r1 u) =
        -(detMat (n + 2) (setRow (setRow base r0 u) r1 v)) := by
      have hdup : ∀ w : Vec R (n + 2),
          detMat (n + 2) (setRow (setRow base r0 w) r1 w) = 0 := by
        intro w; apply detMat_row0_eq_row1_zero; intro j
        change setRow (setRow base r0 w) r1 w r1 j = setRow (setRow base r0 w) r1 w r0 j
        simp only [setRow, hr01, ↓reduceIte]
      have hsw_set : ∀ x y : Vec R (n + 2),
          setRow (setRow base r0 x) r1 y = setRow (setRow base r1 y) r0 x := by
        intro x y; funext i j
        by_cases h0' : i = r0
        · subst h0'; simp only [setRow, hr01, ↓reduceIte]
        · by_cases h1' : i = r1
          · subst h1'; simp only [setRow, hr10, ↓reduceIte]
          · simp only [setRow, h0', h1', ↓reduceIte]
      have hsum : detMat (n + 2) (setRow (setRow base r0 v) r1 u) +
          detMat (n + 2) (setRow (setRow base r0 u) r1 v) = 0 := by
        have hstep1 := detMat_setRow_add (n + 2) (setRow base r0 (vecAdd u v)) r1 u v
        have hstep2 := detMat_setRow_add (n + 2) (setRow base r1 u) r0 u v
        have hstep3 := detMat_setRow_add (n + 2) (setRow base r1 v) r0 u v
        rw [hdup (vecAdd u v)] at hstep1
        rw [hsw_set (vecAdd u v) u, hstep2] at hstep1
        rw [hsw_set (vecAdd u v) v, hstep3] at hstep1
        rw [← hsw_set u u, ← hsw_set v u, ← hsw_set u v, ← hsw_set v v] at hstep1
        rw [hdup u, hdup v, CommRing.zero_add, CommRing.add_zero] at hstep1
        exact hstep1.symm
      rw [CommRing.add_comm] at hsum
      exact (CommRing.neg_eq_of_add_eq_zero hsum).symm
    have hL := hM_uv v u
    have hR : setRow (setRow base r0 u) r1 v = M := by
      rw [hM_uv u v]; funext i j
      by_cases h0 : i.val = 0
      · have hi : i = r0 := Fin.ext h0; simp only [u, h0, hi, ↓reduceIte]
      · by_cases h1 : i.val = 1
        · have hi : i = r1 := Fin.ext h1; simp only [v, h0, h1, hi, Nat.one_ne_zero, ↓reduceIte]
        · simp only [h0, h1, ↓reduceIte]
    rw [hL, hR] at hswap
    exact hswap
  | n + 2, M, r + 1, hr => by
    unfold detMat
    rw [← finSum_neg]
    apply finSum_congr; intro j
    have h0 : (if (⟨0, Nat.zero_lt_succ (n + 1)⟩ : Fin (n + 2)).val = r + 1 then M ⟨r + 2, hr⟩ j
        else if (⟨0, Nat.zero_lt_succ (n + 1)⟩ : Fin (n + 2)).val = r + 2 then M ⟨r + 1, by omega⟩ j
        else M ⟨0, Nat.zero_lt_succ (n + 1)⟩ j) = M ⟨0, Nat.zero_lt_succ (n + 1)⟩ j := by
      simp
    have hih := detMat_swap_adj (n + 1) (fun a b => M a.succ (finSuccAbove j b)) r (by omega)
    have hmin : (fun a b : Fin (n + 1) =>
        if a.succ.val = r + 1 then M ⟨r + 2, hr⟩ (finSuccAbove j b)
        else if a.succ.val = r + 2 then M ⟨r + 1, by omega⟩ (finSuccAbove j b)
        else M a.succ (finSuccAbove j b)) =
        (fun a b : Fin (n + 1) =>
          if a.val = r then M (⟨r + 1, by omega⟩ : Fin (n + 1)).succ (finSuccAbove j b)
          else if a.val = r + 1 then M (⟨r, by omega⟩ : Fin (n + 1)).succ (finSuccAbove j b)
          else M a.succ (finSuccAbove j b)) := by
      funext a b
      by_cases h1 : a.val = r
      · have h1' : a.succ.val = r + 1 := by simp [h1]
        simp only [h1, h1', ↓reduceIte]; rfl
      · by_cases h2 : a.val = r + 1
        · have h2' : a.succ.val = r + 2 := by simp [h2]
          have h1' : a.succ.val ≠ r + 1 := by change a.val + 1 ≠ r + 1; omega
          simp only [h1, h2, h1', h2', show r + 2 ≠ r + 1 by omega, show r + 1 ≠ r by omega, ↓reduceIte]; rfl
        · have h1' : a.succ.val ≠ r + 1 := by change a.val + 1 ≠ r + 1; omega
          have h2' : a.succ.val ≠ r + 2 := by change a.val + 1 ≠ r + 2; omega
          simp only [h1, h2, h1', h2', ↓reduceIte]
    dsimp only
    rw [h0, hmin, hih, CommRing.mul_neg]

private theorem detMat_dup_rows_zero {R : Type u} [CommRing R] {n : Nat}
    (M : Mat R (n + 2) (n + 2)) (k : Nat) (hk : 1 ≤ k) (hkn : k < n + 2)
    (heq : ∀ j, M ⟨k, hkn⟩ j = M ⟨0, by omega⟩ j) :
    detMat (n + 2) M = 0 := by
  induction k generalizing M with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero => exact detMat_row0_eq_row1_zero M heq
    | succ p =>
      let M' : Mat R (n + 2) (n + 2) := fun i j =>
        if i.val = p + 1 then M ⟨p + 2, hkn⟩ j
        else if i.val = p + 2 then M ⟨p + 1, by omega⟩ j
        else M i j
      have hsw := detMat_swap_adj (n + 2) M (p + 1) hkn
      have hM'_eq : ∀ j, M' ⟨p + 1, by omega⟩ j = M' ⟨0, by omega⟩ j := by
        intro j; simp [M', heq j]
      have h0 : detMat (n + 2) M' = 0 := ih M' (by omega) (by omega) hM'_eq
      rw [h0] at hsw
      have := congrArg Neg.neg hsw
      simpa only [CommRing.neg_zero, CommRing.neg_neg] using this.symm

/-- Adding `-c * row 0` to every row `r + 1` leaves `detMat` unchanged. -/
private theorem detMat_row_elim {R : Type u} [CommRing R] {n : Nat}
    (c : Fin n → R) (A : Mat R (n + 1) (n + 1)) :
    detMat (n + 1) (fun i j =>
      if h : i.val = 0 then A i j
      else A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, Nat.zero_lt_succ n⟩ j) =
    detMat (n + 1) A := by
  cases n with
  | zero =>
    congr 1; funext i j
    have hi : i.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ i.isLt)
    rw [dif_pos hi]
  | succ m =>
    have hstep : ∀ (k : Nat) (hk : k ≤ m + 1),
        let B : Mat R (m + 2) (m + 2) := fun i j =>
          if h1 : i.val = 0 then A i j
          else if h2 : i.val - 1 < k then
            A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, by omega⟩ j
          else A i j
        detMat (m + 2) B = detMat (m + 2) A := by
      intro k hk
      induction k with
      | zero =>
        congr 1; funext i j
        by_cases h0 : i.val = 0 <;> simp [h0]
      | succ p ih =>
        let Bprev : Mat R (m + 2) (m + 2) := fun i j =>
          if h1 : i.val = 0 then A i j
          else if h2 : i.val - 1 < p then
            A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, by omega⟩ j
          else A i j
        let Bcur : Mat R (m + 2) (m + 2) := fun i j =>
          if h1 : i.val = 0 then A i j
          else if h2 : i.val - 1 < p + 1 then
            A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, by omega⟩ j
          else A i j
        let rowIdx : Fin (m + 2) := ⟨p + 1, by omega⟩
        have hBcur_eq : Bcur = setRow Bprev rowIdx
            (vecAdd (Bprev rowIdx) (vecSmul (-(c ⟨p, by omega⟩)) (A ⟨0, by omega⟩))) := by
          funext i j
          by_cases hi : i = rowIdx
          · subst hi
            simp [Bcur, Bprev, setRow, vecAdd, vecSmul, rowIdx,
                  CommRing.sub_eq_add_neg, CommRing.neg_mul]
          · have hne : i.val ≠ p + 1 := fun h => hi (Fin.ext h)
            by_cases h0 : i.val = 0
            · simp [Bcur, Bprev, setRow, hi, h0]
            · have hiff : (i.val - 1 < p + 1) ↔ (i.val - 1 < p) := by omega
              by_cases hlt : i.val - 1 < p
              · have hlt' : i.val - 1 < p + 1 := by omega
                simp [Bcur, Bprev, setRow, hi, h0, hlt, hlt']
              · have hlt' : ¬ (i.val - 1 < p + 1) := by omega
                simp [Bcur, Bprev, setRow, hi, h0, hlt, hlt']
        change detMat (m + 2) Bcur = detMat (m + 2) A
        rw [hBcur_eq, detMat_setRow_add, setRow_self, detMat_setRow_smul]
        have hdup : detMat (m + 2) (setRow Bprev rowIdx (A ⟨0, by omega⟩)) = 0 := by
          apply detMat_dup_rows_zero _ (p + 1) (by omega) (by omega)
          intro j; simp [setRow, Bprev, rowIdx]
        rw [hdup, CommRing.mul_zero, CommRing.add_zero]
        exact ih (by omega)
    have hfin := hstep (m + 1) (Nat.le_refl _)
    dsimp only at hfin
    have hBeq : (fun i j =>
        if h : i.val = 0 then A i j
        else A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, Nat.zero_lt_succ (m + 1)⟩ j) =
        (fun i j =>
          if h1 : i.val = 0 then A i j
          else if h2 : i.val - 1 < m + 1 then
            A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, by omega⟩ j
          else A i j) := by
      funext i j
      by_cases h0 : i.val = 0
      · rw [dif_pos h0, dif_pos h0]
      · have hlt : i.val - 1 < m + 1 := by have := i.isLt; omega
        rw [dif_neg h0, dif_neg h0, dif_pos hlt]
    rw [hBeq]
    exact hfin

/-- **Theorem S2a** (Schur-Complement Determinant Factorization: `det(A) = d * det(S)`). -/
theorem det_eq_pivot_mul_schur {R : Type u} [OrderedField R] {n : Nat}
    (A : Mat R (n + 1) (n + 1)) (hd : A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ ≠ 0) :
    detMat (n + 1) A = A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ * detMat n (schurComp A) := by
  let d := A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩
  let dInv := OrderedField.inv d
  let c : Fin n → R := fun r => A r.succ ⟨0, Nat.zero_lt_succ n⟩ * dInv
  let B : Mat R (n + 1) (n + 1) := fun i j =>
    if h : i.val = 0 then A i j
    else A i j - c ⟨i.val - 1, by omega⟩ * A ⟨0, Nat.zero_lt_succ n⟩ j
  have h1 : detMat (n + 1) B = detMat (n + 1) A := detMat_row_elim c A
  have hcol : ∀ r : Fin n, B r.succ ⟨0, Nat.zero_lt_succ n⟩ = 0 := by
    intro r
    have hne : r.succ.val ≠ 0 := by simp
    simp only [B, hne, ↓reduceDIte]
    have hidx : (⟨r.succ.val - 1, by omega⟩ : Fin n) = r := Fin.ext (by dsimp only [Fin.succ]; omega)
    rw [hidx]
    change A r.succ ⟨0, Nat.zero_lt_succ n⟩ - (A r.succ ⟨0, Nat.zero_lt_succ n⟩ * dInv) * d = 0
    rw [CommRing.mul_assoc, OrderedField.inv_mul_cancel hd, CommRing.mul_one, CommRing.sub_self]
  have h2 := detMat_zero_col0 B hcol
  have hB00 : B ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ = d := by simp [B, d]
  have hBsub : (fun r c' : Fin n => B r.succ c'.succ) = schurComp A := by
    funext r c'
    have hne : r.succ.val ≠ 0 := by simp
    simp only [B, hne, ↓reduceDIte, schurComp]
    have hidx : (⟨r.succ.val - 1, by omega⟩ : Fin n) = r := Fin.ext (by dsimp only [Fin.succ]; omega)
    rw [hidx]
    change A r.succ c'.succ - (A r.succ ⟨0, Nat.zero_lt_succ n⟩ * dInv) *
           A ⟨0, Nat.zero_lt_succ n⟩ c'.succ =
           A r.succ c'.succ - A r.succ ⟨0, Nat.zero_lt_succ n⟩ *
           A ⟨0, Nat.zero_lt_succ n⟩ c'.succ * dInv
    have hswap : ∀ (x y z : R), (x * z) * y = x * y * z := by
      intro x y z; rw [CommRing.mul_assoc, CommRing.mul_comm z y, ← CommRing.mul_assoc]
    rw [hswap]
  rw [← h1, h2, hB00, hBsub]

private theorem schurComp_sym {R : Type u} [OrderedField R] {n : Nat}
    {A : Mat R (n + 1) (n + 1)} (hSym : IsSym A) : IsSym (schurComp A) := by
  intro r c
  unfold schurComp
  rw [hSym r.succ c.succ, hSym r.succ ⟨0, Nat.zero_lt_succ n⟩, hSym ⟨0, Nat.zero_lt_succ n⟩ c.succ]
  cring

private theorem schurComp_psd {R : Type u} [OrderedField R] {n : Nat}
    {A : Mat R (n + 1) (n + 1)} (hSym : IsSym A) (hPSD : IsPSD A)
    (hd : 0 < A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩) :
    IsPSD (schurComp A) := by
  let d := A ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩
  let dInv := OrderedField.inv d
  have hcancel : d * dInv = 1 := OrderedField.mul_inv_cancel (OrderedCommRing.ne_of_gt hd)
  intro v
  let b : Vec R n := fun r => A r.succ ⟨0, Nat.zero_lt_succ n⟩
  let bv : R := dotVec b v
  let w : Vec R (n + 1) := fun i =>
    if h : i.val = 0 then -(bv * dInv) else v ⟨i.val - 1, by omega⟩
  have hquad : dotVec w (matVec A w) = dotVec v (matVec (schurComp A) v) := by
    have hsplit_mat : ∀ i : Fin (n + 1), matVec A w i =
        A i ⟨0, Nat.zero_lt_succ n⟩ * (-(bv * dInv)) +
        finSum n (fun c => A i c.succ * v c) := by
      intro i
      change A i ⟨0, Nat.zero_lt_succ n⟩ * w ⟨0, Nat.zero_lt_succ n⟩ +
             finSum n (fun c => A i c.succ * w c.succ) = _
      simp only [w, ↓reduceDIte]
      apply congrArg (A i ⟨0, Nat.zero_lt_succ n⟩ * -(bv * dInv) + ·)
      apply finSum_congr; intro c
      have hne : c.succ.val ≠ 0 := by simp
      simp only [hne, ↓reduceDIte]
      have hi : (⟨c.succ.val - 1, by omega⟩ : Fin n) = c := Fin.ext (by dsimp only [Fin.succ]; omega)
      rw [hi]
    unfold dotVec
    change w ⟨0, Nat.zero_lt_succ n⟩ * matVec A w ⟨0, Nat.zero_lt_succ n⟩ +
           finSum n (fun r => w r.succ * matVec A w r.succ) = _
    simp only [w, ↓reduceDIte]
    rw [hsplit_mat ⟨0, Nat.zero_lt_succ n⟩]
    have hrow0 : finSum n (fun c => A ⟨0, Nat.zero_lt_succ n⟩ c.succ * v c) = bv := by
      unfold bv dotVec b; apply finSum_congr; intro c; rw [hSym]
    rw [hrow0]
    have h0_cancel : -(bv * dInv) * (d * -(bv * dInv) + bv) = 0 := by
      calc -(bv * dInv) * (d * -(bv * dInv) + bv)
          = -(bv * dInv) * (-((d * dInv) * bv) + bv) := by cring
        _ = -(bv * dInv) * (-bv + bv) := by rw [hcancel, CommRing.one_mul]
        _ = 0 := by rw [CommRing.add_left_neg, CommRing.mul_zero]
    change -(bv * dInv) * (d * -(bv * dInv) + bv) + _ = _
    rw [h0_cancel, CommRing.zero_add]
    have hrest : finSum n (fun r => w r.succ * matVec A w r.succ) =
        finSum n (fun r => v r * finSum n (fun c => A r.succ c.succ * v c)) -
        (bv * bv) * dInv := by
      have hr : ∀ r : Fin n, w r.succ * matVec A w r.succ =
          v r * finSum n (fun c => A r.succ c.succ * v c) - (v r * b r) * (bv * dInv) := by
        intro r
        have hne : r.succ.val ≠ 0 := by simp
        have hwr : w r.succ = v r := by
          simp only [w, hne, ↓reduceDIte]
          apply congrArg v; apply Fin.ext; dsimp only [Fin.succ]; omega
        rw [hwr, hsplit_mat r.succ]
        have hp : ∀ (x y z w0 : R), x * (y * -w0 + z) = x * z - (x * y) * w0 := by
          intro x y z w0; cring
        exact hp (v r) (b r) (finSum n (fun c => A r.succ c.succ * v c)) (bv * dInv)
      calc finSum n (fun r => w r.succ * matVec A w r.succ)
          = finSum n (fun r => v r * finSum n (fun c => A r.succ c.succ * v c) -
              (v r * b r) * (bv * dInv)) := by apply finSum_congr; exact hr
        _ = finSum n (fun r => v r * finSum n (fun c => A r.succ c.succ * v c)) -
              finSum n (fun r => (v r * b r) * (bv * dInv)) := finSum_sub n _ _
        _ = _ := by
            congr 1
            rw [finSum_mul_right]
            have hbv : finSum n (fun r => v r * b r) = bv := by
              rw [show bv = dotVec v b from dotVec_comm b v]; rfl
            rw [hbv, ← CommRing.mul_assoc]
    rw [hrest]
    unfold matVec schurComp
    have hschur_exp : finSum n (fun r => v r * finSum n (fun c =>
        (A r.succ c.succ - A r.succ ⟨0, Nat.zero_lt_succ n⟩ *
          A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv) * v c)) =
        finSum n (fun r => v r * finSum n (fun c => A r.succ c.succ * v c)) -
        (bv * bv) * dInv := by
      have hterm : ∀ r : Fin n, v r * finSum n (fun c =>
          (A r.succ c.succ - b r * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv) * v c) =
          v r * finSum n (fun c => A r.succ c.succ * v c) -
          (v r * b r) * (bv * dInv) := by
        intro r
        have hs : finSum n (fun c => (A r.succ c.succ - b r * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv) * v c) =
            finSum n (fun c => A r.succ c.succ * v c) -
            (b r * dInv) * finSum n (fun c => A ⟨0, Nat.zero_lt_succ n⟩ c.succ * v c) := by
          have : (fun c : Fin n => (A r.succ c.succ - b r * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv) * v c) =
                 (fun c : Fin n => A r.succ c.succ * v c -
                   (b r * dInv) * (A ⟨0, Nat.zero_lt_succ n⟩ c.succ * v c)) := by
            funext c; cring
          rw [this, finSum_sub, finSum_mul_left]
        rw [hs, hrow0]
        have hp : ∀ (x y z w0 s : R), x * (z - (y * s) * w0) = x * z - (x * y) * (w0 * s) := by
          intro x y z w0 s; cring
        exact hp (v r) (b r) (finSum n (fun c => A r.succ c.succ * v c)) bv dInv
      change finSum n (fun r => v r * finSum n (fun c =>
        (A r.succ c.succ - b r * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv) * v c)) = _
      calc finSum n (fun r => v r * finSum n (fun c =>
              (A r.succ c.succ - b r * A ⟨0, Nat.zero_lt_succ n⟩ c.succ * dInv) * v c))
          = finSum n (fun r => v r * finSum n (fun c => A r.succ c.succ * v c) -
              (v r * b r) * (bv * dInv)) := by apply finSum_congr; exact hterm
        _ = finSum n (fun r => v r * finSum n (fun c => A r.succ c.succ * v c)) -
              finSum n (fun r => (v r * b r) * (bv * dInv)) := finSum_sub n _ _
        _ = _ := by
            congr 1; rw [finSum_mul_right]
            have hbv : finSum n (fun r => v r * b r) = bv := by
              rw [show bv = dotVec v b from dotVec_comm b v]; rfl
            rw [hbv, ← CommRing.mul_assoc]
    rw [hschur_exp]
  rw [← hquad]
  exact hPSD w

private theorem diag_nonneg_of_psd {R : Type u} [OrderedCommRing R] {n : Nat}
    {A : Mat R n n} (hPSD : IsPSD A) (i : Fin n) : 0 ≤ A i i := by
  have h := hPSD (basisVec i)
  have heq : dotVec (basisVec i) (matVec A (basisVec i)) = A i i := by
    rw [dotVec_basisVec]
    unfold matVec
    have : (fun j : Fin n => A i j * basisVec i j) =
           (fun j : Fin n => (if i = j then (1 : R) else 0) * A i j) := by
      funext j; unfold basisVec
      by_cases hij : i = j
      · subst hij; simp only [↓reduceIte, CommRing.one_mul, CommRing.mul_one]
      · simp only [hij, ↓reduceIte, CommRing.zero_mul, CommRing.mul_zero]
    rw [this, finSum_delta_left]
  rwa [heq] at h

private theorem prodDiag_nonneg_of_psd {R : Type u} [OrderedCommRing R] {n : Nat}
    {A : Mat R n n} (hPSD : IsPSD A) : 0 ≤ prodDiag n A := by
  induction n with
  | zero => exact OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_one
  | succ k ih =>
    simp only [prodDiag]
    apply OrderedCommRing.mul_nonneg (diag_nonneg_of_psd hPSD ⟨0, Nat.zero_lt_succ k⟩)
    apply ih
    intro v
    let w : Vec R (k + 1) := fun i => if h : i.val = 0 then 0 else v ⟨i.val - 1, by omega⟩
    have hw := hPSD w
    have heq : dotVec w (matVec A w) = dotVec v (matVec (fun r c => A r.succ c.succ) v) := by
      change w ⟨0, Nat.zero_lt_succ k⟩ * matVec A w ⟨0, Nat.zero_lt_succ k⟩ +
             finSum k (fun r => w r.succ * matVec A w r.succ) = _
      simp only [w, ↓reduceDIte, CommRing.zero_mul, CommRing.zero_add]
      apply finSum_congr; intro r
      have hr : r.succ.val ≠ 0 := by simp
      simp only [hr, ↓reduceDIte]
      have hri : (⟨r.succ.val - 1, by omega⟩ : Fin k) = r := Fin.ext (by dsimp only [Fin.succ]; omega)
      rw [hri]; congr 1
      change A r.succ ⟨0, Nat.zero_lt_succ k⟩ * w ⟨0, Nat.zero_lt_succ k⟩ +
             finSum k (fun c => A r.succ c.succ * w c.succ) = _
      simp only [w, ↓reduceDIte, CommRing.mul_zero, CommRing.zero_add]
      apply finSum_congr; intro c
      have hc : c.succ.val ≠ 0 := by simp
      simp only [hc, ↓reduceDIte]
      have hci : (⟨c.succ.val - 1, by omega⟩ : Fin k) = c := Fin.ext (by dsimp only [Fin.succ]; omega)
      rw [hci]
    rwa [heq] at hw

private theorem prodDiag_le_of_le {R : Type u} [OrderedCommRing R] :
    ∀ (n : Nat) (A B : Mat R n n),
      (∀ i, 0 ≤ A i i) → (∀ i, A i i ≤ B i i) → prodDiag n A ≤ prodDiag n B
  | 0, _, _, _, _ => OrderedCommRing.le_refl 1
  | n + 1, A, B, hnn, hle => by
    simp only [prodDiag]
    have hrest := prodDiag_le_of_le n (fun r c => A r.succ c.succ) (fun r c => B r.succ c.succ)
      (fun r => hnn r.succ) (fun r => hle r.succ)
    have h0_nn := hnn ⟨0, Nat.zero_lt_succ n⟩
    have h0_le := hle ⟨0, Nat.zero_lt_succ n⟩
    have hBrest_nn : 0 ≤ prodDiag n (fun r c => B r.succ c.succ) :=
      OrderedCommRing.le_trans
        (by
          clear hle hrest h0_nn h0_le
          induction n with
          | zero => exact OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_one
          | succ k ihk =>
            exact OrderedCommRing.mul_nonneg (hnn ⟨1, by omega⟩)
              (ihk (fun r c => A r.succ c.succ) (fun r c => B r.succ c.succ)
                   (fun r => hnn r.succ)))
        hrest
    exact OrderedCommRing.le_trans
      (OrderedCommRing.mul_le_mul_of_nonneg_left hrest h0_nn)
      (OrderedCommRing.mul_le_mul_of_nonneg_right h0_le hBrest_nn)

/-- **Theorem S2b** (`n`-Dim Rational PSD Hadamard Inequality over `OrderedField R`). -/
theorem hadamard_det_le_prod_diag {R : Type u} [OrderedField R] {n : Nat}
    (A : Mat R n n) (hSym : IsSym A) (hPSD : IsPSD A) :
    0 ≤ detMat n A ∧ detMat n A ≤ prodDiag n A := by
  induction n with
  | zero =>
    simp only [detMat, prodDiag]
    exact ⟨OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_one, OrderedCommRing.le_refl 1⟩
  | succ k ih =>
    let d := A ⟨0, Nat.zero_lt_succ k⟩ ⟨0, Nat.zero_lt_succ k⟩
    have hd_nn : 0 ≤ d := diag_nonneg_of_psd hPSD ⟨0, Nat.zero_lt_succ k⟩
    by_cases hd0 : d = 0
    · have he0_quad : dotVec (basisVec ⟨0, Nat.zero_lt_succ k⟩)
          (matVec A (basisVec ⟨0, Nat.zero_lt_succ k⟩)) = 0 := by
        have heq : dotVec (basisVec ⟨0, Nat.zero_lt_succ k⟩)
            (matVec A (basisVec ⟨0, Nat.zero_lt_succ k⟩)) = d := by
          rw [dotVec_basisVec]; unfold matVec
          have : (fun j : Fin (k + 1) => A ⟨0, Nat.zero_lt_succ k⟩ j *
              basisVec ⟨0, Nat.zero_lt_succ k⟩ j) =
              (fun j : Fin (k + 1) => (if (⟨0, Nat.zero_lt_succ k⟩ : Fin (k + 1)) = j
                then (1 : R) else 0) * A ⟨0, Nat.zero_lt_succ k⟩ j) := by
            funext j; unfold basisVec
            by_cases h : (⟨0, Nat.zero_lt_succ k⟩ : Fin (k + 1)) = j
            · subst h; simp only [↓reduceIte, CommRing.one_mul, CommRing.mul_one]
            · simp only [h, ↓reduceIte, CommRing.zero_mul, CommRing.mul_zero]
          rw [this, finSum_delta_left]
        rw [heq, hd0]
      have hcol0 := psd_quad_zero_imp_matVec_zero hSym hPSD he0_quad
      have hcol : ∀ r : Fin k, A r.succ ⟨0, Nat.zero_lt_succ k⟩ = 0 := by
        intro r
        have hr := congrFun hcol0 r.succ
        unfold matVec at hr
        have : (fun j : Fin (k + 1) => A r.succ j * basisVec ⟨0, Nat.zero_lt_succ k⟩ j) =
               (fun j : Fin (k + 1) => (if (⟨0, Nat.zero_lt_succ k⟩ : Fin (k + 1)) = j
                 then (1 : R) else 0) * A r.succ j) := by
          funext j; unfold basisVec
          by_cases h : (⟨0, Nat.zero_lt_succ k⟩ : Fin (k + 1)) = j
          · subst h; simp only [↓reduceIte, CommRing.one_mul, CommRing.mul_one]
          · simp only [h, ↓reduceIte, CommRing.zero_mul, CommRing.mul_zero]
        rw [this, finSum_delta_left] at hr
        exact hr
      have hdet0 : detMat (k + 1) A = 0 := by
        rw [detMat_zero_col0 A hcol, show A ⟨0, Nat.zero_lt_succ k⟩ ⟨0, Nat.zero_lt_succ k⟩ = 0 from hd0,
            CommRing.zero_mul]
      rw [hdet0]
      exact ⟨OrderedCommRing.le_refl 0, prodDiag_nonneg_of_psd hPSD⟩
    · have hd_pos : 0 < d := OrderedCommRing.lt_of_le_of_ne hd_nn (fun h => hd0 h.symm)
      have hS_sym := schurComp_sym hSym
      have hS_psd := schurComp_psd hSym hPSD hd_pos
      obtain ⟨hS_nn, hS_le⟩ := ih (schurComp A) hS_sym hS_psd
      rw [det_eq_pivot_mul_schur A hd0]
      refine ⟨OrderedCommRing.mul_nonneg hd_nn hS_nn, ?_⟩
      have hSdiag_le : ∀ r : Fin k, schurComp A r r ≤ A r.succ r.succ := by
        intro r
        unfold schurComp
        rw [hSym ⟨0, Nat.zero_lt_succ k⟩ r.succ]
        have hsub_nn : 0 ≤ A r.succ ⟨0, Nat.zero_lt_succ k⟩ *
            A r.succ ⟨0, Nat.zero_lt_succ k⟩ * OrderedField.inv d :=
          OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg _)
            (OrderedCommRing.le_of_lt (OrderedField.inv_pos hd_pos))
        have h1 := OrderedCommRing.add_le_add_left (OrderedCommRing.neg_nonpos_of_nonneg hsub_nn)
          (A r.succ r.succ)
        rwa [CommRing.add_zero, ← CommRing.sub_eq_add_neg] at h1
      have hprod_le := prodDiag_le_of_le k (schurComp A) (fun r c => A r.succ c.succ)
        (diag_nonneg_of_psd hS_psd) hSdiag_le
      simp only [prodDiag]
      exact OrderedCommRing.mul_le_mul_of_nonneg_left
        (OrderedCommRing.le_trans hS_le hprod_le) hd_nn

private theorem prodDiag_pos {R : Type u} [OrderedCommRing R] :
    ∀ (n : Nat) (A : Mat R n n), (∀ i, 0 < A i i) → 0 < prodDiag n A
  | 0, _, _ => OrderedCommRing.zero_lt_one
  | n + 1, A, hpos =>
    OrderedCommRing.mul_pos (hpos ⟨0, Nat.zero_lt_succ n⟩)
      (prodDiag_pos n (fun r c => A r.succ c.succ) (fun r => hpos r.succ))

private theorem prodDiag_lt_of_le_of_lt {R : Type u} [OrderedCommRing R] :
    ∀ (n : Nat) (A B : Mat R n n) (k : Fin n),
      (∀ i, 0 < A i i) → (∀ i, A i i ≤ B i i) → A k k < B k k →
      prodDiag n A < prodDiag n B
  | 0, _, _, k, _, _, _ => Fin.elim0 k
  | n + 1, A, B, k, hpos, hle, hlt => by
    simp only [prodDiag]
    have hrest_pos := prodDiag_pos n (fun r c => A r.succ c.succ) (fun r => hpos r.succ)
    have hrest_le := prodDiag_le_of_le n (fun r c => A r.succ c.succ) (fun r c => B r.succ c.succ)
      (fun r => OrderedCommRing.le_of_lt (hpos r.succ)) (fun r => hle r.succ)
    have hB0_pos : 0 < B ⟨0, Nat.zero_lt_succ n⟩ ⟨0, Nat.zero_lt_succ n⟩ :=
      OrderedCommRing.lt_of_lt_of_le (hpos ⟨0, Nat.zero_lt_succ n⟩) (hle ⟨0, Nat.zero_lt_succ n⟩)
    cases k using Fin.cases with
    | zero =>
      exact OrderedCommRing.lt_of_le_of_lt
        (OrderedCommRing.mul_le_mul_of_nonneg_left hrest_le (OrderedCommRing.le_of_lt (hpos ⟨0, Nat.zero_lt_succ n⟩)))
        (OrderedCommRing.mul_lt_mul_of_pos_right hlt
          (OrderedCommRing.lt_of_lt_of_le hrest_pos hrest_le))
    | succ k' =>
      have hrest_lt := prodDiag_lt_of_le_of_lt n (fun r c => A r.succ c.succ)
        (fun r c => B r.succ c.succ) k' (fun r => hpos r.succ) (fun r => hle r.succ) hlt
      exact OrderedCommRing.lt_of_lt_of_le
        (OrderedCommRing.mul_lt_mul_of_pos_left hrest_lt (hpos ⟨0, Nat.zero_lt_succ n⟩))
        (OrderedCommRing.mul_le_mul_of_nonneg_right (hle ⟨0, Nat.zero_lt_succ n⟩)
          (OrderedCommRing.le_of_lt (OrderedCommRing.lt_of_lt_of_le hrest_pos hrest_le)))

private theorem prodDiag_eq_zero_of_diag_zero {R : Type u} [CommRing R] :
    ∀ (p : Nat) (M : Mat R p p) (t : Fin p), M t t = 0 → prodDiag p M = 0
  | 0, _, t, _ => Fin.elim0 t
  | q + 1, M, t, ht => by
    simp only [prodDiag]
    cases t using Fin.cases with
    | zero =>
      rw [show (⟨0, Nat.zero_lt_succ q⟩ : Fin (q + 1)) = 0 from rfl, ht, CommRing.zero_mul]
    | succ t' =>
      rw [prodDiag_eq_zero_of_diag_zero q (fun a b => M a.succ b.succ) t' ht, CommRing.mul_zero]

/-- **Theorem S2c** (Strict `n`-Dim Hadamard Gap whenever any off-diagonal entry is nonzero). -/
theorem hadamard_strict_gap_of_offdiag_ne_zero {R : Type u} [OrderedField R] {n : Nat}
    (A : Mat R n n) (hSym : IsSym A) (hPSD : IsPSD A) (hDiagPos : ∀ i, 0 < A i i)
    (i j : Fin n) (hij : i ≠ j) (hoff : A i j ≠ 0) :
    detMat n A < prodDiag n A := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    let d := A ⟨0, Nat.zero_lt_succ k⟩ ⟨0, Nat.zero_lt_succ k⟩
    have hd_pos : 0 < d := hDiagPos ⟨0, Nat.zero_lt_succ k⟩
    have hd_ne : d ≠ 0 := OrderedCommRing.ne_of_gt hd_pos
    have hS_sym := schurComp_sym hSym
    have hS_psd := schurComp_psd hSym hPSD hd_pos
    obtain ⟨hS_nn, hS_le⟩ := hadamard_det_le_prod_diag (schurComp A) hS_sym hS_psd
    rw [det_eq_pivot_mul_schur A hd_ne]
    simp only [prodDiag]
    by_cases hdetS0 : detMat k (schurComp A) = 0
    · rw [hdetS0, CommRing.mul_zero]
      exact OrderedCommRing.mul_pos hd_pos (prodDiag_pos k (fun r c => A r.succ c.succ) (fun r => hDiagPos r.succ))
    · have hdetS_pos : 0 < detMat k (schurComp A) :=
        OrderedCommRing.lt_of_le_of_ne hS_nn (fun h => hdetS0 h.symm)
      have hprodS_pos : 0 < prodDiag k (schurComp A) :=
        OrderedCommRing.lt_of_lt_of_le hdetS_pos hS_le
      have hSdiag_pos : ∀ r : Fin k, 0 < schurComp A r r := by
        intro r
        have hnn := diag_nonneg_of_psd hS_psd r
        apply OrderedCommRing.lt_of_le_of_ne hnn
        intro h0
        have hp0 : prodDiag k (schurComp A) = 0 :=
          prodDiag_eq_zero_of_diag_zero k (schurComp A) r h0.symm
        exact OrderedCommRing.ne_of_gt hprodS_pos hp0
      have hSdiag_le : ∀ r : Fin k, schurComp A r r ≤ A r.succ r.succ := by
        intro r; unfold schurComp; rw [hSym ⟨0, Nat.zero_lt_succ k⟩ r.succ]
        have hsub_nn : 0 ≤ A r.succ ⟨0, Nat.zero_lt_succ k⟩ *
            A r.succ ⟨0, Nat.zero_lt_succ k⟩ * OrderedField.inv d :=
          OrderedCommRing.mul_nonneg (OrderedCommRing.sq_nonneg _)
            (OrderedCommRing.le_of_lt (OrderedField.inv_pos hd_pos))
        have h1 := OrderedCommRing.add_le_add_left (OrderedCommRing.neg_nonpos_of_nonneg hsub_nn)
          (A r.succ r.succ)
        rwa [CommRing.add_zero, ← CommRing.sub_eq_add_neg] at h1
      have hstrict_col0 : ∀ r : Fin k, A r.succ ⟨0, Nat.zero_lt_succ k⟩ ≠ 0 →
          detMat k (schurComp A) < prodDiag k (fun a b => A a.succ b.succ) := by
        intro r hr
        have hlt_r : schurComp A r r < A r.succ r.succ := by
          unfold schurComp; rw [hSym ⟨0, Nat.zero_lt_succ k⟩ r.succ]
          have hsub_pos : 0 < A r.succ ⟨0, Nat.zero_lt_succ k⟩ *
              A r.succ ⟨0, Nat.zero_lt_succ k⟩ * OrderedField.inv d :=
            OrderedCommRing.mul_pos (OrderedCommRing.sq_pos_of_ne_zero hr) (OrderedField.inv_pos hd_pos)
          rw [← OrderedCommRing.sub_pos]
          have heq : A r.succ r.succ - (A r.succ r.succ - A r.succ ⟨0, Nat.zero_lt_succ k⟩ *
              A r.succ ⟨0, Nat.zero_lt_succ k⟩ * OrderedField.inv d) =
              A r.succ ⟨0, Nat.zero_lt_succ k⟩ * A r.succ ⟨0, Nat.zero_lt_succ k⟩ *
                OrderedField.inv d := by cring
          rwa [heq]
        exact OrderedCommRing.lt_of_le_of_lt hS_le
          (prodDiag_lt_of_le_of_lt k (schurComp A) (fun a b => A a.succ b.succ) r
            hSdiag_pos hSdiag_le hlt_r)
      apply OrderedCommRing.mul_lt_mul_of_pos_left _ hd_pos
      cases i using Fin.cases with
      | zero =>
        cases j using Fin.cases with
        | zero => exact absurd rfl hij
        | succ j' =>
          have hj' : A j'.succ ⟨0, Nat.zero_lt_succ k⟩ ≠ 0 := by
            rwa [hSym j'.succ ⟨0, Nat.zero_lt_succ k⟩]
          exact hstrict_col0 j' hj'
      | succ i' =>
        cases j using Fin.cases with
        | zero => exact hstrict_col0 i' hoff
        | succ j' =>
          have hne' : i' ≠ j' := fun h => hij (congrArg Fin.succ h)
          by_cases hSoff : schurComp A i' j' = 0
          · -- Then `A i'.succ 0 * A 0 j'.succ * d⁻¹ = A i'.succ j'.succ ≠ 0`, so `A i'.succ 0 ≠ 0`!
            have hi0 : A i'.succ ⟨0, Nat.zero_lt_succ k⟩ ≠ 0 := by
              intro h0
              unfold schurComp at hSoff
              rw [h0, CommRing.zero_mul, CommRing.zero_mul, CommRing.sub_eq_add_neg,
                  CommRing.neg_zero, CommRing.add_zero] at hSoff
              exact hoff hSoff
            exact hstrict_col0 i' hi0
          · have hsub_lt := ih (schurComp A) hS_sym hS_psd hSdiag_pos i' j' hne' hSoff
            exact OrderedCommRing.lt_of_lt_of_le hsub_lt
              (prodDiag_le_of_le k (schurComp A) (fun a b => A a.succ b.succ)
                (fun r => OrderedCommRing.le_of_lt (hSdiag_pos r)) hSdiag_le)

/-- **Theorem S2d** (2D Shaw Exact Identities & Algebraic Ratio Form — `L-4` Free!). -/
theorem shaw_trace_invariant {R : Type u} [CommRing R] {a b c s : R} (hcs : c * c + s * s = 1) :
    (a * (c * c) + b * (s * s)) + (a * (s * s) + b * (c * c)) = a + b := by
  calc (a * (c * c) + b * (s * s)) + (a * (s * s) + b * (c * c))
      = (a + b) * (c * c + s * s) := by cring
    _ = (a + b) * 1 := by rw [hcs]
    _ = a + b := by cring

theorem shaw_hadamard_identity {R : Type u} [CommRing R] {a b c s : R} (hcs : c * c + s * s = 1) :
    (a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c)) - a * b =
      (a - b) * (a - b) * (c * s) * (c * s) := by
  calc (a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c)) - a * b
      = (a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c)) -
          a * b * ((c * c + s * s) * (c * c + s * s)) := by rw [hcs, CommRing.one_mul, CommRing.mul_one]
    _ = (a - b) * (a - b) * (c * s) * (c * s) := by cring

theorem shaw_det_ratio_gt_one {R : Type u} [OrderedField R] {a b c s : R}
    (ha : 0 < a) (hb : 0 < b) (hcs : c * c + s * s = 1) (hab : a ≠ b) (hrot : c * s ≠ 0) :
    1 < OrderedField.div ((a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c))) (a * b) := by
  have hab_pos : 0 < a * b := OrderedCommRing.mul_pos ha hb
  have hdiff_pos : 0 < (a - b) * (a - b) * (c * s) * (c * s) := by
    have h1 : 0 < (a - b) * (a - b) :=
      OrderedCommRing.sq_pos_of_ne_zero (fun h => hab (CommRing.sub_eq_zero.mp h))
    have h2 : 0 < (c * s) * (c * s) := OrderedCommRing.sq_pos_of_ne_zero hrot
    have hp := OrderedCommRing.mul_pos h1 h2
    have heq : ((a - b) * (a - b)) * ((c * s) * (c * s)) =
               (a - b) * (a - b) * (c * s) * (c * s) := by cring
    rwa [heq] at hp
  have hgt : a * b < (a * (c * c) + b * (s * s)) * (a * (s * s) + b * (c * c)) := by
    rw [← OrderedCommRing.sub_pos, shaw_hadamard_identity hcs]
    exact hdiff_pos
  have hinv_pos : 0 < OrderedField.inv (a * b) := OrderedField.inv_pos hab_pos
  have hm := OrderedCommRing.mul_lt_mul_of_pos_right hgt hinv_pos
  rw [OrderedField.mul_inv_cancel (OrderedCommRing.ne_of_gt hab_pos)] at hm
  exact hm

/-! ### 4.4 Frobenius Spectral Truncation Bound (X-Ray Distillation) -/

def frobSq {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) : R :=
  finSum m (fun i => finSum n (fun j => A i j * A i j))

private theorem frobSq_transpose {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) :
    frobSq (transpose A) = frobSq A := by
  unfold frobSq transpose
  exact finSum_comm n m (fun j i => A i j * A i j)

private theorem frobSq_orth_left {R : Type u} [CommRing R] {m n : Nat}
    (U : Mat R m m) (A : Mat R m n) (hU : IsOrthogonal U) :
    frobSq (matMul U A) = frobSq A := by
  unfold frobSq
  rw [finSum_comm m n, finSum_comm m n]
  apply finSum_congr; intro j
  change dotVec (matVec U (fun i => A i j)) (matVec U (fun i => A i j)) =
         dotVec (fun i => A i j) (fun i => A i j)
  exact dotVec_orth_invariant hU _ _

/-- **Theorem S3a** (Orthogonal-Basis Frobenius Norm Invariance). -/
theorem frobSq_orth_invariant {R : Type u} [CommRing R] {m n : Nat}
    (U : Mat R m m) (V : Mat R n n) (A : Mat R m n)
    (hU : IsOrthogonal U) (hV : IsOrthogonal V) :
    frobSq (matMul (matMul U A) (transpose V)) = frobSq A := by
  rw [← frobSq_transpose (matMul (matMul U A) (transpose V)),
      transpose_matMul, transpose_transpose,
      frobSq_orth_left V (transpose (matMul U A)) hV,
      frobSq_transpose, frobSq_orth_left U A hU]

def truncDiag {R : Type u} [CommRing R] {m : Nat} (r : Nat) (σ : Vec R m) : Mat R m m :=
  fun i j => if i = j ∧ i.val < r then σ i else 0

def fullDiag {R : Type u} [CommRing R] {m : Nat} (σ : Vec R m) : Mat R m m :=
  fun i j => if i = j then σ i else 0

/-- **Theorem S3b** (Exact Diagonal Tail Truncation Error for X-Ray Distillation). -/
theorem frobenius_truncation_error_sq {R : Type u} [OrderedCommRing R] {m : Nat}
    (r : Nat) (U V : Mat R m m) (σ : Vec R m)
    (hU : IsOrthogonal U) (hV : IsOrthogonal V)
    (hσNonneg : ∀ i, 0 ≤ σ i) (hσDec : ∀ i j : Fin m, i.val ≤ j.val → σ j ≤ σ i) :
    let A := matMul (matMul U (fullDiag σ)) (transpose V)
    let Ar := matMul (matMul U (truncDiag r σ)) (transpose V)
    let diff := fun i j => A i j - Ar i j
    frobSq diff = finSum m (fun i => if r ≤ i.val then σ i * σ i else 0) ∧
    (∀ hr : r < m,
      frobSq diff ≤ CommRing.ofNat (m - r) * (σ ⟨r, hr⟩ * σ ⟨r, hr⟩)) := by
  let tailDiag : Mat R m m := fun i j => if i = j ∧ r ≤ i.val then σ i else 0
  have hdiff_eq : (fun i j => matMul (matMul U (fullDiag σ)) (transpose V) i j -
      matMul (matMul U (truncDiag r σ)) (transpose V) i j) =
      matMul (matMul U tailDiag) (transpose V) := by
    have hdiag_sub : ∀ a b : Fin m, fullDiag σ a b - truncDiag r σ a b = tailDiag a b := by
      intro a b
      unfold fullDiag truncDiag tailDiag
      by_cases hab : a = b
      · subst hab
        by_cases hlt : a.val < r
        · have hge : ¬ (r ≤ a.val) := by omega
          simp only [hlt, hge, and_true, and_false, ↓reduceIte, CommRing.sub_self]
        · have hge : r ≤ a.val := by omega
          simp only [hlt, hge, and_true, and_false, ↓reduceIte,
                     CommRing.sub_eq_add_neg, CommRing.neg_zero, CommRing.add_zero]
      · simp [hab, CommRing.sub_self]
    funext i j
    unfold matMul
    rw [← finSum_sub]
    apply finSum_congr; intro k
    rw [show finSum m (fun s => U i s * fullDiag σ s k) * transpose V k j -
             finSum m (fun s => U i s * truncDiag r σ s k) * transpose V k j =
             (finSum m (fun s => U i s * fullDiag σ s k) -
              finSum m (fun s => U i s * truncDiag r σ s k)) * transpose V k j by cring]
    congr 1
    rw [← finSum_sub]
    apply finSum_congr; intro s
    rw [← hdiag_sub s k]; cring
  have hfrob : frobSq (matMul (matMul U tailDiag) (transpose V)) =
      finSum m (fun i => if r ≤ i.val then σ i * σ i else 0) := by
    rw [frobSq_orth_invariant U V tailDiag hU hV]
    unfold frobSq tailDiag
    apply finSum_congr; intro i
    have hrow : finSum m (fun j => (if i = j ∧ r ≤ i.val then σ i else 0) *
        (if i = j ∧ r ≤ i.val then σ i else 0)) =
        if r ≤ i.val then σ i * σ i else 0 := by
      by_cases hge : r ≤ i.val
      · simp only [hge, and_true, ↓reduceIte]
        have : (fun j : Fin m => (if i = j then σ i else 0) * (if i = j then σ i else 0)) =
               (fun j : Fin m => (if i = j then (1 : R) else 0) * (σ i * σ i)) := by
          funext j; by_cases hij : i = j <;> simp [hij, CommRing.one_mul, CommRing.zero_mul]
        rw [this, finSum_delta_left]
      · simp only [hge, and_false, ↓reduceIte, CommRing.mul_zero]
        exact finSum_zero_fn m
    exact hrow
  dsimp only
  rw [hdiff_eq, hfrob]
  refine ⟨rfl, ?_⟩
  intro hr
  have hcount : ∀ (k : Nat) (f : Fin k → R) (c : R),
      (∀ i, f i ≤ if r ≤ i.val then c else 0) →
      finSum k f ≤ CommRing.ofNat (k - r) * c := by
    intro k f c hle
    have hsum_ind : ∀ (n : Nat) (t : Nat) (g : Fin n → R),
        (∀ i, g i ≤ if t ≤ i.val then c else 0) →
        finSum n g ≤ CommRing.ofNat (n - t) * c := by
      intro n
      induction n with
      | zero => intro _ _ _; simp only [finSum, Nat.zero_sub, CommRing.ofNat, CommRing.zero_mul]; exact OrderedCommRing.le_refl 0
      | succ p ihp =>
        intro t g hg
        simp only [finSum]
        cases t with
        | zero =>
          have h0 : g ⟨0, Nat.zero_lt_succ p⟩ ≤ c := by simpa using hg ⟨0, Nat.zero_lt_succ p⟩
          have hr' := ihp 0 (fun i => g i.succ) (fun i => by simpa using hg i.succ)
          have hadd := OrderedCommRing.add_le_add h0 hr'
          have hrew : c + CommRing.ofNat (p - 0) * c = CommRing.ofNat (p + 1 - 0) * c := by
            simp only [Nat.sub_zero, CommRing.ofNat]; cring
          rwa [hrew] at hadd
        | succ t' =>
          have h0 : g ⟨0, Nat.zero_lt_succ p⟩ ≤ 0 := by simpa using hg ⟨0, Nat.zero_lt_succ p⟩
          have hr' := ihp t' (fun i => g i.succ) (fun i => by
            have := hg i.succ
            have hiff : (t' + 1 ≤ i.succ.val) ↔ (t' ≤ i.val) := by
              change t' + 1 ≤ i.val + 1 ↔ t' ≤ i.val; omega
            simpa [hiff] using this)
          have hadd := OrderedCommRing.add_le_add h0 hr'
          rw [CommRing.zero_add] at hadd
          have hsub : p + 1 - (t' + 1) = p - t' := by omega
          rwa [hsub]
    exact hsum_ind k r f hle
  apply hcount m _ (σ ⟨r, hr⟩ * σ ⟨r, hr⟩)
  intro i
  by_cases hge : r ≤ i.val
  · simp only [hge, ↓reduceIte]
    have hle := hσDec ⟨r, hr⟩ i hge
    have hnn := hσNonneg i
    exact OrderedCommRing.le_trans
      (OrderedCommRing.mul_le_mul_of_nonneg_left hle hnn)
      (OrderedCommRing.mul_le_mul_of_nonneg_right hle (hσNonneg ⟨r, hr⟩))
  · simp only [hge, ↓reduceIte]; exact OrderedCommRing.le_refl 0

/-! ### Concrete `RatQ` Non-Vacuity Witness -/

theorem symmetry_xray_witness_ratQ :
    (∃ A : Mat RatQ 3 3, IsSym A ∧ IsPSD A ∧ (∀ i, 0 < A i i) ∧ detMat 3 A < prodDiag 3 A) ∧
    (∃ (Q : Mat RatQ 3 3), IsOrthogonal Q ∧ Q ≠ idMat 3) := by
  let half : RatQ := OrderedField.inv ((1 : RatQ) + 1)
  let A : Mat RatQ 3 3 := fun i j =>
    if i = j then 1
    else if (i.val = 0 ∧ j.val = 1) ∨ (i.val = 1 ∧ j.val = 0) then half
    else 0
  have hhalf_pos : (0 : RatQ) < half := OrderedField.inv_pos OrderedCommRing.zero_lt_two
  have hhalf_ne : half ≠ 0 := OrderedCommRing.ne_of_gt hhalf_pos
  have hSym : IsSym A := by
    intro i j
    rcases i with ⟨iv, hi⟩; rcases j with ⟨jv, hj⟩
    match iv, jv with
    | 0, 0 | 1, 1 | 2, 2 => rfl
    | 0, 1 | 1, 0 | 0, 2 | 2, 0 | 1, 2 | 2, 1 => rfl
    | _ + 3, _ => omega
    | _, _ + 3 => omega
  have hPSD : IsPSD A := by
    intro v
    have h2c : ((1 : RatQ) + 1) * half = 1 :=
      OrderedField.mul_inv_cancel (OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two)
    have hq : dotVec v (matVec A v) =
        half * ((v ⟨0, by omega⟩ + v ⟨1, by omega⟩) * (v ⟨0, by omega⟩ + v ⟨1, by omega⟩) +
                v ⟨0, by omega⟩ * v ⟨0, by omega⟩ + v ⟨1, by omega⟩ * v ⟨1, by omega⟩) +
        v ⟨2, by omega⟩ * v ⟨2, by omega⟩ := by
      have hA00 : A ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by simp [A]
      have hA11 : A ⟨1, by decide⟩ ⟨1, by decide⟩ = 1 := by simp [A]
      have hA22 : A ⟨2, by decide⟩ ⟨2, by decide⟩ = 1 := by simp [A]
      have hA01 : A ⟨0, by decide⟩ ⟨1, by decide⟩ = half := by simp [A]
      have hA10 : A ⟨1, by decide⟩ ⟨0, by decide⟩ = half := by simp [A]
      have hA02 : A ⟨0, by decide⟩ ⟨2, by decide⟩ = 0 := by simp [A]
      have hA20 : A ⟨2, by decide⟩ ⟨0, by decide⟩ = 0 := by simp [A]
      have hA12 : A ⟨1, by decide⟩ ⟨2, by decide⟩ = 0 := by simp [A]
      have hA21 : A ⟨2, by decide⟩ ⟨1, by decide⟩ = 0 := by simp [A]
      have h3 : ∀ (f : Fin 3 → RatQ), finSum 3 f =
          f ⟨0, by decide⟩ + (f ⟨1, by decide⟩ + (f ⟨2, by decide⟩ + 0)) := fun _ => rfl
      unfold dotVec matVec
      rw [h3, h3, h3, h3, hA00, hA11, hA22, hA01, hA10, hA02, hA20, hA12, hA21]
      calc _ = (((1 : RatQ) + 1) * half) * (v ⟨0, by decide⟩ * v ⟨0, by decide⟩ +
                 v ⟨1, by decide⟩ * v ⟨1, by decide⟩) +
                 half * (v ⟨0, by decide⟩ * v ⟨1, by decide⟩ + v ⟨1, by decide⟩ * v ⟨0, by decide⟩) +
                 v ⟨2, by decide⟩ * v ⟨2, by decide⟩ := by
              rw [h2c]; cring
        _ = _ := by
              have hq2 : ∀ (x y z h : RatQ),
                  h * ((x + y) * (x + y) + x * x + y * y) + z * z =
                    (((1 : RatQ) + 1) * h) * (x * x + y * y) + h * (x * y + y * x) + z * z := by
                intro x y z h; cring
              exact (hq2 (v ⟨0, by decide⟩) (v ⟨1, by decide⟩) (v ⟨2, by decide⟩) half).symm
    rw [hq]
    exact OrderedCommRing.add_nonneg
      (OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt hhalf_pos)
        (OrderedCommRing.add_nonneg
          (OrderedCommRing.add_nonneg (OrderedCommRing.sq_nonneg _) (OrderedCommRing.sq_nonneg _))
          (OrderedCommRing.sq_nonneg _)))
      (OrderedCommRing.sq_nonneg _)
  have hDiagPos : ∀ i : Fin 3, 0 < A i i := by
    intro i; simp [A]; exact OrderedCommRing.zero_lt_one
  have hoff : A ⟨0, by omega⟩ ⟨1, by omega⟩ ≠ 0 := by
    simp [A]; exact hhalf_ne
  let Q : Mat RatQ 3 3 := fun i j =>
    match i.val, j.val with
    | 0, 1 => 1
    | 1, 0 => 1
    | 2, 2 => 1
    | _, _ => 0
  have hQ_orth : IsOrthogonal Q := by
    have h3 : ∀ (f : Fin 3 → RatQ), finSum 3 f =
        f ⟨0, by decide⟩ + (f ⟨1, by decide⟩ + (f ⟨2, by decide⟩ + 0)) := fun _ => rfl
    constructor <;> (
      funext i j
      rcases i with ⟨iv, hi⟩; rcases j with ⟨jv, hj⟩
      match iv, jv with
      | 0, 0 | 0, 1 | 0, 2 | 1, 0 | 1, 1 | 1, 2 | 2, 0 | 2, 1 | 2, 2 =>
        unfold matMul transpose idMat
        rw [h3]
        simp only [Q, ↓reduceIte,
                   show (⟨0, by decide⟩ : Fin 3) ≠ ⟨1, by decide⟩ by decide,
                   show (⟨0, by decide⟩ : Fin 3) ≠ ⟨2, by decide⟩ by decide,
                   show (⟨1, by decide⟩ : Fin 3) ≠ ⟨0, by decide⟩ by decide,
                   show (⟨1, by decide⟩ : Fin 3) ≠ ⟨2, by decide⟩ by decide,
                   show (⟨2, by decide⟩ : Fin 3) ≠ ⟨0, by decide⟩ by decide,
                   show (⟨2, by decide⟩ : Fin 3) ≠ ⟨1, by decide⟩ by decide,
                   CommRing.mul_one, CommRing.one_mul, CommRing.mul_zero, CommRing.zero_mul,
                   CommRing.add_zero, CommRing.zero_add]
      | _ + 3, _ => omega
      | _, _ + 3 => omega)
  have hQ_ne : Q ≠ idMat 3 := by
    intro h
    have h00 := congrFun (congrFun h ⟨0, by omega⟩) ⟨0, by omega⟩
    simp only [Q, idMat, ↓reduceIte] at h00
    exact OrderedCommRing.ne_of_lt OrderedCommRing.zero_lt_one h00
  exact ⟨⟨A, hSym, hPSD, hDiagPos,
      hadamard_strict_gap_of_offdiag_ne_zero A hSym hPSD hDiagPos
        ⟨0, by omega⟩ ⟨1, by omega⟩ (by decide) hoff⟩,
    ⟨Q, hQ_orth, hQ_ne⟩⟩

end FrontierLab.SymmetryAndXRay

