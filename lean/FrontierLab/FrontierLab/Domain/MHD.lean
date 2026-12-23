import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic
import FrontierLab.Cl30Def
import FrontierLab.GenericMetriplectic
import FrontierLab.CliffordV2

/-!
# 3D Incompressible Resistive & Strongly Helical MHD Online LES (`FrontierLab.Domain.MHD`)

Pure Lean 4 (`leanprover/lean4:v4.14.0`, zero Mathlib, zero external dependencies,
zero `sorry`, zero `native_decide`, zero custom axioms, zero `OrderedExpField`).
Formalizes all **36 public theorems** specified in `src/lean_theorem_spec.md` §4 Slot B:
* **B1–B5 (13):** `centralDiff1D_isSkew`, `centralDiff1D_normSq_le`, `splitAdvection_isSkew`,
  `advection_energy_conservation`, `curl_h_normSq_le`, `lorentz_induction_energy_cancel`,
  `faraday_preserves_solenoidal`, `faraday_multistep_solenoidal`, `cross_helicity_conservation`,
  `magnetic_helicity_conservation`, `sgs_dissipation_nonpos`, `sgs_dissipation_strict_neg`,
  `sgs_adjoint_form_eq`.
* **B6 (3):** `mhd_cl30_contractions_exact`, `mhd_cl30_grade_parity_equivariance`,
  `mhd_damping_convention_equiv`.
* **B7 (12):** `rank2Cayley_denom_pos`, `rank2Cayley_norm_preserving`, `rank2Cayley_reversible`,
  `rank2Cayley_implicit_midpoint`, `factoredPSD_cauchy_schwarz`, `blockSkewMhd_isSkew`,
  `skewRelaxRK2_gamma_bounds`, `skewRelaxRK2_norm_preserving`, `mhd_s3_curlCurl_bound`,
  `mhd_reservoir_first_second_law_discrete`, `mhd_s3_rho_diss_bounds`,
  `orthProj_energy_nonincreasing`.
* **B8/B8b/B8c (6):** `relaxation_rk4_energy_exact`, `crankNicolson_contraction`,
  `mhd_full_4stage_valid`, `mhd_les_global_non_blowup`, `mhd_les_global_non_blowup_composed`,
  `mhd_les_forced_energy_budget`.
* **B9 (2):** `mhd_reversible_backscatter_helicity_neutral`, `mhd_backscatter_witness_ratQ`.

Also includes concrete `RatQ` non-vacuity witnesses for every structure defined in this module
(`DiscreteVecCalc`, `MhdState`, `ValidMhdStep`).
-/

namespace FrontierLab.Domain.MHD

open FrontierLab
open FrontierLab.GenericMetriplectic
open FrontierLab.CliffordV2

attribute [local instance] Classical.propDecidable

private instance instTransLeOrdered {R : Type u} [OrderedCommRing R] :
    Trans ((· ≤ ·) : R → R → Prop) (· ≤ ·) (· ≤ ·) where
  trans := OrderedCommRing.le_trans

/-! ### Private Algebraic & `finSum` Helpers -/

private theorem zero_le_one_ord {R : Type u} [OrderedCommRing R] : (0 : R) ≤ 1 :=
  OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_one

private theorem two_ne_zero_ord {R : Type u} [OrderedCommRing R] : ((1 : R) + 1) ≠ 0 :=
  OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two

private theorem two_inv_mul_cancel {R : Type u} [OrderedField R] :
    OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1) = 1 :=
  OrderedField.inv_mul_cancel two_ne_zero_ord

private theorem mul_two_inv_cancel {R : Type u} [OrderedField R] :
    ((1 : R) + 1) * OrderedField.inv ((1 : R) + 1) = 1 := by
  rw [CommRing.mul_comm]; exact two_inv_mul_cancel

private theorem inv_two_nonneg {R : Type u} [OrderedField R] :
    (0 : R) ≤ OrderedField.inv ((1 : R) + 1) :=
  OrderedCommRing.le_of_lt (OrderedField.inv_pos OrderedCommRing.zero_lt_two)

private theorem mul_nonneg_of_nonneg {R : Type u} [OrderedCommRing R] {a b : R}
    (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have h := OrderedCommRing.mul_le_mul_of_nonneg_right ha hb
  rw [CommRing.zero_mul] at h; exact h

private theorem mul_pos_of_pos {R : Type u} [OrderedCommRing R] {a b : R}
    (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h := OrderedCommRing.mul_lt_mul_of_pos_right ha hb
  rw [CommRing.zero_mul] at h; exact h

private theorem dotVec_self_nonneg {R : Type u} [OrderedCommRing R] {n : Nat}
    (u : Vec R n) : 0 ≤ dotVec u u :=
  finSum_nonneg (fun i => OrderedCommRing.sq_nonneg (u i))

private theorem finSum_le_finSum {R : Type u} [OrderedCommRing R] {n : Nat}
    {f g : Fin n → R} (h : ∀ i, f i ≤ g i) : finSum n f ≤ finSum n g := by
  induction n with
  | zero => exact OrderedCommRing.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact OrderedCommRing.add_le_add (h ⟨0, Nat.zero_lt_succ k⟩) (ih (fun i => h i.succ))

private theorem finSum_eq_zero_of_fn {R : Type u} [CommRing R] {n : Nat} {f : Fin n → R}
    (h : ∀ i, f i = 0) : finSum n f = 0 := by
  rw [finSum_congr h, finSum_zero_fn]

private theorem finSum_cast_eq {R : Type u} [CommRing R] {m n : Nat} (h : m = n)
    (f : Fin n → R) :
    finSum m (fun i => f ⟨i.val, h ▸ i.isLt⟩) = finSum n f := by
  subst h; rfl

private theorem finSum_snoc {R : Type u} [CommRing R] :
    ∀ (n : Nat) (f : Fin (n + 1) → R),
      finSum (n + 1) f = finSum n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩
  | 0, f => by simp only [finSum, CommRing.add_zero, CommRing.zero_add]
  | n + 1, f => by
    change f ⟨0, Nat.zero_lt_succ (n + 1)⟩ + finSum (n + 1) (fun i => f i.succ) =
      (f ⟨0, Nat.zero_lt_succ (n + 1)⟩ + finSum n (fun i => f i.succ.castSucc)) +
        f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩
    have h := finSum_snoc n (fun i => f i.succ)
    rw [h, ← CommRing.add_assoc]
    rfl

private theorem finSum_shift_succ {R : Type u} [CommRing R] {N : Nat} (hN : 0 < N)
    (f : Fin N → R) :
    finSum N (fun i => f ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩) = finSum N f := by
  cases N with
  | zero => exact absurd hN (Nat.lt_irrefl 0)
  | succ n =>
    rw [finSum_snoc n (fun i => f ⟨(i.val + 1) % (n + 1), Nat.mod_lt _ (Nat.zero_lt_succ n)⟩)]
    have htail : finSum n (fun i => f ⟨(i.castSucc.val + 1) % (n + 1), Nat.mod_lt _ (Nat.zero_lt_succ n)⟩) =
        finSum n (fun i => f i.succ) := by
      apply finSum_congr; intro i; congr 1; apply Fin.ext
      exact Nat.mod_eq_of_lt (Nat.succ_lt_succ i.isLt)
    have hlast : f ⟨((⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)).val + 1) % (n + 1),
        Nat.mod_lt _ (Nat.zero_lt_succ n)⟩ = f ⟨0, Nat.zero_lt_succ n⟩ := by
      congr 1; apply Fin.ext; exact Nat.mod_self (n + 1)
    rw [htail, hlast, CommRing.add_comm]
    rfl

private theorem finSum_shift_pred {R : Type u} [CommRing R] {N : Nat} (hN : 0 < N)
    (f : Fin N → R) :
    finSum N (fun i => f ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩) = finSum N f := by
  have h := finSum_shift_succ hN (fun j => f ⟨(j.val + N - 1) % N, Nat.mod_lt _ hN⟩)
  have hcomp : finSum N (fun i => f ⟨((i.val + 1) % N + N - 1) % N, Nat.mod_lt _ hN⟩) =
      finSum N f := by
    apply finSum_congr; intro i; congr 1; apply Fin.ext; dsimp only
    have hi : i.val < N := i.isLt
    by_cases hlt : i.val + 1 < N
    · rw [Nat.mod_eq_of_lt hlt]
      have : i.val + 1 + N - 1 = i.val + N := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt hi]
    · have heq : i.val + 1 = N := by omega
      rw [heq, Nat.mod_self, Nat.zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)]; omega
  rw [← hcomp]; exact h.symm

private theorem finSum_add_split {R : Type u} [CommRing R] (m n : Nat)
    (f : Fin (m + n) → R) :
    finSum (m + n) f =
      finSum m (fun i => f ⟨i.val, by omega⟩) +
      finSum n (fun j => f ⟨m + j.val, by omega⟩) := by
  induction n with
  | zero =>
    rw [show finSum 0 (fun j : Fin 0 => f ⟨m + j.val, by omega⟩) = (0 : R) from rfl,
        CommRing.add_zero]
    exact finSum_congr (fun _ => rfl)
  | succ k ih =>
    have hsucc : finSum (m + (k + 1)) f =
        finSum (m + k) (fun i => f i.castSucc) + f ⟨m + k, by omega⟩ :=
      finSum_snoc (m + k) f
    rw [hsucc, ih (fun i => f i.castSucc),
        finSum_snoc k (fun j => f ⟨m + j.val, by omega⟩), CommRing.add_assoc]
    rfl

private theorem finSum_mul_3 {R : Type u} [CommRing R] (N : Nat) (f : Fin (3 * N) → R) :
    finSum (3 * N) f =
      finSum N (fun i => f ⟨i.val, by omega⟩) +
      finSum N (fun i => f ⟨N + i.val, by omega⟩) +
      finSum N (fun i => f ⟨2 * N + i.val, by omega⟩) := by
  have h1 : 3 * N = 2 * N + N := by omega
  have h2 : 2 * N = N + N := by omega
  have hstep1 := finSum_cast_eq h1 (fun i => f ⟨i.val, by omega⟩)
  rw [hstep1, finSum_add_split]
  have hstep2 := finSum_cast_eq h2 (fun i => f ⟨i.val, by omega⟩)
  rw [hstep2, finSum_add_split]

private theorem finSum_4_eq {R : Type u} [CommRing R] (f : Fin 4 → R) :
    finSum 4 f = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ + f ⟨3, by decide⟩ := by
  simp only [finSum, CommRing.add_zero]
  rw [← CommRing.add_assoc, ← CommRing.add_assoc]
  rfl

private theorem finSum_3_012 {R : Type u} [CommRing R] (f : Fin 3 → R) :
    finSum 3 f = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ := by
  simp only [finSum, CommRing.add_zero]
  exact (CommRing.add_assoc _ _ _).symm

private theorem dotVec_neg_left {R : Type u} [CommRing R] {n : Nat} (u v : Vec R n) :
    dotVec (fun i => -u i) v = -dotVec u v := by
  unfold dotVec; rw [← finSum_neg]
  exact finSum_congr (fun i => CommRing.neg_mul (u i) (v i))

private theorem dotVec_neg_right {R : Type u} [CommRing R] {n : Nat} (u v : Vec R n) :
    dotVec u (fun i => -v i) = -dotVec u v := by
  rw [dotVec_comm, dotVec_neg_left, dotVec_comm]

private theorem dotVec_add_l {R : Type u} [CommRing R] {n : Nat} (u v w : Vec R n) :
    dotVec (fun i => u i + v i) w = dotVec u w + dotVec v w :=
  dotVec_add_left u v w

private theorem dotVec_add_r {R : Type u} [CommRing R] {n : Nat} (u v w : Vec R n) :
    dotVec u (fun i => v i + w i) = dotVec u v + dotVec u w :=
  dotVec_add_right u v w

private theorem dotVec_smul_l {R : Type u} [CommRing R] {n : Nat} (c : R) (u v : Vec R n) :
    dotVec (fun i => c * u i) v = c * dotVec u v :=
  dotVec_smul_left c u v

private theorem dotVec_smul_r {R : Type u} [CommRing R] {n : Nat} (c : R) (u v : Vec R n) :
    dotVec u (fun i => c * v i) = c * dotVec u v :=
  dotVec_smul_right c u v

private theorem dotVec_sub_l {R : Type u} [CommRing R] {n : Nat} (u v w : Vec R n) :
    dotVec (fun i => u i - v i) w = dotVec u w - dotVec v w := by
  have h : (fun i => u i - v i) = vecAdd u (fun i => -v i) := by
    funext i; exact CommRing.sub_eq_add_neg _ _
  rw [h, dotVec_add_left, dotVec_neg_left, ← CommRing.sub_eq_add_neg]

private theorem dotVec_sub_r {R : Type u} [CommRing R] {n : Nat} (u v w : Vec R n) :
    dotVec u (fun i => v i - w i) = dotVec u v - dotVec u w := by
  rw [dotVec_comm, dotVec_sub_l, dotVec_comm v u, dotVec_comm w u]

private theorem dotVec_zero_l {R : Type u} [CommRing R] {n : Nat} (u : Vec R n) :
    dotVec (fun _ => 0) u = 0 := by
  rw [dotVec_comm, dotVec_zero_right]

private theorem matVec_sub_r {R : Type u} [CommRing R] {m n : Nat}
    (A : Mat R m n) (u v : Vec R n) :
    matVec A (fun j => u j - v j) = fun i => matVec A u i - matVec A v i := by
  funext i; unfold matVec; rw [← finSum_sub]
  exact finSum_congr (fun j => by cring)

private theorem sub_sq_le_two_sum_sq {R : Type u} [OrderedCommRing R] (a b : R) :
    (a - b) * (a - b) ≤ ((1 : R) + 1) * (a * a + b * b) := by
  rw [← OrderedCommRing.sub_nonneg]
  have hid : ((1 : R) + 1) * (a * a + b * b) - (a - b) * (a - b) = (a + b) * (a + b) := by cring
  rw [hid]; exact OrderedCommRing.sq_nonneg (a + b)

private theorem cauchy_schwarz_3 {R : Type u} [OrderedCommRing R] (u v : Fin 3 → R) :
    finSum 3 (fun r => u r * v r) * finSum 3 (fun r => u r * v r) ≤
      finSum 3 (fun r => u r * u r) * finSum 3 (fun r => v r * v r) := by
  rw [finSum_3_012, finSum_3_012, finSum_3_012, ← OrderedCommRing.sub_nonneg]
  have hid :
      (u ⟨0, by decide⟩ * u ⟨0, by decide⟩ + u ⟨1, by decide⟩ * u ⟨1, by decide⟩ +
        u ⟨2, by decide⟩ * u ⟨2, by decide⟩) *
      (v ⟨0, by decide⟩ * v ⟨0, by decide⟩ + v ⟨1, by decide⟩ * v ⟨1, by decide⟩ +
        v ⟨2, by decide⟩ * v ⟨2, by decide⟩) -
      (u ⟨0, by decide⟩ * v ⟨0, by decide⟩ + u ⟨1, by decide⟩ * v ⟨1, by decide⟩ +
        u ⟨2, by decide⟩ * v ⟨2, by decide⟩) *
      (u ⟨0, by decide⟩ * v ⟨0, by decide⟩ + u ⟨1, by decide⟩ * v ⟨1, by decide⟩ +
        u ⟨2, by decide⟩ * v ⟨2, by decide⟩) =
      (u ⟨0, by decide⟩ * v ⟨1, by decide⟩ - u ⟨1, by decide⟩ * v ⟨0, by decide⟩) *
        (u ⟨0, by decide⟩ * v ⟨1, by decide⟩ - u ⟨1, by decide⟩ * v ⟨0, by decide⟩) +
      (u ⟨0, by decide⟩ * v ⟨2, by decide⟩ - u ⟨2, by decide⟩ * v ⟨0, by decide⟩) *
        (u ⟨0, by decide⟩ * v ⟨2, by decide⟩ - u ⟨2, by decide⟩ * v ⟨0, by decide⟩) +
      (u ⟨1, by decide⟩ * v ⟨2, by decide⟩ - u ⟨2, by decide⟩ * v ⟨1, by decide⟩) *
        (u ⟨1, by decide⟩ * v ⟨2, by decide⟩ - u ⟨2, by decide⟩ * v ⟨1, by decide⟩) := by cring
  rw [hid]
  exact OrderedCommRing.add_nonneg
    (OrderedCommRing.add_nonneg (OrderedCommRing.sq_nonneg _) (OrderedCommRing.sq_nonneg _))
    (OrderedCommRing.sq_nonneg _)

private theorem fin3_idx_lt {N : Nat} (a : Fin 3) (i : Fin N) : a.val * N + i.val < 3 * N := by
  have ha : a.val < 3 := a.isLt
  have hi : i.val < N := i.isLt
  calc a.val * N + i.val < a.val * N + N := Nat.add_lt_add_left hi _
    _ = (a.val + 1) * N := (Nat.succ_mul a.val N).symm
    _ ≤ 3 * N := Nat.mul_le_mul_right N ha

private theorem fin3_div {N : Nat} (hN : 0 < N) (a : Fin 3) (i : Fin N) :
    (a.val * N + i.val) / N = a.val := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hN, Nat.div_eq_of_lt i.isLt, Nat.zero_add]

private theorem fin3_mod {N : Nat} (_hN : 0 < N) (a : Fin 3) (i : Fin N) :
    (a.val * N + i.val) % N = i.val := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]

private theorem div_eq_div_of_cross {R : Type u} [OrderedField R] {a b c d : R}
    (hb : b ≠ 0) (hd : d ≠ 0) (h : a * d = c * b) :
    OrderedField.div a b = OrderedField.div c d := by
  calc OrderedField.div a b
      = (a * d) * (OrderedField.inv b * OrderedField.inv d) := by
          simp only [OrderedField.div]
          calc a * OrderedField.inv b
              = a * OrderedField.inv b * (OrderedField.inv d * d) := by
                  rw [OrderedField.inv_mul_cancel hd, CommRing.mul_one]
            _ = (a * d) * (OrderedField.inv b * OrderedField.inv d) := by cring
    _ = (c * b) * (OrderedField.inv b * OrderedField.inv d) := by rw [h]
    _ = c * (OrderedField.inv b * b) * OrderedField.inv d := by cring
    _ = OrderedField.div c d := by
          rw [OrderedField.inv_mul_cancel hb, CommRing.mul_one]; rfl

private theorem div_lt_div_of_pos {R : Type u} [OrderedField R] {a b c d : R}
    (hb : 0 < b) (hd : 0 < d) (h : a * d < c * b) :
    OrderedField.div a b < OrderedField.div c d := by
  have hinv := mul_pos_of_pos (OrderedField.inv_pos hb) (OrderedField.inv_pos hd)
  have hm := OrderedCommRing.mul_lt_mul_of_pos_right h hinv
  have hl : (a * d) * (OrderedField.inv b * OrderedField.inv d) = OrderedField.div a b := by
    calc (a * d) * (OrderedField.inv b * OrderedField.inv d)
        = (a * OrderedField.inv b) * (OrderedField.inv d * d) := by cring
      _ = OrderedField.div a b := by
            rw [OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt hd), CommRing.mul_one]; rfl
  have hr : (c * b) * (OrderedField.inv b * OrderedField.inv d) = OrderedField.div c d := by
    calc (c * b) * (OrderedField.inv b * OrderedField.inv d)
        = (c * OrderedField.inv d) * (OrderedField.inv b * b) := by cring
      _ = OrderedField.div c d := by
            rw [OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt hb), CommRing.mul_one]; rfl
  rw [hl, hr] at hm; exact hm

/-! ### Local `Cl30` Negation / Scalar Helpers -/

namespace Cl30
export FrontierLab.CliffordV2.Cl30
  (mul rev gradeInv embedEven IsPolarVec IsAxialBivec vecNormSq bivecNormSq pseudoscalar sandwich)

def neg {R : Type u} [CommRing R] (a : FrontierLab.CliffordV2.Cl30 R) :
    FrontierLab.CliffordV2.Cl30 R :=
  ⟨-a.s, -a.v1, -a.v2, -a.v3, -a.b1, -a.b2, -a.b3, -a.p⟩

def smul {R : Type u} [CommRing R] (c : R) (a : FrontierLab.CliffordV2.Cl30 R) :
    FrontierLab.CliffordV2.Cl30 R :=
  ⟨c * a.s, c * a.v1, c * a.v2, c * a.v3, c * a.b1, c * a.b2, c * a.b3, c * a.p⟩
end Cl30

/-! ### B1–B5: Discrete Vector Calculus, Ideal Conservation Laws & SGS Dissipation -/

/-- B.1 Periodic 1D central difference & discrete skew-symmetry (zero boundary leaks). -/
def centralDiff1D {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N) (dxInv : R) :
    Mat R N N :=
  let half := OrderedField.inv ((1 : R) + 1) * dxInv
  fun i j =>
    let ip := ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩
    let im := ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩
    (if j = ip then half else 0) - (if j = im then half else 0)

private theorem matVec_centralDiff1D {R : Type u} [OrderedField R] {N : Nat}
    (hN : 0 < N) (dxInv : R) (f : Vec R N) (i : Fin N) :
    matVec (centralDiff1D hN dxInv) f i =
      OrderedField.inv ((1 : R) + 1) * dxInv *
        (f ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ - f ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩) := by
  let half := OrderedField.inv ((1 : R) + 1) * dxInv
  let ip : Fin N := ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩
  let im : Fin N := ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩
  have h1 : finSum N (fun j => centralDiff1D hN dxInv i j * f j) =
      finSum N (fun j =>
        half * ((if j = ip then (1 : R) else 0) * f j) -
        half * ((if j = im then (1 : R) else 0) * f j)) := by
    apply finSum_congr; intro j
    unfold centralDiff1D; dsimp only
    change ((if j = ip then half else 0) - (if j = im then half else 0)) * f j = _
    by_cases hp : j = ip
    · by_cases hm : j = im
      · rw [if_pos hp, if_pos hm, if_pos hp, if_pos hm,
            CommRing.sub_self, CommRing.zero_mul, CommRing.one_mul, CommRing.sub_self]
      · rw [if_pos hp, if_neg hm, if_pos hp, if_neg hm,
            CommRing.one_mul, CommRing.zero_mul, CommRing.mul_zero,
            CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg,
            CommRing.neg_zero, CommRing.add_zero, CommRing.add_zero]
    · by_cases hm : j = im
      · rw [if_neg hp, if_pos hm, if_neg hp, if_pos hm,
            CommRing.one_mul, CommRing.zero_mul, CommRing.mul_zero,
            CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg,
            CommRing.zero_add, CommRing.zero_add, CommRing.neg_mul]
      · rw [if_neg hp, if_neg hm, if_neg hp, if_neg hm,
            CommRing.zero_mul, CommRing.mul_zero, CommRing.sub_self, CommRing.zero_mul]
  unfold matVec
  rw [h1, finSum_sub, finSum_mul_left, finSum_mul_left, finSum_delta ip, finSum_delta im]
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, ← CommRing.mul_neg]
  exact (CommRing.left_distrib half (f ip) (-f im)).symm

private theorem periodic_succ_eq_iff {N : Nat} (hN : 0 < N) (i j : Fin N) :
    (j = ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩) ↔ (i = ⟨(j.val + N - 1) % N, Nat.mod_lt _ hN⟩) := by
  constructor
  · intro hj; apply Fin.ext; have hv := congrArg Fin.val hj; dsimp only at hv ⊢
    have hi := i.isLt; have hj' := j.isLt
    by_cases hlt : i.val + 1 < N
    · rw [Nat.mod_eq_of_lt hlt] at hv; rw [hv]
      have : i.val + 1 + N - 1 = i.val + N := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt hi]
    · have : i.val + 1 = N := by omega
      rw [this, Nat.mod_self] at hv; rw [hv, Nat.zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)]; omega
  · intro hi; apply Fin.ext; have hv := congrArg Fin.val hi; dsimp only at hv ⊢
    have hi' := i.isLt; have hj := j.isLt
    by_cases h0 : j.val = 0
    · rw [h0, Nat.zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)] at hv
      rw [hv, show N - 1 + 1 = N by omega, Nat.mod_self, h0]
    · have : j.val + N - 1 = (j.val - 1) + N := by omega
      rw [this, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : j.val - 1 < N)] at hv
      rw [hv, show j.val - 1 + 1 = j.val by omega, Nat.mod_eq_of_lt hj]

/-- Theorem B1: Periodic 1D central difference is skew-symmetric. -/
theorem centralDiff1D_isSkew {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N) (dxInv : R) :
    IsSkew (centralDiff1D hN dxInv) := by
  intro i j
  unfold centralDiff1D; dsimp only
  let half := OrderedField.inv ((1 : R) + 1) * dxInv
  have h1 := periodic_succ_eq_iff hN i j
  have h2 := (periodic_succ_eq_iff hN j i).symm
  have hiff1 : (if j = ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ then half else 0) =
      (if i = ⟨(j.val + N - 1) % N, Nat.mod_lt _ hN⟩ then half else 0) := by
    by_cases hp : j = ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩
    · rw [if_pos hp, if_pos (h1.mp hp)]
    · rw [if_neg hp, if_neg (mt h1.mpr hp)]
  have hiff2 : (if j = ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩ then half else 0) =
      (if i = ⟨(j.val + 1) % N, Nat.mod_lt _ hN⟩ then half else 0) := by
    by_cases hm : j = ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩
    · rw [if_pos hm, if_pos (h2.mp hm)]
    · rw [if_neg hm, if_neg (mt h2.mpr hm)]
  rw [hiff1, hiff2]
  exact (CommRing.neg_sub _ _).symm

/-- Theorem B1b (Exact 1D Central-Difference Norm Bound — R1-B04(1)):
    `‖D_1D f‖² ≤ dxInv² * ‖f‖²`. -/
theorem centralDiff1D_normSq_le {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (dxInv : R) (f : Vec R N) :
    dotVec (matVec (centralDiff1D hN dxInv) f) (matVec (centralDiff1D hN dxInv) f) ≤
      (dxInv * dxInv) * dotVec f f := by
  let half := OrderedField.inv ((1 : R) + 1) * dxInv
  have heq : dotVec (matVec (centralDiff1D hN dxInv) f) (matVec (centralDiff1D hN dxInv) f) =
      (half * half) * finSum N (fun i =>
        let d := f ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ - f ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩
        d * d) := by
    unfold dotVec; rw [← finSum_mul_left]
    apply finSum_congr; intro i; rw [matVec_centralDiff1D hN dxInv f i]; cring
  rw [heq]
  have hle1 := finSum_le_finSum (n := N) (fun i =>
    sub_sq_le_two_sum_sq (f ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩)
                         (f ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩))
  have hsum : finSum N (fun i =>
      ((1 : R) + 1) *
        (f ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ * f ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ +
         f ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩ * f ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩)) =
      (((1 : R) + 1) * ((1 : R) + 1)) * dotVec f f := by
    rw [finSum_mul_left, finSum_add,
        finSum_shift_succ hN (fun i => f i * f i),
        finSum_shift_pred hN (fun i => f i * f i)]
    change ((1 : R) + 1) * (dotVec f f + dotVec f f) = (((1 : R) + 1) * ((1 : R) + 1)) * dotVec f f
    exact (by intros; cring : ∀ a b : R, ((1 : R) + 1) * (a + a) = (((1 : R) + 1) * ((1 : R) + 1)) * a)
      (dotVec f f) 0
  rw [hsum] at hle1
  have hle2 := OrderedCommRing.mul_le_mul_of_nonneg_left hle1 (OrderedCommRing.sq_nonneg half)
  have hcoeff : (half * half) * (((1 : R) + 1) * ((1 : R) + 1)) = dxInv * dxInv := by
    calc (half * half) * (((1 : R) + 1) * ((1 : R) + 1))
        = ((((1 : R) + 1) * OrderedField.inv ((1 : R) + 1)) *
           (((1 : R) + 1) * OrderedField.inv ((1 : R) + 1))) * (dxInv * dxInv) := by
             dsimp only [half]; cring
      _ = (1 * 1) * (dxInv * dxInv) := by rw [mul_two_inv_cancel]
      _ = dxInv * dxInv := by rw [CommRing.mul_one, CommRing.one_mul]
  calc (half * half) * _ ≤ (half * half) * ((((1 : R) + 1) * ((1 : R) + 1)) * dotVec f f) := hle2
    _ = ((half * half) * (((1 : R) + 1) * ((1 : R) + 1))) * dotVec f f := by cring
    _ = (dxInv * dxInv) * dotVec f f := by rw [hcoeff]

/-- B.2 General discrete skew-symmetric split-form advection matrix. -/
def splitAdvectionMat {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (u : Vec R N) : Mat R N N :=
  let half := OrderedField.inv ((1 : R) + 1)
  fun i j => half * (u i * D i j + D i j * u j)

/-- Theorem B2a: Split-form advection preserves skew-symmetry even for non-solenoidal `u`. -/
theorem splitAdvection_isSkew {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (hD : IsSkew D) (u : Vec R N) :
    IsSkew (splitAdvectionMat D u) := by
  intro i j; unfold splitAdvectionMat; rw [hD i j]; cring

/-- Theorem B2b: Split-form advection conserves kinetic energy identically. -/
theorem advection_energy_conservation {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (hD : IsSkew D) (u v : Vec R N) :
    dotVec v (matVec (splitAdvectionMat D u) v) = 0 :=
  skew_quad_zero (splitAdvection_isSkew D hD u) v

/-- B.3 Discrete 3D periodic vector-calculus structure (SBP axioms). -/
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

/-- Pointwise 3D field inner product. -/
def fieldDot {R : Type u} [CommRing R] {N : Nat} (u v : Fin 3 → Vec R N) : R :=
  finSum 3 (fun a => dotVec (u a) (v a))

/-- Pointwise 3D field cross product. -/
def fieldCross {R : Type u} [CommRing R] {N : Nat} (u v : Fin 3 → Vec R N) : Fin 3 → Vec R N :=
  fun a i =>
    match a.val with
    | 0 => u ⟨1, by decide⟩ i * v ⟨2, by decide⟩ i - u ⟨2, by decide⟩ i * v ⟨1, by decide⟩ i
    | 1 => u ⟨2, by decide⟩ i * v ⟨0, by decide⟩ i - u ⟨0, by decide⟩ i * v ⟨2, by decide⟩ i
    | _ => u ⟨0, by decide⟩ i * v ⟨1, by decide⟩ i - u ⟨1, by decide⟩ i * v ⟨0, by decide⟩ i

private theorem fieldDot_eq_012 {R : Type u} [CommRing R] {N : Nat} (u v : Fin 3 → Vec R N) :
    fieldDot u v =
      dotVec (u ⟨0, by decide⟩) (v ⟨0, by decide⟩) +
      dotVec (u ⟨1, by decide⟩) (v ⟨1, by decide⟩) +
      dotVec (u ⟨2, by decide⟩) (v ⟨2, by decide⟩) :=
  finSum_3_012 (fun a => dotVec (u a) (v a))

private theorem fieldDot_comm {R : Type u} [CommRing R] {N : Nat} (u v : Fin 3 → Vec R N) :
    fieldDot u v = fieldDot v u :=
  finSum_congr (fun a => dotVec_comm (u a) (v a))

private theorem fieldDot_self_nonneg {R : Type u} [OrderedCommRing R] {N : Nat}
    (u : Fin 3 → Vec R N) : 0 ≤ fieldDot u u :=
  finSum_nonneg (fun a => dotVec_self_nonneg (u a))

private theorem fieldDot_add_l {R : Type u} [CommRing R] {N : Nat} (u v w : Fin 3 → Vec R N) :
    fieldDot (fun a i => u a i + v a i) w = fieldDot u w + fieldDot v w := by
  unfold fieldDot; rw [← finSum_add]
  exact finSum_congr (fun a => dotVec_add_l (u a) (v a) (w a))

private theorem fieldDot_sub_l {R : Type u} [CommRing R] {N : Nat} (u v w : Fin 3 → Vec R N) :
    fieldDot (fun a i => u a i - v a i) w = fieldDot u w - fieldDot v w := by
  unfold fieldDot; rw [← finSum_sub]
  exact finSum_congr (fun a => dotVec_sub_l (u a) (v a) (w a))

private theorem fieldDot_add_r {R : Type u} [CommRing R] {N : Nat} (u v w : Fin 3 → Vec R N) :
    fieldDot u (fun a i => v a i + w a i) = fieldDot u v + fieldDot u w := by
  rw [fieldDot_comm, fieldDot_add_l, fieldDot_comm v u, fieldDot_comm w u]

private theorem fieldDot_sub_r {R : Type u} [CommRing R] {N : Nat} (u v w : Fin 3 → Vec R N) :
    fieldDot u (fun a i => v a i - w a i) = fieldDot u v - fieldDot u w := by
  rw [fieldDot_comm, fieldDot_sub_l, fieldDot_comm v u, fieldDot_comm w u]

private theorem fieldDot_smul_r {R : Type u} [CommRing R] {N : Nat} (c : R) (u v : Fin 3 → Vec R N) :
    fieldDot u (fun a i => c * v a i) = c * fieldDot u v := by
  unfold fieldDot; rw [← finSum_mul_left]
  exact finSum_congr (fun a => dotVec_smul_r c (u a) (v a))

private theorem fieldDot_smul_l {R : Type u} [CommRing R] {N : Nat} (c : R) (u v : Fin 3 → Vec R N) :
    fieldDot (fun a i => c * u a i) v = c * fieldDot u v := by
  rw [fieldDot_comm, fieldDot_smul_r, fieldDot_comm]

private theorem skew_dotVec_swap {R : Type u} [CommRing R] {N : Nat}
    (D : Mat R N N) (hD : IsSkew D) (u v : Vec R N) :
    dotVec u (matVec D v) = -(dotVec (matVec D u) v) := by
  have h := dotVec_matVec_transpose D u v
  have hT : transpose D = fun i j => -(D i j) := by funext i j; exact hD j i
  rw [h, hT]; unfold dotVec matVec; rw [← finSum_neg]
  apply finSum_congr; intro i
  have hs : finSum N (fun j => -D i j * u j) = -finSum N (fun j => D i j * u j) := by
    rw [← finSum_neg]; exact finSum_congr (fun j => CommRing.neg_mul (D i j) (u j))
  rw [hs, CommRing.neg_mul]

private theorem matVec_comm_of_matMul {R : Type u} [CommRing R] {N : Nat}
    (A B : Mat R N N) (hAB : matMul A B = matMul B A) (v : Vec R N) :
    matVec A (matVec B v) = matVec B (matVec A v) := by
  rw [← matVec_matMul, ← matVec_matMul, hAB]

private theorem divOp_zero {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) : V.divOp (fun _ _ => 0) = fun _ => 0 := by
  funext i
  have h := V.sbp_grad_div (fun _ _ => (0 : R)) (basisVec i)
  rw [finSum_eq_zero_of_fn (fun a => dotVec_zero_l (V.gradOp (basisVec i) a))] at h
  rw [dotVec_comm, dotVec_basisVec] at h
  have h2 := congrArg Neg.neg h.symm
  simpa only [CommRing.neg_neg, CommRing.neg_zero] using h2

private theorem divOp_linear_comb {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dt : R) (B C : Fin 3 → Vec R N)
    (hB : V.divOp B = fun _ => 0) (hC : V.divOp C = fun _ => 0) :
    V.divOp (fun a i => B a i - dt * C a i) = fun _ => 0 := by
  funext i
  have hneg : ∀ p : Vec R N,
      dotVec (V.divOp (fun a j => B a j - dt * C a j)) p = 0 := by
    intro p
    have h1 := V.sbp_grad_div (fun a j => B a j - dt * C a j) p
    have h2 : finSum 3 (fun a => dotVec (fun j => B a j - dt * C a j) (V.gradOp p a)) =
        finSum 3 (fun a => dotVec (B a) (V.gradOp p a)) -
        dt * finSum 3 (fun a => dotVec (C a) (V.gradOp p a)) := by
      rw [← finSum_mul_left, ← finSum_sub]
      exact finSum_congr (fun a => by rw [dotVec_sub_l, dotVec_smul_l])
    rw [h2, V.sbp_grad_div B p, V.sbp_grad_div C p, hB, hC] at h1
    simp only [dotVec_zero_l, CommRing.neg_zero, CommRing.mul_zero, CommRing.sub_self] at h1
    have hzero : -(dotVec (V.divOp (fun a j => B a j - dt * C a j)) p) = 0 := h1.symm
    have h3 := congrArg Neg.neg hzero
    simpa only [CommRing.neg_neg, CommRing.neg_zero] using h3
  have h := hneg (basisVec i)
  rw [dotVec_comm, dotVec_basisVec] at h; exact h

/-- Constructive instantiation of `DiscreteVecCalc` from any 3 commuting skew diffs. -/
def mkDiscreteVecCalc {R : Type u} [OrderedField R] {N : Nat}
    (Dx Dy Dz : Mat R N N)
    (hSx : IsSkew Dx) (hSy : IsSkew Dy) (hSz : IsSkew Dz)
    (hxy : matMul Dx Dy = matMul Dy Dx)
    (hyz : matMul Dy Dz = matMul Dz Dy)
    (hzx : matMul Dz Dx = matMul Dx Dz) : DiscreteVecCalc R N where
  divOp u i := matVec Dx (u ⟨0, by decide⟩) i + matVec Dy (u ⟨1, by decide⟩) i +
    matVec Dz (u ⟨2, by decide⟩) i
  gradOp p a :=
    match a.val with
    | 0 => matVec Dx p
    | 1 => matVec Dy p
    | _ => matVec Dz p
  curlOp f a i :=
    match a.val with
    | 0 => matVec Dy (f ⟨2, by decide⟩) i - matVec Dz (f ⟨1, by decide⟩) i
    | 1 => matVec Dz (f ⟨0, by decide⟩) i - matVec Dx (f ⟨2, by decide⟩) i
    | _ => matVec Dx (f ⟨1, by decide⟩) i - matVec Dy (f ⟨0, by decide⟩) i
  sbp_grad_div u p := by
    rw [finSum_3_012]
    change dotVec (u ⟨0, by decide⟩) (matVec Dx p) + dotVec (u ⟨1, by decide⟩) (matVec Dy p) +
           dotVec (u ⟨2, by decide⟩) (matVec Dz p) =
      -(dotVec (fun i => matVec Dx (u ⟨0, by decide⟩) i + matVec Dy (u ⟨1, by decide⟩) i +
                         matVec Dz (u ⟨2, by decide⟩) i) p)
    rw [skew_dotVec_swap Dx hSx, skew_dotVec_swap Dy hSy, skew_dotVec_swap Dz hSz,
        dotVec_add_l, dotVec_add_l]
    cring
  sbp_curl_sym u v := by
    rw [finSum_3_012, finSum_3_012]
    change dotVec (u ⟨0, by decide⟩) (fun i => matVec Dy (v ⟨2, by decide⟩) i - matVec Dz (v ⟨1, by decide⟩) i) +
           dotVec (u ⟨1, by decide⟩) (fun i => matVec Dz (v ⟨0, by decide⟩) i - matVec Dx (v ⟨2, by decide⟩) i) +
           dotVec (u ⟨2, by decide⟩) (fun i => matVec Dx (v ⟨1, by decide⟩) i - matVec Dy (v ⟨0, by decide⟩) i) =
           dotVec (fun i => matVec Dy (u ⟨2, by decide⟩) i - matVec Dz (u ⟨1, by decide⟩) i) (v ⟨0, by decide⟩) +
           dotVec (fun i => matVec Dz (u ⟨0, by decide⟩) i - matVec Dx (u ⟨2, by decide⟩) i) (v ⟨1, by decide⟩) +
           dotVec (fun i => matVec Dx (u ⟨1, by decide⟩) i - matVec Dy (u ⟨0, by decide⟩) i) (v ⟨2, by decide⟩)
    simp only [dotVec_sub_r, dotVec_sub_l,
               skew_dotVec_swap Dx hSx, skew_dotVec_swap Dy hSy, skew_dotVec_swap Dz hSz]
    cring
  div_curl_zero E := by
    funext i
    change matVec Dx (fun j => matVec Dy (E ⟨2, by decide⟩) j - matVec Dz (E ⟨1, by decide⟩) j) i +
           matVec Dy (fun j => matVec Dz (E ⟨0, by decide⟩) j - matVec Dx (E ⟨2, by decide⟩) j) i +
           matVec Dz (fun j => matVec Dx (E ⟨1, by decide⟩) j - matVec Dy (E ⟨0, by decide⟩) j) i = 0
    simp only [matVec_sub_r]
    rw [congrFun (matVec_comm_of_matMul Dx Dy hxy (E ⟨2, by decide⟩)) i,
        congrFun (matVec_comm_of_matMul Dy Dz hyz (E ⟨0, by decide⟩)) i,
        congrFun (matVec_comm_of_matMul Dz Dx hzx (E ⟨1, by decide⟩)) i]
    cring

/-- Theorem B3d (Exact N-Independent Discrete Curl Norm Bound — R1-B04(1)):
    `‖curl_h f‖² ≤ 4 * dxInv² * ‖f‖²`. -/
theorem curl_h_normSq_le {R : Type u} [OrderedField R] {N : Nat}
    (Dx Dy Dz : Mat R N N) (dxInv : R)
    (hNx : ∀ g, dotVec (matVec Dx g) (matVec Dx g) ≤ (dxInv * dxInv) * dotVec g g)
    (hNy : ∀ g, dotVec (matVec Dy g) (matVec Dy g) ≤ (dxInv * dxInv) * dotVec g g)
    (hNz : ∀ g, dotVec (matVec Dz g) (matVec Dz g) ≤ (dxInv * dxInv) * dotVec g g)
    (f : Fin 3 → Vec R N) :
    let curlF : Fin 3 → Vec R N := fun a i =>
      match a.val with
      | 0 => matVec Dy (f ⟨2, by decide⟩) i - matVec Dz (f ⟨1, by decide⟩) i
      | 1 => matVec Dz (f ⟨0, by decide⟩) i - matVec Dx (f ⟨2, by decide⟩) i
      | _ => matVec Dx (f ⟨1, by decide⟩) i - matVec Dy (f ⟨0, by decide⟩) i
    fieldDot curlF curlF ≤ (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot f f := by
  intro curlF
  have hcomp : ∀ (u v : Vec R N),
      dotVec (fun i => u i - v i) (fun i => u i - v i) ≤
        ((1 : R) + 1) * (dotVec u u + dotVec v v) := by
    intro u v
    calc dotVec (fun i => u i - v i) (fun i => u i - v i)
        ≤ finSum N (fun i => ((1 : R) + 1) * (u i * u i + v i * v i)) :=
          finSum_le_finSum (fun i => sub_sq_le_two_sum_sq (u i) (v i))
      _ = ((1 : R) + 1) * (dotVec u u + dotVec v v) := by
          rw [finSum_mul_left, finSum_add]; rfl
  have h2nn : (0 : R) ≤ (1 : R) + 1 := OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two
  have hc0 := OrderedCommRing.le_trans (hcomp _ _)
    (OrderedCommRing.mul_le_mul_of_nonneg_left
      (OrderedCommRing.add_le_add (hNy (f ⟨2, by decide⟩)) (hNz (f ⟨1, by decide⟩))) h2nn)
  have hc1 := OrderedCommRing.le_trans (hcomp _ _)
    (OrderedCommRing.mul_le_mul_of_nonneg_left
      (OrderedCommRing.add_le_add (hNz (f ⟨0, by decide⟩)) (hNx (f ⟨2, by decide⟩))) h2nn)
  have hc2 := OrderedCommRing.le_trans (hcomp _ _)
    (OrderedCommRing.mul_le_mul_of_nonneg_left
      (OrderedCommRing.add_le_add (hNx (f ⟨1, by decide⟩)) (hNy (f ⟨0, by decide⟩))) h2nn)
  rw [fieldDot_eq_012 curlF curlF, fieldDot_eq_012 f f]
  have hsum := OrderedCommRing.add_le_add (OrderedCommRing.add_le_add hc0 hc1) hc2
  have hrhs :
      ((1 : R) + 1) * ((dxInv * dxInv) * dotVec (f ⟨2, by decide⟩) (f ⟨2, by decide⟩) +
                        (dxInv * dxInv) * dotVec (f ⟨1, by decide⟩) (f ⟨1, by decide⟩)) +
      ((1 : R) + 1) * ((dxInv * dxInv) * dotVec (f ⟨0, by decide⟩) (f ⟨0, by decide⟩) +
                        (dxInv * dxInv) * dotVec (f ⟨2, by decide⟩) (f ⟨2, by decide⟩)) +
      ((1 : R) + 1) * ((dxInv * dxInv) * dotVec (f ⟨1, by decide⟩) (f ⟨1, by decide⟩) +
                        (dxInv * dxInv) * dotVec (f ⟨0, by decide⟩) (f ⟨0, by decide⟩)) =
      (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) *
        (dotVec (f ⟨0, by decide⟩) (f ⟨0, by decide⟩) +
         dotVec (f ⟨1, by decide⟩) (f ⟨1, by decide⟩) +
         dotVec (f ⟨2, by decide⟩) (f ⟨2, by decide⟩)) := by cring
  rw [hrhs] at hsum; exact hsum

private theorem fieldDot_triple_antisymm {R : Type u} [CommRing R] {N : Nat}
    (u w B : Fin 3 → Vec R N) :
    fieldDot u (fieldCross w B) + fieldDot w (fieldCross u B) = 0 := by
  rw [fieldDot_eq_012, fieldDot_eq_012]
  unfold dotVec fieldCross
  simp only [← finSum_add]
  exact finSum_eq_zero_of_fn (fun i => by cring)

private theorem fieldDot_cross_self_right {R : Type u} [CommRing R] {N : Nat}
    (u B : Fin 3 → Vec R N) : fieldDot B (fieldCross u B) = 0 := by
  rw [fieldDot_eq_012]
  unfold dotVec fieldCross
  simp only [← finSum_add]
  exact finSum_eq_zero_of_fn (fun i => by cring)

private theorem fieldDot_cross_self_left {R : Type u} [CommRing R] {N : Nat}
    (u B : Fin 3 → Vec R N) : fieldDot (fieldCross u B) B = 0 := by
  rw [fieldDot_comm]; exact fieldDot_cross_self_right u B

/-- Theorem B3b: Exact discrete Lorentz-induction energy exchange cancellation. -/
theorem lorentz_induction_energy_cancel {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (u B : Fin 3 → Vec R N) :
    fieldDot u (fieldCross (V.curlOp B) B) + fieldDot B (V.curlOp (fieldCross u B)) = 0 := by
  have hsbp : fieldDot B (V.curlOp (fieldCross u B)) = fieldDot (V.curlOp B) (fieldCross u B) :=
    V.sbp_curl_sym B (fieldCross u B)
  rw [hsbp]; exact fieldDot_triple_antisymm u (V.curlOp B) B

/-- Theorem B3c (1-step): Faraday induction step preserves `div_h B = 0`. -/
theorem faraday_preserves_solenoidal {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dt : R) (B E : Fin 3 → Vec R N)
    (hDiv : V.divOp B = fun _ => 0) :
    V.divOp (fun a i => B a i - dt * V.curlOp E a i) = fun _ => 0 :=
  divOp_linear_comb V dt B (V.curlOp E) hDiv (V.div_curl_zero E)

/-- Multi-step Faraday induction sequence `B^{n+1} = B^n - dt * curl_h E^n`. -/
def faradaySeq {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dt : R) (B0 : Fin 3 → Vec R N) (Eseq : Nat → Fin 3 → Vec R N) :
    Nat → Fin 3 → Vec R N
  | 0     => B0
  | n + 1 => fun a i => faradaySeq V dt B0 Eseq n a i - dt * V.curlOp (Eseq n) a i

/-- Theorem B3c (multi-step): Faraday induction preserves `div_h B^k = 0` for all `k`. -/
theorem faraday_multistep_solenoidal {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (dt : R) (B0 : Fin 3 → Vec R N) (Eseq : Nat → Fin 3 → Vec R N)
    (hDiv0 : V.divOp B0 = fun _ => 0) (k : Nat) :
    V.divOp (faradaySeq V dt B0 Eseq k) = fun _ => 0 := by
  induction k with
  | zero => exact hDiv0
  | succ m ih => exact faraday_preserves_solenoidal V dt _ (Eseq m) ih

/-- Theorem B4a: Exact discrete cross-helicity Casimir conservation (rotational/Lamb form). -/
theorem cross_helicity_conservation {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (u B : Fin 3 → Vec R N) (p : Vec R N)
    (hDivB : V.divOp B = fun _ => 0) :
    let rhsU := fun a i =>
      fieldCross u (V.curlOp u) a i + fieldCross (V.curlOp B) B a i - V.gradOp p a i
    let rhsB := V.curlOp (fieldCross u B)
    fieldDot B rhsU + fieldDot u rhsB = 0 := by
  intro rhsU rhsB
  have hu : fieldDot B rhsU =
      fieldDot B (fieldCross u (V.curlOp u)) +
      fieldDot B (fieldCross (V.curlOp B) B) -
      fieldDot B (V.gradOp p) := by
    simp only [rhsU]; rw [fieldDot_sub_r, fieldDot_add_r]
  have hL := fieldDot_cross_self_right (V.curlOp B) B
  have hP : fieldDot B (V.gradOp p) = 0 := by
    have h := V.sbp_grad_div B p
    rw [hDivB, dotVec_zero_l, CommRing.neg_zero] at h; exact h
  have hC : fieldDot u rhsB = fieldDot (V.curlOp u) (fieldCross u B) :=
    V.sbp_curl_sym u (fieldCross u B)
  have htr : fieldDot B (fieldCross u (V.curlOp u)) +
      fieldDot (V.curlOp u) (fieldCross u B) = 0 := by
    rw [fieldDot_eq_012, fieldDot_eq_012]
    unfold dotVec fieldCross; simp only [← finSum_add]
    exact finSum_eq_zero_of_fn (fun i => by cring)
  rw [hu, hL, hP, hC]
  calc fieldDot B (fieldCross u (V.curlOp u)) + 0 - 0 + fieldDot (V.curlOp u) (fieldCross u B)
      = fieldDot B (fieldCross u (V.curlOp u)) + fieldDot (V.curlOp u) (fieldCross u B) := by cring
    _ = 0 := htr

/-- Theorem B4b: Exact discrete magnetic-helicity Casimir conservation (`d⟨A, B⟩/dt = 0`). -/
theorem magnetic_helicity_conservation {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (u A : Fin 3 → Vec R N) (φ : Vec R N) :
    let B := V.curlOp A
    let rhsA := fun a i => fieldCross u B a i - V.gradOp φ a i
    let rhsB := V.curlOp (fieldCross u B)
    fieldDot rhsA B + fieldDot A rhsB = 0 := by
  intro B rhsA rhsB
  have h1 : fieldDot rhsA B = fieldDot (fieldCross u B) B - fieldDot (V.gradOp φ) B :=
    fieldDot_sub_l _ _ _
  have h2 : fieldDot (V.gradOp φ) B = 0 := by
    rw [fieldDot_comm]
    have h := V.sbp_grad_div B φ
    rw [V.div_curl_zero A, dotVec_zero_l, CommRing.neg_zero] at h; exact h
  have h3 : fieldDot A rhsB = fieldDot B (fieldCross u B) := V.sbp_curl_sym A (fieldCross u B)
  rw [h1, h2, h3, fieldDot_cross_self_left, fieldDot_cross_self_right,
      CommRing.sub_self, CommRing.zero_add]

/-- B.5 Adjoint-form SGS dissipation rate `-⟨D u, ν ⊙ D u⟩`. -/
def sgsDissipRate {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N) : R :=
  -(dotVec (matVec D u) (fun i => ν i * matVec D u i))

/-- Theorem B5a: Guaranteed non-positive SGS energy dissipation (`Ė_SGS ≤ 0`). -/
theorem sgs_dissipation_nonpos {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N) (hν : ∀ i, 0 ≤ ν i) :
    sgsDissipRate D ν u ≤ 0 := by
  unfold sgsDissipRate
  apply OrderedCommRing.neg_nonpos_of_nonneg
  apply finSum_nonneg; intro i
  have heq : matVec D u i * (ν i * matVec D u i) = ν i * (matVec D u i * matVec D u i) := by cring
  rw [heq]; exact mul_nonneg_of_nonneg (hν i) (OrderedCommRing.sq_nonneg _)

/-- Theorem B5b: Strict negative SGS dissipation when `ν > 0` and `D u ≠ 0`. -/
theorem sgs_dissipation_strict_neg {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N)
    (hν : ∀ i, 0 < ν i) (hne : matVec D u ≠ fun _ => 0) :
    sgsDissipRate D ν u < 0 := by
  have hterm_nn : ∀ i, 0 ≤ matVec D u i * (ν i * matVec D u i) := fun i => by
    have heq : matVec D u i * (ν i * matVec D u i) = ν i * (matVec D u i * matVec D u i) := by cring
    rw [heq]
    exact mul_nonneg_of_nonneg (OrderedCommRing.le_of_lt (hν i)) (OrderedCommRing.sq_nonneg _)
  have hsum_nn : 0 ≤ dotVec (matVec D u) (fun i => ν i * matVec D u i) :=
    finSum_nonneg hterm_nn
  have hsum_ne : dotVec (matVec D u) (fun i => ν i * matVec D u i) ≠ 0 := by
    intro h0; apply hne; funext i
    have hi := finSum_eq_zero_of_nonneg hterm_nn h0 i
    have heq : matVec D u i * (ν i * matVec D u i) = ν i * (matVec D u i * matVec D u i) := by cring
    rw [heq] at hi
    by_cases hdu : matVec D u i = 0
    · exact hdu
    · exact absurd hi (OrderedCommRing.ne_of_gt
        (mul_pos_of_pos (hν i) (OrderedCommRing.sq_pos_of_ne_zero hdu)))
  have hpos := OrderedCommRing.lt_of_le_of_ne hsum_nn hsum_ne.symm
  unfold sgsDissipRate
  rw [← OrderedCommRing.sub_pos]
  have heq2 : 0 - -dotVec (matVec D u) (fun i => ν i * matVec D u i) =
      dotVec (matVec D u) (fun i => ν i * matVec D u i) := by cring
  rw [heq2]; exact hpos

/-- Theorem B5c: Adjoint-form equivalence `⟨u, -Dᵀ(ν ⊙ D u)⟩ = sgsDissipRate D ν u`. -/
theorem sgs_adjoint_form_eq {R : Type u} [OrderedField R] {N : Nat}
    (D : Mat R N N) (ν : Vec R N) (u : Vec R N) :
    dotVec u (fun i => -(matVec (transpose D) (fun j => ν j * matVec D u j) i)) =
      sgsDissipRate D ν u := by
  rw [dotVec_neg_right, dotVec_comm, ← dotVec_matVec_transpose, dotVec_comm]; rfl

/-! ### B6: Exact `Cl_{3,0}` MHD Contractions, Parity, Spin(3) Equivariance & Damping Map -/

/-- Polar grade-1 embedding in `Cl_{3,0}(R)`. -/
def polarOfVec3 {R : Type u} [CommRing R] (u : Vec3 R) : Cl30 R :=
  ⟨0, u.1, u.2.1, u.2.2, 0, 0, 0, 0⟩

/-- Axial grade-2 embedding in Hamilton dual bivector basis `(B1, B2, B3) = (e32, e13, e21)`. -/
def axialOfVec3 {R : Type u} [CommRing R] (b : Vec3 R) : Cl30 R :=
  ⟨0, 0, 0, 0, b.1, b.2.1, b.2.2, 0⟩

/-- Grade-1 projection `⟨x⟩_1`. -/
def grade1Proj {R : Type u} [CommRing R] (x : Cl30 R) : Cl30 R :=
  ⟨0, x.v1, x.v2, x.v3, 0, 0, 0, 0⟩

/-- Grade-3 projection `⟨x⟩_3`. -/
def grade3Proj {R : Type u} [CommRing R] (x : Cl30 R) : Cl30 R :=
  ⟨0, 0, 0, 0, 0, 0, 0, x.p⟩

/-- Theorem B6a: Exact `Cl_{3,0}` MHD contractions & duality in Hamilton dual basis. -/
theorem mhd_cl30_contractions_exact {R : Type u} [CommRing R] (u b j : Vec3 R) :
    let U := polarOfVec3 u; let B := axialOfVec3 b; let J := polarOfVec3 j
    Cl30.mul Cl30.pseudoscalar B = polarOfVec3 b ∧
    grade1Proj (Cl30.mul B J) = polarOfVec3 (cross3 b j) ∧
    grade1Proj (Cl30.mul J B) = polarOfVec3 (cross3 j b) ∧
    grade1Proj (Cl30.mul B U) = polarOfVec3 (cross3 b u) ∧
    grade1Proj (Cl30.mul U B) = polarOfVec3 (cross3 u b) ∧
    grade3Proj (Cl30.mul U B) = ⟨0, 0, 0, 0, 0, 0, 0, -(dot3 u b)⟩ := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (apply Cl30.ext <;>
      simp only [Cl30.mul, Cl30.pseudoscalar, polarOfVec3, axialOfVec3,
                 grade1Proj, grade3Proj, cross3, dot3] <;> cring)

private theorem cl30_rev_embedEven_mul_self {R : Type u} [CommRing R] (r : Cl30Even R) :
    Cl30.mul (Cl30.rev (Cl30.embedEven r)) (Cl30.embedEven r) =
      ⟨Cl30Even.normSq r, 0, 0, 0, 0, 0, 0, 0⟩ := by
  apply Cl30.ext <;>
    simp only [Cl30.mul, Cl30.rev, Cl30.embedEven, Cl30Even.normSq, Cl30Even.ip,
               Cl30Even.mul, Cl30Even.rev] <;> cring

private theorem cl30_embedEven_mul_rev_self {R : Type u} [CommRing R] (r : Cl30Even R) :
    Cl30.mul (Cl30.embedEven r) (Cl30.rev (Cl30.embedEven r)) =
      ⟨Cl30Even.normSq r, 0, 0, 0, 0, 0, 0, 0⟩ := by
  apply Cl30.ext <;>
    simp only [Cl30.mul, Cl30.rev, Cl30.embedEven, Cl30Even.normSq, Cl30Even.ip,
               Cl30Even.mul, Cl30Even.rev] <;> cring

private theorem cl30_scalar_mul {R : Type u} [CommRing R] (c : R) (x : Cl30 R) :
    Cl30.mul ⟨c, 0, 0, 0, 0, 0, 0, 0⟩ x = Cl30.smul c x := by
  apply Cl30.ext <;> simp only [Cl30.mul, Cl30.smul] <;> cring

private theorem cl30_smul_mul_left {R : Type u} [CommRing R] (c : R) (a b : Cl30 R) :
    Cl30.mul (Cl30.smul c a) b = Cl30.smul c (Cl30.mul a b) := by
  apply Cl30.ext <;> simp only [Cl30.mul, Cl30.smul] <;> cring

private theorem cl30_mul_smul_right {R : Type u} [CommRing R] (c : R) (a b : Cl30 R) :
    Cl30.mul a (Cl30.smul c b) = Cl30.smul c (Cl30.mul a b) := by
  apply Cl30.ext <;> simp only [Cl30.mul, Cl30.smul] <;> cring

private theorem cl30_sandwich_mul {R : Type u} [CommRing R] (r : Cl30Even R) (a b : Cl30 R) :
    Cl30.mul (Cl30.sandwich (Cl30.embedEven r) a) (Cl30.sandwich (Cl30.embedEven r) b) =
      Cl30.smul (Cl30Even.normSq r) (Cl30.sandwich (Cl30.embedEven r) (Cl30.mul a b)) := by
  unfold Cl30.sandwich
  calc Cl30.mul (Cl30.mul (Cl30.mul (Cl30.embedEven r) a) (Cl30.rev (Cl30.embedEven r)))
                (Cl30.mul (Cl30.mul (Cl30.embedEven r) b) (Cl30.rev (Cl30.embedEven r)))
      = Cl30.mul (Cl30.mul (Cl30.embedEven r) a)
          (Cl30.mul (Cl30.mul (Cl30.rev (Cl30.embedEven r)) (Cl30.embedEven r))
                    (Cl30.mul b (Cl30.rev (Cl30.embedEven r)))) := by simp only [cl30_mul_assoc]
    _ = Cl30.mul (Cl30.mul (Cl30.embedEven r) a)
          (Cl30.smul (Cl30Even.normSq r) (Cl30.mul b (Cl30.rev (Cl30.embedEven r)))) := by
          rw [cl30_rev_embedEven_mul_self r, cl30_scalar_mul]
    _ = Cl30.smul (Cl30Even.normSq r)
          (Cl30.mul (Cl30.mul (Cl30.embedEven r) (Cl30.mul a b)) (Cl30.rev (Cl30.embedEven r))) := by
          rw [cl30_mul_smul_right]; simp only [cl30_mul_assoc]

private theorem cl30_grade1Proj_sandwich_even {R : Type u} [CommRing R]
    (r : Cl30Even R) (x : Cl30 R) :
    grade1Proj (Cl30.sandwich (Cl30.embedEven r) x) =
      Cl30.sandwich (Cl30.embedEven r) (grade1Proj x) := by
  have hx1 := (cl30_rotor_preserves_polar r (v := grade1Proj x) ⟨rfl, rfl, rfl, rfl, rfl⟩).1
  apply Cl30.ext
  · exact hx1.1.symm
  · simp only [grade1Proj, Cl30.sandwich, Cl30.mul, Cl30.rev, Cl30.embedEven] <;> cring
  · simp only [grade1Proj, Cl30.sandwich, Cl30.mul, Cl30.rev, Cl30.embedEven] <;> cring
  · simp only [grade1Proj, Cl30.sandwich, Cl30.mul, Cl30.rev, Cl30.embedEven] <;> cring
  · exact hx1.2.1.symm
  · exact hx1.2.2.1.symm
  · exact hx1.2.2.2.1.symm
  · exact hx1.2.2.2.2.symm

/-- Theorem B6b: Exact `Cl_{3,0}` grade-parity transformation & `Spin(3)` equivariance. -/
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
    Cl30.sandwich R8 (grade3Proj (Cl30.mul U B)) = Cl30.smul nr (grade3Proj (Cl30.mul U B)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.neg, polarOfVec3] <;> cring
  · apply Cl30.ext <;> simp only [Cl30.gradeInv, axialOfVec3] <;> cring
  · apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.neg, grade1Proj] <;> cring
  · apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.neg, grade1Proj] <;> cring
  · apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.neg, grade3Proj] <;> cring
  · apply Cl30.ext <;> simp only [Cl30.gradeInv, Cl30.neg, grade3Proj] <;> cring
  · rw [cl30_sandwich_mul, ← cl30_grade1Proj_sandwich_even]
    apply Cl30.ext <;> simp only [grade1Proj, Cl30.smul] <;> cring
  · have hg3 : grade3Proj (Cl30.mul (polarOfVec3 u) (axialOfVec3 b)) =
        Cl30.smul (-(dot3 u b)) Cl30.pseudoscalar := by
      apply Cl30.ext <;> simp only [grade3Proj, Cl30.mul, polarOfVec3, axialOfVec3,
                                     Cl30.smul, Cl30.pseudoscalar, dot3] <;> cring
    rw [hg3]; unfold Cl30.sandwich
    rw [cl30_mul_smul_right, cl30_smul_mul_left, ← cl30_pseudoscalar_central,
        cl30_mul_assoc, cl30_embedEven_mul_rev_self]
    apply Cl30.ext <;> simp only [Cl30.mul, Cl30.smul, Cl30.pseudoscalar] <;> cring

/-- Theorem B6c: Exact damping convention equivalence (`α̃ = α_lean = 2α_avx = 4α_cl`). -/
theorem mhd_damping_convention_equiv {R : Type u} [CommRing R] (γ αCl : R) (H m : Vec3 R) :
    let twoR : R := (1 : R) + 1
    let fourR : R := twoR * twoR
    llgOmega γ (fourR * αCl) H m = llgOmega γ (twoR * (twoR * αCl)) H m ∧
    ofVec3 (llgOmega γ (fourR * αCl) H m) =
      Cl30Even.add (Cl30Even.smul γ (ofVec3 H))
                   (Cl30Even.smul (twoR * αCl) (Cl30Even.comm (ofVec3 m) (ofVec3 H))) := by
  intro twoR fourR
  refine ⟨?_, ?_⟩
  · simp only [llgOmega, fourR, twoR]
    have h4 : ((1 : R) + 1) * ((1 : R) + 1) * αCl = ((1 : R) + 1) * (((1 : R) + 1) * αCl) := by cring
    rw [h4]
  · apply Cl30Even.ext <;>
      simp only [ofVec3, llgOmega, Cl30Even.add, Cl30Even.smul, Cl30Even.comm,
                 Cl30Even.sub, Cl30Even.mul, cross3, fourR, twoR] <;> cring

/-! ### B7: Rank-2 Rational Cayley, Skew-RRK2, Curl-Curl PSD & Local Reservoir Laws -/

/-- Exact zero-sqrt Rank-2 Rational Cayley Rotation for orthogonal pair `x ⊥ y` in `Vec R M`. -/
def rank2CayleyStep {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) : Vec R M :=
  let c := τ * OrderedField.inv ((1 : R) + 1)
  let a := dotVec x x; let b := dotVec y y
  let p := dotVec x z; let q := dotVec y z
  let dInv := OrderedField.inv (1 + (c * c) * (a * b))
  let cx := (((1 : R) + 1) * c * dInv) * (q - c * b * p)
  let cy := -((((1 : R) + 1) * c * dInv) * (p + c * a * q))
  fun i => z i + cx * x i + cy * y i

/-- Theorem B7: Rank-2 Cayley denominator positivity for all `τ, x, y`. -/
theorem rank2Cayley_denom_pos {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y : Vec R M) :
    let c := τ * OrderedField.inv ((1 : R) + 1)
    0 < 1 + (c * c) * (dotVec x x * dotVec y y) :=
  OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
    (mul_nonneg_of_nonneg (OrderedCommRing.sq_nonneg _)
      (mul_nonneg_of_nonneg (dotVec_self_nonneg x) (dotVec_self_nonneg y)))

private theorem rank2Cayley_coeffs_midpoint {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    let c := τ * OrderedField.inv ((1 : R) + 1)
    let a := dotVec x x; let b := dotVec y y
    let p := dotVec x z; let q := dotVec y z
    let dInv := OrderedField.inv (1 + (c * c) * (a * b))
    let cx := (((1 : R) + 1) * c * dInv) * (q - c * b * p)
    let cy := -((((1 : R) + 1) * c * dInv) * (p + c * a * q))
    let z' : Vec R M := fun i => z i + cx * x i + cy * y i
    let half := OrderedField.inv ((1 : R) + 1)
    let avg : Vec R M := fun i => (z i + z' i) * half
    cx = τ * dotVec y avg ∧ cy = -(τ * dotVec x avg) := by
  intro c a b p q dInv cx cy z' half avg
  have hd : dInv * (1 + (c * c) * (a * b)) = 1 :=
    OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt (rank2Cayley_denom_pos τ x y))
  have h2c : ((1 : R) + 1) * c = τ := by
    calc ((1 : R) + 1) * (τ * half) = τ * (((1 : R) + 1) * half) := by cring
      _ = τ := by rw [mul_two_inv_cancel, CommRing.mul_one]
  have hyx : dotVec y x = 0 := by rw [dotVec_comm, hOrth]
  have hp' : dotVec x z' = p + cx * a := by
    change dotVec x (fun i => z i + cx * x i + cy * y i) = p + cx * a
    rw [dotVec_add_r, dotVec_add_r, dotVec_smul_r, dotVec_smul_r, hOrth]; cring
  have hq' : dotVec y z' = q + cy * b := by
    change dotVec y (fun i => z i + cx * x i + cy * y i) = q + cy * b
    rw [dotVec_add_r, dotVec_add_r, dotVec_smul_r, dotVec_smul_r, hyx]; cring
  have hp_avg : dotVec x avg = (p + (p + cx * a)) * half := by
    have hfn : avg = fun i => half * (z i + z' i) := by funext i; exact CommRing.mul_comm _ _
    rw [hfn, dotVec_smul_r, dotVec_add_r, hp', CommRing.mul_comm]
  have hq_avg : dotVec y avg = (q + (q + cy * b)) * half := by
    have hfn : avg = fun i => half * (z i + z' i) := by funext i; exact CommRing.mul_comm _ _
    rw [hfn, dotVec_smul_r, dotVec_add_r, hq', CommRing.mul_comm]
  have hq_step : q + (q + cy * b) = ((1 : R) + 1) * dInv * (q - c * b * p) := by
    have h1 : (q + (q + cy * b)) =
        ((1 : R) + 1) * q * (dInv * (1 + (c * c) * (a * b))) + cy * b := by
      rw [hd]; exact by cring
    have h2 : ((1 : R) + 1) * q * (dInv * (1 + (c * c) * (a * b))) +
        (-((((1 : R) + 1) * c * dInv) * (p + c * a * q))) * b =
        ((1 : R) + 1) * dInv * (q - c * b * p) := by cring
    rw [h1]; exact h2
  have hp_step : p + (p + cx * a) = ((1 : R) + 1) * dInv * (p + c * a * q) := by
    have h1 : (p + (p + cx * a)) =
        ((1 : R) + 1) * p * (dInv * (1 + (c * c) * (a * b))) + cx * a := by
      rw [hd]; exact by cring
    have h2 : ((1 : R) + 1) * p * (dInv * (1 + (c * c) * (a * b))) +
        ((((1 : R) + 1) * c * dInv) * (q - c * b * p)) * a =
        ((1 : R) + 1) * dInv * (p + c * a * q) := by cring
    rw [h1]; exact h2
  have hmid : ∀ (two h di s : R), (two * (τ * h) * di) * s = τ * (two * di * s * h) :=
    fun _ _ _ _ => by cring
  constructor
  · rw [hq_avg, hq_step]
    exact hmid ((1 : R) + 1) half dInv (q - c * b * p)
  · rw [hp_avg, hp_step]
    exact congrArg Neg.neg (hmid ((1 : R) + 1) half dInv (p + c * a * q))

/-- Theorem B7: Rank-2 Cayley exact implicit-midpoint form. -/
theorem rank2Cayley_implicit_midpoint {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    let z' := rank2CayleyStep τ x y z
    let half := OrderedField.inv ((1 : R) + 1)
    let avg : Vec R M := fun i => (z i + z' i) * half
    ∀ i, z' i - z i = τ * (dotVec y avg * x i - dotVec x avg * y i) := by
  intro z' half avg i
  obtain ⟨hcx, hcy⟩ := rank2Cayley_coeffs_midpoint τ x y z hOrth
  have hsub : ∀ (zi cx cy xi yi : R), (zi + cx * xi + cy * yi) - zi = cx * xi + cy * yi :=
    fun zi cx cy xi yi => by cring
  change (z i + _ * x i + _ * y i) - z i = _
  rw [hsub]
  have hpoly : ∀ (t px py xi yi : R), (t * py) * xi + (-(t * px)) * yi = t * (py * xi - px * yi) :=
    fun _ _ _ _ _ => by cring
  have hpair : ∀ (a b a' b' : R), a = a' → b = b' → a * x i + b * y i = a' * x i + b' * y i :=
    fun _ _ _ _ ha hb => by rw [ha, hb]
  exact Eq.trans (hpair _ _ (τ * dotVec y avg) (-(τ * dotVec x avg)) hcx hcy)
    (hpoly τ (dotVec x avg) (dotVec y avg) (x i) (y i))

/-- Theorem B7: Rank-2 Cayley exact norm preservation for all `τ, x ⊥ y, z`. -/
theorem rank2Cayley_norm_preserving {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    dotVec (rank2CayleyStep τ x y z) (rank2CayleyStep τ x y z) = dotVec z z := by
  let z' := rank2CayleyStep τ x y z
  let half := OrderedField.inv ((1 : R) + 1)
  let avg : Vec R M := fun i => (z i + z' i) * half
  have hdiff_eq : (fun i => z' i - z i) =
      fun i => τ * (dotVec y avg * x i - dotVec x avg * y i) :=
    funext (rank2Cayley_implicit_midpoint τ x y z hOrth)
  have havg_orth : dotVec avg (fun i => z' i - z i) = 0 := by
    rw [hdiff_eq, dotVec_smul_r, dotVec_sub_r, dotVec_smul_r, dotVec_smul_r,
        dotVec_comm avg x, dotVec_comm avg y]; cring
  have hsum_orth : dotVec (fun i => z i + z' i) (fun i => z' i - z i) = 0 := by
    have hsm : (fun i => z i + z' i) = fun i => ((1 : R) + 1) * avg i := by
      funext i; simp only [avg]
      calc z i + z' i = (z i + z' i) * (half * ((1 : R) + 1)) := by
              rw [two_inv_mul_cancel, CommRing.mul_one]
        _ = ((1 : R) + 1) * ((z i + z' i) * half) := by cring
    rw [hsm, dotVec_smul_l, havg_orth, CommRing.mul_zero]
  have hpol : dotVec (fun i => z i + z' i) (fun i => z' i - z i) =
      dotVec z' z' - dotVec z z := by
    rw [dotVec_add_l, dotVec_sub_r, dotVec_sub_r, dotVec_comm z z']; cring
  rw [hpol] at hsum_orth
  exact CommRing.sub_eq_zero.mp hsum_orth

/-- Theorem B7: Rank-2 Cayley exact time reversibility. -/
theorem rank2Cayley_reversible {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z : Vec R M) (hOrth : dotVec x y = 0) :
    rank2CayleyStep (-τ) x y (rank2CayleyStep τ x y z) = z := by
  let c := τ * OrderedField.inv ((1 : R) + 1)
  let a := dotVec x x; let b := dotVec y y
  let p := dotVec x z; let q := dotVec y z
  let d := 1 + (c * c) * (a * b)
  let dInv := OrderedField.inv d
  have hd : dInv * d = 1 :=
    OrderedField.inv_mul_cancel (OrderedCommRing.ne_of_gt (rank2Cayley_denom_pos τ x y))
  let cx := (((1 : R) + 1) * c * dInv) * (q - c * b * p)
  let cy := -((((1 : R) + 1) * c * dInv) * (p + c * a * q))
  have hyx : dotVec y x = 0 := by rw [dotVec_comm, hOrth]
  have hz1x : dotVec x (rank2CayleyStep τ x y z) = p + cx * a := by
    change dotVec x (fun i => z i + cx * x i + cy * y i) = p + cx * a
    rw [dotVec_add_r, dotVec_add_r, dotVec_smul_r, dotVec_smul_r, hOrth]; cring
  have hz1y : dotVec y (rank2CayleyStep τ x y z) = q + cy * b := by
    change dotVec y (fun i => z i + cx * x i + cy * y i) = q + cy * b
    rw [dotVec_add_r, dotVec_add_r, dotVec_smul_r, dotVec_smul_r, hyx]; cring
  have hneg_c : (-τ) * OrderedField.inv ((1 : R) + 1) = -c := CommRing.neg_mul _ _
  have hneg_d : 1 + ((-c) * (-c)) * (a * b) = d := by simp only [d]; cring
  have hcx_cancel : (((1 : R) + 1) * (-c) * dInv) * ((q + cy * b) - (-c) * b * (p + cx * a)) = -cx := by
    have h1 : (q + cy * b) - (-c) * b * (p + cx * a) =
        (dInv * d) * (q + c * b * p) + cy * b + c * a * b * cx := by rw [hd]; cring
    rw [h1]
    have h2 : (((1 : R) + 1) * (-c) * dInv) * ((dInv * d) * (q + c * b * p) + cy * b + c * a * b * cx) =
        -((((1 : R) + 1) * c * dInv) * ((dInv * d) * (q - c * b * p))) := by
      simp only [cx, cy, d]; cring
    rw [h2, hd]
    rw [CommRing.one_mul]
  have hcy_cancel : -((((1 : R) + 1) * (-c) * dInv) * ((p + cx * a) + (-c) * a * (q + cy * b))) = -cy := by
    have h1 : (p + cx * a) + (-c) * a * (q + cy * b) =
        (dInv * d) * (p - c * a * q) + cx * a - c * a * b * cy := by rw [hd]; cring
    rw [h1]
    have h2 : -((((1 : R) + 1) * (-c) * dInv) * ((dInv * d) * (p - c * a * q) + cx * a - c * a * b * cy)) =
        (((1 : R) + 1) * c * dInv) * ((dInv * d) * (p + c * a * q)) := by
      simp only [cx, cy, d]; cring
    rw [h2, hd, CommRing.one_mul]
    exact (CommRing.neg_neg _).symm
  funext i
  let z1 := rank2CayleyStep τ x y z
  have hz1i : z1 i = z i + cx * x i + cy * y i := rfl
  change (z1 i +
      ((((1 : R) + 1) * ((-τ) * OrderedField.inv ((1 : R) + 1)) *
        OrderedField.inv (1 + ((-τ) * OrderedField.inv ((1 : R) + 1)) * ((-τ) * OrderedField.inv ((1 : R) + 1)) * (a * b))) *
        (dotVec y z1 - ((-τ) * OrderedField.inv ((1 : R) + 1)) * b * dotVec x z1)) * x i +
      (-((((1 : R) + 1) * ((-τ) * OrderedField.inv ((1 : R) + 1)) *
        OrderedField.inv (1 + ((-τ) * OrderedField.inv ((1 : R) + 1)) * ((-τ) * OrderedField.inv ((1 : R) + 1)) * (a * b))) *
        (dotVec x z1 + ((-τ) * OrderedField.inv ((1 : R) + 1)) * a * dotVec y z1))) * y i) = z i
  rw [hneg_c, hneg_d]
  have hx1 : dotVec x z1 = p + cx * a := hz1x
  have hy1 : dotVec y z1 = q + cy * b := hz1y
  rw [hx1, hy1]
  have hcx_c : (((1 : R) + 1) * (-c) * OrderedField.inv d) * ((q + cy * b) - (-c) * b * (p + cx * a)) = -cx := hcx_cancel
  have hcy_c : -((((1 : R) + 1) * (-c) * OrderedField.inv d) * ((p + cx * a) + (-c) * a * (q + cy * b))) = -cy := hcy_cancel
  rw [hcx_c, hcy_c, hz1i]
  have hcancel' : ∀ (zi u v : R), zi + u + v + -u + -v = zi := fun _ _ _ => by cring
  rw [CommRing.neg_mul cx, CommRing.neg_mul cy]
  exact hcancel' (z i) (cx * x i) (cy * y i)

/-- Factored PSD operator `D z = ∑_j λ_j (C_j · z) C_j`. -/
def factoredPSDApply {R : Type u} [OrderedField R] {M K : Nat}
    (C : Fin K → Vec R M) (lam : Fin K → R) (z : Vec R M) : Vec R M :=
  fun i => finSum K (fun j => lam j * dotVec (C j) z * C j i)

/-- Purely rational Cauchy-Schwarz bound `Λ_bound = ∑_j λ_j ‖C_j‖²`. -/
def factoredPSDBound {R : Type u} [OrderedField R] {M K : Nat}
    (C : Fin K → Vec R M) (lam : Fin K → R) : R :=
  finSum K (fun j => lam j * dotVec (C j) (C j))

private theorem dotVec_sq_le {R : Type u} [OrderedCommRing R] {M : Nat}
    (u v : Vec R M) : dotVec u v * dotVec u v ≤ dotVec u u * dotVec v v := by
  by_cases hu : dotVec u u = 0
  · have hu0 : u = fun _ => 0 := by
      funext i
      exact OrderedCommRing.sq_eq_zero_iff.mp
        (finSum_eq_zero_of_nonneg (fun j => OrderedCommRing.sq_nonneg (u j)) hu i)
    simp only [hu0, dotVec_zero_l, CommRing.zero_mul]; exact OrderedCommRing.le_refl (0 : R)
  · have hpos := OrderedCommRing.lt_of_le_of_ne (dotVec_self_nonneg u) (Ne.symm hu)
    have hmul : 0 ≤ dotVec u u * (dotVec u u * dotVec v v - dotVec u v * dotVec u v) := by
      have hquad := dotVec_self_nonneg (fun i => dotVec u u * v i - dotVec u v * u i)
      have hexp : dotVec (fun i => dotVec u u * v i - dotVec u v * u i)
          (fun i => dotVec u u * v i - dotVec u v * u i) =
          dotVec u u * (dotVec u u * dotVec v v - dotVec u v * dotVec u v) := by
        simp only [dotVec_sub_l, dotVec_sub_r, dotVec_smul_l, dotVec_smul_r, dotVec_comm v u]
        have hcs : ∀ (A B C : R),
            A * (A * C - B * B) - B * (A * B - B * A) = A * (A * C - B * B) :=
          fun _ _ _ => by cring
        exact hcs (dotVec u u) (dotVec u v) (dotVec v v)
      rw [← hexp]; exact hquad
    rw [← OrderedCommRing.sub_nonneg]
    cases OrderedCommRing.le_total 0 (dotVec u u * dotVec v v - dotVec u v * dotVec u v) with
    | inl h => exact h
    | inr h =>
      by_cases he : dotVec u u * dotVec v v - dotVec u v * dotVec u v = 0
      · rw [he]; exact OrderedCommRing.le_refl 0
      · exfalso
        have hlt := OrderedCommRing.lt_of_le_of_ne h he
        have hneg := mul_pos_of_pos hpos (OrderedCommRing.sub_pos.mpr hlt)
        have hbad : dotVec u u * (dotVec u u * dotVec v v - dotVec u v * dotVec u v) < 0 := by
          rw [← OrderedCommRing.sub_pos]
          have hrev : 0 - dotVec u u * (dotVec u u * dotVec v v - dotVec u v * dotVec u v) =
              dotVec u u * (0 - (dotVec u u * dotVec v v - dotVec u v * dotVec u v)) := by cring
          rw [hrev]; exact hneg
        exact OrderedCommRing.not_le_of_lt hbad hmul

/-- Theorem B7: Factored PSD Cauchy-Schwarz operator bound. -/
theorem factoredPSD_cauchy_schwarz {R : Type u} [OrderedField R] {M K : Nat}
    (C : Fin K → Vec R M) (lam : Fin K → R) (hlam : ∀ j, 0 ≤ lam j) (z : Vec R M) :
    let Dz := factoredPSDApply C lam z
    0 ≤ dotVec z Dz ∧
    dotVec Dz Dz ≤ factoredPSDBound C lam * dotVec z Dz := by
  intro Dz
  have hzDz : dotVec z Dz = finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)) := by
    unfold dotVec Dz factoredPSDApply
    rw [finSum_congr (fun i => (finSum_mul_left K (z i) _).symm), finSum_comm]
    apply finSum_congr; intro j
    rw [finSum_congr (fun i => show z i * (lam j * dotVec (C j) z * C j i) =
          (lam j * dotVec (C j) z) * (C j i * z i) by cring), finSum_mul_left]; cring
  refine ⟨by rw [hzDz]; exact finSum_nonneg (fun j =>
      mul_nonneg_of_nonneg (hlam j) (OrderedCommRing.sq_nonneg _)), ?_⟩
  have hpair : ∀ (a b : Fin K),
      (lam a * lam b) * (dotVec (C a) z * dotVec (C b) z * dotVec (C a) (C b)) ≤
      OrderedField.inv ((1 : R) + 1) * (lam a * lam b) *
        (dotVec (C a) (C a) * (dotVec (C b) z * dotVec (C b) z) +
         dotVec (C b) (C b) * (dotVec (C a) z * dotVec (C a) z)) := by
    intro a b
    let pa := dotVec (C a) z; let pb := dotVec (C b) z
    let na := dotVec (C a) (C a); let nb := dotVec (C b) (C b)
    have h2le : ((1 : R) + 1) * (pa * pb * dotVec (C a) (C b)) ≤ na * (pb * pb) + nb * (pa * pa) := by
      have hsq_ge : 0 ≤ (na * (pb * pb) + nb * (pa * pa)) * (na * (pb * pb) + nb * (pa * pa)) -
          (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) *
          (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) := by
        have hdiff := OrderedCommRing.sub_nonneg.mpr (dotVec_sq_le (C a) (C b))
        have hid :
            (na * (pb * pb) + nb * (pa * pa)) * (na * (pb * pb) + nb * (pa * pa)) -
            (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) *
            (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) =
            (na * (pb * pb) - nb * (pa * pa)) * (na * (pb * pb) - nb * (pa * pa)) +
            (((1 : R) + 1) * (pa * pb)) * (((1 : R) + 1) * (pa * pb)) *
              (na * nb - dotVec (C a) (C b) * dotVec (C a) (C b)) := by cring
        rw [hid]
        exact OrderedCommRing.add_nonneg (OrderedCommRing.sq_nonneg _)
          (mul_nonneg_of_nonneg (OrderedCommRing.sq_nonneg _) hdiff)
      have hrhs_nn : 0 ≤ na * (pb * pb) + nb * (pa * pa) :=
        OrderedCommRing.add_nonneg
          (mul_nonneg_of_nonneg (dotVec_self_nonneg _) (OrderedCommRing.sq_nonneg _))
          (mul_nonneg_of_nonneg (dotVec_self_nonneg _) (OrderedCommRing.sq_nonneg _))
      cases OrderedCommRing.le_total (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b)))
          (na * (pb * pb) + nb * (pa * pa)) with
      | inl h => exact h
      | inr h =>
        by_cases he : ((1 : R) + 1) * (pa * pb * dotVec (C a) (C b)) =
            na * (pb * pb) + nb * (pa * pa)
        · rw [he]; exact OrderedCommRing.le_refl _
        · exfalso
          have hlt := OrderedCommRing.lt_of_le_of_ne h (Ne.symm he)
          have hpp := mul_pos_of_pos (OrderedCommRing.sub_pos.mpr hlt)
            (OrderedCommRing.add_pos_of_pos_of_nonneg
              (OrderedCommRing.lt_of_le_of_lt hrhs_nn hlt) hrhs_nn)
          have hbad : (na * (pb * pb) + nb * (pa * pa)) * (na * (pb * pb) + nb * (pa * pa)) -
              (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) *
              (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) < 0 := by
            rw [← OrderedCommRing.sub_pos]
            have hrev : 0 - ((na * (pb * pb) + nb * (pa * pa)) * (na * (pb * pb) + nb * (pa * pa)) -
                (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) *
                (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b)))) =
              (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b)) -
                (na * (pb * pb) + nb * (pa * pa))) *
              (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b)) +
                (na * (pb * pb) + nb * (pa * pa))) := by cring
            rw [hrev]; exact hpp
          exact OrderedCommRing.not_le_of_lt hbad hsq_ge
    have hsc := OrderedCommRing.mul_le_mul_of_nonneg_left h2le
      (mul_nonneg_of_nonneg inv_two_nonneg (mul_nonneg_of_nonneg (hlam a) (hlam b)))
    have hl : OrderedField.inv ((1 : R) + 1) * (lam a * lam b) *
        (((1 : R) + 1) * (pa * pb * dotVec (C a) (C b))) =
        (lam a * lam b) * (pa * pb * dotVec (C a) (C b)) := by
      calc _ = (OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1)) *
               ((lam a * lam b) * (pa * pb * dotVec (C a) (C b))) := by cring
        _ = (lam a * lam b) * (pa * pb * dotVec (C a) (C b)) := by
              rw [two_inv_mul_cancel, CommRing.one_mul]
    rw [hl] at hsc; exact hsc
  have hL : dotVec Dz Dz = finSum K (fun a => finSum K (fun b =>
      (lam a * lam b) * (dotVec (C a) z * dotVec (C b) z * dotVec (C a) (C b)))) := by
    unfold dotVec Dz factoredPSDApply
    rw [finSum_congr (fun i => (finSum_mul_right K _ _).symm)]
    rw [finSum_comm M K]
    apply finSum_congr; intro a
    rw [finSum_congr (fun i => (finSum_mul_left K _ _).symm)]
    rw [finSum_comm M K]
    apply finSum_congr; intro b
    rw [finSum_congr (fun i => show (lam a * dotVec (C a) z * C a i) *
          (lam b * dotVec (C b) z * C b i) =
          ((lam a * lam b) * (dotVec (C a) z * dotVec (C b) z)) * (C a i * C b i) by cring),
        finSum_mul_left]
    exact (by intros; cring : ∀ (l1 l2 p1 p2 d : R),
        l1 * l2 * (p1 * p2) * d = l1 * l2 * (p1 * p2 * d))
      (lam a) (lam b) (dotVec (C a) z) (dotVec (C b) z) (dotVec (C a) (C b))
  have hR : finSum K (fun a => finSum K (fun b =>
      OrderedField.inv ((1 : R) + 1) * (lam a * lam b) *
        (dotVec (C a) (C a) * (dotVec (C b) z * dotVec (C b) z) +
         dotVec (C b) (C b) * (dotVec (C a) z * dotVec (C a) z)))) =
      factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)) := by
    have h1 : finSum K (fun a => finSum K (fun b =>
          (lam a * dotVec (C a) (C a)) * (lam b * (dotVec (C b) z * dotVec (C b) z)))) =
        factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)) := by
      unfold factoredPSDBound; rw [← finSum_mul_right]
      exact finSum_congr (fun a => finSum_mul_left K _ _)
    have h2 : finSum K (fun a => finSum K (fun b =>
          (lam b * dotVec (C b) (C b)) * (lam a * (dotVec (C a) z * dotVec (C a) z)))) =
        factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)) := by
      rw [finSum_comm]; exact h1
    rw [finSum_congr (fun a => by
          have : finSum K (fun b => OrderedField.inv ((1 : R) + 1) * (lam a * lam b) *
              (dotVec (C a) (C a) * (dotVec (C b) z * dotVec (C b) z) +
               dotVec (C b) (C b) * (dotVec (C a) z * dotVec (C a) z))) =
            OrderedField.inv ((1 : R) + 1) *
              (finSum K (fun b => (lam a * dotVec (C a) (C a)) * (lam b * (dotVec (C b) z * dotVec (C b) z))) +
               finSum K (fun b => (lam b * dotVec (C b) (C b)) * (lam a * (dotVec (C a) z * dotVec (C a) z)))) := by
            rw [← finSum_add, ← finSum_mul_left]
            exact finSum_congr (fun b => by cring)
          exact this)]
    rw [finSum_mul_left, finSum_add, h1, h2]
    calc OrderedField.inv ((1 : R) + 1) *
          (factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)) +
           factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)))
        = (OrderedField.inv ((1 : R) + 1) * ((1 : R) + 1)) *
          (factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z))) := by cring
      _ = factoredPSDBound C lam * finSum K (fun j => lam j * (dotVec (C j) z * dotVec (C j) z)) := by
            rw [two_inv_mul_cancel, CommRing.one_mul]
  rw [hL, hzDz, ← hR]
  exact finSum_le_finSum (fun a => finSum_le_finSum (fun b => hpair a b))

/-- (S2a) Full-dimensional block-skew operator `[[0, 0, Bu], [0, 0, Bb], [-Buᵀ, -Bbᵀ, 0]]`. -/
def blockSkewMhd {R : Type u} [CommRing R] {N : Nat}
    (Bu Bb : Mat R (3 * N) N) : Mat R (7 * N) (7 * N) :=
  fun i j =>
    if hi1 : i.val < 3 * N then
      if hj3 : 6 * N ≤ j.val then Bu ⟨i.val, hi1⟩ ⟨j.val - 6 * N, by omega⟩ else 0
    else if hi2 : i.val < 6 * N then
      if hj3 : 6 * N ≤ j.val then Bb ⟨i.val - 3 * N, by omega⟩ ⟨j.val - 6 * N, by omega⟩ else 0
    else
      if hj1 : j.val < 3 * N then -(Bu ⟨j.val, hj1⟩ ⟨i.val - 6 * N, by omega⟩)
      else if hj2 : j.val < 6 * N then -(Bb ⟨j.val - 3 * N, by omega⟩ ⟨i.val - 6 * N, by omega⟩)
      else 0

/-- Theorem B7: `blockSkewMhd` is identically skew-symmetric. -/
theorem blockSkewMhd_isSkew {R : Type u} [CommRing R] {N : Nat}
    (Bu Bb : Mat R (3 * N) N) : IsSkew (blockSkewMhd Bu Bb) := by
  intro i j; unfold blockSkewMhd
  by_cases hi1 : i.val < 3 * N <;>
  by_cases hi2 : i.val < 6 * N <;>
  by_cases hj1 : j.val < 3 * N <;>
  by_cases hj2 : j.val < 6 * N <;>
  by_cases hi3 : 6 * N ≤ i.val <;>
  by_cases hj3 : 6 * N ≤ j.val <;>
    (try omega) <;>
    simp only [hi1, hi2, hj1, hj2, hi3, hj3, ↓reduceDIte] <;> cring

/-- (S2a) 2-matvec Skew Relaxation-RK2 update (`γ_rev = 0` when `‖v1‖² = 0`). -/
noncomputable def skewRelaxRK2 {R : Type u} [OrderedField R] {M : Nat}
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

/-- Theorem B7: `skewRelaxRK2` relaxation parameter lies in `(0, 1]`. -/
theorem skewRelaxRK2_gamma_bounds {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (A : Mat R M M) (Z : Vec R M) (hn1 : dotVec (matVec A Z) (matVec A Z) ≠ 0) :
    let v1 := matVec A Z; let v2 := matVec A v1
    let quarter := OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1))
    let γRev := OrderedField.div (dotVec v1 v1) (dotVec v1 v1 + quarter * (τ * τ) * dotVec v2 v2)
    0 < γRev ∧ γRev ≤ 1 := by
  intro v1 v2 quarter γRev
  have hn1_pos := OrderedCommRing.lt_of_le_of_ne (dotVec_self_nonneg v1) (Ne.symm hn1)
  have h2pos := OrderedCommRing.zero_lt_two (R := R)
  have hq_nn := OrderedCommRing.le_of_lt (OrderedField.inv_pos (mul_pos_of_pos h2pos h2pos))
  have htail_nn := mul_nonneg_of_nonneg (mul_nonneg_of_nonneg hq_nn (OrderedCommRing.sq_nonneg τ))
    (dotVec_self_nonneg v2)
  have hden_pos := OrderedCommRing.add_pos_of_pos_of_nonneg hn1_pos htail_nn
  refine ⟨mul_pos_of_pos hn1_pos (OrderedField.inv_pos hden_pos), ?_⟩
  rw [OrderedField.div_le_iff hden_pos, CommRing.one_mul]
  have h := OrderedCommRing.add_le_add_right htail_nn (dotVec v1 v1)
  rw [CommRing.zero_add, CommRing.add_comm] at h; exact h

/-- Theorem B7: `skewRelaxRK2` preserves `‖Z‖²` identically for any skew `A` and any `τ`. -/
theorem skewRelaxRK2_norm_preserving {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (A : Mat R M M) (hSkew : IsSkew A) (Z : Vec R M) :
    dotVec (skewRelaxRK2 τ A Z) (skewRelaxRK2 τ A Z) = dotVec Z Z := by
  unfold skewRelaxRK2; dsimp only
  let v1 := matVec A Z; let n1 := dotVec v1 v1
  let v2 := matVec A v1; let n2 := dotVec v2 v2
  let quarter := OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1))
  let half := OrderedField.inv ((1 : R) + 1)
  let denom := n1 + quarter * (τ * τ) * n2
  let γRev := if n1 = 0 then (0 : R) else OrderedField.div n1 denom
  let w : Vec R M := fun i => τ * v1 i + half * (τ * τ) * v2 i
  have hZv1 : dotVec Z v1 = 0 := skew_quad_zero hSkew Z
  have hv1v2 : dotVec v1 v2 = 0 := skew_quad_zero hSkew v1
  have hZv2 : dotVec Z v2 = -n1 := skew_dotVec_swap A hSkew Z v1
  have hhalf_sq : half * half = quarter :=
    (OrderedField.inv_mul_mul_inv ((1 : R) + 1) ((1 : R) + 1) two_ne_zero_ord two_ne_zero_ord).symm
  have hZw : dotVec Z w = -(half * (τ * τ) * n1) := by
    change dotVec Z (fun i => τ * v1 i + half * (τ * τ) * v2 i) = _
    rw [dotVec_add_r, dotVec_smul_r, dotVec_smul_r, hZv1, hZv2]; cring
  have hww : dotVec w w = (τ * τ) * denom := by
    change dotVec (fun i => τ * v1 i + half * (τ * τ) * v2 i)
                  (fun i => τ * v1 i + half * (τ * τ) * v2 i) = _
    simp only [dotVec_add_l, dotVec_add_r, dotVec_smul_l, dotVec_smul_r, dotVec_comm v2 v1, hv1v2]
    have hww_alg : ∀ (t h q a b : R), h * h = q →
        t * (t * a + h * (t * t) * 0) + h * (t * t) * (t * 0 + h * (t * t) * b) =
        t * t * (a + q * (t * t) * b) := fun _ _ _ _ _ hq => by rw [← hq]; cring
    exact hww_alg τ half quarter n1 n2 hhalf_sq
  have hexp : dotVec (fun i => Z i + γRev * w i) (fun i => Z i + γRev * w i) =
      dotVec Z Z + γRev * (τ * τ) * (γRev * denom - n1) := by
    rw [dotVec_add_l, dotVec_add_r, dotVec_add_r,
        dotVec_smul_l, dotVec_smul_r, dotVec_smul_l, dotVec_smul_r, dotVec_comm w Z, hZw, hww]
    calc dotVec Z Z + γRev * -(half * (τ * τ) * n1) +
           (γRev * -(half * (τ * τ) * n1) + γRev * (γRev * ((τ * τ) * denom)))
        = dotVec Z Z - (((1 : R) + 1) * half) * (γRev * (τ * τ) * n1) +
            γRev * (τ * τ) * (γRev * denom) := by cring
      _ = dotVec Z Z + γRev * (τ * τ) * (γRev * denom - n1) := by rw [mul_two_inv_cancel]; cring
  change dotVec (fun i => Z i + γRev * w i) (fun i => Z i + γRev * w i) = dotVec Z Z
  rw [hexp]
  by_cases hn1 : n1 = 0
  · have hγ0 : γRev = 0 := if_pos hn1
    rw [hγ0, CommRing.zero_mul, CommRing.zero_mul, CommRing.add_zero]
  · have hn1_pos := OrderedCommRing.lt_of_le_of_ne (dotVec_self_nonneg v1) (Ne.symm hn1)
    have hq_nn := OrderedCommRing.le_of_lt (OrderedField.inv_pos
      (mul_pos_of_pos (OrderedCommRing.zero_lt_two (R := R)) (OrderedCommRing.zero_lt_two (R := R))))
    have hden_ne := OrderedCommRing.ne_of_gt
      (OrderedCommRing.add_pos_of_pos_of_nonneg hn1_pos
        (mul_nonneg_of_nonneg (mul_nonneg_of_nonneg hq_nn (OrderedCommRing.sq_nonneg τ))
          (dotVec_self_nonneg v2)))
    have hγd : γRev = OrderedField.div n1 denom := if_neg hn1
    rw [hγd, OrderedField.div_mul_cancel hden_ne, CommRing.sub_self, CommRing.mul_zero, CommRing.add_zero]

/-- Voxel-wise factored PSD 3×3 curl-curl operator `D_θ f := curl_h(B Bᵀ curl_h f)`. -/
def curlCurlPSDApply {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (B : Fin N → Mat R 3 3) (f : Fin 3 → Vec R N) : Fin 3 → Vec R N :=
  let cf := V.curlOp f
  V.curlOp (fun a x => finSum 3 (fun r => B x a r * finSum 3 (fun c => B x c r * cf c x)))

/-- Pointwise local dissipation density `d_loc(x) = ‖B(x)ᵀ (curl_h f)(x)‖² ≥ 0`. -/
def curlCurlLocalDiss {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (B : Fin N → Mat R 3 3) (f : Fin 3 → Vec R N) : Vec R N :=
  let cf := V.curlOp f
  fun x => finSum 3 (fun r =>
    let w := finSum 3 (fun c => B x c r * cf c x)
    w * w)

/-- Theorem B7a (Exact N-Independent Pure-OrderedField Curl-Curl Spectral Bound — R1-B04(1)). -/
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
    V.divOp Df = fun _ => 0 := by
  intro Df Λmax
  have _ := hMnn
  let cf := V.curlOp f
  let g : Fin 3 → Vec R N :=
    fun a x => finSum 3 (fun r => B x a r * finSum 3 (fun c => B x c r * cf c x))
  have hinner : fieldDot f Df = finSum N (curlCurlLocalDiss V B f) := by
    have hsbp := V.sbp_curl_sym f g
    change (finSum 3 fun a => dotVec (f a) (V.curlOp g a)) = _
    rw [hsbp]
    unfold dotVec curlCurlLocalDiss
    rw [finSum_comm 3 N _]
    apply finSum_congr; intro x
    calc finSum 3 (fun a => cf a x * g a x)
        = finSum 3 (fun a => finSum 3 (fun r =>
            (B x a r * cf a x) * finSum 3 (fun c => B x c r * cf c x))) :=
          finSum_congr (fun a => by
            change cf a x * finSum 3 (fun r => B x a r * finSum 3 (fun c => B x c r * cf c x)) = _
            rw [← finSum_mul_left]; exact finSum_congr (fun r => by cring))
      _ = finSum 3 (fun r => finSum 3 (fun a =>
            (B x a r * cf a x) * finSum 3 (fun c => B x c r * cf c x))) := finSum_comm 3 3 _
      _ = finSum 3 (fun r =>
            finSum 3 (fun a => B x a r * cf a x) * finSum 3 (fun c => B x c r * cf c x)) :=
          finSum_congr (fun r => finSum_mul_right 3 _ _)
  have hnn : 0 ≤ fieldDot f Df := by
    rw [hinner]; exact finSum_nonneg (fun x => finSum_nonneg (fun r => OrderedCommRing.sq_nonneg _))
  have hg_le : fieldDot g g ≤ M_max * finSum N (curlCurlLocalDiss V B f) := by
    unfold fieldDot dotVec; rw [finSum_comm, ← finSum_mul_left]
    apply finSum_le_finSum; intro x
    let w : Fin 3 → R := fun r => finSum 3 (fun c => B x c r * cf c x)
    have hw_nn : 0 ≤ finSum 3 (fun r => w r * w r) :=
      finSum_nonneg (fun r => OrderedCommRing.sq_nonneg _)
    calc finSum 3 (fun a => g a x * g a x)
        ≤ finSum 3 (fun a => finSum 3 (fun r => B x a r * B x a r) * finSum 3 (fun r => w r * w r)) :=
          finSum_le_finSum (fun a => cauchy_schwarz_3 (B x a) w)
      _ = finSum 3 (fun a => finSum 3 (fun r => B x a r * B x a r)) * finSum 3 (fun r => w r * w r) :=
          finSum_mul_right 3 _ _
      _ ≤ M_max * finSum 3 (fun r => w r * w r) :=
          OrderedCommRing.mul_le_mul_of_nonneg_right (hTr x) hw_nn
  have hDf_le : fieldDot Df Df ≤ Λmax * fieldDot f Df := by
    have h2nn := OrderedCommRing.le_of_lt (OrderedCommRing.zero_lt_two (R := R))
    have hfac_nn := mul_nonneg_of_nonneg (mul_nonneg_of_nonneg h2nn h2nn) (OrderedCommRing.sq_nonneg dxInv)
    calc fieldDot Df Df ≤ (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g := hCurlBound g
      _ ≤ (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * (M_max * finSum N (curlCurlLocalDiss V B f)) :=
          OrderedCommRing.mul_le_mul_of_nonneg_left hg_le hfac_nn
      _ = Λmax * fieldDot f Df := by rw [hinner]; simp only [Λmax]; cring
  exact ⟨hnn, hinner, hDf_le, V.div_curl_zero g⟩

/-- (S3) Shared-`τ_eff` curl-curl damped metric step. -/
def curlCurlDampStep {R : Type u} [OrderedField R] {N : Nat}
    (V : DiscreteVecCalc R N) (τEff : R) (B : Fin N → Mat R 3 3) (f : Fin 3 → Vec R N) :
    Fin 3 → Vec R N :=
  let Df := curlCurlPSDApply V B f
  fun a x => f a x - τEff * Df a x

/-- Coupled 3D MHD LES state with spatially local reservoir `eSgs(x) ≥ 0` and ledgers `qMol, qFilt`. -/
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

/-- Pack `(u, b, r)` into `Vec R (7 * N)`. -/
def packMhdLocal {R : Type u} {N : Nat} (hN : 0 < N)
    (u b : Fin 3 → Vec R N) (r : Vec R N) : Vec R (7 * N) :=
  fun k =>
    if h1 : k.val < 3 * N then
      u ⟨k.val / N, Nat.div_lt_of_lt_mul (show k.val < N * 3 from Nat.mul_comm 3 N ▸ h1)⟩
        ⟨k.val % N, Nat.mod_lt _ hN⟩
    else if h2 : k.val < 6 * N then
      b ⟨(k.val - 3 * N) / N, Nat.div_lt_of_lt_mul (show k.val - 3 * N < N * 3 by
          have : k.val - 3 * N < 3 * N := by omega
          exact Nat.mul_comm 3 N ▸ this)⟩
        ⟨(k.val - 3 * N) % N, Nat.mod_lt _ hN⟩
    else r ⟨k.val - 6 * N, by omega⟩

private theorem fin3_idx_lt_7 {N : Nat} (a : Fin 3) (i : Fin N) : a.val * N + i.val < 7 * N := by
  have := fin3_idx_lt a i; omega

private theorem fin3_idx_b_lt_7 {N : Nat} (a : Fin 3) (i : Fin N) : 3 * N + a.val * N + i.val < 7 * N := by
  have := fin3_idx_lt a i; omega

private theorem packMhdLocal_u {R : Type u} {N : Nat} (hN : 0 < N)
    (u b : Fin 3 → Vec R N) (r : Vec R N) (a : Fin 3) (i : Fin N) :
    packMhdLocal hN u b r ⟨a.val * N + i.val, fin3_idx_lt_7 a i⟩ = u a i := by
  have hlt := fin3_idx_lt a i
  unfold packMhdLocal; dsimp only; rw [dif_pos hlt]
  have h1 : (⟨(a.val * N + i.val) / N,
      Nat.div_lt_of_lt_mul (show a.val * N + i.val < N * 3 from Nat.mul_comm 3 N ▸ hlt)⟩ : Fin 3) = a :=
    Fin.ext (fin3_div hN a i)
  have h2 : (⟨(a.val * N + i.val) % N, Nat.mod_lt _ hN⟩ : Fin N) = i := Fin.ext (fin3_mod hN a i)
  rw [h1, h2]

private theorem packMhdLocal_b {R : Type u} {N : Nat} (hN : 0 < N)
    (u b : Fin 3 → Vec R N) (r : Vec R N) (a : Fin 3) (i : Fin N) :
    packMhdLocal hN u b r ⟨3 * N + a.val * N + i.val, fin3_idx_b_lt_7 a i⟩ = b a i := by
  have hlt := fin3_idx_lt a i
  have hn1 : ¬ (3 * N + a.val * N + i.val < 3 * N) := by omega
  have h2lt : 3 * N + a.val * N + i.val < 6 * N := by omega
  have hsub : 3 * N + a.val * N + i.val - 3 * N = a.val * N + i.val := by omega
  unfold packMhdLocal; dsimp only; rw [dif_neg hn1, dif_pos h2lt]
  have h1 : (⟨(3 * N + a.val * N + i.val - 3 * N) / N,
      Nat.div_lt_of_lt_mul (show 3 * N + a.val * N + i.val - 3 * N < N * 3 by
        have : 3 * N + a.val * N + i.val - 3 * N < 3 * N := by omega
        exact Nat.mul_comm 3 N ▸ this)⟩ : Fin 3) = a := by
    apply Fin.ext; dsimp only; rw [hsub, fin3_div hN a i]
  have h2 : (⟨(3 * N + a.val * N + i.val - 3 * N) % N, Nat.mod_lt _ hN⟩ : Fin N) = i := by
    apply Fin.ext; dsimp only; rw [hsub, fin3_mod hN a i]
  rw [h1, h2]

private theorem packMhdLocal_r {R : Type u} {N : Nat} (hN : 0 < N)
    (u b : Fin 3 → Vec R N) (r : Vec R N) (x : Fin N) :
    packMhdLocal hN u b r ⟨6 * N + x.val, by omega⟩ = r x := by
  have hn1 : ¬ (6 * N + x.val < 3 * N) := by omega
  have hn2 : ¬ (6 * N + x.val < 6 * N) := by omega
  unfold packMhdLocal; dsimp only; rw [dif_neg hn1, dif_neg hn2]
  have hx : (⟨6 * N + x.val - 6 * N, by omega⟩ : Fin N) = x := by apply Fin.ext; dsimp only; omega
  rw [hx]

private theorem normSq_unpack_7N {R : Type u} [CommRing R] {N : Nat} (Z : Vec R (7 * N)) :
    fieldDot (fun a i => Z ⟨a.val * N + i.val, fin3_idx_lt_7 a i⟩)
             (fun a i => Z ⟨a.val * N + i.val, fin3_idx_lt_7 a i⟩) +
    fieldDot (fun a i => Z ⟨3 * N + a.val * N + i.val, fin3_idx_b_lt_7 a i⟩)
             (fun a i => Z ⟨3 * N + a.val * N + i.val, fin3_idx_b_lt_7 a i⟩) +
    dotVec (fun x : Fin N => Z ⟨6 * N + x.val, by omega⟩)
           (fun x : Fin N => Z ⟨6 * N + x.val, by omega⟩) = dotVec Z Z := by
  have h7 : 7 * N = 6 * N + N := by omega
  have h6 : 6 * N = 3 * N + 3 * N := by omega
  have hdot : dotVec Z Z =
      finSum (3 * N) (fun k => Z ⟨k.val, by omega⟩ * Z ⟨k.val, by omega⟩) +
      finSum (3 * N) (fun k => Z ⟨3 * N + k.val, by omega⟩ * Z ⟨3 * N + k.val, by omega⟩) +
      finSum N (fun x => Z ⟨6 * N + x.val, by omega⟩ * Z ⟨6 * N + x.val, by omega⟩) := by
    unfold dotVec
    have hs1 := finSum_cast_eq h7 (fun k => Z ⟨k.val, by omega⟩ * Z ⟨k.val, by omega⟩)
    rw [hs1, finSum_add_split]
    have hs2 := finSum_cast_eq h6 (fun k => Z ⟨k.val, by omega⟩ * Z ⟨k.val, by omega⟩)
    rw [hs2, finSum_add_split]
  rw [hdot, finSum_mul_3, finSum_mul_3, fieldDot_eq_012, fieldDot_eq_012]
  unfold dotVec
  congr 1; congr 1
  · congr 1
    · congr 1
      · exact finSum_congr (fun i => congrArg (fun k => Z k * Z k) (Fin.ext (by
          dsimp only; simp only [Nat.zero_mul, Nat.zero_add])))
      · exact finSum_congr (fun i => congrArg (fun k => Z k * Z k) (Fin.ext (by
          dsimp only; simp only [Nat.one_mul])))
  · congr 1
    · congr 1
      · exact finSum_congr (fun i => congrArg (fun k => Z k * Z k) (Fin.ext (by
          dsimp only; simp only [Nat.zero_mul, Nat.add_zero])))
      · exact finSum_congr (fun i => congrArg (fun k => Z k * Z k) (Fin.ext (by
          dsimp only; simp only [Nat.one_mul, Nat.add_assoc])))
    · exact finSum_congr (fun i => congrArg (fun k => Z k * Z k) (Fin.ext (by
        dsimp only; simp only [Nat.two_mul, Nat.add_assoc])))

private theorem packMhdLocal_normSq {R : Type u} [CommRing R] {N : Nat} (hN : 0 < N)
    (u b : Fin 3 → Vec R N) (r : Vec R N) :
    dotVec (packMhdLocal hN u b r) (packMhdLocal hN u b r) =
      fieldDot u u + fieldDot b b + dotVec r r := by
  have h := (normSq_unpack_7N (packMhdLocal hN u b r)).symm
  rw [h]
  congr 1; congr 1
  · have hu : (fun a i => packMhdLocal hN u b r ⟨a.val * N + i.val, by have := fin3_idx_lt a i; omega⟩) = u := by
      funext a i; exact packMhdLocal_u hN u b r a i
    exact congrArg (fun x => fieldDot x x) hu
  · have hb : (fun a i => packMhdLocal hN u b r ⟨3 * N + a.val * N + i.val, by have := fin3_idx_lt a i; omega⟩) = b := by
      funext a i; exact packMhdLocal_b hN u b r a i
    exact congrArg (fun x => fieldDot x x) hb
  · have hr : (fun x : Fin N => packMhdLocal hN u b r ⟨6 * N + x.val, by omega⟩) = r := by
      funext x; exact packMhdLocal_r hN u b r x
    exact congrArg (fun x => dotVec x x) hr

private theorem divOp_finSum_zero {R : Type u} [OrderedField R] {N K : Nat}
    (V : DiscreteVecCalc R N) (cols : Fin K → Fin 3 → Vec R N) (w : Fin K → R)
    (hSol : ∀ k : Fin K, V.divOp (cols k) = fun _ => 0) :
    V.divOp (fun a i => finSum K (fun k => cols k a i * w k)) = fun _ => 0 := by
  induction K with
  | zero => exact divOp_zero V
  | succ m ih =>
    funext i
    have hstep : ∀ p : Vec R N,
        dotVec (V.divOp (fun a j => finSum (m + 1) (fun k => cols k a j * w k))) p = 0 := by
      intro p
      have h := V.sbp_grad_div (fun a j => finSum (m + 1) (fun k => cols k a j * w k)) p
      have hsum : finSum 3 (fun a =>
            dotVec (fun j => finSum (m + 1) (fun k => cols k a j * w k)) (V.gradOp p a)) =
          w ⟨0, Nat.zero_lt_succ m⟩ *
            finSum 3 (fun a => dotVec (cols ⟨0, Nat.zero_lt_succ m⟩ a) (V.gradOp p a)) +
          finSum 3 (fun a =>
            dotVec (fun j => finSum m (fun k => cols k.succ a j * w k.succ)) (V.gradOp p a)) := by
        rw [← finSum_mul_left, ← finSum_add]
        apply finSum_congr; intro a
        change dotVec (fun j => cols ⟨0, Nat.zero_lt_succ m⟩ a j * w ⟨0, Nat.zero_lt_succ m⟩ +
            finSum m (fun k => cols k.succ a j * w k.succ)) (V.gradOp p a) = _
        rw [dotVec_add_l]; congr 1
        have hc : (fun j => cols ⟨0, Nat.zero_lt_succ m⟩ a j * w ⟨0, Nat.zero_lt_succ m⟩) =
            fun j => w ⟨0, Nat.zero_lt_succ m⟩ * cols ⟨0, Nat.zero_lt_succ m⟩ a j := by
          funext j; exact CommRing.mul_comm _ _
        rw [hc, dotVec_smul_l]
      rw [hsum, V.sbp_grad_div (cols ⟨0, Nat.zero_lt_succ m⟩) p, hSol,
          V.sbp_grad_div _ p,
          ih (fun k => cols k.succ) (fun k => w k.succ) (fun k => hSol k.succ)] at h
      simp only [dotVec_zero_l, CommRing.neg_zero, CommRing.mul_zero, CommRing.zero_add] at h
      have h2 := congrArg Neg.neg h.symm
      simpa only [CommRing.neg_neg, CommRing.neg_zero] using h2
    have h := hstep (basisVec i)
    rw [dotVec_comm, dotVec_basisVec] at h; exact h

/-- Explicit (S2a) zero-FFT local-reservoir Skew Relaxation-RK2 step. -/
noncomputable def mhdS2aLocalStep {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (τ : R) (Bu Bb : Mat R (3 * N) N) (r : Vec R N) (z : MhdState R N) : MhdState R N :=
  let half := OrderedField.inv ((1 : R) + 1)
  let eRem : Vec R N := fun x => z.eSgs x - half * (r x * r x)
  let Z' := skewRelaxRK2 τ (blockSkewMhd Bu Bb) (packMhdLocal hN z.u z.b r)
  let r' : Vec R N := fun x => Z' ⟨6 * N + x.val, by omega⟩
  ⟨fun a i => Z' ⟨a.val * N + i.val, by have := fin3_idx_lt a i; omega⟩,
   fun a i => Z' ⟨3 * N + a.val * N + i.val, by have := fin3_idx_lt a i; omega⟩,
   fun x => eRem x + half * (r' x * r' x),
   z.qMol, z.qFilt⟩

/-- Explicit (S3) zero-FFT solenoidal curl-curl PSD metric damping with ONE shared `τ_eff`. -/
noncomputable def mhdS3LocalDissStep {R : Type u} [OrderedField R] {N : Nat}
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
  let diss := τEff * sumD - half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db)
  let ρ := if sumD = 0 then (0 : R) else OrderedField.div diss sumD
  ⟨uNew, bNew, fun x => z.eSgs x + ρ * dLoc x, z.qMol, z.qFilt⟩

/-- Theorem B7: Shared-`τ_eff` dissipation deposit factor `ρ ∈ [½ τ_eff, τ_eff]`. -/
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
    half * τEff ≤ ρ ∧ ρ ≤ τEff := by
  intro half Λmax τEff Du Db sumD diss ρ
  have h2nn := OrderedCommRing.le_of_lt (OrderedCommRing.zero_lt_two (R := R))
  have hΛ_nn := mul_nonneg_of_nonneg (mul_nonneg_of_nonneg (mul_nonneg_of_nonneg h2nn h2nn)
    (OrderedCommRing.sq_nonneg dxInv)) hMnn
  have hden_pos := OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
    (mul_nonneg_of_nonneg (OrderedCommRing.le_of_lt hτ) hΛ_nn)
  have hτEff_pos := mul_pos_of_pos hτ (OrderedField.inv_pos hden_pos)
  have hτEff_Λ : τEff * Λmax ≤ 1 := by
    calc τEff * Λmax = OrderedField.div (τ * Λmax) (1 + τ * Λmax) := by
            simp only [τEff, OrderedField.div]; cring
      _ ≤ 1 := by
            rw [OrderedField.div_le_iff hden_pos, CommRing.one_mul]
            have h := OrderedCommRing.add_le_add_right (zero_le_one_ord (R := R)) (τ * Λmax)
            rw [CommRing.zero_add] at h
            exact h
  have hbu := mhd_s3_curlCurl_bound V dxInv M_max hCurlBound BfU hMnn hTrU u
  have hbb := mhd_s3_curlCurl_bound V dxInv M_max hCurlBound BfB hMnn hTrB b
  have hD_le : fieldDot Du Du + fieldDot Db Db ≤ Λmax * sumD := by
    have h := OrderedCommRing.add_le_add hbu.2.2.1 hbb.2.2.1
    rw [hbu.2.1, hbb.2.1] at h
    have heq : Λmax * finSum N (curlCurlLocalDiss V BfU u) +
        Λmax * finSum N (curlCurlLocalDiss V BfB b) = Λmax * sumD := by
      simp only [sumD, finSum_add]; cring
    rw [heq] at h; exact h
  constructor
  · rw [OrderedField.le_div_iff hPos]
    have hterm_le : half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db) ≤ half * τEff * sumD := by
      calc half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db)
          ≤ half * (τEff * τEff) * (Λmax * sumD) :=
            OrderedCommRing.mul_le_mul_of_nonneg_left hD_le
              (mul_nonneg_of_nonneg inv_two_nonneg (OrderedCommRing.sq_nonneg τEff))
        _ = (τEff * Λmax) * (half * τEff * sumD) := by cring
        _ ≤ 1 * (half * τEff * sumD) :=
            OrderedCommRing.mul_le_mul_of_nonneg_right hτEff_Λ
              (mul_nonneg_of_nonneg (mul_nonneg_of_nonneg inv_two_nonneg (OrderedCommRing.le_of_lt hτEff_pos))
                (OrderedCommRing.le_of_lt hPos))
        _ = half * τEff * sumD := by cring
    have hsplit : half * τEff * sumD + half * τEff * sumD = τEff * sumD := by
      calc _ = (((1 : R) + 1) * half) * (τEff * sumD) := by cring
        _ = τEff * sumD := by rw [mul_two_inv_cancel, CommRing.one_mul]
    rw [← OrderedCommRing.sub_nonneg]
    have hsub : diss - half * τEff * sumD =
        half * τEff * sumD - half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db) := by
      simp only [diss, ← hsplit]; cring
    rw [hsub]; exact OrderedCommRing.sub_nonneg.mpr hterm_le
  · rw [OrderedField.div_le_iff hPos, ← OrderedCommRing.sub_nonneg]
    have hsub : τEff * sumD - diss = half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db) := by
      simp only [diss]; cring
    rw [hsub]
    exact mul_nonneg_of_nonneg
      (mul_nonneg_of_nonneg inv_two_nonneg (OrderedCommRing.sq_nonneg τEff))
      (OrderedCommRing.add_nonneg (fieldDot_self_nonneg Du) (fieldDot_self_nonneg Db))

private theorem mhdS3_step_props {R : Type u} [OrderedField R] {N : Nat}
    (V_fd : DiscreteVecCalc R N) (τ dxInv M_max : R) (hτ : 0 < τ) (hMnn : 0 ≤ M_max)
    (hCurlBound : ∀ g, fieldDot (V_fd.curlOp g) (V_fd.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (BfU BfB : Fin N → Mat R 3 3)
    (hTrU : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfU x a c * BfU x a c)) ≤ M_max)
    (hTrB : ∀ x, finSum 3 (fun a => finSum 3 (fun c => BfB x a c * BfB x a c)) ≤ M_max)
    (z2 : MhdState R N) (he2 : ∀ x, 0 ≤ z2.eSgs x) :
    let z3 := mhdS3LocalDissStep V_fd τ dxInv M_max BfU BfB z2
    mhdTotalEnergy z3 = mhdTotalEnergy z2 ∧
    (∀ x, z2.eSgs x ≤ z3.eSgs x) ∧
    (∀ x, 0 ≤ z3.eSgs x) ∧
    V_fd.divOp (fun a i => z3.u a i - z2.u a i) = (fun _ => 0) ∧
    V_fd.divOp (fun a i => z3.b a i - z2.b a i) = (fun _ => 0) := by
  intro z3
  let half := OrderedField.inv ((1 : R) + 1)
  let Λmax := (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * M_max
  let τEff := OrderedField.div τ (1 + τ * Λmax)
  let Du := curlCurlPSDApply V_fd BfU z2.u; let Db := curlCurlPSDApply V_fd BfB z2.b
  let dLoc : Vec R N := fun x => curlCurlLocalDiss V_fd BfU z2.u x + curlCurlLocalDiss V_fd BfB z2.b x
  let sumD := finSum N dLoc
  let diss := τEff * sumD - half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db)
  let ρ := if sumD = 0 then (0 : R) else OrderedField.div diss sumD
  have hbu := mhd_s3_curlCurl_bound V_fd dxInv M_max hCurlBound BfU hMnn hTrU z2.u
  have hbb := mhd_s3_curlCurl_bound V_fd dxInv M_max hCurlBound BfB hMnn hTrB z2.b
  have hsumD_eq : sumD = fieldDot z2.u Du + fieldDot z2.b Db := by
    show finSum N (fun x => curlCurlLocalDiss V_fd BfU z2.u x + curlCurlLocalDiss V_fd BfB z2.b x) = _
    rw [finSum_add, hbu.2.1, hbb.2.1]
  have hdLoc_nn : ∀ x, 0 ≤ dLoc x := fun x =>
    OrderedCommRing.add_nonneg
      (finSum_nonneg (fun r => OrderedCommRing.sq_nonneg _))
      (finSum_nonneg (fun r => OrderedCommRing.sq_nonneg _))
  have hsumD_nn : 0 ≤ sumD := finSum_nonneg hdLoc_nn
  have hres_drop : mhdResEnergy z3 = mhdResEnergy z2 - diss := by
    unfold mhdResEnergy
    change half * (fieldDot (fun a x => z2.u a x - τEff * Du a x) (fun a x => z2.u a x - τEff * Du a x) +
                   fieldDot (fun a x => z2.b a x - τEff * Db a x) (fun a x => z2.b a x - τEff * Db a x)) =
      half * (fieldDot z2.u z2.u + fieldDot z2.b z2.b) - diss
    simp only [fieldDot_sub_l, fieldDot_sub_r, fieldDot_smul_l, fieldDot_smul_r,
               fieldDot_comm Du z2.u, fieldDot_comm Db z2.b, diss, hsumD_eq]
    calc _ = half * (fieldDot z2.u z2.u + fieldDot z2.b z2.b) -
               (((1 : R) + 1) * half) * (τEff * (fieldDot z2.u Du + fieldDot z2.b Db)) +
               half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db) := by cring
      _ = _ := by rw [mul_two_inv_cancel]; cring
  have hρ_sum : ρ * sumD = diss := by
    by_cases hs0 : sumD = 0
    · have hDle : fieldDot Du Du + fieldDot Db Db ≤ Λmax * sumD := by
        have h := OrderedCommRing.add_le_add hbu.2.2.1 hbb.2.2.1
        rw [hbu.2.1, hbb.2.1] at h
        have heq : Λmax * finSum N (curlCurlLocalDiss V_fd BfU z2.u) +
            Λmax * finSum N (curlCurlLocalDiss V_fd BfB z2.b) = Λmax * sumD := by
          simp only [sumD, dLoc, finSum_add]; cring
        rw [heq] at h; exact h
      rw [hs0, CommRing.mul_zero] at hDle
      have hD0 := OrderedCommRing.le_antisymm hDle
        (OrderedCommRing.add_nonneg (fieldDot_self_nonneg Du) (fieldDot_self_nonneg Db))
      have hρ0 : ρ = 0 := if_pos hs0
      rw [hρ0, CommRing.zero_mul]; show (0 : R) = τEff * sumD - half * (τEff * τEff) * (fieldDot Du Du + fieldDot Db Db)
      rw [hs0, hD0]; cring
    · have hρd : ρ = OrderedField.div diss sumD := if_neg hs0
      rw [hρd, OrderedField.div_mul_cancel hs0]
  have hE3 : mhdTotalEnergy z3 = mhdTotalEnergy z2 := by
    unfold mhdTotalEnergy; rw [hres_drop]
    have he3 : finSum N z3.eSgs = finSum N z2.eSgs + ρ * sumD := by
      change finSum N (fun x => z2.eSgs x + ρ * dLoc x) = _
      rw [finSum_add, finSum_mul_left]
    rw [he3, hρ_sum]
    calc (mhdResEnergy z2 - diss) + (finSum N z2.eSgs + diss)
        = mhdResEnergy z2 + (-diss + diss) + finSum N z2.eSgs := by
            rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, CommRing.add_assoc,
                CommRing.add_comm (finSum N z2.eSgs) diss, ← CommRing.add_assoc (-diss),
                ← CommRing.add_assoc (mhdResEnergy z2), CommRing.add_comm (mhdResEnergy z2 + (-diss + diss))]
      _ = mhdResEnergy z2 + finSum N z2.eSgs := by
            rw [CommRing.add_left_neg, CommRing.add_zero]
  have hρ_nn : 0 ≤ ρ := by
    by_cases hs0 : sumD = 0
    · have hρ0 : ρ = 0 := if_pos hs0; rw [hρ0]; exact OrderedCommRing.le_refl 0
    · have hpos := OrderedCommRing.lt_of_le_of_ne hsumD_nn (Ne.symm hs0)
      have hbd := mhd_s3_rho_diss_bounds V_fd τ dxInv M_max hτ hMnn hCurlBound BfU BfB hTrU hTrB z2.u z2.b hpos
      have h2nn := OrderedCommRing.le_of_lt (OrderedCommRing.zero_lt_two (R := R))
      have hΛ_nn := mul_nonneg_of_nonneg (mul_nonneg_of_nonneg (mul_nonneg_of_nonneg h2nn h2nn)
        (OrderedCommRing.sq_nonneg dxInv)) hMnn
      have hτEff_nn := OrderedCommRing.le_of_lt
        (mul_pos_of_pos hτ (OrderedField.inv_pos
          (OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one
            (mul_nonneg_of_nonneg (OrderedCommRing.le_of_lt hτ) hΛ_nn))))
      have hρd : ρ = OrderedField.div diss sumD := if_neg hs0
      rw [hρd]; exact OrderedCommRing.le_trans (mul_nonneg_of_nonneg inv_two_nonneg hτEff_nn) hbd.1
  have hmono : ∀ x, z2.eSgs x ≤ z3.eSgs x := by
    intro x; change z2.eSgs x ≤ z2.eSgs x + ρ * dLoc x
    have h := OrderedCommRing.add_le_add_right (mul_nonneg_of_nonneg hρ_nn (hdLoc_nn x)) (z2.eSgs x)
    rw [CommRing.zero_add, CommRing.add_comm] at h; exact h
  have hdiv3u : V_fd.divOp (fun a i => z3.u a i - z2.u a i) = fun _ => 0 := by
    have hd : (fun a i => z3.u a i - z2.u a i) = fun a i => (0 : R) - τEff * Du a i := by
      funext a i
      calc (z2.u a i - τEff * Du a i) - z2.u a i
          = (z2.u a i + -(z2.u a i)) + -(τEff * Du a i) := by
              rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
                  CommRing.add_comm (-(τEff * Du a i)) (-(z2.u a i)), ← CommRing.add_assoc]
        _ = (0 : R) - τEff * Du a i := by
              rw [CommRing.add_right_neg, CommRing.sub_eq_add_neg]
    rw [hd]; exact divOp_linear_comb V_fd τEff (fun _ _ => 0) Du (divOp_zero V_fd) hbu.2.2.2
  have hdiv3b : V_fd.divOp (fun a i => z3.b a i - z2.b a i) = fun _ => 0 := by
    have hd : (fun a i => z3.b a i - z2.b a i) = fun a i => (0 : R) - τEff * Db a i := by
      funext a i
      calc (z2.b a i - τEff * Db a i) - z2.b a i
          = (z2.b a i + -(z2.b a i)) + -(τEff * Db a i) := by
              rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
                  CommRing.add_comm (-(τEff * Db a i)) (-(z2.b a i)), ← CommRing.add_assoc]
        _ = (0 : R) - τEff * Db a i := by
              rw [CommRing.add_right_neg, CommRing.sub_eq_add_neg]
    rw [hd]; exact divOp_linear_comb V_fd τEff (fun _ _ => 0) Db (divOp_zero V_fd) hbb.2.2.2
  exact ⟨hE3, hmono, fun x => OrderedCommRing.le_trans (he2 x) (hmono x), hdiv3u, hdiv3b⟩

/-- Theorem B7: Exact discrete spatially local reservoir First & Second Laws with FD-solenoidal
    increments (`V_fd.divOp (Δu) = 0 ∧ V_fd.divOp (Δb) = 0`). -/
theorem mhd_reservoir_first_second_law_discrete {R : Type u} [OrderedField R] {N : Nat} (hN : 0 < N)
    (V_fd : DiscreteVecCalc R N) (τ dxInv M_max : R) (hτ : 0 < τ) (hMnn : 0 ≤ M_max)
    (hCurlBound : ∀ g, fieldDot (V_fd.curlOp g) (V_fd.curlOp g) ≤
                       (((1 : R) + 1) * ((1 : R) + 1) * (dxInv * dxInv)) * fieldDot g g)
    (z : MhdState R N) (he : ∀ x, 0 ≤ z.eSgs x)
    (Bu Bb : Mat R (3 * N) N)
    (hSolBu : ∀ k : Fin N, V_fd.divOp (fun a i => Bu ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0)
    (hSolBb : ∀ k : Fin N, V_fd.divOp (fun a i => Bb ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0)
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
    V_fd.divOp (fun a i => z3.b a i - z2.b a i) = (fun _ => 0) := by
  intro z2 z3
  have _ := he
  let half := OrderedField.inv ((1 : R) + 1)
  let A := blockSkewMhd Bu Bb
  let Z := packMhdLocal hN z.u z.b r
  let Z' := skewRelaxRK2 τ A Z
  have hnormZ' : dotVec Z' Z' = dotVec Z Z :=
    skewRelaxRK2_norm_preserving τ A (blockSkewMhd_isSkew Bu Bb) Z
  have hE2 : mhdTotalEnergy z2 = mhdTotalEnergy z := by
    unfold mhdTotalEnergy mhdResEnergy
    have hz2_e : finSum N z2.eSgs =
        finSum N z.eSgs - half * dotVec r r +
        half * dotVec (fun x : Fin N => Z' ⟨6 * N + x.val, by omega⟩)
                      (fun x : Fin N => Z' ⟨6 * N + x.val, by omega⟩) := by
      change finSum N (fun x => (z.eSgs x - half * (r x * r x)) +
        half * (Z' ⟨6 * N + x.val, by omega⟩ * Z' ⟨6 * N + x.val, by omega⟩)) = _
      rw [finSum_add, finSum_sub, finSum_mul_left, finSum_mul_left]; rfl
    change half * (fieldDot z2.u z2.u + fieldDot z2.b z2.b) + finSum N z2.eSgs =
      half * (fieldDot z.u z.u + fieldDot z.b z.b) + finSum N z.eSgs
    rw [hz2_e]
    calc half * (fieldDot z2.u z2.u + fieldDot z2.b z2.b) +
          (finSum N z.eSgs - half * dotVec r r +
           half * dotVec (fun x : Fin N => Z' ⟨6 * N + x.val, by omega⟩)
                         (fun x : Fin N => Z' ⟨6 * N + x.val, by omega⟩))
        = half * (fieldDot z2.u z2.u + fieldDot z2.b z2.b +
            dotVec (fun x : Fin N => Z' ⟨6 * N + x.val, by omega⟩)
                   (fun x : Fin N => Z' ⟨6 * N + x.val, by omega⟩)) +
            finSum N z.eSgs - half * dotVec r r := by cring
      _ = half * dotVec Z' Z' + finSum N z.eSgs - half * dotVec r r := by
            congr 2; exact congrArg (half * ·) (normSq_unpack_7N Z')
      _ = half * dotVec Z Z + finSum N z.eSgs - half * dotVec r r := by rw [hnormZ']
      _ = half * (fieldDot z.u z.u + fieldDot z.b z.b + dotVec r r) +
            finSum N z.eSgs - half * dotVec r r := by rw [packMhdLocal_normSq hN z.u z.b r]
      _ = half * (fieldDot z.u z.u + fieldDot z.b z.b) + finSum N z.eSgs := by cring
  have he2 : ∀ x, 0 ≤ z2.eSgs x := by
    intro x
    have hr_half : half * (r x * r x) ≤ z.eSgs x := by
      have hm := OrderedCommRing.mul_le_mul_of_nonneg_left (hr x) inv_two_nonneg
      have h1 : half * (((1 : R) + 1) * z.eSgs x) = z.eSgs x := by
        calc _ = (half * ((1 : R) + 1)) * z.eSgs x := by cring
          _ = z.eSgs x := by rw [two_inv_mul_cancel, CommRing.one_mul]
      rw [h1] at hm; exact hm
    exact OrderedCommRing.add_nonneg (OrderedCommRing.sub_nonneg.mpr hr_half)
      (mul_nonneg_of_nonneg inv_two_nonneg (OrderedCommRing.sq_nonneg _))
  -- S2a increment ΔZ = A W ⇒ Δu = Bu w, Δb = Bb w
  let v1 := matVec A Z; let n1 := dotVec v1 v1
  let v2 := matVec A v1; let n2 := dotVec v2 v2
  let quarter := OrderedField.inv (((1 : R) + 1) * ((1 : R) + 1))
  let γRev := if n1 = 0 then (0 : R) else OrderedField.div n1 (n1 + quarter * (τ * τ) * n2)
  let W : Vec R (7 * N) := fun j => γRev * (τ * Z j + half * (τ * τ) * v1 j)
  let w : Vec R N := fun k => W ⟨6 * N + k.val, by omega⟩
  have hZdiff : ∀ idx : Fin (7 * N), Z' idx - Z idx = matVec A W idx := by
    intro idx
    have hW : W = vecAdd (vecSmul (γRev * τ) Z) (vecSmul (γRev * (half * (τ * τ))) v1) := by
      funext j
      change γRev * (τ * Z j + half * (τ * τ) * v1 j) =
        (γRev * τ) * Z j + (γRev * (half * (τ * τ))) * v1 j
      rw [CommRing.left_distrib, ← CommRing.mul_assoc, ← CommRing.mul_assoc]
    have hAW : matVec A W idx = γRev * (τ * v1 idx + half * (τ * τ) * v2 idx) := by
      simp only [hW, matVec_add, matVec_smul]
      change (γRev * τ) * matVec A Z idx + (γRev * (half * (τ * τ))) * matVec A v1 idx =
        γRev * (τ * matVec A Z idx + half * (τ * τ) * matVec A v1 idx)
      rw [CommRing.left_distrib, CommRing.mul_assoc, CommRing.mul_assoc]
    change (Z idx + γRev * (τ * v1 idx + half * (τ * τ) * v2 idx)) - Z idx = matVec A W idx
    rw [hAW]; cring
  have h7 : 7 * N = 6 * N + N := by omega
  have hdiv2u : V_fd.divOp (fun a i => z2.u a i - z.u a i) = fun _ => 0 := by
    have heq : (fun a i => z2.u a i - z.u a i) =
        fun a i => finSum N (fun k => Bu ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k * w k) := by
      funext a i
      have hlt := fin3_idx_lt a i
      let idx : Fin (7 * N) := ⟨a.val * N + i.val, by omega⟩
      change Z' idx - z.u a i = _
      rw [← packMhdLocal_u hN z.u z.b r a i, hZdiff idx]
      unfold matVec
      rw [finSum_cast_eq h7 (fun j => A idx ⟨j.val, by omega⟩ * W ⟨j.val, by omega⟩), finSum_add_split]
      have hz0 : finSum (6 * N) (fun j => A idx ⟨j.val, by omega⟩ * W ⟨j.val, by omega⟩) = 0 :=
        finSum_eq_zero_of_fn (fun j => by
          unfold A blockSkewMhd; rw [dif_pos hlt, dif_neg (by omega : ¬ 6 * N ≤ j.val), CommRing.zero_mul])
      rw [hz0, CommRing.zero_add]
      apply finSum_congr; intro k
      unfold A blockSkewMhd; rw [dif_pos hlt, dif_pos (by omega : 6 * N ≤ 6 * N + k.val)]
      congr 1; congr 1; apply Fin.ext; dsimp only; omega
    rw [heq]; exact divOp_finSum_zero V_fd _ w hSolBu
  have hdiv2b : V_fd.divOp (fun a i => z2.b a i - z.b a i) = fun _ => 0 := by
    have heq : (fun a i => z2.b a i - z.b a i) =
        fun a i => finSum N (fun k => Bb ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k * w k) := by
      funext a i
      have hlt := fin3_idx_lt a i
      have hn1 : ¬ (3 * N + a.val * N + i.val < 3 * N) := by omega
      have h2lt : 3 * N + a.val * N + i.val < 6 * N := by omega
      let idx : Fin (7 * N) := ⟨3 * N + a.val * N + i.val, by omega⟩
      change Z' idx - z.b a i = _
      rw [← packMhdLocal_b hN z.u z.b r a i, hZdiff idx]
      unfold matVec
      rw [finSum_cast_eq h7 (fun j => A idx ⟨j.val, by omega⟩ * W ⟨j.val, by omega⟩), finSum_add_split]
      have hz0 : finSum (6 * N) (fun j => A idx ⟨j.val, by omega⟩ * W ⟨j.val, by omega⟩) = 0 :=
        finSum_eq_zero_of_fn (fun j => by
          unfold A blockSkewMhd; rw [dif_neg hn1, dif_pos h2lt, dif_neg (by omega : ¬ 6 * N ≤ j.val), CommRing.zero_mul])
      rw [hz0, CommRing.zero_add]
      apply finSum_congr; intro k
      unfold A blockSkewMhd; rw [dif_neg hn1, dif_pos h2lt, dif_pos (by omega : 6 * N ≤ 6 * N + k.val)]
      congr 1; congr 1
      · apply Fin.ext; dsimp only; omega
      · apply Fin.ext; dsimp only; omega
    rw [heq]; exact divOp_finSum_zero V_fd _ w hSolBb
  have h3 := mhdS3_step_props V_fd τ dxInv M_max hτ hMnn hCurlBound BfU BfB hTrU hTrB z2 he2
  exact ⟨hE2, he2, hdiv2u, hdiv2b, h3.1.trans hE2, h3.2.1, h3.2.2.1, h3.2.2.2.1, h3.2.2.2.2⟩

/-- Theorem B7b: Orthogonal projection `P_clean = P_{2/3} P_spec` energy drop & `Q_filt ≥ 0`. -/
theorem orthProj_energy_nonincreasing {R : Type u} [OrderedField R] {M : Nat}
    (P : Vec R M → Vec R M)
    (hSelfAdj : ∀ x y, dotVec x (P y) = dotVec (P x) y)
    (hIdemp : ∀ x, P (P x) = P x)
    (z : Vec R M) :
    let diff : Vec R M := fun i => z i - P z i
    dotVec (P z) (P z) + dotVec diff diff = dotVec z z ∧
    0 ≤ dotVec diff diff ∧
    dotVec (P z) (P z) ≤ dotVec z z := by
  intro diff
  have horth : dotVec (P z) diff = 0 := by
    simp only [diff, dotVec_sub_r]
    rw [hSelfAdj (P z) z, hIdemp z, CommRing.sub_self]
  have hpyth : dotVec (P z) (P z) + dotVec diff diff = dotVec z z := by
    have hsum : z = fun i => P z i + diff i := by funext i; simp only [diff]; cring
    calc dotVec (P z) (P z) + dotVec diff diff
        = dotVec (P z) (P z) + dotVec (P z) diff + (dotVec diff (P z) + dotVec diff diff) := by
            rw [horth, dotVec_comm diff (P z), horth]; cring
      _ = dotVec (fun i => P z i + diff i) (fun i => P z i + diff i) := by
            rw [dotVec_add_l, dotVec_add_r, dotVec_add_r]
      _ = dotVec z z := by rw [← hsum]
  have hnn := dotVec_self_nonneg diff
  have hle : dotVec (P z) (P z) ≤ dotVec z z := by
    rw [← hpyth]
    have h := OrderedCommRing.add_le_add_right hnn (dotVec (P z) (P z))
    rw [CommRing.zero_add, CommRing.add_comm] at h; exact h
  exact ⟨hpyth, hnn, hle⟩

/-! ### B8/B8b/B8c: Hybrid 4-Stage Composition, Non-Blow-Up & Forced Energy Budget -/

/-- Theorem B8 (S1): Guarded Relaxation-RK4 exact norm preservation. -/
theorem relaxation_rk4_energy_exact {R : Type u} [OrderedField R] {M : Nat}
    (z dz : Vec R M) (hdz : dotVec dz dz ≠ 0) :
    let γRel := OrderedField.div (-(((1 : R) + 1) * dotVec z dz)) (dotVec dz dz)
    dotVec (fun i => z i + γRel * dz i) (fun i => z i + γRel * dz i) = dotVec z z := by
  intro γRel
  rw [dotVec_add_l, dotVec_add_r, dotVec_add_r,
      dotVec_smul_l, dotVec_smul_r, dotVec_smul_l, dotVec_smul_r, dotVec_comm dz z]
  calc dotVec z z + γRel * dotVec z dz + (γRel * dotVec z dz + γRel * (γRel * dotVec dz dz))
      = dotVec z z + γRel * (((1 : R) + 1) * dotVec z dz + γRel * dotVec dz dz) := by cring
    _ = dotVec z z := by rw [OrderedField.div_mul_cancel hdz]; cring

/-- (S4) Spectral Crank-Nicolson rational multiplier. -/
def crankNicolsonMult {R : Type u} [OrderedField R] (τ ν k2 : R) : R :=
  let half := OrderedField.inv ((1 : R) + 1)
  OrderedField.div (1 - half * τ * ν * k2) (1 + half * τ * ν * k2)

/-- Theorem B8 (S4): Spectral Crank-Nicolson contraction (`c² ≤ 1` for all `τ, ν, k² ≥ 0`). -/
theorem crankNicolson_contraction {R : Type u} [OrderedField R]
    (τ ν k2 : R) (hτ : 0 ≤ τ) (hν : 0 ≤ ν) (hk2 : 0 ≤ k2) :
    let c := crankNicolsonMult τ ν k2
    0 < 1 + OrderedField.inv ((1 : R) + 1) * τ * ν * k2 ∧ c * c ≤ 1 := by
  intro c
  let half := OrderedField.inv ((1 : R) + 1)
  let a := half * τ * ν * k2
  have ha_nn := mul_nonneg_of_nonneg (mul_nonneg_of_nonneg (mul_nonneg_of_nonneg inv_two_nonneg hτ) hν) hk2
  have hden_pos := OrderedCommRing.add_pos_of_pos_of_nonneg OrderedCommRing.zero_lt_one ha_nn
  refine ⟨hden_pos, ?_⟩
  have hden_sq_pos := mul_pos_of_pos hden_pos hden_pos
  have hc_sq : c * c = OrderedField.div ((1 - a) * (1 - a)) ((1 + a) * (1 + a)) := by
    have hinv_sq := OrderedField.inv_mul_mul_inv (1 + a) (1 + a)
      (OrderedCommRing.ne_of_gt hden_pos) (OrderedCommRing.ne_of_gt hden_pos)
    change ((1 - a) * OrderedField.inv (1 + a)) * ((1 - a) * OrderedField.inv (1 + a)) =
      ((1 - a) * (1 - a)) * OrderedField.inv ((1 + a) * (1 + a))
    rw [hinv_sq]; cring
  rw [hc_sq, OrderedField.div_le_iff hden_sq_pos, CommRing.one_mul, ← OrderedCommRing.sub_nonneg]
  have hid : (1 + a) * (1 + a) - (1 - a) * (1 - a) = (((1 : R) + 1) * ((1 : R) + 1)) * a := by cring
  rw [hid]
  have h2nn := OrderedCommRing.le_of_lt (OrderedCommRing.zero_lt_two (R := R))
  exact mul_nonneg_of_nonneg (mul_nonneg_of_nonneg h2nn h2nn) ha_nn

/-- Valid single hybrid 4-stage MHD LES step separating step-boundary `divSpec` from FD increments. -/
structure ValidMhdStep {R : Type u} [OrderedField R] {N : Nat}
    (divSpec : (Fin 3 → Vec R N) → Vec R N) (z z' : MhdState R N) : Prop where
  energy_noninc  : mhdTotalEnergy z' ≤ mhdTotalEnergy z
  ledger_eq      : mhdLedgerEnergy z' = mhdLedgerEnergy z
  esgs_nonneg    : ∀ x, 0 ≤ z'.eSgs x
  qmol_mono      : z.qMol ≤ z'.qMol
  qfilt_mono     : z.qFilt ≤ z'.qFilt
  divspec_u_zero : divSpec z'.u = fun _ => 0
  divspec_b_zero : divSpec z'.b = fun _ => 0

private theorem kin_le_two_total {R : Type u} [OrderedField R] {N : Nat}
    (z : MhdState R N) (he : ∀ x, 0 ≤ z.eSgs x) :
    fieldDot z.u z.u + fieldDot z.b z.b ≤ ((1 : R) + 1) * mhdTotalEnergy z := by
  have hres_le : mhdResEnergy z ≤ mhdTotalEnergy z := by
    unfold mhdTotalEnergy
    have h := OrderedCommRing.add_le_add_right (finSum_nonneg he) (mhdResEnergy z)
    rw [CommRing.zero_add, CommRing.add_comm] at h; exact h
  have hmul := OrderedCommRing.mul_le_mul_of_nonneg_left hres_le
    (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
  have h2 : ((1 : R) + 1) * mhdResEnergy z = fieldDot z.u z.u + fieldDot z.b z.b := by
    unfold mhdResEnergy; rw [← CommRing.mul_assoc, mul_two_inv_cancel, CommRing.one_mul]
  rw [h2] at hmul; exact hmul

/-- Theorem B8: Global-in-time non-blow-up certificate for valid MHD LES trajectories. -/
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
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0 := by
  have hinv : ∀ n : Nat,
      mhdTotalEnergy (traj n) ≤ mhdTotalEnergy (traj 0) ∧
      mhdLedgerEnergy (traj n) = mhdLedgerEnergy (traj 0) ∧
      (∀ x, 0 ≤ (traj n).eSgs x) ∧
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0 := by
    intro n; induction n with
    | zero => exact ⟨OrderedCommRing.le_refl _, rfl, he0, hdivU0, hdivB0⟩
    | succ k ih =>
      have hs := hstep k ih.2.2.1 ih.2.2.2.1 ih.2.2.2.2
      exact ⟨OrderedCommRing.le_trans hs.energy_noninc ih.1,
             hs.ledger_eq.trans ih.2.1, hs.esgs_nonneg, hs.divspec_u_zero, hs.divspec_b_zero⟩
  intro n; obtain ⟨hE, hL, he, hdu, hdb⟩ := hinv n
  exact ⟨OrderedCommRing.le_trans (kin_le_two_total (traj n) he)
           (OrderedCommRing.mul_le_mul_of_nonneg_left hE
             (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)),
         hL, he, hdu, hdb⟩

/-- Concrete 4-stage hybrid composition theorem chaining `(S1) → (S2a) → (S2b) → (S3) → (S4)`. -/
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
    (hSolBu : ∀ k : Fin N, V_fd.divOp (fun a i => Bu ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0)
    (hSolBb : ∀ k : Fin N, V_fd.divOp (fun a i => Bb ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0)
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
    ValidMhdStep divSpec z z4 := by
  have he1 : ∀ x, 0 ≤ z1.eSgs x := by rw [hS1.2.1]; exact he
  have h23 := mhd_reservoir_first_second_law_discrete hN V_fd τ dxInv M_max hτ hMnn hCurlBound
    z1 he1 Bu Bb hSolBu hSolBb r hr BfU BfB hTrU hTrB
  have he2b : ∀ x, 0 ≤ z2b.eSgs x := by rw [hS2b.2.1]; exact h23.2.1
  have h3 := mhdS3_step_props V_fd τ dxInv M_max hτ hMnn hCurlBound BfU BfB hTrU hTrB z2b he2b
  let z3 := mhdS3LocalDissStep V_fd τ dxInv M_max BfU BfB z2b
  have hE3 : mhdTotalEnergy z3 = mhdTotalEnergy z :=
    h3.1.trans (hS2b.1.trans (h23.1.trans hS1.1))
  have hqmol3 : z3.qMol = z.qMol := hS2b.2.2.1.trans hS1.2.2.1
  have hqfilt3 : z3.qFilt = z.qFilt := hS2b.2.2.2.trans hS1.2.2.2.1
  have hL : mhdLedgerEnergy z4 = mhdLedgerEnergy z := by
    rw [hS4.1]; unfold mhdLedgerEnergy; rw [hE3, hqmol3, hqfilt3]
  have hqm_le : z.qMol ≤ z4.qMol := by rw [← hqmol3]; exact hS4.2.2.1
  have hqf_le : z.qFilt ≤ z4.qFilt := by rw [← hqfilt3]; exact hS4.2.2.2.1
  have hE4_le : mhdTotalEnergy z4 ≤ mhdTotalEnergy z := by
    rw [← OrderedCommRing.sub_nonneg]
    have hdiff : mhdTotalEnergy z - mhdTotalEnergy z4 = (z4.qMol - z.qMol) + (z4.qFilt - z.qFilt) := by
      have hl : mhdTotalEnergy z4 + z4.qMol + z4.qFilt = mhdTotalEnergy z + z.qMol + z.qFilt := hL
      calc mhdTotalEnergy z - mhdTotalEnergy z4
          = (mhdTotalEnergy z + z.qMol + z.qFilt) - (mhdTotalEnergy z4 + z.qMol + z.qFilt) := by cring
        _ = (mhdTotalEnergy z4 + z4.qMol + z4.qFilt) - (mhdTotalEnergy z4 + z.qMol + z.qFilt) := by rw [← hl]
        _ = (z4.qMol - z.qMol) + (z4.qFilt - z.qFilt) := by cring
    rw [hdiff]
    exact OrderedCommRing.add_nonneg (OrderedCommRing.sub_nonneg.mpr hqm_le)
      (OrderedCommRing.sub_nonneg.mpr hqf_le)
  exact ⟨hE4_le, hL, by rw [hS4.2.1]; exact h3.2.2.1, hqm_le, hqf_le, hS4.2.2.2.2.1, hS4.2.2.2.2.2⟩

/-- Theorem B8c: Instantiated global-in-time non-blow-up for the hybrid 4-stage stepper. -/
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
    (hSolBu : ∀ n k, V_fd.divOp (fun a i => Bu n ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0)
    (hSolBb : ∀ n k, V_fd.divOp (fun a i => Bb n ⟨a.val * N + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0)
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
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0 :=
  mhd_les_global_non_blowup divSpec traj he0 hdivU0 hdivB0
    (fun n hen _ _ =>
      mhd_full_4stage_valid hN V_fd divSpec τ dxInv M_max hτ hMnn hCurlBound
        (traj n) (s1 n) (s2b n) (traj (n + 1)) hen (hS1 n)
        (Bu n) (Bb n) (hSolBu n) (hSolBb n) (r n) (hr n) (hS2b n)
        (BfU n) (BfB n) (hTrU n) (hTrB n) (hS4 n))

/-- Theorem B8b: Forced MHD LES finite-horizon linear `O(T_n)` power-input energy budget.
    (Strictly finite-horizon linear bound, NOT a time-uniform absorbing ball.) -/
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
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0 := by
  have hinv : ∀ n : Nat,
      mhdTotalEnergy (traj n) ≤ mhdTotalEnergy (traj 0) + finSum n (fun k => pIn k.val * τ) ∧
      (∀ x, 0 ≤ (traj n).eSgs x) ∧
      divSpec (traj n).u = (fun _ => 0) ∧ divSpec (traj n).b = fun _ => 0 := by
    intro n; induction n with
    | zero =>
      simp only [finSum, CommRing.add_zero]
      exact ⟨OrderedCommRing.le_refl _, he0, hdivU0, hdivB0⟩
    | succ k ih =>
      have hs := hstep k
      have hle := OrderedCommRing.le_trans hs.1 (OrderedCommRing.add_le_add_right ih.1 (pIn k * τ))
      have hrhs : mhdTotalEnergy (traj 0) + finSum k (fun j => pIn j.val * τ) + pIn k * τ =
          mhdTotalEnergy (traj 0) + finSum (k + 1) (fun j => pIn j.val * τ) := by
        rw [finSum_snoc k (fun j => pIn j.val * τ)]; cring
      rw [hrhs] at hle; exact ⟨hle, hs.2.1, hs.2.2.1, hs.2.2.2⟩
  intro n; obtain ⟨hE, he, hdu, hdb⟩ := hinv n
  exact ⟨OrderedCommRing.le_trans (kin_le_two_total (traj n) he)
           (OrderedCommRing.mul_le_mul_of_nonneg_left hE
             (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)),
         he, hdu, hdb⟩

/-! ### B9: Reversible Backscatter & Casimir-Neutrality Scope (`S2b` vs `S2a`) -/

/-- Theorem B9a: Helicity/Casimir neutrality holds strictly for `rank2CayleyStep` (`S2b`)
    on the Casimir-orthogonal subspace (`⟨∇C, x⟩ = 0 ∧ ⟨∇C, y⟩ = 0`). -/
theorem mhd_reversible_backscatter_helicity_neutral {R : Type u} [OrderedField R] {M : Nat}
    (τ : R) (x y z gradC : Vec R M) (hOrth : dotVec x y = 0)
    (hCx : dotVec gradC x = 0) (hCy : dotVec gradC y = 0) :
    let z' := rank2CayleyStep τ x y z
    dotVec z' z' = dotVec z z ∧ dotVec gradC z' = dotVec gradC z := by
  refine ⟨rank2Cayley_norm_preserving τ x y z hOrth, ?_⟩
  unfold rank2CayleyStep; dsimp only
  rw [dotVec_add_r, dotVec_add_r, dotVec_smul_r, dotVec_smul_r, hCx, hCy]; cring

/-- Theorem B9b: Concrete `RatQ` witnesses proving strict indefinite local backscatter for
    both `(a) S2a skewRelaxRK2` (`Z=(1,0,2,0) ↦ (5/3,0,2/3,-4/3)`) and
    `(b) S2b rank2CayleyStep` (`zR=(1,0,0,2) ↦ (11/5,0,0,2/5)`, `zC=(2,0,1) ↦ (6/5,-8/5,1)`). -/
theorem mhd_backscatter_witness_ratQ :
    let two : RatQ := 1 + 1
    let A_w : Mat RatQ 4 4 := fun i j =>
      if (i.val = 0 ∧ (j.val = 2 ∨ j.val = 3)) then 1
      else if ((i.val = 2 ∨ i.val = 3) ∧ j.val = 0) then -1 else 0
    let Z_w : Vec RatQ 4 := fun i => if i.val = 0 then 1 else if i.val = 2 then two else 0
    let Z_w' := skewRelaxRK2 1 A_w Z_w
    dotVec Z_w' Z_w' = dotVec Z_w Z_w ∧
    Z_w' ⟨0, by decide⟩ * Z_w' ⟨0, by decide⟩ > Z_w ⟨0, by decide⟩ * Z_w ⟨0, by decide⟩ ∧
    let xR : Vec RatQ 4 := fun i => if i.val = 0 then 1 else 0
    let yR : Vec RatQ 4 := fun i => if i.val = 3 then 1 else 0
    let zR : Vec RatQ 4 := fun i => if i.val = 0 then 1 else if i.val = 3 then two else 0
    let zR' := rank2CayleyStep 1 xR yR zR
    dotVec zR' zR' = dotVec zR zR ∧
    zR' ⟨0, by decide⟩ * zR' ⟨0, by decide⟩ > zR ⟨0, by decide⟩ * zR ⟨0, by decide⟩ ∧
    let xC : Vec RatQ 3 := fun i => if i.val = 0 then 1 else 0
    let yC : Vec RatQ 3 := fun i => if i.val = 1 then 1 else 0
    let zC : Vec RatQ 3 := fun i => if i.val = 0 then two else if i.val = 2 then 1 else 0
    let zC' := rank2CayleyStep 1 xC yC zC
    dotVec zC' zC' = dotVec zC zC ∧
    zC' ⟨0, by decide⟩ * zC' ⟨0, by decide⟩ < zC ⟨0, by decide⟩ * zC ⟨0, by decide⟩ ∧
    zC' ⟨1, by decide⟩ * zC' ⟨1, by decide⟩ > zC ⟨1, by decide⟩ * zC ⟨1, by decide⟩ := by
  intro two A_w Z_w Z_w'
  let xR : Vec RatQ 4 := fun i => if i.val = 0 then 1 else 0
  let yR : Vec RatQ 4 := fun i => if i.val = 3 then 1 else 0
  let zR : Vec RatQ 4 := fun i => if i.val = 0 then 1 else if i.val = 3 then two else 0
  let zR' := rank2CayleyStep 1 xR yR zR
  let xC : Vec RatQ 3 := fun i => if i.val = 0 then 1 else 0
  let yC : Vec RatQ 3 := fun i => if i.val = 1 then 1 else 0
  let zC : Vec RatQ 3 := fun i => if i.val = 0 then two else if i.val = 2 then 1 else 0
  let zC' := rank2CayleyStep 1 xC yC zC
  let three : RatQ := two + 1
  let four : RatQ := two * two
  let five : RatQ := three + two
  let nine : RatQ := three * three
  have h1pos : (0 : RatQ) < 1 := OrderedCommRing.zero_lt_one
  have h2pos : (0 : RatQ) < two := OrderedCommRing.zero_lt_two
  have h3pos : (0 : RatQ) < three := OrderedCommRing.add_pos h2pos h1pos
  have h5pos : (0 : RatQ) < five := OrderedCommRing.add_pos h3pos h2pos
  have h2ne : two ≠ 0 := two_ne_zero_ord
  have h3ne : three ≠ 0 := OrderedCommRing.ne_of_gt h3pos
  have h4ne : four ≠ 0 := OrderedCommRing.ne_of_gt (mul_pos_of_pos h2pos h2pos)
  have h5ne : five ≠ 0 := OrderedCommRing.ne_of_gt h5pos
  have h9ne : nine ≠ 0 := OrderedCommRing.ne_of_gt (mul_pos_of_pos h3pos h3pos)
  have h9pos : (0 : RatQ) < nine := mul_pos_of_pos h3pos h3pos
  -- (a) S2a skewRelaxRK2 witness: Z=(1,0,2,0) ↦ (5/3,0,2/3,-4/3)
  have hAskew : IsSkew A_w := by
    intro i j
    have h4 : ∀ k : Fin 4, k.val = 0 ∨ k.val = 1 ∨ k.val = 2 ∨ k.val = 3 := by intro k; omega
    rcases h4 i with hi | hi | hi | hi <;> rcases h4 j with hj | hj | hj | hj <;>
      simp only [A_w, hi, hj, and_self, and_true, and_false, true_and, false_and,
                 or_self, or_true, or_false, true_or, false_or, ↓reduceIte,
                 CommRing.neg_zero, CommRing.neg_neg]
    all_goals first | rfl | exact (CommRing.neg_neg 1).symm | exact CommRing.neg_zero.symm
  have hZw_norm := skewRelaxRK2_norm_preserving 1 A_w hAskew Z_w
  have hZw0 : Z_w' ⟨0, by decide⟩ = OrderedField.div five three := by
    have hv1_0 : matVec A_w Z_w ⟨0, by decide⟩ = two := by
      unfold matVec; rw [finSum_4_eq]; dsimp only [A_w, Z_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hv1_1 : matVec A_w Z_w ⟨1, by decide⟩ = 0 := by
      unfold matVec; rw [finSum_4_eq]; dsimp only [A_w, Z_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hv1_2 : matVec A_w Z_w ⟨2, by decide⟩ = -1 := by
      unfold matVec; rw [finSum_4_eq]; dsimp only [A_w, Z_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hv1_3 : matVec A_w Z_w ⟨3, by decide⟩ = -1 := by
      unfold matVec; rw [finSum_4_eq]; dsimp only [A_w, Z_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hn1 : dotVec (matVec A_w Z_w) (matVec A_w Z_w) = two * three := by
      unfold dotVec; rw [finSum_4_eq, hv1_0, hv1_1, hv1_2, hv1_3]; simp only [two, three]; cring
    have hv2_0 : matVec A_w (matVec A_w Z_w) ⟨0, by decide⟩ = -two := by
      change finSum 4 (fun j => A_w ⟨0, by decide⟩ j * matVec A_w Z_w j) = -two
      rw [finSum_4_eq]; dsimp only [A_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      rw [hv1_2, hv1_3]; simp only [two]; cring
    have hv2_1 : matVec A_w (matVec A_w Z_w) ⟨1, by decide⟩ = 0 := by
      change finSum 4 (fun j => A_w ⟨1, by decide⟩ j * matVec A_w Z_w j) = 0
      rw [finSum_4_eq]; dsimp only [A_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hv2_2 : matVec A_w (matVec A_w Z_w) ⟨2, by decide⟩ = -two := by
      change finSum 4 (fun j => A_w ⟨2, by decide⟩ j * matVec A_w Z_w j) = -two
      rw [finSum_4_eq]; dsimp only [A_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      rw [hv1_0]; cring
    have hv2_3 : matVec A_w (matVec A_w Z_w) ⟨3, by decide⟩ = -two := by
      change finSum 4 (fun j => A_w ⟨3, by decide⟩ j * matVec A_w Z_w j) = -two
      rw [finSum_4_eq]; dsimp only [A_w]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      rw [hv1_0]; cring
    have hn2 : dotVec (matVec A_w (matVec A_w Z_w)) (matVec A_w (matVec A_w Z_w)) = four * three := by
      unfold dotVec; rw [finSum_4_eq, hv2_0, hv2_1, hv2_2, hv2_3]; simp only [two, three, four]; cring
    have hden : two * three + OrderedField.inv four * (1 * 1) * (four * three) = nine := by
      calc two * three + OrderedField.inv four * (1 * 1) * (four * three)
          = two * three + (OrderedField.inv four * four) * three := by cring
        _ = two * three + 1 * three := by rw [OrderedField.inv_mul_cancel h4ne]
        _ = nine := by simp only [two, three, nine]; cring
    have hγ : OrderedField.div (two * three) nine = OrderedField.div two three :=
      div_eq_div_of_cross h9ne h3ne (by simp only [two, three, nine]; cring)
    have hst : (1 : RatQ) * two + OrderedField.inv two * (1 * 1) * (-two) = 1 := by
      calc (1 : RatQ) * two + OrderedField.inv two * (1 * 1) * (-two)
          = two - OrderedField.inv two * two := by cring
        _ = two - 1 := by rw [two_inv_mul_cancel]
        _ = 1 := by simp only [two]; cring
    change skewRelaxRK2 1 A_w Z_w ⟨0, by decide⟩ = _
    unfold skewRelaxRK2
    rw [hn1, hn2, if_neg (OrderedCommRing.ne_of_gt (mul_pos_of_pos h2pos h3pos))]
    change 1 + OrderedField.div (two * three) (two * three + OrderedField.inv four * (1 * 1) * (four * three)) *
        (1 * matVec A_w Z_w ⟨0, by decide⟩ + OrderedField.inv two * (1 * 1) * matVec A_w (matVec A_w Z_w) ⟨0, by decide⟩) = _
    rw [hden, hγ, hv1_0, hv2_0, hst, CommRing.mul_one]
    calc (1 : RatQ) + OrderedField.div two three
        = OrderedField.div three three + OrderedField.div two three := by rw [OrderedField.div_self h3ne]
      _ = OrderedField.div five three := by rw [OrderedField.div_add_div_same]
  have hZw0_gt : Z_w' ⟨0, by decide⟩ * Z_w' ⟨0, by decide⟩ > Z_w ⟨0, by decide⟩ * Z_w ⟨0, by decide⟩ := by
    rw [hZw0]
    have hz : Z_w ⟨0, by decide⟩ * Z_w ⟨0, by decide⟩ = 1 := CommRing.one_mul (1 : RatQ)
    rw [hz]
    have h1lt : (1 : RatQ) < OrderedField.div five three := by
      rw [← OrderedField.div_self h3ne]; apply div_lt_div_of_pos h3pos h3pos
      rw [← OrderedCommRing.sub_pos]
      have hd : five * three - three * three = two * three := by simp only [five, three, two]; cring
      rw [hd]; exact mul_pos_of_pos h2pos h3pos
    have hsq := OrderedCommRing.mul_lt_mul_of_pos_right h1lt (OrderedCommRing.lt_trans h1pos h1lt)
    rw [CommRing.one_mul] at hsq; exact OrderedCommRing.lt_trans h1lt hsq
  -- Shared 5/4 denominator helper for (b) and (b')
  have hden54 : (1 : RatQ) + (1 * OrderedField.inv two) * (1 * OrderedField.inv two) * (1 * 1) =
      OrderedField.div five four := by
    have hinv_sq : OrderedField.inv two * OrderedField.inv two = OrderedField.inv four :=
      (OrderedField.inv_mul_mul_inv two two h2ne h2ne).symm
    calc (1 : RatQ) + (1 * OrderedField.inv two) * (1 * OrderedField.inv two) * (1 * 1)
        = OrderedField.div four four + OrderedField.div 1 four := by
            rw [OrderedField.div_self h4ne]
            simp only [OrderedField.div, CommRing.one_mul, CommRing.mul_one]
            rw [hinv_sq]
      _ = OrderedField.div five four := by
            rw [OrderedField.div_add_div_same]
            have h41 : four + 1 = five := by simp only [five, four, three, two]; cring
            rw [h41]
  have hdInv45 : OrderedField.inv (OrderedField.div five four) = OrderedField.div four five := by
    have hd_ne := OrderedCommRing.ne_of_gt
      (mul_pos_of_pos h5pos (OrderedField.inv_pos (mul_pos_of_pos h2pos h2pos)))
    have hmul : OrderedField.div four five * OrderedField.div five four = 1 := by
      simp only [OrderedField.div]
      calc _ = (OrderedField.inv five * five) * (OrderedField.inv four * four) := by cring
        _ = 1 := by rw [OrderedField.inv_mul_cancel h5ne, OrderedField.inv_mul_cancel h4ne, CommRing.one_mul]
    calc OrderedField.inv (OrderedField.div five four)
        = (OrderedField.div four five * OrderedField.div five four) *
            OrderedField.inv (OrderedField.div five four) := by rw [hmul, CommRing.one_mul]
      _ = OrderedField.div four five *
            (OrderedField.inv (OrderedField.div five four) * OrderedField.div five four) := by cring
      _ = OrderedField.div four five := by
            rw [show OrderedField.inv (OrderedField.div five four) * OrderedField.div five four = 1 from
                  OrderedField.inv_mul_cancel hd_ne, CommRing.mul_one]
  -- (b) S2b rank2CayleyStep witness (zR)
  have hOrthR : dotVec xR yR = 0 := by
    unfold dotVec; rw [finSum_4_eq]; dsimp only [xR, yR]
    repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
    cring
  have hzR_norm := rank2Cayley_norm_preserving 1 xR yR zR hOrthR
  have hzR0 : zR' ⟨0, by decide⟩ = OrderedField.div (five + five + 1) five := by
    have ha : dotVec xR xR = 1 := by
      unfold dotVec; rw [finSum_4_eq]; dsimp only [xR]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hb : dotVec yR yR = 1 := by
      unfold dotVec; rw [finSum_4_eq]; dsimp only [yR]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hp : dotVec xR zR = 1 := by
      unfold dotVec; rw [finSum_4_eq]; dsimp only [xR, zR]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hq : dotVec yR zR = two := by
      unfold dotVec; rw [finSum_4_eq]; dsimp only [yR, zR]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    change rank2CayleyStep 1 xR yR zR ⟨0, by decide⟩ = _
    unfold rank2CayleyStep; rw [ha, hb, hp, hq]
    change 1 + ((two * (1 * OrderedField.inv two) *
        OrderedField.inv (1 + (1 * OrderedField.inv two) * (1 * OrderedField.inv two) * (1 * 1))) *
        (two - 1 * OrderedField.inv two * 1 * 1)) * 1 + _ * 0 = _
    rw [hden54, hdInv45]
    simp only [CommRing.mul_zero, CommRing.add_zero, CommRing.mul_one, CommRing.one_mul]
    rw [show two * OrderedField.inv two = 1 from mul_two_inv_cancel, CommRing.one_mul]
    have hprod : OrderedField.div four five * (two - OrderedField.inv two) =
        OrderedField.div (five + 1) five := by
      simp only [OrderedField.div]
      calc four * OrderedField.inv five * (two - OrderedField.inv two)
          = (two * two * two - two * (two * OrderedField.inv two)) * OrderedField.inv five := by
              simp only [four]; cring
        _ = (five + 1) * OrderedField.inv five := by
              rw [show two * OrderedField.inv two = 1 from mul_two_inv_cancel]
              exact congrArg (· * OrderedField.inv five) (by simp only [five, three, two]; cring)
    rw [hprod]
    calc (1 : RatQ) + OrderedField.div (five + 1) five
        = OrderedField.div five five + OrderedField.div (five + 1) five := by
            rw [OrderedField.div_self h5ne]
      _ = OrderedField.div (five + five + 1) five := by
            rw [OrderedField.div_add_div_same, ← CommRing.add_assoc]
  have hzR0_gt : zR' ⟨0, by decide⟩ * zR' ⟨0, by decide⟩ > zR ⟨0, by decide⟩ * zR ⟨0, by decide⟩ := by
    rw [hzR0]
    have hz : zR ⟨0, by decide⟩ * zR ⟨0, by decide⟩ = 1 := CommRing.one_mul (1 : RatQ)
    rw [hz]
    have h1lt : (1 : RatQ) < OrderedField.div (five + five + 1) five := by
      rw [← OrderedField.div_self h5ne]; apply div_lt_div_of_pos h5pos h5pos
      rw [← OrderedCommRing.sub_pos]
      have hd : (five + five + 1) * five - five * five = (five + 1) * five := by cring
      have h55 : (OrderedField.div five five : RatQ) = 1 := OrderedField.div_self h5ne
      rw [h55, hd]; exact mul_pos_of_pos (OrderedCommRing.add_pos h5pos h1pos) h5pos
    have hsq := OrderedCommRing.mul_lt_mul_of_pos_right h1lt (OrderedCommRing.lt_trans h1pos h1lt)
    rw [CommRing.one_mul] at hsq; exact OrderedCommRing.lt_trans h1lt hsq
  -- (b') S2b rank2CayleyStep cross-scale witness (zC)
  have hOrthC : dotVec xC yC = 0 := by
    unfold dotVec; rw [finSum_3_012]; dsimp only [xC, yC]
    repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
    cring
  have hzC_norm := rank2Cayley_norm_preserving 1 xC yC zC hOrthC
  have hzC0 : zC' ⟨0, by decide⟩ = OrderedField.div (five + 1) five := by
    have ha : dotVec xC xC = 1 := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [xC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hb : dotVec yC yC = 1 := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [yC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hp : dotVec xC zC = two := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [xC, zC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hq : dotVec yC zC = 0 := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [yC, zC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    change rank2CayleyStep 1 xC yC zC ⟨0, by decide⟩ = _
    unfold rank2CayleyStep; rw [ha, hb, hp, hq]
    change two + ((two * (1 * OrderedField.inv two) *
        OrderedField.inv (1 + (1 * OrderedField.inv two) * (1 * OrderedField.inv two) * (1 * 1))) *
        (0 - 1 * OrderedField.inv two * 1 * two)) * 1 + _ * 0 = _
    rw [hden54, hdInv45]
    simp only [CommRing.mul_zero, CommRing.add_zero, CommRing.mul_one, CommRing.one_mul]
    rw [show two * OrderedField.inv two = 1 from mul_two_inv_cancel,
        show OrderedField.inv two * two = 1 from two_inv_mul_cancel, CommRing.one_mul]
    calc two + OrderedField.div four five * (0 - 1)
        = two * (OrderedField.inv five * five) - four * OrderedField.inv five := by
            rw [OrderedField.inv_mul_cancel h5ne]; simp only [OrderedField.div]; cring
      _ = (five + 1) * OrderedField.inv five := by
            simp only [five, four, three, two]; cring
  have hzC1 : zC' ⟨1, by decide⟩ = -(OrderedField.div (two * four) five) := by
    have ha : dotVec xC xC = 1 := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [xC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hb : dotVec yC yC = 1 := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [yC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hp : dotVec xC zC = two := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [xC, zC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    have hq : dotVec yC zC = 0 := by
      unfold dotVec; rw [finSum_3_012]; dsimp only [yC, zC]
      repeat' (first | rw [if_pos (by decide)] | rw [if_neg (by decide)])
      cring
    change rank2CayleyStep 1 xC yC zC ⟨1, by decide⟩ = _
    unfold rank2CayleyStep; rw [ha, hb, hp, hq]
    change 0 + _ * 0 + (-((two * (1 * OrderedField.inv two) *
        OrderedField.inv (1 + (1 * OrderedField.inv two) * (1 * OrderedField.inv two) * (1 * 1))) *
        (two + 1 * OrderedField.inv two * 1 * 0))) * 1 = _
    rw [hden54, hdInv45, CommRing.mul_zero, CommRing.add_zero, CommRing.zero_add,
        CommRing.mul_one, CommRing.mul_zero, CommRing.add_zero, CommRing.one_mul,
        mul_two_inv_cancel, CommRing.one_mul]
    simp only [OrderedField.div]; cring
  have hzC0_lt : zC' ⟨0, by decide⟩ * zC' ⟨0, by decide⟩ < zC ⟨0, by decide⟩ * zC ⟨0, by decide⟩ := by
    rw [hzC0]
    have hpos_val := mul_pos_of_pos (OrderedCommRing.add_pos h5pos h1pos) (OrderedField.inv_pos h5pos)
    have hlt2 : OrderedField.div (five + 1) five < two := by
      have h2eq : two = OrderedField.div (two * five) five := by
        simp only [OrderedField.div]
        calc two = two * (OrderedField.inv five * five) := by
                rw [OrderedField.inv_mul_cancel h5ne, CommRing.mul_one]
          _ = two * five * OrderedField.inv five := by cring
      rw [h2eq]; apply div_lt_div_of_pos h5pos h5pos; rw [← OrderedCommRing.sub_pos]
      have hd : two * five * five - (five + 1) * five = four * five := by
        simp only [five, four, three, two]; cring
      rw [hd]; exact mul_pos_of_pos (mul_pos_of_pos h2pos h2pos) h5pos
    have hz : zC ⟨0, by decide⟩ * zC ⟨0, by decide⟩ = two * two := rfl
    rw [hz]
    exact OrderedCommRing.lt_trans
      (OrderedCommRing.mul_lt_mul_of_pos_right hlt2 hpos_val)
      (OrderedCommRing.mul_lt_mul_of_pos_left hlt2 h2pos)
  have hzC1_gt : zC' ⟨1, by decide⟩ * zC' ⟨1, by decide⟩ > zC ⟨1, by decide⟩ * zC ⟨1, by decide⟩ := by
    rw [hzC1]
    have hz : zC ⟨1, by decide⟩ * zC ⟨1, by decide⟩ = 0 := CommRing.zero_mul (0 : RatQ)
    rw [hz]
    apply OrderedCommRing.sq_pos_of_ne_zero
    intro h0
    have hpos := mul_pos_of_pos (mul_pos_of_pos h2pos (mul_pos_of_pos h2pos h2pos))
      (OrderedField.inv_pos h5pos)
    have h2 := congrArg Neg.neg h0
    simp only [CommRing.neg_neg, CommRing.neg_zero] at h2
    exact OrderedCommRing.ne_of_gt hpos h2
  exact ⟨hZw_norm, hZw0_gt, hzR_norm, hzR0_gt, hzC_norm, hzC0_lt, hzC1_gt⟩

/-! ### Constructive `RatQ` Non-Vacuity Witnesses for All Structures in `Domain.MHD` -/

/-- Non-vacuous `DiscreteVecCalc RatQ 4` witness (`Dx = centralDiff1D ≠ 0`, `Dy = Dz = 0`). -/
def discreteVecCalc_witness_ratQ : DiscreteVecCalc RatQ 4 :=
  mkDiscreteVecCalc
    (centralDiff1D (by decide : 0 < 4) 1) (fun _ _ => 0) (fun _ _ => 0)
    (centralDiff1D_isSkew (by decide : 0 < 4) 1)
    (fun _ _ => by cring) (fun _ _ => by cring)
    (by funext i j; unfold matMul; rw [finSum_eq_zero_of_fn (fun _ => by cring),
          finSum_eq_zero_of_fn (fun _ => by cring)])
    (by funext i j; unfold matMul; exact Eq.trans (finSum_eq_zero_of_fn (fun _ => by cring))
          (finSum_eq_zero_of_fn (fun _ => by cring)).symm)
    (by funext i j; unfold matMul; rw [finSum_eq_zero_of_fn (fun _ => by cring),
          finSum_eq_zero_of_fn (fun _ => by cring)])

/-- Non-vacuous `MhdState RatQ 4` witness with non-zero `(u, b)` and strictly positive `eSgs`. -/
def mhdState_witness_ratQ : MhdState RatQ 4 where
  u a i := if a.val = 1 ∧ i.val = 0 then 1 else 0
  b a i := if a.val = 2 ∧ i.val = 0 then 1 else 0
  eSgs _ := 1
  qMol := 0
  qFilt := 0

/-- Non-vacuous `ValidMhdStep` witness instantiated via `mhd_full_4stage_valid` on `N = 4`. -/
theorem validMhdStep_witness_ratQ :
    ∃ (z z' : MhdState RatQ 4),
      ValidMhdStep discreteVecCalc_witness_ratQ.divOp z z' ∧
      0 < mhdTotalEnergy z := by
  let V := discreteVecCalc_witness_ratQ
  let z0 := mhdState_witness_ratQ
  let Z4 : Mat RatQ 4 4 := fun _ _ => 0
  have hZ4 : ∀ g : Vec RatQ 4, matVec Z4 g = fun _ => 0 := by
    intro g; funext i; unfold matVec; exact finSum_eq_zero_of_fn (fun _ => by cring)
  have hZ4_norm : ∀ g : Vec RatQ 4,
      dotVec (matVec Z4 g) (matVec Z4 g) ≤ ((1 : RatQ) * 1) * dotVec g g := by
    intro g; rw [hZ4, dotVec_zero_l]
    exact mul_nonneg_of_nonneg (OrderedCommRing.sq_nonneg 1) (dotVec_self_nonneg g)
  have hcb : ∀ g : Fin 3 → Vec RatQ 4,
      fieldDot (V.curlOp g) (V.curlOp g) ≤
        (((1 : RatQ) + 1) * ((1 : RatQ) + 1) * (1 * 1)) * fieldDot g g :=
    curl_h_normSq_le (centralDiff1D (by decide : 0 < 4) 1) Z4 Z4 1
      (centralDiff1D_normSq_le (by decide : 0 < 4) 1) hZ4_norm hZ4_norm
  have hZ34_div : ∀ k : Fin 4, V.divOp (fun a i => (fun (_ : Fin (3 * 4)) (_ : Fin 4) => (0 : RatQ))
      ⟨a.val * 4 + i.val, fin3_idx_lt a i⟩ k) = fun _ => 0 :=
    fun _ => divOp_zero V
  let Bf : Fin 4 → Mat RatQ 3 3 := fun _ a c => if a = c then 1 else 0
  let three : RatQ := 1 + 1 + 1
  have hTr : ∀ x : Fin 4,
      finSum 3 (fun a => finSum 3 (fun c => Bf x a c * Bf x a c)) ≤ three := by
    intro x
    have hv : finSum 3 (fun a => finSum 3 (fun c => Bf x a c * Bf x a c)) = three := by
      rw [finSum_3_012, finSum_3_012, finSum_3_012, finSum_3_012]
      have h01 : (⟨0, by decide⟩ : Fin 3) ≠ ⟨1, by decide⟩ := by decide
      have h02 : (⟨0, by decide⟩ : Fin 3) ≠ ⟨2, by decide⟩ := by decide
      have h10 : (⟨1, by decide⟩ : Fin 3) ≠ ⟨0, by decide⟩ := by decide
      have h12 : (⟨1, by decide⟩ : Fin 3) ≠ ⟨2, by decide⟩ := by decide
      have h20 : (⟨2, by decide⟩ : Fin 3) ≠ ⟨0, by decide⟩ := by decide
      have h21 : (⟨2, by decide⟩ : Fin 3) ≠ ⟨1, by decide⟩ := by decide
      simp only [Bf, three, ↓reduceIte, h01, h02, h10, h12, h20, h21,
                 CommRing.one_mul, CommRing.zero_mul, CommRing.add_zero, CommRing.zero_add]
    rw [hv]; exact OrderedCommRing.le_refl _
  let z3 := mhdS3LocalDissStep V 1 1 three Bf Bf z0
  have hdiv_zero_x : ∀ (f : Fin 3 → Vec RatQ 4), f ⟨0, by decide⟩ = (fun _ => 0) →
      V.divOp f = fun _ => 0 := by
    intro f hf; funext i
    change matVec (centralDiff1D (by decide : 0 < 4) 1) (f ⟨0, by decide⟩) i +
           matVec Z4 (f ⟨1, by decide⟩) i + matVec Z4 (f ⟨2, by decide⟩) i = 0
    rw [hf, matVec_zero, hZ4, hZ4]; cring
  have hS2a_id : mhdS2aLocalStep (by decide : 0 < 4) 1 (fun _ _ => 0) (fun _ _ => 0) (fun _ => 0) z0 = z0 := by
    have hv1 : matVec (blockSkewMhd (fun _ _ => (0 : RatQ)) (fun _ _ => (0 : RatQ)))
        (packMhdLocal (by decide : 0 < 4) z0.u z0.b (fun _ => 0)) = fun _ => 0 := by
      funext i; unfold matVec
      exact finSum_eq_zero_of_fn (fun j => by
        unfold blockSkewMhd
        by_cases h1 : i.val < 3 * 4 <;> by_cases h2 : i.val < 6 * 4 <;>
        by_cases g1 : j.val < 3 * 4 <;> by_cases g2 : j.val < 6 * 4 <;>
        by_cases g3 : 6 * 4 ≤ j.val <;> (try omega) <;>
        simp only [h1, h2, g1, g2, g3, ↓reduceDIte] <;> cring)
    have hpk : ∀ idx : Fin (7 * 4),
        skewRelaxRK2 1 (blockSkewMhd (fun _ _ => (0 : RatQ)) (fun _ _ => (0 : RatQ)))
          (packMhdLocal (by decide : 0 < 4) z0.u z0.b (fun _ => 0)) idx =
        packMhdLocal (by decide : 0 < 4) z0.u z0.b (fun _ => 0) idx := by
      intro idx; unfold skewRelaxRK2; rw [hv1, dotVec_zero_l, if_pos rfl]; cring
    unfold mhdS2aLocalStep; dsimp only
    change MhdState.mk _ _ _ z0.qMol z0.qFilt = MhdState.mk z0.u z0.b z0.eSgs z0.qMol z0.qFilt
    congr 1
    · funext a i; rw [hpk]; exact packMhdLocal_u (by decide) z0.u z0.b _ a i
    · funext a i; rw [hpk]; exact packMhdLocal_b (by decide) z0.u z0.b _ a i
    · funext x; rw [hpk, packMhdLocal_r]; cring
  have hvalid : ValidMhdStep V.divOp z0 z3 := by
    have h3nn := OrderedCommRing.le_of_lt
      (OrderedCommRing.add_pos (OrderedCommRing.zero_lt_two (R := RatQ)) OrderedCommRing.zero_lt_one)
    exact mhd_full_4stage_valid (by decide : 0 < 4) V V.divOp 1 1 three
      OrderedCommRing.zero_lt_one h3nn hcb z0 z0 z0 z3
      (fun _ => zero_le_one_ord)
      ⟨rfl, rfl, rfl, rfl,
       hdiv_zero_x z0.u (by funext j; simp [z0, mhdState_witness_ratQ]),
       hdiv_zero_x z0.b (by funext j; simp [z0, mhdState_witness_ratQ])⟩
      (fun _ _ => 0) (fun _ _ => 0) hZ34_div hZ34_div
      (fun _ => 0) (fun _ => by
        rw [CommRing.zero_mul]
        exact mul_nonneg_of_nonneg (OrderedCommRing.le_of_lt OrderedCommRing.zero_lt_two)
                                   zero_le_one_ord)
      (by dsimp only; rw [hS2a_id]; exact ⟨rfl, rfl, rfl, rfl⟩)
      Bf Bf hTr hTr
      ⟨rfl, rfl, OrderedCommRing.le_refl _, OrderedCommRing.le_refl _,
       hdiv_zero_x z3.u (by
         funext j
         change z0.u ⟨0, by decide⟩ j - _ * (matVec Z4 _ j - matVec Z4 _ j) = 0
         rw [hZ4, hZ4]; dsimp only [z0, mhdState_witness_ratQ]
         simp only [show (0 : Nat) ≠ 1 by decide, false_and, ↓reduceIte]
         cring),
       hdiv_zero_x z3.b (by
         funext j
         change z0.b ⟨0, by decide⟩ j - _ * (matVec Z4 _ j - matVec Z4 _ j) = 0
         rw [hZ4, hZ4]; dsimp only [z0, mhdState_witness_ratQ]
         simp only [show (0 : Nat) ≠ 2 by decide, false_and, ↓reduceIte]
         cring)⟩
  refine ⟨z0, z3, hvalid, ?_⟩
  have hsgs_pos : (0 : RatQ) < finSum 4 z0.eSgs := by
    simp only [z0, mhdState_witness_ratQ, finSum, CommRing.add_zero]
    exact OrderedCommRing.add_pos OrderedCommRing.zero_lt_one
      (OrderedCommRing.add_pos OrderedCommRing.zero_lt_one OrderedCommRing.zero_lt_two)
  exact OrderedCommRing.add_pos_of_nonneg_of_pos
    (mul_nonneg_of_nonneg inv_two_nonneg
      (OrderedCommRing.add_nonneg (fieldDot_self_nonneg z0.u) (fieldDot_self_nonneg z0.b)))
    hsgs_pos

end FrontierLab.Domain.MHD
