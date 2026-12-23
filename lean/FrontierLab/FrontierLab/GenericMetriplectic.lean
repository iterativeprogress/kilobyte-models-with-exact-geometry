import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic

/-!
# General Finite-Dimensional GENERIC Metriplectic Theory (`FrontierLab.GenericMetriplectic`)

Core Architecture v2 Module 2 (pure Lean 4 `v4.14.0`, zero Mathlib, zero custom axioms,
100% division-free over any `OrderedCommRing R`).
Covers spec theorems G1a, G1b, G2, G3, G4, G5, G5b, G6, G7, plus concrete `Int` and `RatQ`
non-vacuous witnesses.
-/

namespace FrontierLab.GenericMetriplectic

open FrontierLab

/-- Skew-symmetric matrix predicate `Lᵀ = -L`. -/
def IsSkew {R : Type u} [CommRing R] {n : Nat} (L : Mat R n n) : Prop :=
  ∀ i j, L i j = -(L j i)

/-- Symmetric matrix predicate `Mᵀ = M`. -/
def IsSym {R : Type u} [CommRing R] {n : Nat} (M : Mat R n n) : Prop :=
  ∀ i j, M i j = M j i

/-- Positive semidefinite quadratic form predicate `∀ v, 0 ≤ vᵀ M v`. -/
def IsPSD {R : Type u} [OrderedCommRing R] {n : Nat} (M : Mat R n n) : Prop :=
  ∀ v : Vec R n, 0 ≤ dotVec v (matVec M v)

/-- Finite-dimensional GENERIC state specification `(L, M, ∇E, ∇S)`. -/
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

/-- Continuous-time GENERIC vector field `ż = L ∇E + M ∇S`. -/
def genericRHS {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) : Vec R n :=
  vecAdd (matVec G.L G.gradE) (matVec G.M G.gradS)

private theorem transpose_eq_neg_of_isSkew {R : Type u} [CommRing R] {n : Nat}
    {L : Mat R n n} (hL : IsSkew L) (u : Vec R n) :
    matVec (transpose L) u = fun i => -(matVec L u i) := by
  funext i
  unfold matVec transpose
  rw [← finSum_neg]
  apply finSum_congr
  intro j
  rw [show L j i = -(L i j) by have h := hL i j; rw [h, CommRing.neg_neg], CommRing.neg_mul]

private theorem transpose_eq_self_of_isSym {R : Type u} [CommRing R] {n : Nat}
    {M : Mat R n n} (hM : IsSym M) : transpose M = M := by
  funext i j
  exact (hM i j).symm

/-- **Theorem G1a**: Skew-symmetric quadratic form vanishes identically (division-free). -/
theorem skew_quad_zero {R : Type u} [OrderedCommRing R] {n : Nat}
    {L : Mat R n n} (hL : IsSkew L) (u : Vec R n) :
    dotVec u (matVec L u) = 0 := by
  have hneg : dotVec u (matVec L u) = -(dotVec u (matVec L u)) := by
    calc dotVec u (matVec L u)
        = dotVec (matVec (transpose L) u) u := dotVec_matVec_transpose L u u
      _ = dotVec u (matVec (transpose L) u) := dotVec_comm _ _
      _ = dotVec u (fun i => -(matVec L u i)) := by rw [transpose_eq_neg_of_isSkew hL]
      _ = -(dotVec u (matVec L u)) := by
          unfold dotVec
          rw [← finSum_neg]
          apply finSum_congr; intro i; exact CommRing.mul_neg _ _
  apply two_mul_cancel_ord
  have hl : ((1 : R) + 1) * dotVec u (matVec L u) = 0 := by
    rw [CommRing.right_distrib, CommRing.one_mul]
    calc dotVec u (matVec L u) + dotVec u (matVec L u)
        = dotVec u (matVec L u) + -(dotVec u (matVec L u)) := by rw [← hneg]
      _ = 0 := CommRing.add_right_neg _
  rw [hl, CommRing.mul_zero]

/-- **Theorem G1b** (Division-Free PSD Kernel Lemma over any `OrderedCommRing R`):
    If `M` is symmetric PSD and `vᵀ M v = 0`, then `M v = 0` identically. -/
theorem psd_quad_zero_imp_matVec_zero {R : Type u} [OrderedCommRing R] {n : Nat}
    {M : Mat R n n} (hSym : IsSym M) (hPSD : IsPSD M) {v : Vec R n}
    (h0 : dotVec v (matVec M v) = 0) :
    matVec M v = fun _ => 0 := by
  have hdot_zero : ∀ u : Vec R n, dotVec u (matVec M v) = 0 := by
    intro u
    let two : R := (1 : R) + 1
    let a : R := dotVec u (matVec M u)
    let b : R := dotVec u (matVec M v)
    let c1 : R := two * b
    let c2 : R := -(a + 1)
    let w : Vec R n := vecAdd (vecSmul c1 u) (vecSmul c2 v)
    have hvu : dotVec v (matVec M u) = b := by
      rw [dotVec_matVec_transpose, transpose_eq_self_of_isSym hSym, dotVec_comm]
    have hquad : dotVec w (matVec M w) = -(two * two * (b * b)) := by
      show dotVec (vecAdd (vecSmul c1 u) (vecSmul c2 v))
                  (matVec M (vecAdd (vecSmul c1 u) (vecSmul c2 v))) = _
      rw [matVec_add, matVec_smul, matVec_smul,
          dotVec_add_left, dotVec_add_right, dotVec_add_right,
          dotVec_smul_left, dotVec_smul_left, dotVec_smul_left, dotVec_smul_left,
          dotVec_smul_right, dotVec_smul_right, dotVec_smul_right, dotVec_smul_right]
      change c1 * (c1 * a) + c1 * (c2 * b) + (c2 * (c1 * dotVec v (matVec M u)) +
             c2 * (c2 * dotVec v (matVec M v))) = -(two * two * (b * b))
      rw [hvu, h0]
      simp only [c1, c2, two]
      cring
    have hw_nn : 0 ≤ dotVec w (matVec M w) := hPSD w
    rw [hquad] at hw_nn
    by_cases hb : b = 0
    · exact hb
    · exfalso
      have hb2_pos : 0 < b * b := OrderedCommRing.sq_pos_of_ne_zero hb
      have h4_pos : 0 < two * two :=
        OrderedCommRing.mul_pos OrderedCommRing.zero_lt_two OrderedCommRing.zero_lt_two
      have hp : 0 < two * two * (b * b) := OrderedCommRing.mul_pos h4_pos hb2_pos
      have hn : -(two * two * (b * b)) < 0 := by
        have h := OrderedCommRing.add_lt_add_left hp (-(two * two * (b * b)))
        rwa [CommRing.add_zero, CommRing.add_left_neg] at h
      exact OrderedCommRing.not_le_of_lt hn hw_nn
  funext i
  have h := hdot_zero (basisVec i)
  rwa [dotVec_basisVec] at h

/-- **Theorem G2** (GENERIC First Law — Exact Energy Conservation: `Ė = ⟨∇E, ż⟩ = 0`). -/
theorem generic_first_law {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) :
    dotVec G.gradE (genericRHS G) = 0 := by
  unfold genericRHS
  rw [dotVec_add_right, skew_quad_zero G.skew_L G.gradE, CommRing.zero_add,
      dotVec_matVec_transpose, transpose_eq_self_of_isSym G.sym_M, G.degen_ME,
      dotVec_comm, dotVec_zero_right]

/-- **Theorem G3** (GENERIC Second Law — Entropy Non-Decrease: `Ṡ = ⟨∇S, ż⟩ ≥ 0`). -/
theorem generic_second_law {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) :
    0 ≤ dotVec G.gradS (genericRHS G) := by
  have heq : dotVec G.gradS (genericRHS G) = dotVec G.gradS (matVec G.M G.gradS) := by
    unfold genericRHS
    rw [dotVec_add_right, dotVec_matVec_transpose, transpose_eq_neg_of_isSkew G.skew_L]
    have hLS : (fun i => -(matVec G.L G.gradS i)) = fun _ => 0 := by
      rw [G.degen_LS]; funext i; exact CommRing.neg_zero
    rw [hLS, dotVec_comm, dotVec_zero_right, CommRing.zero_add]
  rw [heq]
  exact G.psd_M G.gradS

/-- **Theorem G4** (Exact Casimir Conservation: `L ∇C = 0 ∧ M ∇C = 0 → Ċ = 0`). -/
theorem generic_casimir_conservation {R : Type u} [OrderedCommRing R] {n : Nat}
    (G : GenericOp R n) (gradC : Vec R n)
    (hLC : matVec G.L gradC = fun _ => 0) (hMC : matVec G.M gradC = fun _ => 0) :
    dotVec gradC (genericRHS G) = 0 := by
  unfold genericRHS
  rw [dotVec_add_right]
  have h1 : dotVec gradC (matVec G.L G.gradE) = 0 := by
    rw [dotVec_matVec_transpose, transpose_eq_neg_of_isSkew G.skew_L, hLC]
    have h0 : (fun _ : Fin n => -(0 : R)) = fun _ => 0 := by funext i; exact CommRing.neg_zero
    rw [h0, dotVec_comm, dotVec_zero_right]
  have h2 : dotVec gradC (matVec G.M G.gradS) = 0 := by
    rw [dotVec_matVec_transpose, transpose_eq_self_of_isSym G.sym_M, hMC,
        dotVec_comm, dotVec_zero_right]
  rw [h1, h2, CommRing.zero_add]

/-- **Theorem G5** (Exact Equilibrium Characterization: `Ṡ = 0 ↔ M ∇S = 0`). -/
theorem generic_equilibrium_iff {R : Type u} [OrderedCommRing R] {n : Nat} (G : GenericOp R n) :
    dotVec G.gradS (genericRHS G) = 0 ↔ matVec G.M G.gradS = fun _ => 0 := by
  have heq : dotVec G.gradS (genericRHS G) = dotVec G.gradS (matVec G.M G.gradS) := by
    unfold genericRHS
    rw [dotVec_add_right, dotVec_matVec_transpose, transpose_eq_neg_of_isSkew G.skew_L]
    have hLS : (fun i => -(matVec G.L G.gradS i)) = fun _ => 0 := by
      rw [G.degen_LS]; funext i; exact CommRing.neg_zero
    rw [hLS, dotVec_comm, dotVec_zero_right, CommRing.zero_add]
  rw [heq]
  constructor
  · exact psd_quad_zero_imp_matVec_zero G.sym_M G.psd_M
  · intro h; rw [h, dotVec_zero_right]

/-- **Theorem G5b** (Strict Entropy Production when `M ∇S ≠ 0`). -/
theorem generic_strict_entropy_pos {R : Type u} [OrderedCommRing R] {n : Nat}
    (G : GenericOp R n) (hne : matVec G.M G.gradS ≠ fun _ => 0) :
    0 < dotVec G.gradS (genericRHS G) :=
  OrderedCommRing.lt_of_le_of_ne (generic_second_law G)
    (fun h0 => hne ((generic_equilibrium_iff G).mp h0.symm))

private theorem finSum_add_split {R : Type u} [CommRing R] (n1 n2 : Nat)
    (f : Fin (n1 + n2) → R) :
    finSum (n1 + n2) f =
      finSum n1 (fun i => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right n1 n2)⟩) +
      finSum n2 (fun j => f ⟨n1 + j.val, Nat.add_lt_add_left j.isLt n1⟩) := by
  induction n1 with
  | zero =>
    have heq : n2 = 0 + n2 := (Nat.zero_add n2).symm
    simp only [finSum, CommRing.zero_add]
    have hsub : ∀ (m : Nat) (g : Fin (0 + m) → R),
        finSum (0 + m) g = finSum m (fun j => g ⟨0 + j.val, Nat.add_lt_add_left j.isLt 0⟩) := by
      intro m g
      induction m with
      | zero => rfl
      | succ k ihk =>
        change g ⟨0, by omega⟩ + finSum (0 + k) (fun t => g t.succ) =
               g ⟨0, by omega⟩ + finSum k (fun j => g ⟨0 + (j.val + 1), by omega⟩)
        congr 1
        exact ihk (fun t => g t.succ)
    exact hsub n2 f
  | succ k ih =>
    have hcast : ∀ (a b : Nat) (hab : a = b) (g : Fin a → R),
        finSum a g = finSum b (fun i => g ⟨i.val, hab ▸ i.isLt⟩) := by
      intro a b hab g; subst hab; rfl
    rw [hcast (k + 1 + n2) ((k + n2) + 1) (by omega) f]
    simp only [finSum]
    have hih := ih (fun i => f ⟨i.val + 1, by omega⟩)
    change f ⟨0, by omega⟩ + finSum (k + n2) (fun i => f ⟨i.val + 1, by omega⟩) =
           (f ⟨0, by omega⟩ + finSum k (fun i => f ⟨i.val + 1, by omega⟩)) +
           finSum n2 (fun j => f ⟨k + 1 + j.val, by omega⟩)
    rw [hih, CommRing.add_assoc]
    congr 2
    apply finSum_congr
    intro j
    congr 1
    apply Fin.ext
    dsimp only
    omega

/-- Block-diagonal matrix builder on `Fin (n1 + n2)`. -/
def blockDiag {R : Type u} [CommRing R] {n1 n2 : Nat}
    (A1 : Mat R n1 n1) (A2 : Mat R n2 n2) : Mat R (n1 + n2) (n1 + n2) :=
  fun i j =>
    if h1 : i.val < n1 then
      if h2 : j.val < n1 then A1 ⟨i.val, h1⟩ ⟨j.val, h2⟩ else 0
    else
      if h2 : j.val < n1 then 0
      else A2 ⟨i.val - n1, by omega⟩ ⟨j.val - n1, by omega⟩

/-- Vector concatenation on `Fin (n1 + n2)`. -/
def vecCat {R : Type u} {n1 n2 : Nat} (u1 : Vec R n1) (u2 : Vec R n2) : Vec R (n1 + n2) :=
  fun i => if h : i.val < n1 then u1 ⟨i.val, h⟩ else u2 ⟨i.val - n1, by omega⟩

private theorem matVec_blockDiag {R : Type u} [CommRing R] {n1 n2 : Nat}
    (A1 : Mat R n1 n1) (A2 : Mat R n2 n2) (v : Vec R (n1 + n2)) :
    matVec (blockDiag A1 A2) v =
      vecCat (matVec A1 (fun i => v ⟨i.val, by omega⟩))
             (matVec A2 (fun j => v ⟨n1 + j.val, by omega⟩)) := by
  funext i
  unfold matVec
  rw [finSum_add_split n1 n2]
  by_cases hi : i.val < n1
  · simp only [vecCat, hi, ↓reduceDIte]
    have hL : finSum n1 (fun k => blockDiag A1 A2 i ⟨k.val, by omega⟩ * v ⟨k.val, by omega⟩) =
              finSum n1 (fun k => A1 ⟨i.val, hi⟩ k * v ⟨k.val, by omega⟩) := by
      apply finSum_congr; intro k
      simp only [blockDiag, hi, k.isLt, ↓reduceDIte]
    have hR : finSum n2 (fun j => blockDiag A1 A2 i ⟨n1 + j.val, by omega⟩ * v ⟨n1 + j.val, by omega⟩) = 0 := by
      calc finSum n2 (fun j => blockDiag A1 A2 i ⟨n1 + j.val, by omega⟩ * v ⟨n1 + j.val, by omega⟩)
          = finSum n2 (fun _ : Fin n2 => (0 : R)) := by
              apply finSum_congr; intro j
              have hn : ¬ (n1 + j.val < n1) := by omega
              simp only [blockDiag, hi, hn, ↓reduceDIte, CommRing.zero_mul]
        _ = 0 := finSum_zero_fn n2
    rw [hL, hR, CommRing.add_zero]
  · simp only [vecCat, hi, ↓reduceDIte]
    have hL : finSum n1 (fun k => blockDiag A1 A2 i ⟨k.val, by omega⟩ * v ⟨k.val, by omega⟩) = 0 := by
      calc finSum n1 (fun k => blockDiag A1 A2 i ⟨k.val, by omega⟩ * v ⟨k.val, by omega⟩)
          = finSum n1 (fun _ : Fin n1 => (0 : R)) := by
              apply finSum_congr; intro k
              simp only [blockDiag, hi, k.isLt, ↓reduceDIte, CommRing.zero_mul]
        _ = 0 := finSum_zero_fn n1
    have hR : finSum n2 (fun j => blockDiag A1 A2 i ⟨n1 + j.val, by omega⟩ * v ⟨n1 + j.val, by omega⟩) =
              finSum n2 (fun j => A2 ⟨i.val - n1, by omega⟩ j * v ⟨n1 + j.val, by omega⟩) := by
      apply finSum_congr; intro j
      have hn : ¬ (n1 + j.val < n1) := by omega
      simp only [blockDiag, hi, hn, ↓reduceDIte]
      have hidx : (⟨n1 + j.val - n1, by omega⟩ : Fin n2) = j := Fin.ext (by dsimp only; omega)
      rw [hidx]
    rw [hL, hR, CommRing.zero_add]

private theorem dotVec_vecCat {R : Type u} [CommRing R] {n1 n2 : Nat}
    (u1 v1 : Vec R n1) (u2 v2 : Vec R n2) :
    dotVec (vecCat u1 u2) (vecCat v1 v2) = dotVec u1 v1 + dotVec u2 v2 := by
  unfold dotVec
  rw [finSum_add_split n1 n2]
  congr 1
  · apply finSum_congr; intro i; simp only [vecCat, i.isLt, ↓reduceDIte]
  · apply finSum_congr; intro j
    have hn : ¬ (n1 + j.val < n1) := by omega
    simp only [vecCat, hn, ↓reduceDIte]
    have hidx : (⟨n1 + j.val - n1, by omega⟩ : Fin n2) = j := Fin.ext (by dsimp only; omega)
    rw [hidx]

/-- **Theorem G6** (Multi-Grade Direct-Sum Composition). -/
def genericDirectSum {R : Type u} [OrderedCommRing R] {n1 n2 : Nat}
    (G1 : GenericOp R n1) (G2 : GenericOp R n2) : GenericOp R (n1 + n2) where
  L := blockDiag G1.L G2.L
  M := blockDiag G1.M G2.M
  gradE := vecCat G1.gradE G2.gradE
  gradS := vecCat G1.gradS G2.gradS
  skew_L := by
    intro i j
    unfold blockDiag
    by_cases hi : i.val < n1 <;> by_cases hj : j.val < n1 <;> simp only [hi, hj, ↓reduceDIte]
    · exact G1.skew_L ⟨i.val, hi⟩ ⟨j.val, hj⟩
    · exact CommRing.neg_zero.symm
    · exact CommRing.neg_zero.symm
    · exact G2.skew_L ⟨i.val - n1, by omega⟩ ⟨j.val - n1, by omega⟩
  sym_M := by
    intro i j
    unfold blockDiag
    by_cases hi : i.val < n1 <;> by_cases hj : j.val < n1 <;> simp only [hi, hj, ↓reduceDIte]
    · exact G1.sym_M ⟨i.val, hi⟩ ⟨j.val, hj⟩
    · exact G2.sym_M ⟨i.val - n1, by omega⟩ ⟨j.val - n1, by omega⟩
  psd_M := by
    intro v
    let v1 : Vec R n1 := fun i => v ⟨i.val, by omega⟩
    let v2 : Vec R n2 := fun j => v ⟨n1 + j.val, by omega⟩
    have hv : v = vecCat v1 v2 := by
      funext i
      by_cases hi : i.val < n1
      · simp only [vecCat, v1, hi, ↓reduceDIte]
      · simp only [vecCat, v2, hi, ↓reduceDIte]
        congr 1; apply Fin.ext; dsimp only; omega
    have hv1 : (fun i : Fin n1 => vecCat v1 v2 ⟨i.val, by omega⟩) = v1 := by
      funext i; simp only [vecCat, i.isLt, ↓reduceDIte]
    have hv2 : (fun j : Fin n2 => vecCat v1 v2 ⟨n1 + j.val, by omega⟩) = v2 := by
      funext j; have hn : ¬ (n1 + j.val < n1) := by omega
      simp only [vecCat, hn, ↓reduceDIte]; congr 1; apply Fin.ext; dsimp only; omega
    rw [hv, matVec_blockDiag, hv1, hv2, dotVec_vecCat]
    exact OrderedCommRing.add_nonneg (G1.psd_M v1) (G2.psd_M v2)
  degen_LS := by
    rw [matVec_blockDiag]
    have h1 : (fun i : Fin n1 => vecCat G1.gradS G2.gradS ⟨i.val, by omega⟩) = G1.gradS := by
      funext i; simp only [vecCat, i.isLt, ↓reduceDIte]
    have h2 : (fun j : Fin n2 => vecCat G1.gradS G2.gradS ⟨n1 + j.val, by omega⟩) = G2.gradS := by
      funext j
      have hn : ¬ (n1 + j.val < n1) := by omega
      simp only [vecCat, hn, ↓reduceDIte]
      congr 1; apply Fin.ext; dsimp only; omega
    rw [h1, h2, G1.degen_LS, G2.degen_LS]
    funext i; by_cases hi : i.val < n1 <;> simp [vecCat, hi]
  degen_ME := by
    rw [matVec_blockDiag]
    have h1 : (fun i : Fin n1 => vecCat G1.gradE G2.gradE ⟨i.val, by omega⟩) = G1.gradE := by
      funext i; simp only [vecCat, i.isLt, ↓reduceDIte]
    have h2 : (fun j : Fin n2 => vecCat G1.gradE G2.gradE ⟨n1 + j.val, by omega⟩) = G2.gradE := by
      funext j
      have hn : ¬ (n1 + j.val < n1) := by omega
      simp only [vecCat, hn, ↓reduceDIte]
      congr 1; apply Fin.ext; dsimp only; omega
    rw [h1, h2, G1.degen_ME, G2.degen_ME]
    funext i; by_cases hi : i.val < n1 <;> simp [vecCat, hi]

theorem generic_direct_sum_laws {R : Type u} [OrderedCommRing R] {n1 n2 : Nat}
    (G1 : GenericOp R n1) (G2 : GenericOp R n2) :
    dotVec (genericDirectSum G1 G2).gradE (genericRHS (genericDirectSum G1 G2)) = 0 ∧
    0 ≤ dotVec (genericDirectSum G1 G2).gradS (genericRHS (genericDirectSum G1 G2)) ∧
    dotVec (genericDirectSum G1 G2).gradS (genericRHS (genericDirectSum G1 G2)) =
      dotVec G1.gradS (genericRHS G1) + dotVec G2.gradS (genericRHS G2) := by
  refine ⟨generic_first_law _, generic_second_law _, ?_⟩
  unfold genericRHS genericDirectSum
  dsimp only
  have hS1 : (fun i : Fin n1 => vecCat G1.gradS G2.gradS ⟨i.val, by omega⟩) = G1.gradS := by
    funext i; simp only [vecCat, i.isLt, ↓reduceDIte]
  have hS2 : (fun j : Fin n2 => vecCat G1.gradS G2.gradS ⟨n1 + j.val, by omega⟩) = G2.gradS := by
    funext j; have hn : ¬ (n1 + j.val < n1) := by omega
    simp only [vecCat, hn, ↓reduceDIte]; congr 1; apply Fin.ext; dsimp only; omega
  have hE1 : (fun i : Fin n1 => vecCat G1.gradE G2.gradE ⟨i.val, by omega⟩) = G1.gradE := by
    funext i; simp only [vecCat, i.isLt, ↓reduceDIte]
  have hE2 : (fun j : Fin n2 => vecCat G1.gradE G2.gradE ⟨n1 + j.val, by omega⟩) = G2.gradE := by
    funext j; have hn : ¬ (n1 + j.val < n1) := by omega
    simp only [vecCat, hn, ↓reduceDIte]; congr 1; apply Fin.ext; dsimp only; omega
  rw [matVec_blockDiag, matVec_blockDiag, hE1, hE2, hS1, hS2]
  have hadd : vecAdd (vecCat (matVec G1.L G1.gradE) (matVec G2.L G2.gradE))
                     (vecCat (matVec G1.M G1.gradS) (matVec G2.M G2.gradS)) =
              vecCat (vecAdd (matVec G1.L G1.gradE) (matVec G1.M G1.gradS))
                     (vecAdd (matVec G2.L G2.gradE) (matVec G2.M G2.gradS)) := by
    funext i; by_cases hi : i.val < n1 <;> simp only [vecAdd, vecCat, hi, ↓reduceDIte]
  rw [hadd, dotVec_vecCat]

private theorem matVec_weightedSum {R : Type u} [CommRing R] {n E : Nat}
    (g : Fin E → R) (As : Fin E → Mat R n n) (v : Vec R n) :
    matVec (fun i j => finSum E (fun e => g e * As e i j)) v =
      fun i => finSum E (fun e => g e * matVec (As e) v i) := by
  funext i
  unfold matVec
  calc finSum n (fun j => finSum E (fun e => g e * As e i j) * v j)
      = finSum n (fun j => finSum E (fun e => (g e * As e i j) * v j)) := by
          apply finSum_congr; intro j; exact (finSum_mul_right E _ _).symm
    _ = finSum E (fun e => finSum n (fun j => (g e * As e i j) * v j)) :=
          finSum_comm n E _
    _ = finSum E (fun e => g e * finSum n (fun j => As e i j * v j)) := by
          apply finSum_congr; intro e
          rw [← finSum_mul_left]
          apply finSum_congr; intro j; exact CommRing.mul_assoc _ _ _

/-- **Theorem G7** (Conservation-Preserving `Operator ⊥ Sparse-Routing` Gate):
    Any non-negative sparse routing `g : Fin E → R` over individually degenerate GENERIC
    operators sharing `(∇E, ∇S)` preserves exact First Law, Second Law, and shared Casimirs. -/
def sparseRoutedGeneric {R : Type u} [OrderedCommRing R] {n E : Nat}
    (experts : Fin E → GenericOp R n) (gradE gradS : Vec R n)
    (hE : ∀ e, (experts e).gradE = gradE) (hS : ∀ e, (experts e).gradS = gradS)
    (g : Fin E → R) (hg : ∀ e, 0 ≤ g e) : GenericOp R n where
  L := fun i j => finSum E (fun e => g e * (experts e).L i j)
  M := fun i j => finSum E (fun e => g e * (experts e).M i j)
  gradE := gradE
  gradS := gradS
  skew_L := by
    intro i j
    rw [← finSum_neg]
    apply finSum_congr; intro e
    rw [(experts e).skew_L i j, CommRing.mul_neg]
  sym_M := by
    intro i j
    apply finSum_congr; intro e
    rw [(experts e).sym_M i j]
  psd_M := by
    intro v
    rw [matVec_weightedSum]
    have heq : dotVec v (fun i => finSum E (fun e => g e * matVec (experts e).M v i)) =
               finSum E (fun e => g e * dotVec v (matVec (experts e).M v)) := by
      unfold dotVec
      calc finSum n (fun i => v i * finSum E (fun e => g e * matVec (experts e).M v i))
          = finSum n (fun i => finSum E (fun e => v i * (g e * matVec (experts e).M v i))) := by
              apply finSum_congr; intro i; exact (finSum_mul_left E _ _).symm
        _ = finSum E (fun e => finSum n (fun i => v i * (g e * matVec (experts e).M v i))) :=
              finSum_comm n E _
        _ = finSum E (fun e => g e * finSum n (fun i => v i * matVec (experts e).M v i)) := by
              apply finSum_congr; intro e
              rw [← finSum_mul_left]
              apply finSum_congr; intro i
              rw [← CommRing.mul_assoc, CommRing.mul_comm (v i) (g e), CommRing.mul_assoc]
    rw [heq]
    exact finSum_nonneg (fun e => OrderedCommRing.mul_nonneg (hg e) ((experts e).psd_M v))
  degen_LS := by
    rw [matVec_weightedSum]
    funext i
    calc finSum E (fun e => g e * matVec (experts e).L gradS i)
        = finSum E (fun _ : Fin E => (0 : R)) := by
            apply finSum_congr; intro e
            rw [← hS e, (experts e).degen_LS]
            exact CommRing.mul_zero (g e)
      _ = 0 := finSum_zero_fn E
  degen_ME := by
    rw [matVec_weightedSum]
    funext i
    calc finSum E (fun e => g e * matVec (experts e).M gradE i)
        = finSum E (fun _ : Fin E => (0 : R)) := by
            apply finSum_congr; intro e
            rw [← hE e, (experts e).degen_ME]
            exact CommRing.mul_zero (g e)
      _ = 0 := finSum_zero_fn E

theorem sparse_routed_generic_laws {R : Type u} [OrderedCommRing R] {n E : Nat}
    (experts : Fin E → GenericOp R n) (gradE gradS : Vec R n)
    (hE : ∀ e, (experts e).gradE = gradE) (hS : ∀ e, (experts e).gradS = gradS)
    (g : Fin E → R) (hg : ∀ e, 0 ≤ g e) :
    let G := sparseRoutedGeneric experts gradE gradS hE hS g hg
    dotVec G.gradE (genericRHS G) = 0 ∧
    0 ≤ dotVec G.gradS (genericRHS G) ∧
    (∀ gradC : Vec R n,
      (∀ e, (matVec (experts e).L gradC = fun _ => 0) ∧ (matVec (experts e).M gradC = fun _ => 0)) →
      dotVec gradC (genericRHS G) = 0) := by
  refine ⟨generic_first_law _, generic_second_law _, ?_⟩
  intro gradC hC
  apply generic_casimir_conservation
  · change matVec (fun i j => finSum E (fun e => g e * (experts e).L i j)) gradC = fun _ => 0
    rw [matVec_weightedSum]; funext i
    calc finSum E (fun e => g e * matVec (experts e).L gradC i)
        = finSum E (fun _ : Fin E => (0 : R)) := by
            apply finSum_congr; intro e; rw [(hC e).1]; exact CommRing.mul_zero (g e)
      _ = 0 := finSum_zero_fn E
  · change matVec (fun i j => finSum E (fun e => g e * (experts e).M i j)) gradC = fun _ => 0
    rw [matVec_weightedSum]; funext i
    calc finSum E (fun e => g e * matVec (experts e).M gradC i)
        = finSum E (fun _ : Fin E => (0 : R)) := by
            apply finSum_congr; intro e; rw [(hC e).2]; exact CommRing.mul_zero (g e)
      _ = 0 := finSum_zero_fn E

/-- Canonical nontrivial 3×3 GENERIC witness builder over any `OrderedCommRing R`. -/
private def mkWitness3 {R : Type u} [OrderedCommRing R] : GenericOp R 3 where
  L := fun i j =>
    match i.val, j.val with
    | 0, 1 => -1
    | 1, 0 => 1
    | _, _ => 0
  M := fun i j =>
    match i.val, j.val with
    | 2, 2 => 1
    | _, _ => 0
  gradE := fun i => if i.val = 0 then 1 else 0
  gradS := fun i => if i.val = 2 then 1 else 0
  skew_L := by
    intro i j
    cases i with | mk iv hi =>
    cases j with | mk jv hj =>
    match iv, jv with
    | 0, 0 => exact CommRing.neg_zero.symm
    | 0, 1 => rfl
    | 0, 2 => exact CommRing.neg_zero.symm
    | 1, 0 => exact (CommRing.neg_neg (1 : R)).symm
    | 1, 1 => exact CommRing.neg_zero.symm
    | 1, 2 => exact CommRing.neg_zero.symm
    | 2, 0 => exact CommRing.neg_zero.symm
    | 2, 1 => exact CommRing.neg_zero.symm
    | 2, 2 => exact CommRing.neg_zero.symm
    | _ + 3, _ => omega
    | _, _ + 3 => omega
  sym_M := by
    intro i j
    cases i with | mk iv hi =>
    cases j with | mk jv hj =>
    match iv, jv with
    | 0, 0 | 0, 1 | 0, 2 | 1, 0 | 1, 1 | 1, 2 | 2, 0 | 2, 1 | 2, 2 => rfl
    | _ + 3, _ => omega
    | _, _ + 3 => omega
  psd_M := by
    intro v
    have heq : dotVec v (matVec (fun i j : Fin 3 =>
        match i.val, j.val with | 2, 2 => (1 : R) | _, _ => 0) v) =
        v ⟨2, by omega⟩ * v ⟨2, by omega⟩ := by
      simp only [dotVec, matVec, finSum, Fin.succ, CommRing.zero_mul, CommRing.one_mul,
                 CommRing.mul_zero, CommRing.zero_add, CommRing.add_zero]
    rw [heq]
    exact OrderedCommRing.sq_nonneg _
  degen_LS := by
    funext i
    cases i with | mk iv hi =>
    match iv with
    | 0 | 1 | 2 =>
      simp only [matVec, finSum, Fin.succ, show (0 : Nat) ≠ 2 by omega,
                 show (0 : Nat) + 1 ≠ 2 by omega, show (0 : Nat) + 1 + 1 = 2 by omega,
                 ↓reduceIte, CommRing.zero_mul, CommRing.mul_zero,
                 CommRing.zero_add, CommRing.add_zero]
    | _ + 3 => omega
  degen_ME := by
    funext i
    cases i with | mk iv hi =>
    match iv with
    | 0 | 1 | 2 =>
      simp only [matVec, finSum, Fin.succ,
                 show (0 : Nat) + 1 ≠ 0 by omega, show (0 : Nat) + 1 + 1 ≠ 0 by omega,
                 ↓reduceIte, CommRing.zero_mul, CommRing.mul_zero,
                 CommRing.one_mul, CommRing.zero_add, CommRing.add_zero]
    | _ + 3 => omega

theorem generic_witness_ratQ : ∃ (G : GenericOp RatQ 3),
    dotVec G.gradE (genericRHS G) = 0 ∧
    0 < dotVec G.gradS (genericRHS G) ∧
    genericRHS G ≠ (fun _ => 0) := by
  refine ⟨mkWitness3, generic_first_law _, ?_, ?_⟩
  · have heq : dotVec (mkWitness3 (R := RatQ)).gradS (genericRHS mkWitness3) = 1 := by
      simp only [mkWitness3, genericRHS, vecAdd, dotVec, matVec, finSum, Fin.succ,
                 show (0 : Nat) ≠ 2 by omega, show (0 : Nat) + 1 ≠ 2 by omega,
                 show (0 : Nat) + 1 ≠ 0 by omega, show (0 : Nat) + 1 + 1 ≠ 0 by omega,
                 ↓reduceIte, CommRing.zero_mul, CommRing.one_mul, CommRing.mul_zero,
                 CommRing.zero_add, CommRing.add_zero]
    rw [heq]; exact OrderedCommRing.zero_lt_one
  · intro h
    have h2 := congrFun h ⟨2, by omega⟩
    have hv : genericRHS (mkWitness3 (R := RatQ)) ⟨2, by omega⟩ = 1 := by
      simp only [mkWitness3, genericRHS, vecAdd, matVec, finSum, Fin.succ,
                 ↓reduceIte, CommRing.zero_mul, CommRing.one_mul, CommRing.mul_zero,
                 CommRing.zero_add, CommRing.add_zero]
    rw [hv] at h2
    exact OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_one h2

theorem generic_witness_int : ∃ (G : GenericOp Int 3),
    dotVec G.gradE (genericRHS G) = 0 ∧
    0 < dotVec G.gradS (genericRHS G) := by
  refine ⟨mkWitness3, generic_first_law _, ?_⟩
  have heq : dotVec (mkWitness3 (R := Int)).gradS (genericRHS mkWitness3) = 1 := by
    simp only [mkWitness3, genericRHS, vecAdd, dotVec, matVec, finSum, Fin.succ,
               show (0 : Nat) ≠ 2 by omega, show (0 : Nat) + 1 ≠ 2 by omega,
               show (0 : Nat) + 1 ≠ 0 by omega, show (0 : Nat) + 1 + 1 ≠ 0 by omega,
               ↓reduceIte, CommRing.zero_mul, CommRing.one_mul, CommRing.mul_zero,
               CommRing.zero_add, CommRing.add_zero]
  rw [heq]; exact OrderedCommRing.zero_lt_one

end FrontierLab.GenericMetriplectic
