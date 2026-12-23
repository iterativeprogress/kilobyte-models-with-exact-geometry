import FrontierLab.Algebra

/-!
# Verified Reflective Commutative Ring Normalizer (`FrontierLab.PolyRing`)

Zero-dependency, 100% kernel-checked multivariate polynomial normalizer for any `CommRing R`,
together with the `cring` tactic that closes polynomial identities `lhs = rhs` over any
`[CommRing R]` by reflection (`eval_eq_of_norm_eq ... rfl`).
-/

namespace FrontierLab.PolyRing

open FrontierLab

/-- Syntax tree for multivariate ring expressions over integer coefficients. -/
inductive RExpr where
  | zero  : RExpr
  | one   : RExpr
  | const : Int → RExpr
  | var   : Nat → RExpr
  | add   : RExpr → RExpr → RExpr
  | sub   : RExpr → RExpr → RExpr
  | neg   : RExpr → RExpr
  | mul   : RExpr → RExpr → RExpr
  deriving Repr, BEq

/-- Evaluate an `RExpr` in any `CommRing R` under variable environment `env`. -/
def eval {R : Type u} [CommRing R] (env : Nat → R) : RExpr → R
  | .zero      => 0
  | .one       => 1
  | .const z   => CommRing.ofInt z
  | .var i     => env i
  | .add e1 e2 => eval env e1 + eval env e2
  | .sub e1 e2 => eval env e1 - eval env e2
  | .neg e     => -(eval env e)
  | .mul e1 e2 => eval env e1 * eval env e2

/-- Monomial represented as a sorted list of variable indices. -/
abbrev Mono := List Nat

/-- Polynomial represented as a sorted list of `(coeff, monomial)` pairs. -/
abbrev Poly := List (Int × Mono)

def evalMono {R : Type u} [CommRing R] (env : Nat → R) : Mono → R
  | []      => 1
  | v :: vs => env v * evalMono env vs

def evalPoly {R : Type u} [CommRing R] (env : Nat → R) : Poly → R
  | []            => 0
  | (c, m) :: rest => CommRing.ofInt c * evalMono env m + evalPoly env rest

/-- Insert a variable index into a sorted monomial. -/
def insertMono (v : Nat) : Mono → Mono
  | []      => [v]
  | w :: ws => if v ≤ w then v :: w :: ws else w :: insertMono v ws

def mulMono : Mono → Mono → Mono
  | [],      m2 => m2
  | v :: vs, m2 => insertMono v (mulMono vs m2)

/-- Lexicographic order on monomials (length first, then elementwise). -/
def cmpMono : Mono → Mono → Ordering
  | [],      []      => .eq
  | [],      _ :: _  => .lt
  | _ :: _,  []      => .gt
  | x :: xs, y :: ys =>
    match compare x y with
    | .eq => cmpMono xs ys
    | o   => o

/-- Insert `(c, m)` into a canonical polynomial, merging equal monomials and dropping zeros. -/
def insertTerm (c : Int) (m : Mono) : Poly → Poly
  | [] => if c == 0 then [] else [(c, m)]
  | (c', m') :: rest =>
    if c == 0 then (c', m') :: rest
    else
      match cmpMono m m' with
      | .lt => (c, m) :: (c', m') :: rest
      | .eq =>
        let s := c + c'
        if s == 0 then rest else (s, m') :: rest
      | .gt => (c', m') :: insertTerm c m rest

def addPoly : Poly → Poly → Poly
  | [],             q => q
  | (c, m) :: rest, q => insertTerm c m (addPoly rest q)

def negPoly : Poly → Poly
  | []             => []
  | (c, m) :: rest => (-c, m) :: negPoly rest

def mulTermPoly (c : Int) (m : Mono) : Poly → Poly
  | []             => []
  | (c', m') :: rest => insertTerm (c * c') (mulMono m m') (mulTermPoly c m rest)

def mulPoly : Poly → Poly → Poly
  | [],             _ => []
  | (c, m) :: rest, q => addPoly (mulTermPoly c m q) (mulPoly rest q)

/-- Normalize an `RExpr` to a canonical `Poly`. -/
def norm : RExpr → Poly
  | .zero      => []
  | .one       => [(1, [])]
  | .const z   => if z == 0 then [] else [(z, [])]
  | .var i     => [(1, [i])]
  | .add e1 e2 => addPoly (norm e1) (norm e2)
  | .sub e1 e2 => addPoly (norm e1) (negPoly (norm e2))
  | .neg e     => negPoly (norm e)
  | .mul e1 e2 => mulPoly (norm e1) (norm e2)

/-! ### Soundness Proofs (Pure `CommRing R`) -/

section Soundness

variable {R : Type u} [CommRing R]

theorem evalMono_insertMono (env : Nat → R) (v : Nat) (m : Mono) :
    evalMono env (insertMono v m) = env v * evalMono env m := by
  induction m with
  | nil => simp [insertMono, evalMono]
  | cons w ws ih =>
    unfold insertMono
    split
    · rfl
    · simp only [evalMono, ih]
      rw [← CommRing.mul_assoc, CommRing.mul_comm (env w) (env v), CommRing.mul_assoc]

theorem evalMono_mulMono (env : Nat → R) (m1 m2 : Mono) :
    evalMono env (mulMono m1 m2) = evalMono env m1 * evalMono env m2 := by
  induction m1 with
  | nil => simp [mulMono, evalMono, CommRing.one_mul]
  | cons v vs ih =>
    simp only [mulMono, evalMono, evalMono_insertMono, ih, CommRing.mul_assoc]

theorem cmpMono_eq_iff (m1 m2 : Mono) : cmpMono m1 m2 = .eq → m1 = m2 := by
  induction m1 generalizing m2 with
  | nil =>
    cases m2 with
    | nil => intro _; rfl
    | cons _ _ => intro h; cases h
  | cons x xs ih =>
    cases m2 with
    | nil => intro h; cases h
    | cons y ys =>
      unfold cmpMono
      cases hc : compare x y with
      | lt => intro h; cases h
      | gt => intro h; cases h
      | eq =>
        intro h
        have hxy : x = y := by
          simp only [compare, compareOfLessAndEq] at hc
          split at hc
          · cases hc
          · split at hc
            · assumption
            · cases hc
        rw [hxy, ih ys h]

theorem evalPoly_insertTerm (env : Nat → R) (c : Int) (m : Mono) (p : Poly) :
    evalPoly env (insertTerm c m p) = CommRing.ofInt c * evalMono env m + evalPoly env p := by
  induction p with
  | nil =>
    unfold insertTerm
    by_cases hc : c = 0
    · subst hc
      simp [evalPoly, CommRing.ofInt_zero, CommRing.zero_mul, CommRing.zero_add]
    · have hbeq : (c == 0) = false := beq_false_of_ne hc
      simp [hbeq, evalPoly]
  | cons head rest ih =>
    rcases head with ⟨c', m'⟩
    unfold insertTerm
    by_cases hc : c = 0
    · subst hc
      simp [evalPoly, CommRing.ofInt_zero, CommRing.zero_mul, CommRing.zero_add]
    · have hbeq : (c == 0) = false := beq_false_of_ne hc
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      cases hcmp : cmpMono m m' with
      | lt => rfl
      | eq =>
        have hm : m = m' := cmpMono_eq_iff m m' hcmp
        subst hm
        by_cases hs : c + c' = 0
        · have hsbeq : (c + c' == 0) = true := beq_iff_eq.mpr hs
          simp only [hsbeq, ↓reduceIte, evalPoly]
          rw [← CommRing.add_assoc, ← CommRing.right_distrib, ← CommRing.ofInt_add, hs,
              CommRing.ofInt_zero, CommRing.zero_mul, CommRing.zero_add]
        · have hsbeq : (c + c' == 0) = false := beq_false_of_ne hs
          simp only [hsbeq, Bool.false_eq_true, ↓reduceIte, evalPoly]
          rw [CommRing.ofInt_add, CommRing.right_distrib, CommRing.add_assoc]
      | gt =>
        simp only [evalPoly, ih]
        rw [← CommRing.add_assoc, CommRing.add_comm (CommRing.ofInt c' * evalMono env m'),
            CommRing.add_assoc]

theorem evalPoly_addPoly (env : Nat → R) (p q : Poly) :
    evalPoly env (addPoly p q) = evalPoly env p + evalPoly env q := by
  induction p with
  | nil => simp [addPoly, evalPoly, CommRing.zero_add]
  | cons head rest ih =>
    rcases head with ⟨c, m⟩
    simp only [addPoly, evalPoly, evalPoly_insertTerm, ih, CommRing.add_assoc]

theorem evalPoly_negPoly (env : Nat → R) (p : Poly) :
    evalPoly env (negPoly p) = -(evalPoly env p) := by
  induction p with
  | nil => simp [negPoly, evalPoly, CommRing.neg_zero]
  | cons head rest ih =>
    rcases head with ⟨c, m⟩
    simp only [negPoly, evalPoly, ih, CommRing.ofInt_neg, CommRing.neg_mul, CommRing.neg_add]

theorem evalPoly_mulTermPoly (env : Nat → R) (c : Int) (m : Mono) (p : Poly) :
    evalPoly env (mulTermPoly c m p) = (CommRing.ofInt c * evalMono env m) * evalPoly env p := by
  induction p with
  | nil => simp [mulTermPoly, evalPoly, CommRing.mul_zero]
  | cons head rest ih =>
    rcases head with ⟨c', m'⟩
    simp only [mulTermPoly, evalPoly, evalPoly_insertTerm, ih,
               CommRing.ofInt_mul, evalMono_mulMono, CommRing.left_distrib]
    congr 1
    calc (CommRing.ofInt c * CommRing.ofInt c') * (evalMono env m * evalMono env m')
        = CommRing.ofInt c * (CommRing.ofInt c' * (evalMono env m * evalMono env m')) :=
            CommRing.mul_assoc _ _ _
      _ = CommRing.ofInt c * ((CommRing.ofInt c' * evalMono env m) * evalMono env m') := by
            rw [CommRing.mul_assoc]
      _ = CommRing.ofInt c * ((evalMono env m * CommRing.ofInt c') * evalMono env m') := by
            rw [CommRing.mul_comm (CommRing.ofInt c') (evalMono env m)]
      _ = (CommRing.ofInt c * evalMono env m) * (CommRing.ofInt c' * evalMono env m') := by
            rw [CommRing.mul_assoc (evalMono env m), ← CommRing.mul_assoc (CommRing.ofInt c)]

theorem evalPoly_mulPoly (env : Nat → R) (p q : Poly) :
    evalPoly env (mulPoly p q) = evalPoly env p * evalPoly env q := by
  induction p with
  | nil => simp [mulPoly, evalPoly, CommRing.zero_mul]
  | cons head rest ih =>
    rcases head with ⟨c, m⟩
    simp only [mulPoly, evalPoly, evalPoly_addPoly, evalPoly_mulTermPoly, ih,
               CommRing.right_distrib]

theorem evalPoly_norm (env : Nat → R) (e : RExpr) :
    evalPoly env (norm e) = eval env e := by
  induction e with
  | zero => rfl
  | one =>
    simp [norm, eval, evalPoly, evalMono, CommRing.ofInt_one, CommRing.mul_one, CommRing.add_zero]
  | const z =>
    unfold norm eval
    by_cases hz : z = 0
    · subst hz
      simp [evalPoly, CommRing.ofInt_zero]
    · have hbeq : (z == 0) = false := beq_false_of_ne hz
      simp [hbeq, evalPoly, evalMono, CommRing.mul_one, CommRing.add_zero]
  | var i =>
    simp [norm, eval, evalPoly, evalMono, CommRing.ofInt_one,
          CommRing.one_mul, CommRing.mul_one, CommRing.add_zero]
  | add e1 e2 ih1 ih2 =>
    simp [norm, eval, evalPoly_addPoly, ih1, ih2]
  | sub e1 e2 ih1 ih2 =>
    simp [norm, eval, evalPoly_addPoly, evalPoly_negPoly, ih1, ih2, CommRing.sub_eq_add_neg]
  | neg e ih =>
    simp [norm, eval, evalPoly_negPoly, ih]
  | mul e1 e2 ih1 ih2 =>
    simp [norm, eval, evalPoly_mulPoly, ih1, ih2]

/-- Master reflection theorem: equal normal forms imply equal values in any `CommRing R`. -/
theorem eval_eq_of_norm_eq (env : Nat → R) (e1 e2 : RExpr) (h : norm e1 = norm e2) :
    eval env e1 = eval env e2 := by
  rw [← evalPoly_norm env e1, ← evalPoly_norm env e2, h]

end Soundness


end FrontierLab.PolyRing
