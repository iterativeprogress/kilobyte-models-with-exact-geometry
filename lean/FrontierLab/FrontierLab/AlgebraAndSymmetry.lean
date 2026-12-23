import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.PolyRingTactic
import FrontierLab.Cl30Def

/-!
# Fast Clifford Algebra Multiplication & Dihedral Symmetry Theory (`FrontierLab.AlgebraAndSymmetry`)

Pure Lean 4 (`v4.14.0`, zero Mathlib, zero `sorry`, zero custom axioms, zero `native_decide`)
formalization of:
* **Theorem 2** — Exact 8-multiplication Howell–Lafon / de Groote formula for
  $\mathrm{Cl}^+_{3,0}(R) \cong \mathbb{H}(R)$, both division-free over any `[CommRing R]`
  and exact over any `[OrderedField R]`, plus concrete instantiation at `RatQ`.
* **Theorem 3a** — Dihedral group $D_4$ acting on the $8 \times 8$ Othello board,
  general Burnside's lemma proved from orbit-stabilizer double counting, explicit 10-square
  canonical triangle, and exact orbit counts `10`, `278`, `518`, `528` (and `288` with diagonal).
* **Theorem 3b** — $D_4$ conjugacy classes, character table orthogonality, permutation
  character $\chi_{64}$ decomposition `10 A1 + 6 A2 + 6 B1 + 10 B2 + 16 E`, exact `548 B`
  Schur accounting identities, and strict N-tuple impossibility for all $k \ge 7$.
-/

namespace FrontierLab.AlgebraAndSymmetry

open FrontierLab
open FrontierLab.Cl30Even

/-! ## Theorem 2: Exact 8-Multiplication Howell–Lafon / de Groote Formula -/

section DeGroote

/-- Division-free 8-multiplication de Groote formula computing `2 • (a * b)` in
    $\mathrm{Cl}^+_{3,0}(R)$ over any commutative ring `R`. -/
def de_groote_two_mul {R : Type u} [CommRing R] (a b : Cl30Even R) : Cl30Even R :=
  let m1 := (a.s + a.x) * (b.s + b.x)
  let m2 := (a.z - a.y) * (b.y - b.z)
  let m3 := (a.s - a.x) * (b.y + b.z)
  let m4 := (a.y + a.z) * (b.s - b.x)
  let m5 := (a.x + a.z) * (b.x + b.y)
  let m6 := (a.x - a.z) * (b.x - b.y)
  let m7 := (a.s + a.y) * (b.s - b.z)
  let m8 := (a.s - a.y) * (b.s + b.z)
  let two : R := (1 : R) + 1
  ⟨two * m2 - m5 - m6 + m7 + m8,
   two * m1 - m5 - m6 - m7 - m8,
   two * m3 + m5 - m6 + m7 - m8,
   two * m4 + m5 - m6 - m7 + m8⟩

/-- Exact division-free correctness over every `[CommRing R]`:
    `de_groote_two_mul a b = (1 + 1) • (a * b)`. -/
theorem de_groote_two_mul_exact {R : Type u} [CommRing R] (a b : Cl30Even R) :
    de_groote_two_mul a b = smul ((1 : R) + 1) (mul a b) := by
  ext <;> dsimp [de_groote_two_mul, smul, mul] <;> cring

/-- Exact 8-multiplication Howell–Lafon / de Groote product over any `[OrderedField R]`.
    The scalar `1/2` is absorbed into the linear prefactors of `m5..m8`, leaving exactly
    8 bilinear multiplications. -/
def de_groote_mul {R : Type u} [OrderedField R] (a b : Cl30Even R) : Cl30Even R :=
  let half : R := OrderedField.inv ((1 : R) + 1)
  let m1 := (a.s + a.x) * (b.s + b.x)
  let m2 := (a.z - a.y) * (b.y - b.z)
  let m3 := (a.s - a.x) * (b.y + b.z)
  let m4 := (a.y + a.z) * (b.s - b.x)
  let m5 := (half * (a.x + a.z)) * (b.x + b.y)
  let m6 := (half * (a.x - a.z)) * (b.x - b.y)
  let m7 := (half * (a.s + a.y)) * (b.s - b.z)
  let m8 := (half * (a.s - a.y)) * (b.s + b.z)
  ⟨m2 - m5 - m6 + m7 + m8,
   m1 - m5 - m6 - m7 - m8,
   m3 + m5 - m6 + m7 - m8,
   m4 + m5 - m6 - m7 + m8⟩

private theorem two_mul_half_prod {R : Type u} [OrderedField R] (u v : R) :
    ((1 : R) + 1) * ((OrderedField.inv ((1 : R) + 1) * u) * v) = u * v := by
  have htwo : ((1 : R) + 1) ≠ 0 := OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two
  calc ((1 : R) + 1) * ((OrderedField.inv ((1 : R) + 1) * u) * v)
      = ((1 : R) + 1) * (OrderedField.inv ((1 : R) + 1) * (u * v)) := by
          rw [CommRing.mul_assoc (OrderedField.inv ((1 : R) + 1)) u v]
    _ = (((1 : R) + 1) * OrderedField.inv ((1 : R) + 1)) * (u * v) := by
          rw [← CommRing.mul_assoc]
    _ = 1 * (u * v) := by rw [OrderedField.mul_inv_cancel htwo]
    _ = u * v := CommRing.one_mul _

private theorem two_mul_cancel {R : Type u} [OrderedField R] {u v : R}
    (h : ((1 : R) + 1) * u = ((1 : R) + 1) * v) : u = v := by
  have htwo : ((1 : R) + 1) ≠ 0 := OrderedCommRing.ne_of_gt OrderedCommRing.zero_lt_two
  have h1 : OrderedField.inv ((1 : R) + 1) * (((1 : R) + 1) * u) =
            OrderedField.inv ((1 : R) + 1) * (((1 : R) + 1) * v) :=
    congrArg (OrderedField.inv ((1 : R) + 1) * ·) h
  rw [← CommRing.mul_assoc, ← CommRing.mul_assoc,
      OrderedField.inv_mul_cancel htwo, CommRing.one_mul, CommRing.one_mul] at h1
  exact h1

private theorem two_mul_sub {R : Type u} [OrderedField R] (u v : R) :
    ((1 : R) + 1) * (u - v) = ((1 : R) + 1) * u - ((1 : R) + 1) * v := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.left_distrib, CommRing.mul_neg]

private theorem two_mul_half_add {R : Type u} [OrderedField R] (u v : R) :
    ((1 : R) + 1) * (u + v) = ((1 : R) + 1) * u + ((1 : R) + 1) * v :=
  CommRing.left_distrib _ u v

private theorem smul_two_de_groote_mul {R : Type u} [OrderedField R] (a b : Cl30Even R) :
    smul ((1 : R) + 1) (de_groote_mul a b) = de_groote_two_mul a b := by
  ext <;> dsimp [smul, de_groote_mul, de_groote_two_mul] <;>
    simp only [two_mul_sub, two_mul_half_add, two_mul_half_prod] <;>
    cring

/-- **Theorem 2**: Exactness of the 8-multiplication Howell–Lafon / de Groote formula
    for all elements of $\mathrm{Cl}^+_{3,0}(R)$ over every `[OrderedField R]`. -/
theorem de_groote_8mult_exact {R : Type u} [OrderedField R] (a b : Cl30Even R) :
    de_groote_mul a b = mul a b := by
  have h := (smul_two_de_groote_mul a b).trans (de_groote_two_mul_exact a b)
  ext
  · exact two_mul_cancel (congrArg Cl30Even.s h)
  · exact two_mul_cancel (congrArg Cl30Even.x h)
  · exact two_mul_cancel (congrArg Cl30Even.y h)
  · exact two_mul_cancel (congrArg Cl30Even.z h)

/-- Concrete instantiation of Theorem 2 over the exact rational field `RatQ`. -/
theorem de_groote_8mult_exact_ratQ (a b : Cl30Even RatQ) :
    de_groote_mul a b = mul a b :=
  de_groote_8mult_exact a b

end DeGroote

/-! ## Theorem 3a: Dihedral Group $D_4$, Burnside's Lemma, and Exact Board Orbit Counts -/

section D4Group

/-- The 8 elements of the dihedral group $D_4$ (symmetries of the $8 \times 8$ square board).
    `r0..r3` are counterclockwise/clockwise quarter-turn rotations; `s0..s3` are reflections. -/
inductive D4 where
  | r0 | r1 | r2 | r3 | s0 | s1 | s2 | s3
  deriving DecidableEq, Repr

namespace D4

/-- Identity element of $D_4$. -/
def id : D4 := .r0

/-- Complete duplicate-free enumeration of all 8 elements of $D_4$. -/
def all : List D4 := [.r0, .r1, .r2, .r3, .s0, .s1, .s2, .s3]

theorem all_length : all.length = 8 := rfl

theorem mem_all (g : D4) : g ∈ all := by
  cases g <;> simp [all]

theorem all_nodup : all.Nodup := by
  decide

/-- Semidirect product encoding `(k, flip)` representing `r^k * s0^flip`,
    with `r0 = (0,F), r1 = (1,F), r2 = (2,F), r3 = (3,F),
          s0 = (0,T), s3 = (1,T), s1 = (2,T), s2 = (3,T)`. -/
def toPair : D4 → Fin 4 × Bool
  | .r0 => (0, false)
  | .r1 => (1, false)
  | .r2 => (2, false)
  | .r3 => (3, false)
  | .s0 => (0, true)
  | .s3 => (1, true)
  | .s1 => (2, true)
  | .s2 => (3, true)

def ofPair : Fin 4 × Bool → D4
  | (⟨0, _⟩, false) => .r0
  | (⟨1, _⟩, false) => .r1
  | (⟨2, _⟩, false) => .r2
  | (⟨3, _⟩, false) => .r3
  | (⟨0, _⟩, true)  => .s0
  | (⟨1, _⟩, true)  => .s3
  | (⟨2, _⟩, true)  => .s1
  | (⟨3, _⟩, true)  => .s2

theorem ofPair_toPair (g : D4) : ofPair (toPair g) = g := by
  cases g <;> rfl

/-- Group multiplication in $D_4$, chosen to match composition of `d4Act`. -/
def mul (g h : D4) : D4 :=
  let (a, fa) := toPair g
  let (b, fb) := toPair h
  let k : Fin 4 := if fa then a - b else a + b
  ofPair (k, xor fa fb)

/-- Group inverse in $D_4$. -/
def inv : D4 → D4
  | .r0 => .r0
  | .r1 => .r3
  | .r2 => .r2
  | .r3 => .r1
  | .s0 => .s0
  | .s1 => .s1
  | .s2 => .s2
  | .s3 => .s3

theorem id_mul (g : D4) : mul id g = g := by
  cases g <;> decide

theorem mul_id (g : D4) : mul g id = g := by
  cases g <;> decide

theorem inv_mul (g : D4) : mul (inv g) g = id := by
  cases g <;> decide

theorem mul_inv (g : D4) : mul g (inv g) = id := by
  cases g <;> decide

theorem mul_assoc (a b c : D4) : mul (mul a b) c = mul a (mul b c) := by
  cases a <;> cases b <;> cases c <;> decide

theorem mul_left_cancel {g h1 h2 : D4} (h : mul g h1 = mul g h2) : h1 = h2 := by
  have h' := congrArg (mul (inv g)) h
  rw [← mul_assoc, ← mul_assoc, inv_mul, id_mul, id_mul] at h'
  exact h'

theorem mul_right_cancel {g h1 h2 : D4} (h : mul h1 g = mul h2 g) : h1 = h2 := by
  have h' : mul (mul h1 g) (inv g) = mul (mul h2 g) (inv g) :=
    congrArg (fun x => mul x (inv g)) h
  rw [mul_assoc, mul_assoc, mul_inv, mul_id, mul_id] at h'
  exact h'

end D4

/-! ### General Finite-List Helpers & Burnside's Lemma for $D_4$ -/

section Burnside

/-- Sum of natural numbers in a list. -/
def sumNat : List Nat → Nat
  | []      => 0
  | x :: xs => x + sumNat xs

theorem sumNat_append (xs ys : List Nat) : sumNat (xs ++ ys) = sumNat xs + sumNat ys := by
  induction xs with
  | nil => simp [sumNat]
  | cons x xs ih => simp [sumNat, ih, Nat.add_assoc]

theorem sumNat_map_add {α : Type} (xs : List α) (f g : α → Nat) :
    sumNat (xs.map (fun x => f x + g x)) = sumNat (xs.map f) + sumNat (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, sumNat, ih]
    omega

theorem sumNat_map_const {α : Type} (xs : List α) (c : Nat) :
    sumNat (xs.map (fun _ => c)) = xs.length * c := by
  induction xs with
  | nil => simp [sumNat]
  | cons x xs ih =>
    simp only [List.map_cons, sumNat, ih, List.length_cons, Nat.succ_mul]
    omega

private theorem nodup_filter {α : Type} (p : α → Bool) {xs : List α} (h : xs.Nodup) :
    (xs.filter p).Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    rcases List.nodup_cons.mp h with ⟨hnot, h'⟩
    dsimp [List.filter]
    cases hp : p x
    · exact ih h'
    · exact List.nodup_cons.mpr ⟨fun hm => hnot (List.mem_filter.mp hm).1, ih h'⟩

private theorem nodup_append_of_disjoint {α : Type} {xs ys : List α}
    (hx : xs.Nodup) (hy : ys.Nodup) (hdisj : ∀ a ∈ xs, a ∉ ys) :
    (xs ++ ys).Nodup := by
  induction xs with
  | nil => exact hy
  | cons x xs ih =>
    rcases List.nodup_cons.mp hx with ⟨hnot, hx'⟩
    refine List.nodup_cons.mpr ⟨?_, ih hx' (fun a ha => hdisj a (List.mem_cons_of_mem x ha))⟩
    intro hm
    rcases List.mem_append.mp hm with h1 | h2
    · exact hnot h1
    · exact hdisj x (List.mem_cons_self x xs) h2

private theorem filter_true_eq {α : Type} (xs : List α) :
    xs.filter (fun _ => true) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.filter, ih]

private theorem sumNat_map_ite_zero {α : Type} (xs : List α) (p : α → Bool)
    (h : ∀ x ∈ xs, p x = false) :
    sumNat (xs.map (fun x => if p x then 1 else 0)) = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons, sumNat, h x (List.mem_cons_self x xs)]
    simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
    exact ih (fun y hy => h y (List.mem_cons_of_mem x hy))

private theorem nodup_map_of_inj {α β : Type} (f : α → β) {xs : List α}
    (h : xs.Nodup) (hinj : ∀ a b, f a = f b → a = b) : (xs.map f).Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    rcases List.nodup_cons.mp h with ⟨hnot, h'⟩
    refine List.nodup_cons.mpr ⟨?_, ih h'⟩
    intro hm
    rcases List.mem_map.mp hm with ⟨y, hy, heq⟩
    exact hnot (hinj y x heq ▸ hy)

theorem sumNat_map_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → Nat) :
    sumNat (xs.map (fun x => sumNat (ys.map (fun y => f x y)))) =
    sumNat (ys.map (fun y => sumNat (xs.map (fun x => f x y)))) := by
  induction xs with
  | nil =>
    simp only [List.map_nil, sumNat]
    induction ys with
    | nil => rfl
    | cons y ys ihy =>
      rw [List.map_cons, sumNat, ← ihy]
  | cons x xs ih =>
    simp only [List.map_cons, sumNat, ih]
    rw [← sumNat_map_add]

theorem sumNat_map_congr {α : Type} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, f x = g x) :
    sumNat (xs.map f) = sumNat (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, sumNat]
    rw [h x (List.mem_cons_self x xs),
        ih (fun y hy => h y (List.mem_cons_of_mem x hy))]

theorem filter_length_eq_sumNat {α : Type} (xs : List α) (p : α → Bool) :
    (xs.filter p).length = sumNat (xs.map (fun x => if p x then 1 else 0)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases hp : p x <;> simp [List.filter, hp, sumNat, ih] <;> omega

theorem filter_length_le {α : Type} (xs : List α) (p : α → Bool) :
    (xs.filter p).length ≤ xs.length := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    cases hp : p x <;> simp [List.filter, hp] <;> omega

theorem filter_length_eq_sum_partition {α β : Type} [DecidableEq β]
    (xs : List α) (ys : List β) (hnd : ys.Nodup)
    (f : α → β) (hmap : ∀ x ∈ xs, f x ∈ ys) :
    xs.length = sumNat (ys.map (fun y => (xs.filter (fun x => decide (f x = y))).length)) := by
  have h1 : ∀ x ∈ xs, sumNat (ys.map (fun y => if decide (f x = y) then 1 else 0)) = 1 := by
    intro x hx
    have hmem : f x ∈ ys := hmap x hx
    clear hmap hx xs
    induction ys with
    | nil => cases hmem
    | cons y ys ih =>
      rcases List.nodup_cons.mp hnd with ⟨hnot, hnd'⟩
      simp only [List.map_cons, sumNat]
      by_cases heq : f x = y
      · have hzero : sumNat (ys.map (fun z => if decide (f x = z) then 1 else 0)) = 0 :=
          sumNat_map_ite_zero ys (fun z => decide (f x = z)) (fun z hz =>
            decide_eq_false (fun hxz => hnot (heq ▸ hxz ▸ hz)))
        rw [decide_eq_true heq, hzero]
        rfl
      · have hmem' : f x ∈ ys := by
          rcases List.mem_cons.mp hmem with h | h
          · exact absurd h heq
          · exact h
        rw [decide_eq_false heq]
        simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        exact ih hnd' hmem'
  calc xs.length
      = sumNat (xs.map (fun _ => 1)) := by rw [sumNat_map_const, Nat.mul_one]
    _ = sumNat (xs.map (fun x => sumNat (ys.map (fun y => if decide (f x = y) then 1 else 0)))) :=
          sumNat_map_congr (fun x hx => (h1 x hx).symm)
    _ = sumNat (ys.map (fun y => sumNat (xs.map (fun x => if decide (f x = y) then 1 else 0)))) :=
          sumNat_map_swap xs ys _
    _ = sumNat (ys.map (fun y => (xs.filter (fun x => decide (f x = y))).length)) :=
          sumNat_map_congr (fun y _ => (filter_length_eq_sumNat xs _).symm)

theorem length_eq_of_bij {α β : Type} [DecidableEq α] [DecidableEq β]
    (xs : List α) (ys : List β) (hxnd : xs.Nodup) (hynd : ys.Nodup)
    (f : α → β) (g : β → α)
    (hf : ∀ x ∈ xs, f x ∈ ys) (hg : ∀ y ∈ ys, g y ∈ xs)
    (hgf : ∀ x ∈ xs, g (f x) = x) (hfg : ∀ y ∈ ys, f (g y) = y) :
    xs.length = ys.length := by
  have le_of_inj : ∀ {γ δ : Type} [DecidableEq γ] [DecidableEq δ]
      (as : List γ) (bs : List δ), as.Nodup →
      (φ : γ → δ) → (∀ a ∈ as, φ a ∈ bs) →
      (∀ a1 ∈ as, ∀ a2 ∈ as, φ a1 = φ a2 → a1 = a2) →
      as.length ≤ bs.length := by
    intro γ δ _ _ as bs hand φ hmem hinj
    induction as generalizing bs with
    | nil => exact Nat.zero_le _
    | cons a as ih =>
      rcases List.nodup_cons.mp hand with ⟨hnot, hand'⟩
      have hφa : φ a ∈ bs := hmem a (List.mem_cons_self a as)
      have hlen_erase : (bs.erase (φ a)).length + 1 = bs.length := by
        rw [List.length_erase_of_mem hφa]
        have hpos : 0 < bs.length := List.length_pos_of_mem hφa
        omega
      have hsub : as.length ≤ (bs.erase (φ a)).length :=
        ih (bs.erase (φ a)) hand'
          (fun a' ha' => by
            have hne : φ a' ≠ φ a := by
              intro heq
              have := hinj a' (List.mem_cons_of_mem a ha') a (List.mem_cons_self a as) heq
              exact hnot (this ▸ ha')
            exact (List.mem_erase_of_ne hne).mpr (hmem a' (List.mem_cons_of_mem a ha')))
          (fun a1 h1 a2 h2 heq =>
            hinj a1 (List.mem_cons_of_mem a h1) a2 (List.mem_cons_of_mem a h2) heq)
      simp only [List.length_cons]
      omega
  have h1 : xs.length ≤ ys.length :=
    le_of_inj xs ys hxnd f hf (fun a1 h1 a2 h2 heq => by
      have := congrArg g heq
      rwa [hgf a1 h1, hgf a2 h2] at this)
  have h2 : ys.length ≤ xs.length :=
    le_of_inj ys xs hynd g hg (fun b1 h1 b2 h2 heq => by
      have := congrArg f heq
      rwa [hfg b1 h1, hfg b2 h2] at this)
  exact Nat.le_antisymm h1 h2

/-- A `D4` group action structure on `α`. -/
structure D4Action (α : Type) where
  act : D4 → α → α
  act_id : ∀ x, act D4.id x = x
  act_mul : ∀ g h x, act (D4.mul g h) x = act g (act h x)

/-- Fixed points of `g` inside `elems`. -/
def fixList {α : Type} [DecidableEq α] (A : D4Action α) (g : D4) (elems : List α) : List α :=
  elems.filter (fun x => decide (A.act g x = x))

/-- Number of fixed points of `g` inside `elems`. -/
def fixCount {α : Type} [DecidableEq α] (A : D4Action α) (g : D4) (elems : List α) : Nat :=
  (fixList A g elems).length

/-- Sum of fixed-point counts over all 8 elements of $D_4$. -/
def sumFix {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α) : Nat :=
  sumNat (D4.all.map (fun g => fixCount A g elems))

/-- Stabilizer subgroup of `x` in $D_4$. -/
def stabList {α : Type} [DecidableEq α] (A : D4Action α) (x : α) : List D4 :=
  D4.all.filter (fun g => decide (A.act g x = x))

/-- Size of the stabilizer of `x`. -/
def stabCount {α : Type} [DecidableEq α] (A : D4Action α) (x : α) : Nat :=
  (stabList A x).length

/-- Orbit membership relation `x ~ y`. -/
def SameOrbit {α : Type} (A : D4Action α) (x y : α) : Prop :=
  ∃ g : D4, A.act g x = y

instance {α : Type} [DecidableEq α] (A : D4Action α) (x y : α) :
    Decidable (SameOrbit A x y) :=
  decidable_of_iff (D4.all.any (fun g => decide (A.act g x = y)) = true) (by
    constructor
    · intro h
      rw [List.any_eq_true] at h
      rcases h with ⟨g, _, hg⟩
      exact ⟨g, of_decide_eq_true hg⟩
    · rintro ⟨g, hg⟩
      rw [List.any_eq_true]
      exact ⟨g, D4.mem_all g, decide_eq_true hg⟩)

theorem sameOrbit_refl {α : Type} (A : D4Action α) (x : α) : SameOrbit A x x :=
  ⟨D4.id, A.act_id x⟩

theorem sameOrbit_symm {α : Type} (A : D4Action α) {x y : α} (h : SameOrbit A x y) :
    SameOrbit A y x := by
  rcases h with ⟨g, rfl⟩
  refine ⟨D4.inv g, ?_⟩
  rw [← A.act_mul, D4.inv_mul, A.act_id]

theorem sameOrbit_trans {α : Type} (A : D4Action α) {x y z : α}
    (h1 : SameOrbit A x y) (h2 : SameOrbit A y z) : SameOrbit A x z := by
  rcases h1 with ⟨g1, rfl⟩
  rcases h2 with ⟨g2, rfl⟩
  exact ⟨D4.mul g2 g1, A.act_mul g2 g1 x⟩

/-- Orbit of `x` within a closed finite carrier `elems`. -/
def orbitList {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α) (x : α) : List α :=
  elems.filter (fun y => decide (SameOrbit A x y))

/-- Stabilizer sizes are constant along every orbit (conjugation bijection). -/
theorem stabCount_eq_of_sameOrbit {α : Type} [DecidableEq α] (A : D4Action α) {x y : α}
    (h : SameOrbit A x y) : stabCount A x = stabCount A y := by
  rcases h with ⟨g, rfl⟩
  unfold stabCount stabList
  apply length_eq_of_bij _ _
    (nodup_filter _ D4.all_nodup) (nodup_filter _ D4.all_nodup)
    (fun k => D4.mul g (D4.mul k (D4.inv g)))
    (fun k => D4.mul (D4.inv g) (D4.mul k g))
  · intro k hk
    rw [List.mem_filter] at hk ⊢
    refine ⟨D4.mem_all _, decide_eq_true ?_⟩
    have hkx : A.act k x = x := of_decide_eq_true hk.2
    rw [A.act_mul, A.act_mul, ← A.act_mul (D4.inv g) g x, D4.inv_mul, A.act_id, hkx]
  · intro k hk
    rw [List.mem_filter] at hk ⊢
    refine ⟨D4.mem_all _, decide_eq_true ?_⟩
    have hky : A.act k (A.act g x) = A.act g x := of_decide_eq_true hk.2
    rw [A.act_mul, A.act_mul, hky, ← A.act_mul, D4.inv_mul, A.act_id]
  · intro k _
    calc D4.mul (D4.inv g) (D4.mul (D4.mul g (D4.mul k (D4.inv g))) g)
        = D4.mul (D4.mul (D4.inv g) g) (D4.mul k (D4.mul (D4.inv g) g)) := by
            simp only [D4.mul_assoc]
      _ = k := by rw [D4.inv_mul, D4.id_mul, D4.mul_id]
  · intro k _
    calc D4.mul g (D4.mul (D4.mul (D4.inv g) (D4.mul k g)) (D4.inv g))
        = D4.mul (D4.mul g (D4.inv g)) (D4.mul k (D4.mul g (D4.inv g))) := by
            simp only [D4.mul_assoc]
      _ = k := by rw [D4.mul_inv, D4.id_mul, D4.mul_id]

/-- **Orbit–Stabilizer Theorem for $D_4$**: `|Orbit(x)| * |Stab(x)| = 8`. -/
theorem orbit_stabilizer {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α)
    (hnd : elems.Nodup) (hclosed : ∀ g x, x ∈ elems → A.act g x ∈ elems)
    {x : α} (hx : x ∈ elems) :
    (orbitList A elems x).length * stabCount A x = 8 := by
  have hpart : D4.all.length =
      sumNat ((orbitList A elems x).map
        (fun y => (D4.all.filter (fun g => decide (A.act g x = y))).length)) :=
    filter_length_eq_sum_partition D4.all (orbitList A elems x)
      (nodup_filter _ hnd) (fun g => A.act g x)
      (fun g _ => by
        rw [orbitList, List.mem_filter]
        exact ⟨hclosed g x hx, decide_eq_true ⟨g, rfl⟩⟩)
  have hfiber : ∀ y ∈ orbitList A elems x,
      (D4.all.filter (fun g => decide (A.act g x = y))).length = stabCount A x := by
    intro y hy
    rw [orbitList, List.mem_filter] at hy
    rcases of_decide_eq_true hy.2 with ⟨g0, rfl⟩
    unfold stabCount stabList
    symm
    apply length_eq_of_bij _ _
      (nodup_filter _ D4.all_nodup) (nodup_filter _ D4.all_nodup)
      (fun k => D4.mul g0 k)
      (fun k => D4.mul (D4.inv g0) k)
    · intro k hk
      rw [List.mem_filter] at hk ⊢
      refine ⟨D4.mem_all _, decide_eq_true ?_⟩
      rw [A.act_mul, of_decide_eq_true hk.2]
    · intro k hk
      rw [List.mem_filter] at hk ⊢
      refine ⟨D4.mem_all _, decide_eq_true ?_⟩
      rw [A.act_mul, of_decide_eq_true hk.2, ← A.act_mul, D4.inv_mul, A.act_id]
    · intro k _
      rw [← D4.mul_assoc, D4.inv_mul, D4.id_mul]
    · intro k _
      rw [← D4.mul_assoc, D4.mul_inv, D4.id_mul]
  calc (orbitList A elems x).length * stabCount A x
      = sumNat ((orbitList A elems x).map (fun _ => stabCount A x)) := (sumNat_map_const _ _).symm
    _ = sumNat ((orbitList A elems x).map
          (fun y => (D4.all.filter (fun g => decide (A.act g x = y))).length)) :=
          sumNat_map_congr (fun y hy => (hfiber y hy).symm)
    _ = D4.all.length := hpart.symm
    _ = 8 := D4.all_length

/-- Double counting: `∑_{g ∈ D4} |Fix(g)| = ∑_{x ∈ elems} |Stab(x)|`. -/
theorem sumFix_eq_sumStab {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α) :
    sumFix A elems = sumNat (elems.map (fun x => stabCount A x)) := by
  calc sumFix A elems
      = sumNat (D4.all.map (fun g => sumNat (elems.map (fun x => if decide (A.act g x = x) then 1 else 0)))) :=
          sumNat_map_congr (fun g _ => filter_length_eq_sumNat elems _)
    _ = sumNat (elems.map (fun x => sumNat (D4.all.map (fun g => if decide (A.act g x = x) then 1 else 0)))) :=
          sumNat_map_swap D4.all elems _
    _ = sumNat (elems.map (fun x => stabCount A x)) :=
          sumNat_map_congr (fun x _ => (filter_length_eq_sumNat D4.all _).symm)

/-- Predicate stating `reps` is a complete irredundant list of orbit representatives for `elems`. -/
structure IsOrbitReps {α : Type} (A : D4Action α) (elems reps : List α) : Prop where
  nodup : reps.Nodup
  subset : ∀ r ∈ reps, r ∈ elems
  cover : ∀ x ∈ elems, ∃ r ∈ reps, SameOrbit A r x
  unique : ∀ r1 ∈ reps, ∀ r2 ∈ reps, SameOrbit A r1 r2 → r1 = r2

/-- **Burnside's Lemma for $D_4$**: for any complete irredundant set of orbit representatives
    `reps` of a closed duplicate-free finite set `elems`,
    `∑_{g ∈ D4} |Fix(g)| = 8 * reps.length`. -/
theorem d4_burnside {α : Type} [DecidableEq α] (A : D4Action α) (elems reps : List α)
    (hnd : elems.Nodup) (hclosed : ∀ g x, x ∈ elems → A.act g x ∈ elems)
    (hreps : IsOrbitReps A elems reps) :
    sumFix A elems = 8 * reps.length := by
  rw [sumFix_eq_sumStab]
  have hrep_of : ∀ x ∈ elems, ∃ r ∈ reps, SameOrbit A r x := hreps.cover
  have hsum_part : ∀ (f : α → Nat),
      sumNat (elems.map f) =
      sumNat (reps.map (fun r => sumNat ((orbitList A elems r).map f))) := by
    intro f
    have hdisj : ∀ x ∈ elems,
        sumNat (reps.map (fun r => if decide (SameOrbit A r x) then 1 else 0)) = 1 := by
      intro x hx
      rcases hrep_of x hx with ⟨r0, hr0, hsim0⟩
      have hsub_nodup := hreps.nodup
      have hsub_uniq : ∀ r ∈ reps, SameOrbit A r x → r = r0 := fun r hr hsim =>
        hreps.unique r hr r0 hr0 (sameOrbit_trans A hsim (sameOrbit_symm A hsim0))
      clear hrep_of hreps hclosed hnd hx elems f
      induction reps with
      | nil => cases hr0
      | cons r rs ih =>
        rcases List.nodup_cons.mp hsub_nodup with ⟨hnot, hnd'⟩
        simp only [List.map_cons, sumNat]
        by_cases hrr : r = r0
        · subst hrr
          have hzero : sumNat (rs.map (fun s => if decide (SameOrbit A s x) then 1 else 0)) = 0 :=
            sumNat_map_ite_zero rs (fun s => decide (SameOrbit A s x)) (fun s hs =>
              decide_eq_false (fun hsx =>
                hnot ((hsub_uniq s (List.mem_cons_of_mem r hs) hsx) ▸ hs)))
          rw [decide_eq_true hsim0, hzero]
          rfl
        · have hnsim : ¬ SameOrbit A r x := fun hrx =>
            hrr (hsub_uniq r (List.mem_cons_self r rs) hrx)
          have hr0' : r0 ∈ rs := by
            rcases List.mem_cons.mp hr0 with h | h
            · exact absurd h.symm hrr
            · exact h
          rw [decide_eq_false hnsim]
          simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
          exact ih hr0' hnd' (fun s hs h => hsub_uniq s (List.mem_cons_of_mem r hs) h)
    have horb_sum : ∀ r : α,
        sumNat ((orbitList A elems r).map f) =
        sumNat (elems.map (fun x => if decide (SameOrbit A r x) then f x else 0)) := by
      intro r
      unfold orbitList
      clear hdisj hrep_of hreps hclosed hnd
      induction elems with
      | nil => rfl
      | cons x xs ih =>
        by_cases h : SameOrbit A r x <;> simp [List.filter, h, sumNat, ih]
    calc sumNat (elems.map f)
        = sumNat (elems.map (fun x =>
            sumNat (reps.map (fun r => if decide (SameOrbit A r x) then f x else 0)))) := by
            apply sumNat_map_congr
            intro x hx
            have hmul : ∀ (rs : List α),
                sumNat (rs.map (fun r => if decide (SameOrbit A r x) then f x else 0)) =
                f x * sumNat (rs.map (fun r => if decide (SameOrbit A r x) then 1 else 0)) := by
              intro rs
              induction rs with
              | nil => simp [sumNat]
              | cons r rs ih =>
                by_cases h : SameOrbit A r x
                · rw [List.map_cons, sumNat, decide_eq_true h, List.map_cons, sumNat,
                      decide_eq_true h]
                  simp only [↓reduceIte, ih, Nat.mul_add, Nat.mul_one]
                · rw [List.map_cons, sumNat, decide_eq_false h, List.map_cons, sumNat,
                      decide_eq_false h]
                  simp only [Bool.false_eq_true, ↓reduceIte, ih, Nat.zero_add]
            rw [hmul, hdisj x hx, Nat.mul_one]
      _ = sumNat (reps.map (fun r =>
            sumNat (elems.map (fun x => if decide (SameOrbit A r x) then f x else 0)))) :=
            sumNat_map_swap elems reps _
      _ = sumNat (reps.map (fun r => sumNat ((orbitList A elems r).map f))) :=
            sumNat_map_congr (fun r _ => (horb_sum r).symm)
  rw [hsum_part (fun x => stabCount A x)]
  have hterm : ∀ r ∈ reps, sumNat ((orbitList A elems r).map (fun x => stabCount A x)) = 8 := by
    intro r hr
    calc sumNat ((orbitList A elems r).map (fun x => stabCount A x))
        = sumNat ((orbitList A elems r).map (fun _ => stabCount A r)) := by
            apply sumNat_map_congr
            intro y hy
            rw [orbitList, List.mem_filter] at hy
            exact (stabCount_eq_of_sameOrbit A (of_decide_eq_true hy.2)).symm
      _ = (orbitList A elems r).length * stabCount A r := sumNat_map_const _ _
      _ = 8 := orbit_stabilizer A elems hnd hclosed (hreps.subset r hr)
  calc sumNat (reps.map (fun r => sumNat ((orbitList A elems r).map (fun x => stabCount A x))))
      = sumNat (reps.map (fun _ => 8)) := sumNat_map_congr hterm
    _ = reps.length * 8 := sumNat_map_const _ _
    _ = 8 * reps.length := Nat.mul_comm _ _

/-- Constructive canonical orbit representatives by greedy deduplication. -/
def canonicalReps {α : Type} [DecidableEq α] (A : D4Action α) : List α → List α
  | []      => []
  | x :: xs =>
    let rest := canonicalReps A xs
    if rest.any (fun r => decide (SameOrbit A r x)) then rest else x :: rest

/-- Number of distinct $D_4$-orbits inside a finite set `elems`. -/
def orbitCount {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α) : Nat :=
  (canonicalReps A elems).length

theorem canonicalReps_isOrbitReps {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α) :
    IsOrbitReps A elems (canonicalReps A elems) := by
  induction elems with
  | nil =>
    exact ⟨List.nodup_nil, (fun _ h => by cases h), (fun _ h => by cases h), (fun _ h => by cases h)⟩
  | cons x xs ih =>
    dsimp only [canonicalReps]
    split
    · rename_i hany
      rw [List.any_eq_true] at hany
      rcases hany with ⟨r0, hr0, hsim0⟩
      refine ⟨ih.nodup,
              fun r hr => List.mem_cons_of_mem x (ih.subset r hr),
              ?_,
              ih.unique⟩
      intro y hy
      rcases List.mem_cons.mp hy with rfl | hys
      · exact ⟨r0, hr0, of_decide_eq_true hsim0⟩
      · exact ih.cover y hys
    · rename_i hnotany
      have hnone : ∀ r ∈ canonicalReps A xs, ¬ SameOrbit A r x := by
        intro r hr hsim
        apply hnotany
        rw [List.any_eq_true]
        exact ⟨r, hr, decide_eq_true hsim⟩
      have hxnot : x ∉ canonicalReps A xs := fun hmem =>
        hnone x hmem (sameOrbit_refl A x)
      refine ⟨List.nodup_cons.mpr ⟨hxnot, ih.nodup⟩, ?_, ?_, ?_⟩
      · intro r hr
        rcases List.mem_cons.mp hr with rfl | hrs
        · exact List.mem_cons_self _ _
        · exact List.mem_cons_of_mem _ (ih.subset r hrs)
      · intro y hy
        rcases List.mem_cons.mp hy with rfl | hys
        · exact ⟨y, List.mem_cons_self _ _, sameOrbit_refl A y⟩
        · rcases ih.cover y hys with ⟨r, hr, hsim⟩
          exact ⟨r, List.mem_cons_of_mem _ hr, hsim⟩
      · intro r1 hr1 r2 hr2 hsim
        rcases List.mem_cons.mp hr1 with rfl | h1 <;>
        rcases List.mem_cons.mp hr2 with rfl | h2
        · rfl
        · exact absurd (sameOrbit_symm A hsim) (hnone r2 h2)
        · exact absurd hsim (hnone r1 h1)
        · exact ih.unique r1 h1 r2 h2 hsim

/-- **Universal Burnside's Lemma for $D_4$**: `sumFix A elems = 8 * orbitCount A elems`. -/
theorem d4_burnside_orbitCount {α : Type} [DecidableEq α] (A : D4Action α) (elems : List α)
    (hnd : elems.Nodup) (hclosed : ∀ g x, x ∈ elems → A.act g x ∈ elems) :
    sumFix A elems = 8 * orbitCount A elems :=
  d4_burnside A elems (canonicalReps A elems) hnd hclosed (canonicalReps_isOrbitReps A elems)

/-- Any complete irredundant representative list has length equal to `orbitCount A elems`. -/
theorem orbitCount_eq_reps_length {α : Type} [DecidableEq α] (A : D4Action α) (elems reps : List α)
    (hnd : elems.Nodup) (hclosed : ∀ g x, x ∈ elems → A.act g x ∈ elems)
    (hreps : IsOrbitReps A elems reps) :
    orbitCount A elems = reps.length := by
  have h1 := d4_burnside_orbitCount A elems hnd hclosed
  have h2 := d4_burnside A elems reps hnd hclosed hreps
  omega

end Burnside

/-! ### Action of $D_4$ on the $8 \times 8$ Othello Board & Exact Orbit Counts -/

section BoardOrbits

/-- Square on the $8 \times 8$ Othello board: `(row, col) ∈ Fin 8 × Fin 8`. -/
abbrev Sq := Fin 8 × Fin 8

/-- Explicit $D_4$ action on $8 \times 8$ board squares. -/
def d4Act (g : D4) (p : Sq) : Sq :=
  let (r, c) := p
  match g with
  | .r0 => (r, c)
  | .r1 => (c, ⟨7 - r.val, by omega⟩)
  | .r2 => (⟨7 - r.val, by omega⟩, ⟨7 - c.val, by omega⟩)
  | .r3 => (⟨7 - c.val, by omega⟩, r)
  | .s0 => (r, ⟨7 - c.val, by omega⟩)
  | .s1 => (⟨7 - r.val, by omega⟩, c)
  | .s2 => (c, r)
  | .s3 => (⟨7 - c.val, by omega⟩, ⟨7 - r.val, by omega⟩)

theorem d4Act_id (p : Sq) : d4Act D4.id p = p := by
  rcases p with ⟨r, c⟩
  rfl

private theorem d4_mul_cases (g h : D4) :
    D4.mul g h =
    match g, h with
    | .r0, x => x
    | x, .r0 => x
    | .r1, .r1 => .r2 | .r1, .r2 => .r3 | .r1, .r3 => .r0
    | .r2, .r1 => .r3 | .r2, .r2 => .r0 | .r2, .r3 => .r1
    | .r3, .r1 => .r0 | .r3, .r2 => .r1 | .r3, .r3 => .r2
    | .r1, .s0 => .s3 | .r1, .s1 => .s2 | .r1, .s2 => .s0 | .r1, .s3 => .s1
    | .r2, .s0 => .s1 | .r2, .s1 => .s0 | .r2, .s2 => .s3 | .r2, .s3 => .s2
    | .r3, .s0 => .s2 | .r3, .s1 => .s3 | .r3, .s2 => .s1 | .r3, .s3 => .s0
    | .s0, .r1 => .s2 | .s0, .r2 => .s1 | .s0, .r3 => .s3
    | .s1, .r1 => .s3 | .s1, .r2 => .s0 | .s1, .r3 => .s2
    | .s2, .r1 => .s1 | .s2, .r2 => .s3 | .s2, .r3 => .s0
    | .s3, .r1 => .s0 | .s3, .r2 => .s2 | .s3, .r3 => .s1
    | .s0, .s0 => .r0 | .s0, .s1 => .r2 | .s0, .s2 => .r1 | .s0, .s3 => .r3
    | .s1, .s0 => .r2 | .s1, .s1 => .r0 | .s1, .s2 => .r3 | .s1, .s3 => .r1
    | .s2, .s0 => .r3 | .s2, .s1 => .r1 | .s2, .s2 => .r0 | .s2, .s3 => .r2
    | .s3, .s0 => .r1 | .s3, .s1 => .r3 | .s3, .s2 => .r2 | .s3, .s3 => .r0 := by
  cases g <;> cases h <;> decide

theorem d4Act_mul (g h : D4) (p : Sq) : d4Act (D4.mul g h) p = d4Act g (d4Act h p) := by
  rw [d4_mul_cases]
  rcases p with ⟨r, c⟩
  cases g <;> cases h <;>
    apply Prod.ext <;> apply Fin.ext <;> dsimp [d4Act] <;> omega

/-- Bundled $D_4$ group action on single board squares. -/
def sqAction : D4Action Sq := ⟨d4Act, d4Act_id, d4Act_mul⟩

/-- Cartesian product of two lists. -/
def listProd {α β : Type} (xs : List α) (ys : List β) : List (α × β) :=
  xs.flatMap (fun x => ys.map (fun y => (x, y)))

theorem mem_listProd {α β : Type} {xs : List α} {ys : List β} {p : α × β} :
    p ∈ listProd xs ys ↔ p.1 ∈ xs ∧ p.2 ∈ ys := by
  unfold listProd
  constructor
  · intro h
    rw [List.mem_flatMap] at h
    rcases h with ⟨x, hx, hmap⟩
    rw [List.mem_map] at hmap
    rcases hmap with ⟨y, hy, heq⟩
    cases heq
    exact ⟨hx, hy⟩
  · rintro ⟨hx, hy⟩
    rw [List.mem_flatMap]
    exact ⟨p.1, hx, List.mem_map.mpr ⟨p.2, hy, rfl⟩⟩

theorem length_listProd {α β : Type} (xs : List α) (ys : List β) :
    (listProd xs ys).length = xs.length * ys.length := by
  induction xs with
  | nil => simp [listProd]
  | cons x xs ih =>
    simp only [listProd, List.flatMap_cons, List.length_append, List.length_map,
               List.length_cons, Nat.succ_mul] at *
    omega

theorem nodup_listProd {α β : Type} {xs : List α} {ys : List β}
    (hx : xs.Nodup) (hy : ys.Nodup) : (listProd xs ys).Nodup := by
  induction xs with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    rcases List.nodup_cons.mp hx with ⟨hnot, hx'⟩
    simp only [listProd, List.flatMap_cons]
    refine nodup_append_of_disjoint ?_ (ih hx') ?_
    · exact nodup_map_of_inj (fun y => (x, y)) hy (fun _ _ heq => (Prod.mk.inj heq).2)
    · intro p hp1 hq1
      rw [List.mem_map] at hp1
      rcases hp1 with ⟨y, _, rfl⟩
      exact hnot (mem_listProd.mp hq1).1

/-- Complete duplicate-free list of all 8 board coordinates `0..7`. -/
def finRange8 : List (Fin 8) := [0, 1, 2, 3, 4, 5, 6, 7]

theorem finRange8_length : finRange8.length = 8 := rfl

theorem finRange8_nodup : finRange8.Nodup := by decide

theorem mem_finRange8 (i : Fin 8) : i ∈ finRange8 := by
  rcases i with ⟨v, hv⟩
  match v with
  | 0 => exact List.mem_cons_self _ _
  | 1 => simp [finRange8]
  | 2 => simp [finRange8]
  | 3 => simp [finRange8]
  | 4 => simp [finRange8]
  | 5 => simp [finRange8]
  | 6 => simp [finRange8]
  | 7 => simp [finRange8]
  | n + 8 => omega

/-- Complete duplicate-free list of all 64 squares. -/
def allSq : List Sq := listProd finRange8 finRange8

theorem allSq_length : allSq.length = 64 := by
  rw [allSq, length_listProd, finRange8_length]

theorem allSq_nodup : allSq.Nodup :=
  nodup_listProd finRange8_nodup finRange8_nodup

theorem mem_allSq (p : Sq) : p ∈ allSq := by
  rw [allSq, mem_listProd]
  exact ⟨mem_finRange8 p.1, mem_finRange8 p.2⟩

/-- Explicit 10 canonical squares in the fundamental triangle `{(r, c) | r ≤ c ∧ c ≤ 3}`. -/
def canonSq10 : List Sq :=
  [(0, 0), (0, 1), (0, 2), (0, 3),
   (1, 1), (1, 2), (1, 3),
   (2, 2), (2, 3),
   (3, 3)]

theorem canonSq10_length : canonSq10.length = 10 := rfl

private def foldCoord (i : Fin 8) : Nat :=
  if i.val ≤ 3 then i.val else 7 - i.val

private theorem foldCoord_flip (i : Fin 8) :
    foldCoord ⟨7 - i.val, by omega⟩ = foldCoord i := by
  unfold foldCoord
  dsimp
  split <;> split <;> omega

/-- Complete $D_4$-invariant mapping every square to its unique representative in `canonSq10`. -/
private def canonKey (p : Sq) : Nat × Nat :=
  let a := foldCoord p.1
  let b := foldCoord p.2
  if a ≤ b then (a, b) else (b, a)

private theorem canonKey_d4Act (g : D4) (p : Sq) : canonKey (d4Act g p) = canonKey p := by
  rcases p with ⟨r, c⟩
  cases g <;> simp only [canonKey, d4Act, foldCoord_flip] <;>
    split <;> split <;> first | rfl | (apply Prod.ext <;> dsimp <;> omega)

/-- **Exact 10 Single-Square Orbits**: `canonSq10` has length 10 and is a complete irredundant
    set of $D_4$-orbit representatives for all 64 squares. -/
theorem d4_sq_orbits_exact :
    canonSq10.length = 10 ∧ IsOrbitReps sqAction allSq canonSq10 := by
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · decide
  · intro r _; exact mem_allSq r
  · intro ⟨r, c⟩ _
    let g1 : D4 := if r.val ≤ 3 then .r0 else .s1
    let p1 := d4Act g1 (r, c)
    let g2 : D4 := if p1.2.val ≤ 3 then .r0 else .s0
    let p2 := d4Act g2 p1
    let g3 : D4 := if p2.1.val ≤ p2.2.val then .r0 else .s2
    let p3 := d4Act g3 p2
    have hmem : p3 ∈ canonSq10 := by
      have hp1 : p1.1.val ≤ 3 ∧ p1.2 = c := by
        by_cases h1 : r.val ≤ 3
        · have hg1 : g1 = .r0 := if_pos h1
          dsimp only [p1]; rw [hg1]; exact ⟨h1, rfl⟩
        · have hg1 : g1 = .s1 := if_neg h1
          dsimp only [p1]; rw [hg1]; dsimp [d4Act]; exact ⟨by omega, rfl⟩
      have hp2 : p2.1.val ≤ 3 ∧ p2.2.val ≤ 3 := by
        by_cases h2 : p1.2.val ≤ 3
        · have hg2 : g2 = .r0 := if_pos h2
          dsimp only [p2]; rw [hg2]; exact ⟨hp1.1, h2⟩
        · have hg2 : g2 = .s0 := if_neg h2
          dsimp only [p2]; rw [hg2]
          exact ⟨hp1.1, by change 7 - p1.2.val ≤ 3; omega⟩
      have hp3 : p3.1.val ≤ p3.2.val ∧ p3.2.val ≤ 3 := by
        by_cases h3 : p2.1.val ≤ p2.2.val
        · have hg3 : g3 = .r0 := if_pos h3
          dsimp only [p3]; rw [hg3]; exact ⟨h3, hp2.2⟩
        · have hg3 : g3 = .s2 := if_neg h3
          dsimp only [p3]; rw [hg3]
          exact ⟨by change p2.2.val ≤ p2.1.val; omega, hp2.1⟩
      rcases p3 with ⟨⟨rv, hr⟩, ⟨cv, hc⟩⟩
      dsimp at hp3
      have hcases :
          (rv = 0 ∧ cv = 0) ∨ (rv = 0 ∧ cv = 1) ∨ (rv = 0 ∧ cv = 2) ∨ (rv = 0 ∧ cv = 3) ∨
          (rv = 1 ∧ cv = 1) ∨ (rv = 1 ∧ cv = 2) ∨ (rv = 1 ∧ cv = 3) ∨
          (rv = 2 ∧ cv = 2) ∨ (rv = 2 ∧ cv = 3) ∨ (rv = 3 ∧ cv = 3) := by omega
      rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
        ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        simp [canonSq10]
    have hsim : SameOrbit sqAction (r, c) p3 :=
      ⟨D4.mul g3 (D4.mul g2 g1), by simp [sqAction, p3, p2, p1, d4Act_mul]⟩
    exact ⟨p3, hmem, sameOrbit_symm sqAction hsim⟩
  · intro r1 hr1 r2 hr2 ⟨g, hg⟩
    have hk : canonKey r1 = canonKey r2 := by
      have := congrArg canonKey hg
      simpa [sqAction, canonKey_d4Act] using this
    have hval : ∀ r ∈ canonSq10, canonKey r = (r.1.val, r.2.val) := by
      intro r hr
      simp only [canonSq10, List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
    have heq := (hval r1 hr1).symm.trans (hk.trans (hval r2 hr2))
    apply Prod.ext <;> apply Fin.ext
    · exact (Prod.mk.inj heq).1
    · exact (Prod.mk.inj heq).2

/-- Closed-form fixed-point count of each $D_4$ element on the 64 board squares. -/
def expectedFixSq : D4 → Nat
  | .r0 => 64
  | .r1 => 0
  | .r2 => 0
  | .r3 => 0
  | .s0 => 0
  | .s1 => 0
  | .s2 => 8
  | .s3 => 8

theorem fixCount_sq_eq (g : D4) : fixCount sqAction g allSq = expectedFixSq g := by
  have hno_fix : ∀ g', (∀ p : Sq, d4Act g' p ≠ p) → fixCount sqAction g' allSq = 0 := by
    intro g' h
    have hempty : fixList sqAction g' allSq = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro p hp
      rw [fixList, List.mem_filter] at hp
      exact h p (of_decide_eq_true hp.2)
    simp [fixCount, hempty]
  cases g
  · -- r0: fixes all 64 squares
    have hall : fixList sqAction .r0 allSq = allSq := by
      unfold fixList
      apply List.filter_eq_self.mpr
      intro p _; exact decide_eq_true (d4Act_id p)
    simp [fixCount, hall, allSq_length, expectedFixSq]
  · -- r1: 0 fixed points
    exact hno_fix .r1 (fun ⟨r, c⟩ h => by
      have h1 := congrArg (fun p : Sq => p.1.val) h
      have h2 := congrArg (fun p : Sq => p.2.val) h
      dsimp [d4Act] at h1 h2; omega)
  · -- r2: 0 fixed points
    exact hno_fix .r2 (fun ⟨r, c⟩ h => by
      have h1 := congrArg (fun p : Sq => p.1.val) h
      dsimp [d4Act] at h1; omega)
  · -- r3: 0 fixed points
    exact hno_fix .r3 (fun ⟨r, c⟩ h => by
      have h1 := congrArg (fun p : Sq => p.1.val) h
      have h2 := congrArg (fun p : Sq => p.2.val) h
      dsimp [d4Act] at h1 h2; omega)
  · -- s0: 0 fixed points
    exact hno_fix .s0 (fun ⟨r, c⟩ h => by
      have h2 := congrArg (fun p : Sq => p.2.val) h
      dsimp [d4Act] at h2; omega)
  · -- s1: 0 fixed points
    exact hno_fix .s1 (fun ⟨r, c⟩ h => by
      have h1 := congrArg (fun p : Sq => p.1.val) h
      dsimp [d4Act] at h1; omega)
  · -- s2: fixes the 8 main-diagonal squares `(r, r)`
    change (fixList sqAction .s2 allSq).length = finRange8.length
    apply length_eq_of_bij _ _
      (nodup_filter _ allSq_nodup) finRange8_nodup
      (fun p => p.1) (fun r => (r, r))
    · intro _ _; exact mem_finRange8 _
    · intro r _
      rw [List.mem_filter]
      exact ⟨mem_allSq _, decide_eq_true rfl⟩
    · intro ⟨r, c⟩ hp
      rw [List.mem_filter] at hp
      have heq := of_decide_eq_true hp.2
      have hcr : c = r := (Prod.mk.inj heq).1
      rw [hcr]
    · intro _ _; rfl
  · -- s3: fixes the 8 anti-diagonal squares `(r, 7 - r)`
    change (fixList sqAction .s3 allSq).length = finRange8.length
    apply length_eq_of_bij _ _
      (nodup_filter _ allSq_nodup) finRange8_nodup
      (fun p => p.1) (fun r => (r, ⟨7 - r.val, by omega⟩))
    · intro _ _; exact mem_finRange8 _
    · intro r _
      rw [List.mem_filter]
      refine ⟨mem_allSq _, decide_eq_true ?_⟩
      apply Prod.ext <;> apply Fin.ext <;> dsimp [sqAction, d4Act] <;> omega
    · intro ⟨r, c⟩ hp
      rw [List.mem_filter] at hp
      have heq := of_decide_eq_true hp.2
      have h1 := congrArg (fun p : Sq => p.1.val) heq
      dsimp [sqAction, d4Act] at h1
      apply Prod.ext
      · rfl
      · apply Fin.ext; dsimp; omega
    · intro _ _; rfl

theorem sumFix_sq_eq_80 : sumFix sqAction allSq = 80 := by
  unfold sumFix
  rw [sumNat_map_congr (fun g _ => fixCount_sq_eq g)]
  rfl

theorem orbitCount_sq_eq_10 : orbitCount sqAction allSq = 10 := by
  have h := d4_burnside_orbitCount sqAction allSq allSq_nodup (fun _ _ _ => mem_allSq _)
  rw [sumFix_sq_eq_80] at h
  omega

/-! #### Ordered Pairs (`64 × 64 = 4096 → 528` orbits) -/

/-- Product $D_4$-action on ordered pairs of board squares. -/
def sqPairAction : D4Action (Sq × Sq) where
  act g pq := (d4Act g pq.1, d4Act g pq.2)
  act_id pq := by simp [d4Act_id]
  act_mul g h pq := by simp [d4Act_mul]

/-- All `64 × 64 = 4096` ordered pairs of board squares. -/
def allSqPairs : List (Sq × Sq) := listProd allSq allSq

theorem allSqPairs_length : allSqPairs.length = 4096 := by
  rw [allSqPairs, length_listProd, allSq_length]

theorem allSqPairs_nodup : allSqPairs.Nodup :=
  nodup_listProd allSq_nodup allSq_nodup

theorem mem_allSqPairs (pq : Sq × Sq) : pq ∈ allSqPairs := by
  rw [allSqPairs, mem_listProd]
  exact ⟨mem_allSq pq.1, mem_allSq pq.2⟩

/-- Product fixed-point formula: `|Fix(g, X × Y)| = |Fix(g, X)| * |Fix(g, Y)|`. -/
theorem fixCount_prod {α β : Type} [DecidableEq α] [DecidableEq β]
    (A : D4Action α) (B : D4Action β) (xs : List α) (ys : List β) (g : D4) :
    let AB : D4Action (α × β) :=
      ⟨fun k p => (A.act k p.1, B.act k p.2),
       fun p => by simp [A.act_id, B.act_id],
       fun k1 k2 p => by simp [A.act_mul, B.act_mul]⟩
    fixCount AB g (listProd xs ys) = fixCount A g xs * fixCount B g ys := by
  intro AB
  have hlen : ∀ (as : List α) (bs : List β),
      ((listProd as bs).filter (fun p => decide (AB.act g p = p))).length =
      (as.filter (fun a => decide (A.act g a = a))).length *
      (bs.filter (fun b => decide (B.act g b = b))).length := by
    intro as bs
    induction as with
    | nil => simp [listProd]
    | cons a as ih =>
      rw [show listProd (a :: as) bs = bs.map (fun b => (a, b)) ++ listProd as bs from rfl,
          List.filter_append, List.length_append, ih]
      by_cases ha : A.act g a = a
      · have hmap : ((bs.map (fun b => (a, b))).filter (fun p => decide (AB.act g p = p))).length =
            (bs.filter (fun b => decide (B.act g b = b))).length := by
          clear ih
          induction bs with
          | nil => rfl
          | cons b bs ihb =>
            by_cases hb : B.act g b = b
            · simp [List.filter, AB, ha, hb, ihb]
            · simp [List.filter, AB, ha, hb, ihb]
        have hcons : ((a :: as).filter (fun a' => decide (A.act g a' = a'))).length =
            (as.filter (fun a' => decide (A.act g a' = a'))).length + 1 := by
          dsimp [List.filter]
          rw [decide_eq_true ha]
          rfl
        rw [hcons, hmap, Nat.succ_mul]
        exact Nat.add_comm _ _
      · have hmap : ((bs.map (fun b => (a, b))).filter (fun p => decide (AB.act g p = p))).length = 0 := by
          clear ih
          induction bs with
          | nil => rfl
          | cons b bs ihb =>
            have hne : AB.act g (a, b) ≠ (a, b) := fun h => ha (Prod.mk.inj h).1
            simp [List.filter, hne, ihb]
        have hcons : ((a :: as).filter (fun a' => decide (A.act g a' = a'))).length =
            (as.filter (fun a' => decide (A.act g a' = a'))).length := by
          dsimp [List.filter]
          rw [decide_eq_false ha]
        rw [hcons, hmap, Nat.zero_add]
  exact hlen xs ys

theorem fixCount_sqPairs_eq (g : D4) :
    fixCount sqPairAction g allSqPairs = expectedFixSq g * expectedFixSq g := by
  have h := fixCount_prod sqAction sqAction allSq allSq g
  simpa [sqPairAction, allSqPairs, fixCount_sq_eq] using h

theorem sumFix_sqPairs_eq_4224 : sumFix sqPairAction allSqPairs = 4224 := by
  unfold sumFix
  rw [sumNat_map_congr (fun g _ => fixCount_sqPairs_eq g)]
  rfl

theorem orbitCount_sqPairs_eq_528 : orbitCount sqPairAction allSqPairs = 528 := by
  have h := d4_burnside_orbitCount sqPairAction allSqPairs allSqPairs_nodup
    (fun _ _ _ => mem_allSqPairs _)
  rw [sumFix_sqPairs_eq_4224] at h
  omega

/-! #### Ordered Distinct Pairs (`64 × 63 = 4032 → 518` orbits) -/

/-- All `64 × 63 = 4032` ordered distinct pairs of board squares. -/
def ordDistinctPairs : List (Sq × Sq) :=
  allSqPairs.filter (fun pq => decide (pq.1 ≠ pq.2))

theorem d4Act_injective (g : D4) {p q : Sq} (h : d4Act g p = d4Act g q) : p = q := by
  have h' := congrArg (d4Act (D4.inv g)) h
  rw [← d4Act_mul, ← d4Act_mul, D4.inv_mul, d4Act_id, d4Act_id] at h'
  exact h'

theorem ordDistinctPairs_nodup : ordDistinctPairs.Nodup :=
  nodup_filter _ allSqPairs_nodup

theorem ordDistinctPairs_closed (g : D4) (pq : Sq × Sq) (h : pq ∈ ordDistinctPairs) :
    sqPairAction.act g pq ∈ ordDistinctPairs := by
  rw [ordDistinctPairs, List.mem_filter] at h ⊢
  refine ⟨mem_allSqPairs _, decide_eq_true ?_⟩
  intro heq
  exact (of_decide_eq_true h.2) (d4Act_injective g heq)

private theorem split_filter_length {α : Type} (xs : List α) (p q : α → Bool) :
    (xs.filter p).length =
    (xs.filter (fun x => p x && q x)).length +
    (xs.filter (fun x => p x && !q x)).length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases hp : p x <;> cases hq : q x <;> simp [List.filter, hp, hq, ih] <;> omega

theorem fixCount_ordDistinct_add_sq (g : D4) :
    fixCount sqPairAction g ordDistinctPairs + fixCount sqAction g allSq =
    fixCount sqPairAction g allSqPairs := by
  have hsplit := split_filter_length allSqPairs
    (fun pq => decide (sqPairAction.act g pq = pq))
    (fun pq => decide (pq.1 ≠ pq.2))
  have h1 : (allSqPairs.filter (fun pq =>
      decide (sqPairAction.act g pq = pq) && decide (pq.1 ≠ pq.2))).length =
      fixCount sqPairAction g ordDistinctPairs := by
    unfold fixCount fixList ordDistinctPairs
    rw [List.filter_filter]
  have h2 : (allSqPairs.filter (fun pq =>
      decide (sqPairAction.act g pq = pq) && !decide (pq.1 ≠ pq.2))).length =
      fixCount sqAction g allSq := by
    apply length_eq_of_bij _ _
      (nodup_filter _ allSqPairs_nodup) (nodup_filter _ allSq_nodup)
      (fun pq => pq.1) (fun p => (p, p))
    · intro pq hpq
      rw [List.mem_filter] at hpq
      have hfix := (Bool.and_eq_true _ _ |>.mp hpq.2).1
      rw [List.mem_filter]
      exact ⟨mem_allSq _, decide_eq_true (Prod.mk.inj (of_decide_eq_true hfix)).1⟩
    · intro p hp
      unfold fixList at hp
      rw [List.mem_filter] at hp
      have hfp : d4Act g p = p := of_decide_eq_true hp.2
      rw [List.mem_filter]
      refine ⟨mem_allSqPairs _, ?_⟩
      simp [sqPairAction, hfp]
    · intro ⟨p, q⟩ hpq
      rw [List.mem_filter] at hpq
      have hneq := (Bool.and_eq_true _ _ |>.mp hpq.2).2
      have hp_eq_q : p = q := by
        cases h : decide (p ≠ q)
        · exact Classical.byContradiction (fun hne => by
            have := decide_eq_true hne
            rw [this] at h; cases h)
        · rw [h] at hneq; cases hneq
      rw [hp_eq_q]
    · intro _ _; rfl
  change fixCount sqPairAction g allSqPairs = _ at hsplit
  rw [h1, h2] at hsplit
  exact hsplit.symm

theorem fixCount_ordDistinct_eq (g : D4) :
    fixCount sqPairAction g ordDistinctPairs =
    expectedFixSq g * expectedFixSq g - expectedFixSq g := by
  have h := fixCount_ordDistinct_add_sq g
  rw [fixCount_sq_eq, fixCount_sqPairs_eq] at h
  omega

theorem ordDistinctPairs_length : ordDistinctPairs.length = 4032 := by
  have h := fixCount_ordDistinct_eq .r0
  have hall : fixList sqPairAction .r0 ordDistinctPairs = ordDistinctPairs := by
    unfold fixList
    apply List.filter_eq_self.mpr
    intro pq _; exact decide_eq_true (sqPairAction.act_id pq)
  simp only [fixCount, hall, expectedFixSq] at h
  exact h

theorem sumFix_ordDistinct_eq_4144 : sumFix sqPairAction ordDistinctPairs = 4144 := by
  unfold sumFix
  rw [sumNat_map_congr (fun g _ => fixCount_ordDistinct_eq g)]
  rfl

theorem orbitCount_ordDistinct_eq_518 : orbitCount sqPairAction ordDistinctPairs = 518 := by
  have h := d4_burnside_orbitCount sqPairAction ordDistinctPairs ordDistinctPairs_nodup
    ordDistinctPairs_closed
  rw [sumFix_ordDistinct_eq_4144] at h
  omega

theorem ordPairs_orbit_decomp :
    orbitCount sqAction allSq + orbitCount sqPairAction ordDistinctPairs =
    orbitCount sqPairAction allSqPairs := by
  rw [orbitCount_sq_eq_10, orbitCount_ordDistinct_eq_518, orbitCount_sqPairs_eq_528]

/-! #### Unordered Distinct Pairs (`2016 → 278` orbits, `288` with diagonal) -/

/-- Strict linear order on board squares (`row * 8 + col`). -/
def sqLt (p q : Sq) : Bool :=
  decide (p.1.val * 8 + p.2.val < q.1.val * 8 + q.2.val)

theorem sqLt_irrefl (p : Sq) : sqLt p p = false := by
  unfold sqLt; simp

theorem sqLt_asymm {p q : Sq} (h : sqLt p q = true) : sqLt q p = false := by
  unfold sqLt at *; simp only [decide_eq_true_eq] at h; simp; omega

theorem sqLt_trichotomy {p q : Sq} (hne : p ≠ q) : sqLt p q = true ∨ sqLt q p = true := by
  unfold sqLt
  have h : p.1.val * 8 + p.2.val ≠ q.1.val * 8 + q.2.val := by
    intro heq
    apply hne
    apply Prod.ext <;> apply Fin.ext <;> omega
  simp only [decide_eq_true_eq]; omega

/-- Canonical ordered representative of an unordered pair `{p, q}`. -/
def mkUnord (pq : Sq × Sq) : Sq × Sq :=
  if sqLt pq.1 pq.2 then pq else (pq.2, pq.1)

theorem mkUnord_swap (p q : Sq) : mkUnord (q, p) = mkUnord (p, q) := by
  unfold mkUnord
  by_cases hne : p = q
  · subst hne; simp [sqLt_irrefl]
  · rcases sqLt_trichotomy hne with h | h
    · simp [h, sqLt_asymm h]
    · simp [h, sqLt_asymm h]

/-- Induced $D_4$-action on ordered pairs preserving orientation (`<` stays `<`, `>` stays `>`),
    restricting identically to `mkUnord (d4Act g p, d4Act g q)` on canonically oriented
    unordered distinct pairs `unordDistinctPairs`. -/
def unordPairAction : D4Action (Sq × Sq) where
  act g pq :=
    let m := mkUnord (d4Act g pq.1, d4Act g pq.2)
    if sqLt pq.1 pq.2 then m else if sqLt pq.2 pq.1 then (m.2, m.1) else (d4Act g pq.1, d4Act g pq.2)
  act_id pq := by
    rcases pq with ⟨p, q⟩
    dsimp only
    rw [d4Act_id, d4Act_id]
    by_cases h1 : sqLt p q = true
    · simp [h1, mkUnord]
    · by_cases h2 : sqLt q p = true
      · simp [h1, h2, mkUnord]
      · simp [h1, h2]
  act_mul g h pq := by
    rcases pq with ⟨p, q⟩
    have hact_inj : ∀ k : D4, ∀ a b : Sq, d4Act k a = d4Act k b → a = b := fun k a b heq => by
      have h' := congrArg (d4Act (D4.inv k)) heq
      rw [← d4Act_mul, ← d4Act_mul, D4.inv_mul, d4Act_id, d4Act_id] at h'
      exact h'
    by_cases hne : p = q
    · subst hne
      simp [sqLt_irrefl, d4Act_mul]
    · have hne_h : d4Act h p ≠ d4Act h q := fun heq => hne (hact_inj h p q heq)
      rcases sqLt_trichotomy hne with hlt | hgt
      · simp only [hlt, ↓reduceIte]
        rcases sqLt_trichotomy hne_h with hh | hh
        · simp [mkUnord, hh, d4Act_mul]
        · have hswap := mkUnord_swap (d4Act g (d4Act h p)) (d4Act g (d4Act h q))
          simp [mkUnord, hh, sqLt_asymm hh, d4Act_mul] at hswap ⊢
          exact hswap.symm
      · have hnlt : sqLt p q = false := sqLt_asymm hgt
        simp only [hnlt, Bool.false_eq_true, ↓reduceIte, hgt]
        rcases sqLt_trichotomy hne_h with hh | hh
        · have hswap := mkUnord_swap (d4Act g (d4Act h p)) (d4Act g (d4Act h q))
          simp [mkUnord, hh, sqLt_asymm hh, d4Act_mul] at hswap ⊢
          exact ⟨congrArg Prod.snd hswap.symm, congrArg Prod.fst hswap.symm⟩
        · simp [mkUnord, hh, sqLt_asymm hh, d4Act_mul]

/-- All `C(64, 2) = 2016` unordered distinct pairs represented canonically with `sqLt p q`. -/
def unordDistinctPairs : List (Sq × Sq) :=
  allSqPairs.filter (fun pq => sqLt pq.1 pq.2)

theorem unordDistinctPairs_nodup : unordDistinctPairs.Nodup :=
  nodup_filter _ allSqPairs_nodup

theorem unordDistinctPairs_closed (g : D4) (pq : Sq × Sq) (h : pq ∈ unordDistinctPairs) :
    unordPairAction.act g pq ∈ unordDistinctPairs := by
  rw [unordDistinctPairs, List.mem_filter] at h ⊢
  have hne : pq.1 ≠ pq.2 := by
    intro heq
    have := h.2
    rw [heq, sqLt_irrefl] at this
    cases this
  have hne' : d4Act g pq.1 ≠ d4Act g pq.2 := fun heq => hne (d4Act_injective g heq)
  refine ⟨mem_allSqPairs _, ?_⟩
  dsimp [unordPairAction, mkUnord]
  rw [h.2]
  simp only [↓reduceIte]
  rcases sqLt_trichotomy hne' with hlt' | hlt'
  · simp [hlt']
  · simp [sqLt_asymm hlt', hlt']

private theorem two_mul_unord_filter (P : Sq × Sq → Bool)
    (hsym : ∀ p q, P (q, p) = P (p, q)) :
    2 * (unordDistinctPairs.filter P).length =
    (ordDistinctPairs.filter P).length := by
  have hsplit := split_filter_length ordDistinctPairs P (fun pq => sqLt pq.1 pq.2)
  have h1 : (ordDistinctPairs.filter (fun pq => P pq && sqLt pq.1 pq.2)).length =
      (unordDistinctPairs.filter P).length := by
    unfold ordDistinctPairs unordDistinctPairs
    rw [List.filter_filter, List.filter_filter]
    congr 1
    apply List.filter_congr
    intro pq _
    cases hlt : sqLt pq.1 pq.2 <;> cases hP : P pq <;> simp
    have hne : pq.1 ≠ pq.2 := by
      intro heq
      rw [heq, sqLt_irrefl] at hlt
      cases hlt
    simp [hne]
  have h2 : (ordDistinctPairs.filter (fun pq => P pq && !sqLt pq.1 pq.2)).length =
      (unordDistinctPairs.filter P).length := by
    apply length_eq_of_bij _ _
      (nodup_filter _ ordDistinctPairs_nodup) (nodup_filter _ unordDistinctPairs_nodup)
      (fun pq => (pq.2, pq.1)) (fun pq => (pq.2, pq.1))
    · intro ⟨p, q⟩ hpq
      rw [List.mem_filter] at hpq
      have hne := of_decide_eq_true (List.mem_filter.mp hpq.1).2
      have ⟨hP, hnlt⟩ := (Bool.and_eq_true _ _).mp hpq.2
      have hqp : sqLt q p = true := by
        rcases sqLt_trichotomy hne with h | h
        · simp [h] at hnlt
        · exact h
      rw [List.mem_filter]
      exact ⟨List.mem_filter.mpr ⟨mem_allSqPairs _, hqp⟩, by rwa [hsym]⟩
    · intro ⟨p, q⟩ hpq
      rw [List.mem_filter] at hpq
      have hlt := (List.mem_filter.mp hpq.1).2
      have hne : q ≠ p := by
        intro heq; subst heq; rw [sqLt_irrefl] at hlt; cases hlt
      rw [List.mem_filter]
      refine ⟨List.mem_filter.mpr ⟨mem_allSqPairs _, decide_eq_true hne⟩, ?_⟩
      simp [hsym p q, hpq.2, sqLt_asymm hlt]
    · intro ⟨_, _⟩ _; rfl
    · intro ⟨_, _⟩ _; rfl
  rw [hsplit, h1, h2]
  omega

theorem unordDistinctPairs_length : unordDistinctPairs.length = 2016 := by
  have h := two_mul_unord_filter (fun _ => true) (fun _ _ => rfl)
  rw [filter_true_eq, filter_true_eq, ordDistinctPairs_length] at h
  omega

/-- Exact Burnside fixed-point formula for unordered distinct pairs:
    `2 * |Fix(g, Sym²≠(Sq))| = |Fix(g)|*(|Fix(g)| - 1) + (|Fix(g²)| - |Fix(g)|)`. -/
theorem two_mul_fixCount_unord (g : D4) :
    2 * fixCount unordPairAction g unordDistinctPairs =
    expectedFixSq g * (expectedFixSq g - 1) +
    (expectedFixSq (D4.mul g g) - expectedFixSq g) := by
  let P : Sq × Sq → Bool := fun pq =>
    decide ((d4Act g pq.1 = pq.1 ∧ d4Act g pq.2 = pq.2) ∨
            (d4Act g pq.1 = pq.2 ∧ d4Act g pq.2 = pq.1))
  have hsym : ∀ p q, P (q, p) = P (p, q) := by
    intro p q
    dsimp [P]
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq]
    constructor
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
      · exact Or.inl ⟨h2, h1⟩
      · exact Or.inr ⟨h2, h1⟩
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
      · exact Or.inl ⟨h2, h1⟩
      · exact Or.inr ⟨h2, h1⟩
  have heq_filter : fixList unordPairAction g unordDistinctPairs =
      unordDistinctPairs.filter P := by
    unfold fixList
    apply List.filter_congr
    intro ⟨p, q⟩ hpq
    have hlt : sqLt p q = true := (List.mem_filter.mp hpq).2
    have hne : p ≠ q := by intro heq; subst heq; rw [sqLt_irrefl] at hlt; cases hlt
    have hne' : d4Act g p ≠ d4Act g q := fun heq => hne (d4Act_injective g heq)
    dsimp [unordPairAction, mkUnord, P]
    rw [hlt]
    simp only [↓reduceIte]
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq]
    constructor
    · intro h
      split at h
      · exact Or.inl (Prod.mk.inj h)
      · exact Or.inr ⟨(Prod.mk.inj h).2, (Prod.mk.inj h).1⟩
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
      · simp [h1, h2, hlt]
      · simp [h1, h2, sqLt_asymm hlt]
  have hdouble : 2 * fixCount unordPairAction g unordDistinctPairs =
      (ordDistinctPairs.filter P).length := by
    unfold fixCount
    rw [heq_filter]
    exact two_mul_unord_filter P hsym
  have hsplit := split_filter_length ordDistinctPairs P
    (fun pq => decide (d4Act g pq.1 = pq.1 ∧ d4Act g pq.2 = pq.2))
  -- Part A: ordered distinct pairs fixed pointwise
  have hA : (ordDistinctPairs.filter (fun pq =>
      P pq && decide (d4Act g pq.1 = pq.1 ∧ d4Act g pq.2 = pq.2))).length =
      expectedFixSq g * (expectedFixSq g - 1) := by
    have heqA : ordDistinctPairs.filter (fun pq =>
        P pq && decide (d4Act g pq.1 = pq.1 ∧ d4Act g pq.2 = pq.2)) =
        fixList sqPairAction g ordDistinctPairs := by
      unfold fixList
      apply List.filter_congr
      intro pq _
      dsimp [P, sqPairAction]
      apply Bool.eq_iff_iff.mpr
      simp only [Bool.and_eq_true, decide_eq_true_eq, Prod.ext_iff]
      constructor
      · exact And.right
      · intro h; exact ⟨Or.inl h, h⟩
    rw [heqA]
    have hfx := fixCount_ordDistinct_eq g
    unfold fixCount at hfx
    rw [hfx]
    cases h : expectedFixSq g with
    | zero => simp
    | succ n =>
      rw [Nat.mul_sub_left_distrib, Nat.mul_one]
  -- Part B: ordered distinct pairs swapped by `g` (bijection with `Fix(g²) \ Fix(g)`)
  have hB : (ordDistinctPairs.filter (fun pq =>
      P pq && !decide (d4Act g pq.1 = pq.1 ∧ d4Act g pq.2 = pq.2))).length =
      expectedFixSq (D4.mul g g) - expectedFixSq g := by
    have hdiff_eq : (allSq.filter (fun p =>
        decide (d4Act (D4.mul g g) p = p) && !decide (d4Act g p = p))).length =
        expectedFixSq (D4.mul g g) - expectedFixSq g := by
      have hsp := split_filter_length allSq
        (fun p => decide (d4Act (D4.mul g g) p = p))
        (fun p => decide (d4Act g p = p))
      have hsub : (allSq.filter (fun p =>
          decide (d4Act (D4.mul g g) p = p) && decide (d4Act g p = p))).length =
          fixCount sqAction g allSq := by
        unfold fixCount fixList
        congr 1
        apply List.filter_congr
        intro p _
        dsimp [sqAction]
        apply Bool.eq_iff_iff.mpr
        simp only [Bool.and_eq_true, decide_eq_true_eq]
        constructor
        · exact And.right
        · intro h; exact ⟨by rw [d4Act_mul, h, h], h⟩
      have htot : (allSq.filter (fun p => decide (d4Act (D4.mul g g) p = p))).length =
          expectedFixSq (D4.mul g g) := fixCount_sq_eq (D4.mul g g)
      rw [htot, hsub, fixCount_sq_eq] at hsp
      omega
    rw [← hdiff_eq]
    apply length_eq_of_bij _ _
      (nodup_filter _ ordDistinctPairs_nodup) (nodup_filter _ allSq_nodup)
      (fun pq => pq.1) (fun p => (p, d4Act g p))
    · intro ⟨p, q⟩ hpq
      rw [List.mem_filter] at hpq
      have hne := of_decide_eq_true (List.mem_filter.mp hpq.1).2
      have ⟨hP, hnfix⟩ := (Bool.and_eq_true _ _).mp hpq.2
      have hswap : d4Act g p = q ∧ d4Act g q = p := by
        dsimp [P] at hP
        rcases of_decide_eq_true hP with h | h
        · simp [h] at hnfix
        · exact h
      rw [List.mem_filter]
      refine ⟨mem_allSq _, ?_⟩
      apply (Bool.and_eq_true _ _).mpr
      refine ⟨decide_eq_true ?_, ?_⟩
      · rw [d4Act_mul, hswap.1, hswap.2]
      · simp [hswap.1, hne.symm]
    · intro p hp
      rw [List.mem_filter] at hp
      have ⟨hg2, hng1⟩ := (Bool.and_eq_true _ _).mp hp.2
      have hg2' : d4Act g (d4Act g p) = p := by
        simpa [d4Act_mul] using of_decide_eq_true hg2
      have hne : p ≠ d4Act g p := by
        intro heq; simp [heq.symm] at hng1
      rw [List.mem_filter]
      refine ⟨List.mem_filter.mpr ⟨mem_allSqPairs _, decide_eq_true hne⟩, ?_⟩
      apply (Bool.and_eq_true _ _).mpr
      refine ⟨decide_eq_true (Or.inr ⟨rfl, hg2'⟩), ?_⟩
      simp [hne.symm]
    · intro ⟨p, q⟩ hpq
      rw [List.mem_filter] at hpq
      have ⟨hP, hnfix⟩ := (Bool.and_eq_true _ _).mp hpq.2
      dsimp [P] at hP
      rcases of_decide_eq_true hP with h | h
      · simp [h] at hnfix
      · rw [h.1]
    · intro _ _; rfl
  rw [hdouble, hsplit, hA, hB]

def expectedFixUnord : D4 → Nat
  | .r0 => 2016
  | .r1 => 0
  | .r2 => 32
  | .r3 => 0
  | .s0 => 32
  | .s1 => 32
  | .s2 => 56
  | .s3 => 56

private theorem expectedFixSq_sq (g : D4) :
    expectedFixSq (D4.mul g g) = match g with | .r1 | .r3 => 0 | _ => 64 := by
  cases g <;> decide

theorem fixCount_unord_eq (g : D4) :
    fixCount unordPairAction g unordDistinctPairs = expectedFixUnord g := by
  have h := two_mul_fixCount_unord g
  rw [expectedFixSq_sq g] at h
  cases g <;> dsimp [expectedFixSq, expectedFixUnord] at h ⊢ <;> omega

theorem sumFix_unord_eq_2224 : sumFix unordPairAction unordDistinctPairs = 2224 := by
  unfold sumFix
  rw [sumNat_map_congr (fun g _ => fixCount_unord_eq g)]
  rfl

theorem orbitCount_unord_eq_278 : orbitCount unordPairAction unordDistinctPairs = 278 := by
  have h := d4_burnside_orbitCount unordPairAction unordDistinctPairs
    unordDistinctPairs_nodup unordDistinctPairs_closed
  rw [sumFix_unord_eq_2224] at h
  omega

theorem unord_plus_diag_eq_288 :
    orbitCount sqAction allSq + orbitCount unordPairAction unordDistinctPairs = 288 := by
  rw [orbitCount_sq_eq_10, orbitCount_unord_eq_278]

end BoardOrbits

/-! ## Theorem 3b: $D_4$ Character Table, Schur `548 B` Accounting & N-Tuple Impossibility -/

section CharactersAndImpossibility

/-- The 5 conjugacy classes of $D_4$. -/
inductive ConjClass where
  | e | r90_270 | r180 | hv | da
  deriving DecidableEq, Repr

def ConjClass.all : List ConjClass := [.e, .r90_270, .r180, .hv, .da]

def ConjClass.size : ConjClass → Nat
  | .e       => 1
  | .r90_270 => 2
  | .r180    => 1
  | .hv      => 2
  | .da      => 2

def ConjClass.rep : ConjClass → D4
  | .e       => .r0
  | .r90_270 => .r1
  | .r180    => .r2
  | .hv      => .s0
  | .da      => .s2

def D4.conjClass : D4 → ConjClass
  | .r0 => .e
  | .r1 => .r90_270
  | .r2 => .r180
  | .r3 => .r90_270
  | .s0 => .hv
  | .s1 => .hv
  | .s2 => .da
  | .s3 => .da

theorem conjClass_size_exact (c : ConjClass) :
    (D4.all.filter (fun g => decide (D4.conjClass g = c))).length = c.size := by
  cases c <;> decide

theorem conjClass_eq_iff_conjugate (g1 g2 : D4) :
    D4.conjClass g1 = D4.conjClass g2 ↔
    ∃ h : D4, D4.mul h (D4.mul g1 (D4.inv h)) = g2 := by
  have hex : (∃ h : D4, D4.mul h (D4.mul g1 (D4.inv h)) = g2) ↔
      D4.all.any (fun h => decide (D4.mul h (D4.mul g1 (D4.inv h)) = g2)) = true := by
    rw [List.any_eq_true]
    constructor
    · rintro ⟨h, hh⟩; exact ⟨h, D4.mem_all h, decide_eq_true hh⟩
    · rintro ⟨h, _, hh⟩; exact ⟨h, of_decide_eq_true hh⟩
  rw [hex]
  cases g1 <;> cases g2 <;> decide

/-- The 5 irreducible representations of $D_4$. -/
inductive Irrep where
  | A1 | A2 | B1 | B2 | E
  deriving DecidableEq, Repr

def Irrep.all : List Irrep := [.A1, .A2, .B1, .B2, .E]

/-- Irreducible character table of $D_4$. -/
def charVal : Irrep → ConjClass → Int
  | .A1, .e       =>  1 | .A1, .r90_270 =>  1 | .A1, .r180 =>  1 | .A1, .hv =>  1 | .A1, .da =>  1
  | .A2, .e       =>  1 | .A2, .r90_270 =>  1 | .A2, .r180 =>  1 | .A2, .hv => -1 | .A2, .da => -1
  | .B1, .e       =>  1 | .B1, .r90_270 => -1 | .B1, .r180 =>  1 | .B1, .hv =>  1 | .B1, .da => -1
  | .B2, .e       =>  1 | .B2, .r90_270 => -1 | .B2, .r180 =>  1 | .B2, .hv => -1 | .B2, .da =>  1
  | .E,  .e       =>  2 | .E,  .r90_270 =>  0 | .E,  .r180 => -2 | .E,  .hv =>  0 | .E,  .da =>  0

/-- Unnormalized character inner product `∑_C |C| χ(C) ψ(C)` (equals `8 ⟨χ, ψ⟩`). -/
def charDot8 (χ ψ : ConjClass → Int) : Int :=
  ConjClass.all.foldl (fun acc c => acc + Int.ofNat c.size * χ c * ψ c) 0

/-- **Character Orthogonality** for all 5 irreducible representations of $D_4$:
    `∑_C |C| χ_i(C) χ_j(C) = 8 δ_{ij}`. -/
theorem d4_char_orthogonality (i j : Irrep) :
    charDot8 (charVal i) (charVal j) = if i = j then 8 else 0 := by
  cases i <;> cases j <;> decide

/-- Permutation character `χ64` of $D_4$ on the 64 Othello board squares,
    derived directly from the proved fixed-point count `fixCount sqAction`. -/
def chi64 (c : ConjClass) : Int :=
  Int.ofNat (fixCount sqAction c.rep allSq)

theorem chi64_values :
    chi64 .e = 64 ∧ chi64 .r90_270 = 0 ∧ chi64 .r180 = 0 ∧
    chi64 .hv = 0 ∧ chi64 .da = 8 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp [chi64, ConjClass.rep, fixCount_sq_eq, expectedFixSq]

/-- Exact irrep multiplicity of `i` inside `χ64`. -/
def mult64 (i : Irrep) : Int :=
  charDot8 (charVal i) chi64 / 8

theorem mult64_exact :
    mult64 .A1 = 10 ∧ mult64 .A2 = 6 ∧ mult64 .B1 = 6 ∧
    mult64 .B2 = 10 ∧ mult64 .E = 16 := by
  have hχ : chi64 = fun c => match c with | .e => 64 | .da => 8 | _ => 0 := by
    funext c
    cases c <;> simp [chi64, ConjClass.rep, fixCount_sq_eq, expectedFixSq]
  unfold mult64
  rw [hχ]
  decide

theorem mult64_dim_sum :
    10 + 6 + 6 + 10 + 2 * 16 = 64 := by omega

theorem chi64_decomposition (c : ConjClass) :
    10 * charVal .A1 c + 6 * charVal .A2 c + 6 * charVal .B1 c +
    10 * charVal .B2 c + 16 * charVal .E c = chi64 c := by
  rw [show chi64 c = Int.ofNat (expectedFixSq c.rep) from by simp [chi64, fixCount_sq_eq]]
  cases c <;> decide

/-! #### Exact `548 B` Schur's Lemma Accounting Identities -/

theorem dim_end_d4_eq_528 :
    10 ^ 2 + 6 ^ 2 + 6 ^ 2 + 10 ^ 2 + 16 ^ 2 = 528 := by omega

theorem dim_sym_d4_eq_288 :
    (10 * 11 + 6 * 7 + 6 * 7 + 10 * 11 + 16 * 17) / 2 = 288 := by omega

theorem dim_skew_d4_eq_240 :
    (10 * 9 + 6 * 5 + 6 * 5 + 10 * 9 + 16 * 15) / 2 = 240 := by omega

theorem sym_plus_skew_eq_528 : 288 + 240 = 528 := by omega

theorem end_plus_globals_eq_548 : 528 + 20 = 548 := by omega

theorem dim_sym2_16E_eq_136 : 16 * 17 / 2 = 136 := by omega

theorem sym2_16E_f32_eq_548 : (136 + 1) * 4 = 548 := by omega

/-! #### Strict N-Tuple Impossibility for All $k \ge 7$ -/

/-- Burnside orbit count for ternary length-$k$ tuples under reflection ($\mathbb{Z}_2$):
    `(3^k + 3^((k+1)/2)) / 2`. -/
def ntuple_refl_orbits (k : Nat) : Nat :=
  (3 ^ k + 3 ^ ((k + 1) / 2)) / 2

/-- Burnside orbit count for ternary length-$k$ tuples under reflection + color-swap
    ($\mathbb{Z}_2 \times \mathbb{Z}_2$): `(3^k + 3^((k+1)/2) + 1 + 3^(k/2)) / 4`. -/
def ntuple_rc_orbits (k : Nat) : Nat :=
  (3 ^ k + 3 ^ ((k + 1) / 2) + 1 + 3 ^ (k / 2)) / 4

private theorem three_pow_mod_two (n : Nat) : 3 ^ n % 2 = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Nat.pow_succ]; omega

private theorem three_pow_mod_four (n : Nat) :
    3 ^ n % 4 = if n % 2 = 0 then 1 else 3 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.pow_succ]
    split at ih <;> split <;> omega

theorem ntuple_refl_div_exact (k : Nat) :
    2 ∣ (3 ^ k + 3 ^ ((k + 1) / 2)) := by
  have h1 := three_pow_mod_two k
  have h2 := three_pow_mod_two ((k + 1) / 2)
  omega

theorem ntuple_rc_div_exact (k : Nat) :
    4 ∣ (3 ^ k + 3 ^ ((k + 1) / 2) + 1 + 3 ^ (k / 2)) := by
  have h1 := three_pow_mod_four k
  have h2 := three_pow_mod_four ((k + 1) / 2)
  have h3 := three_pow_mod_four (k / 2)
  by_cases hpar : k % 2 = 0
  · have hhalf : (k + 1) / 2 = k / 2 := by omega
    rw [hhalf] at h2 ⊢
    simp [hpar] at h1
    split at h2 <;> omega
  · have hhalf : (k + 1) / 2 = k / 2 + 1 := by omega
    have hpow : 3 ^ ((k + 1) / 2) = 3 ^ (k / 2) * 3 := by rw [hhalf, Nat.pow_succ]
    simp [hpar] at h1
    rw [hpow]
    split at h3 <;> omega

theorem ntuple_refl_orbits_7 : ntuple_refl_orbits 7 = 1134 := by
  unfold ntuple_refl_orbits
  decide

theorem ntuple_rc_orbits_7 : ntuple_rc_orbits 7 = 574 := by
  unfold ntuple_rc_orbits
  decide

theorem ntuple_rc_orbits_8 : ntuple_rc_orbits 8 = 1681 := by
  unfold ntuple_rc_orbits
  decide

private theorem pow3_mono {a b : Nat} (h : a ≤ b) : 3 ^ a ≤ 3 ^ b :=
  Nat.pow_le_pow_right (by omega) h

/-- **Strict N-Tuple Impossibility (Reflection Symmetry)**:
    for every $k \ge 7$, the number of distinct reflection-symmetric ternary $k$-tuples
    strictly exceeds 548. -/
theorem ntuple_refl_gt_548 : ∀ k : Nat, 7 ≤ k → 548 < ntuple_refl_orbits k := by
  intro k hk
  unfold ntuple_refl_orbits
  have h1 : 3 ^ 7 ≤ 3 ^ k := pow3_mono hk
  have h2 : 3 ^ 4 ≤ 3 ^ ((k + 1) / 2) := pow3_mono (by omega)
  have h7 : 3 ^ 7 = 2187 := by decide
  have h4 : 3 ^ 4 = 81 := by decide
  omega

/-- **Strict N-Tuple Impossibility (Full Reflection + Color-Swap Symmetry)**:
    for every $k \ge 7$, even under full $\mathbb{Z}_2 \times \mathbb{Z}_2$ symmetry
    at 1 byte per entry, no ternary $k$-tuple table can fit in 548 bytes. -/
theorem ntuple_rc_gt_548 : ∀ k : Nat, 7 ≤ k → 548 < ntuple_rc_orbits k := by
  intro k hk
  unfold ntuple_rc_orbits
  have h1 : 3 ^ 7 ≤ 3 ^ k := pow3_mono hk
  have h2 : 3 ^ 4 ≤ 3 ^ ((k + 1) / 2) := pow3_mono (by omega)
  have h3 : 3 ^ 3 ≤ 3 ^ (k / 2) := pow3_mono (by omega)
  have h7 : 3 ^ 7 = 2187 := by decide
  have h4 : 3 ^ 4 = 81 := by decide
  have h3v : 3 ^ 3 = 27 := by decide
  omega

end CharactersAndImpossibility

end D4Group

end FrontierLab.AlgebraAndSymmetry
