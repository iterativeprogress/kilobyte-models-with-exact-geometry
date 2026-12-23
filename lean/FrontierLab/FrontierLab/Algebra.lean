/-!
# Algebraic Foundations (`FrontierLab.Algebra`)

Pure Lean 4 (zero external dependencies, zero custom axioms) algebraic hierarchy:
* `CommRing R` — commutative ring with `0, 1, +, -, *`
* `OrderedCommRing R` — linearly ordered commutative ring (`≤, <`) with `0 < 1`
* `OrderedField R` — ordered field with multiplicative inverse `inv`

We also provide constructively inhabited concrete instances (`OrderedCommRing Int`,
`OrderedField RatQ`, `CommRing F2`, `CommRing GaussQ`) plus pure-`Init` finite-sum,
vector/matrix linear algebra, and recursive Laplace determinant (`detMat`) primitives.
-/

namespace FrontierLab

/-- Additive identity `0`. -/
class Zero (R : Type u) where
  zero : R

/-- Multiplicative identity `1`. -/
class One (R : Type u) where
  one : R

instance {R : Type u} [Zero R] : OfNat R 0 := ⟨Zero.zero⟩
instance {R : Type u} [One R] : OfNat R 1 := ⟨One.one⟩

/-- Commutative ring with unity. -/
class CommRing (R : Type u) extends Zero R, One R, Add R, Sub R, Neg R, Mul R where
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, 0 + a = a
  add_left_neg : ∀ a : R, -a + a = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + -b
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, 1 * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c

namespace CommRing

variable {R : Type u} [CommRing R]

theorem add_zero (a : R) : a + 0 = a := by
  rw [add_comm, zero_add]

theorem add_right_neg (a : R) : a + -a = 0 := by
  rw [add_comm, add_left_neg]

theorem mul_one (a : R) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : -a + (a + b) = -a + (a + c) := congrArg (-a + ·) h
  rw [← add_assoc, ← add_assoc, add_left_neg, zero_add, zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : a + b = c + b) : a = c := by
  rw [add_comm a b, add_comm c b] at h
  exact add_left_cancel h

theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← add_assoc, add_comm a b, add_assoc]

theorem neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [add_right_neg, h]

theorem neg_zero : -(0 : R) = 0 :=
  neg_eq_of_add_eq_zero (zero_add 0)

theorem neg_neg (a : R) : -(-a) = a :=
  neg_eq_of_add_eq_zero (add_left_neg a)

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  apply neg_eq_of_add_eq_zero
  calc (a + b) + (-a + -b)
      = (a + -a) + (b + -b) := by
          rw [add_assoc, ← add_assoc b (-a) (-b), add_comm b (-a), add_assoc (-a) b (-b), ← add_assoc]
    _ = 0 + 0 := by rw [add_right_neg, add_right_neg]
    _ = 0 := zero_add 0

theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (a := a * 0)
  rw [← left_distrib, add_zero, add_zero]

theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_self (a : R) : a - a = 0 := by
  rw [sub_eq_add_neg, add_right_neg]

theorem neg_sub (a b : R) : -(a - b) = b - a := by
  rw [sub_eq_add_neg, neg_add, neg_neg, add_comm, ← sub_eq_add_neg]

theorem add_sub_cancel (a b : R) : (a + b) - b = a := by
  rw [sub_eq_add_neg, add_assoc, add_right_neg, add_zero]

theorem sub_add_cancel (a b : R) : (a - b) + b = a := by
  rw [sub_eq_add_neg, add_assoc, add_left_neg, add_zero]

theorem sub_eq_zero {a b : R} : a - b = 0 ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (· + b) h
    simp only [sub_add_cancel, zero_add] at h1
    exact h1
  · intro h
    rw [h, sub_self]

theorem neg_one_mul (a : R) : (-1 : R) * a = -a := by
  rw [neg_mul, one_mul]

/-- Canonical ring homomorphism `Nat → R`. -/
def ofNat (n : Nat) : R :=
  match n with
  | 0 => 0
  | n + 1 => ofNat n + 1

/-- Canonical ring homomorphism `Int → R`. -/
def ofInt (z : Int) : R :=
  match z with
  | Int.ofNat n => ofNat n
  | Int.negSucc n => -(ofNat (n + 1))

theorem ofNat_zero : (ofNat 0 : R) = 0 := rfl
theorem ofNat_one : (ofNat 1 : R) = 1 := zero_add 1

theorem ofNat_add (m n : Nat) : (ofNat (m + n) : R) = ofNat m + ofNat n := by
  induction n with
  | zero => simp [ofNat, add_zero]
  | succ k ih =>
    rw [Nat.add_succ]
    simp only [ofNat, ih, add_assoc]

theorem ofNat_mul (m n : Nat) : (ofNat (m * n) : R) = ofNat m * ofNat n := by
  induction n with
  | zero => simp [ofNat, mul_zero]
  | succ k ih =>
    rw [Nat.mul_succ, ofNat_add, ih]
    simp only [ofNat, left_distrib, mul_one]

theorem ofInt_zero : (ofInt 0 : R) = 0 := rfl
theorem ofInt_one : (ofInt 1 : R) = 1 := zero_add 1

theorem ofInt_neg (z : Int) : (ofInt (-z) : R) = -(ofInt z) := by
  cases z with
  | ofNat n =>
    cases n with
    | zero => exact neg_zero.symm
    | succ k => rfl
  | negSucc n =>
    change (ofNat (n + 1) : R) = -(-(ofNat (n + 1) : R))
    exact (neg_neg _).symm

theorem ofInt_sub_nat (m n : Nat) :
    (ofInt (Int.ofNat m - Int.ofNat n) : R) = ofNat m - ofNat n := by
  by_cases h : n ≤ m
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
    have hsub : Int.ofNat (n + k) - Int.ofNat n = Int.ofNat k := by
      simp only [Int.ofNat_eq_coe]; omega
    rw [hsub]
    change (ofNat k : R) = ofNat (n + k) - ofNat n
    rw [ofNat_add, add_comm (ofNat n) (ofNat k), add_sub_cancel]
  · have hlt : m < n := Nat.lt_of_not_ge h
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt hlt)
    have hsub : Int.ofNat m - Int.ofNat (m + 1 + k) = Int.negSucc k := by
      simp only [Int.ofNat_eq_coe, Int.negSucc_eq]; omega
    rw [hsub]
    change -(ofNat (k + 1) : R) = ofNat m - ofNat (m + 1 + k)
    have h1 : m + 1 + k = m + (k + 1) := by omega
    rw [h1, ofNat_add m (k + 1), sub_eq_add_neg, neg_add, ← add_assoc, add_right_neg, zero_add]

theorem ofInt_add (a b : Int) : (ofInt (a + b) : R) = ofInt a + ofInt b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      exact ofNat_add m n
    | negSucc n =>
      have h : Int.ofNat m + Int.negSucc n = Int.ofNat m - Int.ofNat (n + 1) := by
        simp only [Int.ofNat_eq_coe, Int.negSucc_eq]; omega
      rw [h, ofInt_sub_nat, sub_eq_add_neg]
      rfl
  | negSucc m =>
    cases b with
    | ofNat n =>
      have h : Int.negSucc m + Int.ofNat n = Int.ofNat n - Int.ofNat (m + 1) := by
        simp only [Int.ofNat_eq_coe, Int.negSucc_eq]; omega
      rw [h, ofInt_sub_nat, sub_eq_add_neg, add_comm]
      rfl
    | negSucc n =>
      have h : Int.negSucc m + Int.negSucc n = Int.negSucc (m + n + 1) := by
        simp only [Int.negSucc_eq]; omega
      rw [h]
      change -(ofNat (m + n + 1 + 1) : R) = -(ofNat (m + 1) : R) + -(ofNat (n + 1) : R)
      have h1 : m + n + 1 + 1 = (m + 1) + (n + 1) := by omega
      rw [h1, ofNat_add, neg_add]

theorem ofInt_mul (a b : Int) : (ofInt (a * b) : R) = ofInt a * ofInt b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      exact ofNat_mul m n
    | negSucc n =>
      have h : Int.ofNat m * Int.negSucc n = -(Int.ofNat (m * (n + 1))) := by
        show Int.ofNat m * (-(Int.ofNat (n + 1))) = -(Int.ofNat (m * (n + 1)))
        rw [Int.mul_neg]
        rfl
      rw [h, ofInt_neg]
      change -(ofNat (m * (n + 1)) : R) = ofNat m * -(ofNat (n + 1) : R)
      rw [mul_neg, ofNat_mul]
  | negSucc m =>
    cases b with
    | ofNat n =>
      have h : Int.negSucc m * Int.ofNat n = -(Int.ofNat ((m + 1) * n)) := by
        show (-(Int.ofNat (m + 1))) * Int.ofNat n = -(Int.ofNat ((m + 1) * n))
        rw [Int.neg_mul]
        rfl
      rw [h, ofInt_neg]
      change -(ofNat ((m + 1) * n) : R) = -(ofNat (m + 1) : R) * ofNat n
      rw [neg_mul, ofNat_mul]
    | negSucc n =>
      have h : Int.negSucc m * Int.negSucc n = Int.ofNat ((m + 1) * (n + 1)) := by
        show (-(Int.ofNat (m + 1))) * (-(Int.ofNat (n + 1))) = Int.ofNat ((m + 1) * (n + 1))
        rw [Int.neg_mul_neg]
        rfl
      rw [h]
      change (ofNat ((m + 1) * (n + 1)) : R) = -(ofNat (m + 1) : R) * -(ofNat (n + 1) : R)
      rw [neg_mul_neg, ofNat_mul]

/-- Scalar-integer ring constant `2 := 1 + 1`. -/
abbrev two (R : Type u) [CommRing R] : R := (1 : R) + 1

end CommRing

/-- Linearly ordered commutative ring with `0 < 1`. -/
class OrderedCommRing (R : Type u) extends CommRing R, LE R, LT R where
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : R}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : R, a < b ↔ a ≤ b ∧ ¬ b ≤ a
  add_le_add_left : ∀ {a b : R}, a ≤ b → ∀ c : R, c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos : ∀ {a b : R}, 0 < a → 0 < b → 0 < a * b
  zero_lt_one : (0 : R) < 1

namespace OrderedCommRing

variable {R : Type u} [OrderedCommRing R]

theorem le_of_lt {a b : R} (h : a < b) : a ≤ b :=
  ((lt_iff_le_not_le a b).mp h).1

theorem not_le_of_lt {a b : R} (h : a < b) : ¬ b ≤ a :=
  ((lt_iff_le_not_le a b).mp h).2

theorem ne_of_lt {a b : R} (h : a < b) : a ≠ b := by
  intro heq
  subst heq
  exact not_le_of_lt h (le_refl a)

theorem ne_of_gt {a b : R} (h : b < a) : a ≠ b :=
  (ne_of_lt h).symm

theorem lt_of_le_of_ne {a b : R} (hle : a ≤ b) (hne : a ≠ b) : a < b := by
  rw [lt_iff_le_not_le]
  refine ⟨hle, fun hba => hne (le_antisymm hle hba)⟩

theorem lt_of_le_of_lt {a b c : R} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [lt_iff_le_not_le]
  refine ⟨le_trans hab (le_of_lt hbc), fun hca => not_le_of_lt hbc (le_trans hca hab)⟩

theorem lt_of_lt_of_le {a b c : R} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [lt_iff_le_not_le]
  refine ⟨le_trans (le_of_lt hab) hbc, fun hca => not_le_of_lt hab (le_trans hbc hca)⟩

theorem lt_trans {a b c : R} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab (le_of_lt hbc)

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [CommRing.add_comm a c, CommRing.add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : R} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  le_trans (add_le_add_right hab c) (add_le_add_left hcd b)

theorem add_lt_add_left {a b : R} (h : a < b) (c : R) : c + a < c + b := by
  apply lt_of_le_of_ne (add_le_add_left (le_of_lt h) c)
  intro heq
  exact ne_of_lt h (CommRing.add_left_cancel heq)

theorem add_lt_add_right {a b : R} (h : a < b) (c : R) : a + c < b + c := by
  rw [CommRing.add_comm a c, CommRing.add_comm b c]
  exact add_lt_add_left h c

theorem add_nonneg {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h := add_le_add ha hb
  rw [CommRing.zero_add] at h
  exact h

theorem add_pos_of_pos_of_nonneg {a b : R} (ha : 0 < a) (hb : 0 ≤ b) : 0 < a + b := by
  have h1 : 0 + 0 < a + 0 := add_lt_add_right ha 0
  have h2 : a + 0 ≤ a + b := add_le_add_left hb a
  rw [CommRing.zero_add] at h1
  exact lt_of_lt_of_le h1 h2

theorem add_pos_of_nonneg_of_pos {a b : R} (ha : 0 ≤ a) (hb : 0 < b) : 0 < a + b := by
  rw [CommRing.add_comm]
  exact add_pos_of_pos_of_nonneg hb ha

theorem add_pos {a b : R} (ha : 0 < a) (hb : 0 < b) : 0 < a + b :=
  add_pos_of_pos_of_nonneg ha (le_of_lt hb)

theorem neg_le_neg {a b : R} (h : a ≤ b) : -b ≤ -a := by
  have h1 := add_le_add_left h (-a + -b)
  have hl : (-a + -b) + a = -b := by
    rw [CommRing.add_comm (-a) (-b), CommRing.add_assoc, CommRing.add_left_neg, CommRing.add_zero]
  have hr : (-a + -b) + b = -a := by
    rw [CommRing.add_assoc, CommRing.add_left_neg, CommRing.add_zero]
  rw [hl, hr] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := neg_le_neg h
  rw [CommRing.neg_zero] at h1
  exact h1

theorem neg_nonpos_of_nonneg {a : R} (h : 0 ≤ a) : -a ≤ 0 := by
  have h1 := neg_le_neg h
  rw [CommRing.neg_zero] at h1
  exact h1

theorem sub_nonneg {a b : R} : 0 ≤ a - b ↔ b ≤ a := by
  constructor
  · intro h
    have h1 := add_le_add_right h b
    rw [CommRing.zero_add, CommRing.sub_add_cancel] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h (-b)
    rw [CommRing.add_right_neg, ← CommRing.sub_eq_add_neg] at h1
    exact h1

theorem sub_pos {a b : R} : 0 < a - b ↔ b < a := by
  constructor
  · intro h
    have h1 := add_lt_add_right h b
    rw [CommRing.zero_add, CommRing.sub_add_cancel] at h1
    exact h1
  · intro h
    have h1 := add_lt_add_right h (-b)
    rw [CommRing.add_right_neg, ← CommRing.sub_eq_add_neg] at h1
    exact h1

theorem mul_le_mul_of_nonneg_left {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  rw [← sub_nonneg]
  have hsub : c * b - c * a = c * (b - a) := by
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.left_distrib, CommRing.mul_neg]
  rw [hsub]
  exact mul_nonneg hc (sub_nonneg.mpr hab)

theorem mul_le_mul_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [CommRing.mul_comm a c, CommRing.mul_comm b c]
  exact mul_le_mul_of_nonneg_left hab hc

theorem mul_lt_mul_of_pos_left {a b c : R} (hab : a < b) (hc : 0 < c) : c * a < c * b := by
  rw [← sub_pos]
  have hsub : c * b - c * a = c * (b - a) := by
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.left_distrib, CommRing.mul_neg]
  rw [hsub]
  exact mul_pos hc (sub_pos.mpr hab)

theorem mul_lt_mul_of_pos_right {a b c : R} (hab : a < b) (hc : 0 < c) : a * c < b * c := by
  rw [CommRing.mul_comm a c, CommRing.mul_comm b c]
  exact mul_lt_mul_of_pos_left hab hc

theorem sq_nonneg (a : R) : 0 ≤ a * a := by
  rcases le_total 0 a with h | h
  · exact mul_nonneg h h
  · have h' : 0 ≤ -a := neg_nonneg_of_nonpos h
    have hmul := mul_nonneg h' h'
    rw [CommRing.neg_mul_neg] at hmul
    exact hmul

theorem sq_pos_of_ne_zero {a : R} (ha : a ≠ 0) : 0 < a * a := by
  rcases le_total 0 a with h | h
  · have hpos : 0 < a := lt_of_le_of_ne h ha.symm
    exact mul_pos hpos hpos
  · have hneg : a < 0 := lt_of_le_of_ne h ha
    have hpos : 0 < -a := by
      have h1 := add_lt_add_right hneg (-a)
      rw [CommRing.add_right_neg, CommRing.zero_add] at h1
      exact h1
    have hmul := mul_pos hpos hpos
    rw [CommRing.neg_mul_neg] at hmul
    exact hmul

theorem sq_eq_zero_iff {a : R} : a * a = 0 ↔ a = 0 := by
  constructor
  · intro h
    by_cases ha : a = 0
    · exact ha
    · exfalso
      exact ne_of_lt (sq_pos_of_ne_zero ha) h.symm
  · intro h
    rw [h, CommRing.mul_zero]

theorem add_eq_zero_of_nonneg {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 0) :
    a = 0 ∧ b = 0 := by
  have ha0 : a ≤ 0 := by
    have h1 := add_le_add_left hb a
    rw [CommRing.add_zero, hab] at h1
    exact h1
  have haeq : a = 0 := le_antisymm ha0 ha
  rw [haeq, CommRing.zero_add] at hab
  exact ⟨haeq, hab⟩

theorem zero_lt_two : (0 : R) < (1 : R) + 1 :=
  add_pos zero_lt_one zero_lt_one

theorem one_lt_two : (1 : R) < (1 : R) + 1 := by
  have h := add_lt_add_left zero_lt_one (1 : R)
  rw [CommRing.add_zero] at h
  exact h

end OrderedCommRing

/-- Linearly ordered field with explicit inverse `inv`. -/
class OrderedField (R : Type u) extends OrderedCommRing R where
  inv : R → R
  mul_inv_cancel : ∀ {a : R}, a ≠ 0 → a * inv a = 1

namespace OrderedField

variable {R : Type u} [OrderedField R]

def div (a b : R) : R := a * inv b

theorem inv_mul_cancel {a : R} (ha : a ≠ 0) : inv a * a = 1 := by
  rw [CommRing.mul_comm, mul_inv_cancel ha]

theorem inv_pos {a : R} (ha : 0 < a) : 0 < inv a := by
  have hne : a ≠ 0 := OrderedCommRing.ne_of_gt ha
  rcases OrderedCommRing.le_total 0 (inv a) with h | h
  · apply OrderedCommRing.lt_of_le_of_ne h
    intro h0
    have h1 := mul_inv_cancel hne
    rw [← h0, CommRing.mul_zero] at h1
    exact OrderedCommRing.ne_of_lt OrderedCommRing.zero_lt_one h1
  · exfalso
    have hneg : 0 ≤ -inv a := OrderedCommRing.neg_nonneg_of_nonpos h
    have hprod : 0 ≤ a * (-inv a) := OrderedCommRing.mul_nonneg (OrderedCommRing.le_of_lt ha) hneg
    rw [CommRing.mul_neg, mul_inv_cancel hne] at hprod
    have h1 := OrderedCommRing.add_le_add_left hprod (1 : R)
    rw [CommRing.add_zero, CommRing.add_right_neg] at h1
    exact OrderedCommRing.not_le_of_lt OrderedCommRing.zero_lt_one h1

theorem inv_mul_eq_div (a b : R) : inv b * a = div a b :=
  CommRing.mul_comm (inv b) a

theorem div_mul_cancel {a b : R} (hb : b ≠ 0) : div a b * b = a := by
  unfold div
  rw [CommRing.mul_assoc, inv_mul_cancel hb, CommRing.mul_one]

theorem mul_div_cancel {a b : R} (hb : b ≠ 0) : b * div a b = a := by
  rw [CommRing.mul_comm, div_mul_cancel hb]

theorem div_self {a : R} (ha : a ≠ 0) : div a a = 1 :=
  mul_inv_cancel ha

theorem div_le_div_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : 0 < c) :
    div a c ≤ div b c :=
  OrderedCommRing.mul_le_mul_of_nonneg_right hab (OrderedCommRing.le_of_lt (inv_pos hc))

theorem le_div_iff {a b c : R} (hc : 0 < c) : a ≤ div b c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := OrderedCommRing.ne_of_gt hc
  constructor
  · intro h
    have h1 := OrderedCommRing.mul_le_mul_of_nonneg_right h (OrderedCommRing.le_of_lt hc)
    rw [div_mul_cancel hne] at h1
    exact h1
  · intro h
    have h1 := OrderedCommRing.mul_le_mul_of_nonneg_right h (OrderedCommRing.le_of_lt (inv_pos hc))
    rw [CommRing.mul_assoc, mul_inv_cancel hne, CommRing.mul_one] at h1
    exact h1

theorem div_le_iff {a b c : R} (hc : 0 < c) : div a c ≤ b ↔ a ≤ b * c := by
  have hne : c ≠ 0 := OrderedCommRing.ne_of_gt hc
  constructor
  · intro h
    have h1 := OrderedCommRing.mul_le_mul_of_nonneg_right h (OrderedCommRing.le_of_lt hc)
    rw [div_mul_cancel hne] at h1
    exact h1
  · intro h
    have h1 := OrderedCommRing.mul_le_mul_of_nonneg_right h (OrderedCommRing.le_of_lt (inv_pos hc))
    rw [CommRing.mul_assoc, mul_inv_cancel hne, CommRing.mul_one] at h1
    exact h1

theorem div_add_div_same (a b c : R) : div a c + div b c = div (a + b) c := by
  unfold div
  rw [← CommRing.right_distrib]

theorem inv_mul_mul_inv (a b : R) (ha : a ≠ 0) (hb : b ≠ 0) :
    inv (a * b) = inv a * inv b := by
  have hab : a * b ≠ 0 := by
    intro h
    have h1 : inv a * (a * b) = inv a * 0 := congrArg (inv a * ·) h
    rw [← CommRing.mul_assoc, inv_mul_cancel ha, CommRing.one_mul, CommRing.mul_zero] at h1
    exact hb h1
  have h1 : (a * b) * inv (a * b) = (a * b) * (inv a * inv b) := by
    rw [mul_inv_cancel hab]
    calc (1 : R)
        = 1 * 1 := (CommRing.one_mul 1).symm
      _ = (a * inv a) * (b * inv b) := by rw [mul_inv_cancel ha, mul_inv_cancel hb]
      _ = (a * b) * (inv a * inv b) := by
          rw [CommRing.mul_assoc, ← CommRing.mul_assoc (inv a) b (inv b),
              CommRing.mul_comm (inv a) b, CommRing.mul_assoc b (inv a) (inv b),
              ← CommRing.mul_assoc]
  have h2 : inv (a * b) * ((a * b) * inv (a * b)) = inv (a * b) * ((a * b) * (inv a * inv b)) :=
    congrArg (inv (a * b) * ·) h1
  rw [← CommRing.mul_assoc, inv_mul_cancel hab, CommRing.one_mul] at h2
  rw [← CommRing.mul_assoc, inv_mul_cancel hab, CommRing.one_mul] at h2
  exact h2

end OrderedField

/-- Concrete `OrderedCommRing Int` instance, witnessing consistency & inhabitation. -/
instance : Zero Int := ⟨0⟩
instance : One Int := ⟨1⟩

instance : OrderedCommRing Int where
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_left_neg := Int.add_left_neg
  sub_eq_add_neg := fun _ _ => Int.sub_eq_add_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add
  le_refl := Int.le_refl
  le_trans := fun h1 h2 => Int.le_trans h1 h2
  le_antisymm := fun h1 h2 => Int.le_antisymm h1 h2
  le_total := Int.le_total
  lt_iff_le_not_le := by
    intro a b
    omega
  add_le_add_left := by
    intro a b h c
    omega
  mul_nonneg := fun ha hb => Int.mul_nonneg ha hb
  mul_pos := fun ha hb => Int.mul_pos ha hb
  zero_lt_one := by decide

/-- Exact rational numbers constructed directly as a quotient of `(num : Int, den : Int, 0 < den)`
    so `OrderedField RatQ` is constructively inhabited with zero external dependencies. -/
structure RawRat where
  num : Int
  den : Int
  den_pos : 0 < den

def RawRat.equiv (a b : RawRat) : Prop :=
  a.num * b.den = b.num * a.den

theorem RawRat.equiv_refl (a : RawRat) : RawRat.equiv a a := rfl

theorem RawRat.equiv_symm {a b : RawRat} (h : RawRat.equiv a b) : RawRat.equiv b a := h.symm

theorem RawRat.equiv_trans {a b c : RawRat} (h1 : RawRat.equiv a b) (h2 : RawRat.equiv b c) :
    RawRat.equiv a c := by
  unfold RawRat.equiv at *
  have hb : b.den ≠ 0 := by have := b.den_pos; omega
  have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by
    calc (a.num * c.den) * b.den
        = (a.num * b.den) * c.den := by rw [Int.mul_assoc, Int.mul_comm c.den b.den, ← Int.mul_assoc]
      _ = (b.num * a.den) * c.den := by rw [h1]
      _ = (b.num * c.den) * a.den := by rw [Int.mul_assoc, Int.mul_comm a.den c.den, ← Int.mul_assoc]
      _ = (c.num * b.den) * a.den := by rw [h2]
      _ = (c.num * a.den) * b.den := by rw [Int.mul_assoc, Int.mul_comm b.den a.den, ← Int.mul_assoc]
  exact Int.eq_of_mul_eq_mul_right hb hmul

instance : Setoid RawRat where
  r := RawRat.equiv
  iseqv := ⟨RawRat.equiv_refl, RawRat.equiv_symm, RawRat.equiv_trans⟩

abbrev RatQ := Quotient (inferInstance : Setoid RawRat)

namespace RatQ

def mk (n d : Int) (hd : 0 < d) : RatQ := Quotient.mk _ ⟨n, d, hd⟩

def ofInt (n : Int) : RatQ := mk n 1 (by decide)

def add (x y : RatQ) : RatQ :=
  Quotient.liftOn₂ x y
    (fun a b => mk (a.num * b.den + b.num * a.den) (a.den * b.den) (Int.mul_pos a.den_pos b.den_pos))
    (by
      intro a1 b1 a2 b2 ha hb
      apply Quotient.sound
      change (a1.num * b1.den + b1.num * a1.den) * (a2.den * b2.den) =
             (a2.num * b2.den + b2.num * a2.den) * (a1.den * b1.den)
      change a1.num * a2.den = a2.num * a1.den at ha
      change b1.num * b2.den = b2.num * b1.den at hb
      rw [Int.add_mul, Int.add_mul]
      have t1 : (a1.num * b1.den) * (a2.den * b2.den) = (a2.num * b2.den) * (a1.den * b1.den) := by
        calc (a1.num * b1.den) * (a2.den * b2.den)
            = (a1.num * a2.den) * (b1.den * b2.den) := by
                rw [Int.mul_assoc, ← Int.mul_assoc b1.den a2.den b2.den,
                    Int.mul_comm b1.den a2.den, Int.mul_assoc a2.den b1.den b2.den, ← Int.mul_assoc]
          _ = (a2.num * a1.den) * (b1.den * b2.den) := by rw [ha]
          _ = (a2.num * b2.den) * (a1.den * b1.den) := by
                rw [Int.mul_assoc, Int.mul_comm b1.den b2.den, ← Int.mul_assoc a1.den b2.den b1.den,
                    Int.mul_comm a1.den b2.den, Int.mul_assoc b2.den a1.den b1.den, ← Int.mul_assoc]
      have t2 : (b1.num * a1.den) * (a2.den * b2.den) = (b2.num * a2.den) * (a1.den * b1.den) := by
        calc (b1.num * a1.den) * (a2.den * b2.den)
            = (b1.num * b2.den) * (a1.den * a2.den) := by
                rw [Int.mul_assoc, Int.mul_comm a2.den b2.den, ← Int.mul_assoc a1.den b2.den a2.den,
                    Int.mul_comm a1.den b2.den, Int.mul_assoc b2.den a1.den a2.den, ← Int.mul_assoc]
          _ = (b2.num * b1.den) * (a1.den * a2.den) := by rw [hb]
          _ = (b2.num * a2.den) * (a1.den * b1.den) := by
                rw [Int.mul_assoc, Int.mul_comm a1.den a2.den, ← Int.mul_assoc b1.den a2.den a1.den,
                    Int.mul_comm b1.den a2.den, Int.mul_assoc a2.den b1.den a1.den,
                    Int.mul_comm b1.den a1.den, ← Int.mul_assoc]
      rw [t1, t2])

def neg (x : RatQ) : RatQ :=
  Quotient.liftOn x (fun a => mk (-a.num) a.den a.den_pos) (by
    intro a b h
    apply Quotient.sound
    change (-a.num) * b.den = (-b.num) * a.den
    change a.num * b.den = b.num * a.den at h
    rw [Int.neg_mul, Int.neg_mul, h])

def mul (x y : RatQ) : RatQ :=
  Quotient.liftOn₂ x y
    (fun a b => mk (a.num * b.num) (a.den * b.den) (Int.mul_pos a.den_pos b.den_pos))
    (by
      intro a1 b1 a2 b2 ha hb
      apply Quotient.sound
      change (a1.num * b1.num) * (a2.den * b2.den) = (a2.num * b2.num) * (a1.den * b1.den)
      change a1.num * a2.den = a2.num * a1.den at ha
      change b1.num * b2.den = b2.num * b1.den at hb
      calc (a1.num * b1.num) * (a2.den * b2.den)
          = (a1.num * a2.den) * (b1.num * b2.den) := by
              rw [Int.mul_assoc, ← Int.mul_assoc b1.num a2.den b2.den,
                  Int.mul_comm b1.num a2.den, Int.mul_assoc a2.den b1.num b2.den, ← Int.mul_assoc]
        _ = (a2.num * a1.den) * (b2.num * b1.den) := by rw [ha, hb]
        _ = (a2.num * b2.num) * (a1.den * b1.den) := by
              rw [Int.mul_assoc, ← Int.mul_assoc a1.den b2.num b1.den,
                  Int.mul_comm a1.den b2.num, Int.mul_assoc b2.num a1.den b1.den, ← Int.mul_assoc])

def inv (x : RatQ) : RatQ :=
  Quotient.liftOn x
    (fun a =>
      if hpos : 0 < a.num then mk a.den a.num hpos
      else if hneg : a.num < 0 then mk (-a.den) (-a.num) (by omega)
      else ofInt 0)
    (by
      intro a b h
      change a.num * b.den = b.num * a.den at h
      have ha_den := a.den_pos
      have hb_den := b.den_pos
      dsimp only
      split
      · rename_i hapos
        have hbpos : 0 < b.num := by
          apply Decidable.byContradiction
          intro hnb
          have hle : b.num ≤ 0 := by omega
          have h1 : b.num * a.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hle (by omega)
          have h2 : 0 < a.num * b.den := Int.mul_pos hapos hb_den
          omega
        simp only [hbpos, ↓reduceDIte]
        apply Quotient.sound
        change a.den * b.num = b.den * a.num
        rw [Int.mul_comm a.den b.num, Int.mul_comm b.den a.num, h]
      · rename_i hanpos
        split
        · rename_i haneg
          have hbnpos : ¬ 0 < b.num := by
            intro hbpos
            have h1 : a.num * b.den < 0 := by
              have := Int.mul_pos (show 0 < -a.num by omega) hb_den
              rw [Int.neg_mul] at this; omega
            have h2 : 0 < b.num * a.den := Int.mul_pos hbpos ha_den
            omega
          have hbneg : b.num < 0 := by
            apply Decidable.byContradiction
            intro hnb
            have hb0 : b.num = 0 := by omega
            rw [hb0, Int.zero_mul] at h
            have h1 : a.num * b.den < 0 := by
              have := Int.mul_pos (show 0 < -a.num by omega) hb_den
              rw [Int.neg_mul] at this; omega
            omega
          simp only [hbnpos, hbneg, ↓reduceDIte]
          apply Quotient.sound
          change (-a.den) * (-b.num) = (-b.den) * (-a.num)
          rw [Int.neg_mul_neg, Int.neg_mul_neg, Int.mul_comm a.den b.num, Int.mul_comm b.den a.num, h]
        · rename_i hanneg
          have ha0 : a.num = 0 := by omega
          rw [ha0, Int.zero_mul] at h
          have hb0 : b.num = 0 := by
            have hne : a.den ≠ 0 := by omega
            have := Int.eq_of_mul_eq_mul_right hne (by simpa [Int.zero_mul] using h.symm : b.num * a.den = 0 * a.den)
            exact this
          simp [hb0])

def le (x y : RatQ) : Prop :=
  Quotient.liftOn₂ x y
    (fun a b => a.num * b.den ≤ b.num * a.den)
    (by
      intro a1 b1 a2 b2 ha hb
      change a1.num * a2.den = a2.num * a1.den at ha
      change b1.num * b2.den = b2.num * b1.den at hb
      apply propext
      have hpos1 : 0 < a2.den * b2.den := Int.mul_pos a2.den_pos b2.den_pos
      have hpos2 : 0 < a1.den * b1.den := Int.mul_pos a1.den_pos b1.den_pos
      have hl : (a1.num * b1.den) * (a2.den * b2.den) = (a2.num * b2.den) * (a1.den * b1.den) := by
        calc (a1.num * b1.den) * (a2.den * b2.den)
            = (a1.num * a2.den) * (b1.den * b2.den) := by
                rw [Int.mul_assoc, ← Int.mul_assoc b1.den a2.den b2.den,
                    Int.mul_comm b1.den a2.den, Int.mul_assoc a2.den b1.den b2.den, ← Int.mul_assoc]
          _ = (a2.num * a1.den) * (b1.den * b2.den) := by rw [ha]
          _ = (a2.num * b2.den) * (a1.den * b1.den) := by
                rw [Int.mul_assoc, Int.mul_comm b1.den b2.den, ← Int.mul_assoc a1.den b2.den b1.den,
                    Int.mul_comm a1.den b2.den, Int.mul_assoc b2.den a1.den b1.den, ← Int.mul_assoc]
      have hr : (b1.num * a1.den) * (a2.den * b2.den) = (b2.num * a2.den) * (a1.den * b1.den) := by
        calc (b1.num * a1.den) * (a2.den * b2.den)
            = (b1.num * b2.den) * (a1.den * a2.den) := by
                rw [Int.mul_assoc, Int.mul_comm a2.den b2.den, ← Int.mul_assoc a1.den b2.den a2.den,
                    Int.mul_comm a1.den b2.den, Int.mul_assoc b2.den a1.den a2.den, ← Int.mul_assoc]
          _ = (b2.num * b1.den) * (a1.den * a2.den) := by rw [hb]
          _ = (b2.num * a2.den) * (a1.den * b1.den) := by
                rw [Int.mul_assoc, Int.mul_comm a1.den a2.den, ← Int.mul_assoc b1.den a2.den a1.den,
                    Int.mul_comm b1.den a2.den, Int.mul_assoc a2.den b1.den a1.den,
                    Int.mul_comm b1.den a1.den, ← Int.mul_assoc]
      constructor
      · intro h
        have h1 : (a1.num * b1.den) * (a2.den * b2.den) ≤ (b1.num * a1.den) * (a2.den * b2.den) :=
          Int.mul_le_mul_of_nonneg_right h (by omega)
        rw [hl, hr] at h1
        exact Int.le_of_mul_le_mul_right h1 hpos2
      · intro h
        have h1 : (a2.num * b2.den) * (a1.den * b1.den) ≤ (b2.num * a2.den) * (a1.den * b1.den) :=
          Int.mul_le_mul_of_nonneg_right h (by omega)
        rw [← hl, ← hr] at h1
        exact Int.le_of_mul_le_mul_right h1 hpos1)

instance : Zero RatQ := ⟨ofInt 0⟩
instance : One RatQ := ⟨ofInt 1⟩
instance : Add RatQ := ⟨add⟩
instance : Neg RatQ := ⟨neg⟩
instance : Sub RatQ := ⟨fun x y => add x (neg y)⟩
instance : Mul RatQ := ⟨mul⟩
instance : LE RatQ := ⟨le⟩
instance : LT RatQ := ⟨fun x y => le x y ∧ ¬ le y x⟩

instance : OrderedField RatQ where
  add_assoc := by
    intro x y z
    refine Quotient.inductionOn₃ x y z ?_
    intro a b c
    apply Quotient.sound
    change ((a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den)) * (a.den * (b.den * c.den)) =
           (a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den) * ((a.den * b.den) * c.den)
    have h1 : (a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den) =
              a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den := by
      rw [Int.add_mul, Int.add_mul, Int.add_assoc]
      congr 1
      · exact Int.mul_assoc _ _ _
      · congr 1
        · rw [Int.mul_assoc, Int.mul_comm a.den c.den, ← Int.mul_assoc]
        · rw [Int.mul_comm a.den b.den, ← Int.mul_assoc]
    rw [h1, Int.mul_assoc]
  add_comm := by
    intro x y
    refine Quotient.inductionOn₂ x y ?_
    intro a b
    apply Quotient.sound
    change (a.num * b.den + b.num * a.den) * (b.den * a.den) =
           (b.num * a.den + a.num * b.den) * (a.den * b.den)
    rw [Int.add_comm (a.num * b.den), Int.mul_comm b.den a.den]
  zero_add := by
    intro x
    refine Quotient.inductionOn x ?_
    intro a
    apply Quotient.sound
    change (0 * a.den + a.num * 1) * a.den = a.num * (1 * a.den)
    simp [Int.zero_mul, Int.zero_add, Int.mul_one, Int.one_mul]
  add_left_neg := by
    intro x
    refine Quotient.inductionOn x ?_
    intro a
    apply Quotient.sound
    change ((-a.num) * a.den + a.num * a.den) * 1 = 0 * (a.den * a.den)
    rw [Int.neg_mul, Int.add_left_neg, Int.zero_mul, Int.zero_mul]
  sub_eq_add_neg := fun _ _ => rfl
  mul_assoc := by
    intro x y z
    refine Quotient.inductionOn₃ x y z ?_
    intro a b c
    apply Quotient.sound
    change ((a.num * b.num) * c.num) * (a.den * (b.den * c.den)) =
           (a.num * (b.num * c.num)) * ((a.den * b.den) * c.den)
    rw [Int.mul_assoc a.num b.num c.num, Int.mul_assoc a.den b.den c.den]
  mul_comm := by
    intro x y
    refine Quotient.inductionOn₂ x y ?_
    intro a b
    apply Quotient.sound
    change (a.num * b.num) * (b.den * a.den) = (b.num * a.num) * (a.den * b.den)
    rw [Int.mul_comm a.num b.num, Int.mul_comm b.den a.den]
  one_mul := by
    intro x
    refine Quotient.inductionOn x ?_
    intro a
    apply Quotient.sound
    change (1 * a.num) * a.den = a.num * (1 * a.den)
    simp [Int.one_mul]
  left_distrib := by
    intro x y z
    refine Quotient.inductionOn₃ x y z ?_
    intro a b c
    apply Quotient.sound
    change (a.num * (b.num * c.den + c.num * b.den)) * ((a.den * b.den) * (a.den * c.den)) =
           ((a.num * b.num) * (a.den * c.den) + (a.num * c.num) * (a.den * b.den)) * (a.den * (b.den * c.den))
    rw [Int.mul_add, Int.add_mul, Int.add_mul]
    congr 1
    · calc (a.num * (b.num * c.den)) * ((a.den * b.den) * (a.den * c.den))
          = ((a.num * b.num) * c.den) * (a.den * (b.den * (a.den * c.den))) := by
              rw [Int.mul_assoc a.num b.num c.den, Int.mul_assoc a.den b.den (a.den * c.den)]
        _ = ((a.num * b.num) * (a.den * c.den)) * (a.den * (b.den * c.den)) := by
              have h : c.den * (a.den * (b.den * (a.den * c.den))) =
                       (a.den * c.den) * (a.den * (b.den * c.den)) := by
                calc c.den * (a.den * (b.den * (a.den * c.den)))
                    = (c.den * a.den) * (b.den * (a.den * c.den)) := (Int.mul_assoc _ _ _).symm
                  _ = (a.den * c.den) * ((b.den * a.den) * c.den) := by
                        rw [Int.mul_comm c.den a.den, Int.mul_assoc b.den a.den c.den]
                  _ = (a.den * c.den) * ((a.den * b.den) * c.den) := by rw [Int.mul_comm b.den a.den]
                  _ = (a.den * c.den) * (a.den * (b.den * c.den)) := by rw [Int.mul_assoc a.den b.den c.den]
              rw [Int.mul_assoc (a.num * b.num), Int.mul_assoc (a.num * b.num), h]
    · calc (a.num * (c.num * b.den)) * ((a.den * b.den) * (a.den * c.den))
          = ((a.num * c.num) * b.den) * ((a.den * b.den) * (a.den * c.den)) := by
              rw [Int.mul_assoc a.num c.num b.den]
        _ = ((a.num * c.num) * (a.den * b.den)) * (a.den * (b.den * c.den)) := by
              have h : b.den * ((a.den * b.den) * (a.den * c.den)) =
                       (a.den * b.den) * (a.den * (b.den * c.den)) := by
                calc b.den * ((a.den * b.den) * (a.den * c.den))
                    = (a.den * b.den) * (b.den * (a.den * c.den)) := by
                        rw [← Int.mul_assoc, Int.mul_comm b.den (a.den * b.den), Int.mul_assoc]
                  _ = (a.den * b.den) * ((b.den * a.den) * c.den) := by rw [Int.mul_assoc b.den a.den c.den]
                  _ = (a.den * b.den) * ((a.den * b.den) * c.den) := by rw [Int.mul_comm b.den a.den]
                  _ = (a.den * b.den) * (a.den * (b.den * c.den)) := by rw [Int.mul_assoc a.den b.den c.den]
              rw [Int.mul_assoc (a.num * c.num), Int.mul_assoc (a.num * c.num), h]
  le_refl := by
    intro x
    refine Quotient.inductionOn x ?_
    intro a
    exact Int.le_refl _
  le_trans := by
    intro x y z
    refine Quotient.inductionOn₃ x y z ?_
    intro a b c h1 h2
    change a.num * b.den ≤ b.num * a.den at h1
    change b.num * c.den ≤ c.num * b.den at h2
    change a.num * c.den ≤ c.num * a.den
    have hc : 0 ≤ c.den := by have := c.den_pos; omega
    have ha : 0 ≤ a.den := by have := a.den_pos; omega
    have m1 := Int.mul_le_mul_of_nonneg_right h1 hc
    have m2 := Int.mul_le_mul_of_nonneg_right h2 ha
    have eq1 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by
      rw [Int.mul_assoc, Int.mul_comm a.den c.den, ← Int.mul_assoc]
    rw [eq1] at m1
    have htr := Int.le_trans m1 m2
    have eqL : (a.num * b.den) * c.den = (a.num * c.den) * b.den := by
      rw [Int.mul_assoc, Int.mul_comm b.den c.den, ← Int.mul_assoc]
    have eqR : (c.num * b.den) * a.den = (c.num * a.den) * b.den := by
      rw [Int.mul_assoc, Int.mul_comm b.den a.den, ← Int.mul_assoc]
    rw [eqL, eqR] at htr
    exact Int.le_of_mul_le_mul_right htr b.den_pos
  le_antisymm := by
    intro x y
    refine Quotient.inductionOn₂ x y ?_
    intro a b h1 h2
    apply Quotient.sound
    exact Int.le_antisymm h1 h2
  le_total := by
    intro x y
    refine Quotient.inductionOn₂ x y ?_
    intro a b
    exact Int.le_total _ _
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  add_le_add_left := by
    intro x y h z
    revert h
    refine Quotient.inductionOn₃ x y z ?_
    intro a b c h
    change a.num * b.den ≤ b.num * a.den at h
    change (c.num * a.den + a.num * c.den) * (c.den * b.den) ≤
           (c.num * b.den + b.num * c.den) * (c.den * a.den)
    rw [Int.add_mul, Int.add_mul]
    have hsame : (c.num * a.den) * (c.den * b.den) = (c.num * b.den) * (c.den * a.den) := by
      calc (c.num * a.den) * (c.den * b.den)
          = c.num * (a.den * (c.den * b.den)) := Int.mul_assoc _ _ _
        _ = c.num * (b.den * (c.den * a.den)) := by
              congr 1
              rw [Int.mul_comm c.den b.den, ← Int.mul_assoc, Int.mul_comm a.den b.den,
                  Int.mul_assoc, Int.mul_comm a.den c.den]
        _ = (c.num * b.den) * (c.den * a.den) := (Int.mul_assoc _ _ _).symm
    rw [hsame]
    have hcc : 0 ≤ c.den * c.den := Int.mul_nonneg (by have := c.den_pos; omega) (by have := c.den_pos; omega)
    have hmul := Int.mul_le_mul_of_nonneg_right h hcc
    have eL : (a.num * c.den) * (c.den * b.den) = (a.num * b.den) * (c.den * c.den) := by
      rw [Int.mul_assoc, Int.mul_comm c.den b.den, ← Int.mul_assoc c.den b.den c.den,
          Int.mul_comm c.den b.den, Int.mul_assoc b.den c.den c.den, ← Int.mul_assoc]
    have eR : (b.num * c.den) * (c.den * a.den) = (b.num * a.den) * (c.den * c.den) := by
      rw [Int.mul_assoc, Int.mul_comm c.den a.den, ← Int.mul_assoc c.den a.den c.den,
          Int.mul_comm c.den a.den, Int.mul_assoc a.den c.den c.den, ← Int.mul_assoc]
    rw [eL, eR]
    omega
  mul_nonneg := by
    intro x y hx hy
    revert hx hy
    refine Quotient.inductionOn₂ x y ?_
    intro a b ha hb
    change 0 * a.den ≤ a.num * 1 at ha
    change 0 * b.den ≤ b.num * 1 at hb
    change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
    simp only [Int.zero_mul, Int.mul_one] at *
    exact Int.mul_nonneg ha hb
  mul_pos := by
    intro x y hx hy
    revert hx hy
    refine Quotient.inductionOn₂ x y ?_
    intro a b ha hb
    have ha' : 0 < a.num := by
      have h1 : 0 * a.den ≤ a.num * 1 := ha.1
      have h2 : ¬ a.num * 1 ≤ 0 * a.den := ha.2
      simp only [Int.zero_mul, Int.mul_one] at h1 h2
      omega
    have hb' : 0 < b.num := by
      have h1 : 0 * b.den ≤ b.num * 1 := hb.1
      have h2 : ¬ b.num * 1 ≤ 0 * b.den := hb.2
      simp only [Int.zero_mul, Int.mul_one] at h1 h2
      omega
    have hp : 0 < a.num * b.num := Int.mul_pos ha' hb'
    constructor
    · change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
      simp only [Int.zero_mul, Int.mul_one]; omega
    · change ¬ (a.num * b.num) * 1 ≤ 0 * (a.den * b.den)
      simp only [Int.zero_mul, Int.mul_one]; omega
  zero_lt_one := by
    constructor
    · change (0 : Int) * 1 ≤ 1 * 1; decide
    · change ¬ ((1 : Int) * 1 ≤ 0 * 1); decide
  inv := inv
  mul_inv_cancel := by
    intro x hx
    revert hx
    refine Quotient.inductionOn x ?_
    intro a ha
    have hnum : a.num ≠ 0 := by
      intro h0
      apply ha
      apply Quotient.sound
      change a.num * 1 = 0 * a.den
      rw [h0, Int.zero_mul, Int.zero_mul]
    change mul (Quotient.mk _ a)
      (if hpos : 0 < a.num then mk a.den a.num hpos
       else if hneg : a.num < 0 then mk (-a.den) (-a.num) (by omega)
       else ofInt 0) = ofInt 1
    split
    · rename_i hpos
      apply Quotient.sound
      change (a.num * a.den) * 1 = 1 * (a.den * a.num)
      rw [Int.mul_one, Int.one_mul, Int.mul_comm]
    · rename_i hnpos
      have hneg : a.num < 0 := by omega
      simp only [hneg, ↓reduceDIte]
      apply Quotient.sound
      change (a.num * (-a.den)) * 1 = 1 * (a.den * (-a.num))
      rw [Int.mul_one, Int.one_mul, Int.mul_neg, Int.mul_neg, Int.mul_comm]

end RatQ

/-! ### Architecture v2 Constructive Extensions (`F2`, `GaussQ`, `finSum`, `Vec`/`Mat`, `detMat`) -/

/-- Characteristic-2 finite field `F₂` (`false = 0`, `true = 1`, `xor = + = -`, `and = *`). -/
abbrev F2 := Bool

instance F2.instCommRing : CommRing F2 where
  zero := false
  one := true
  add := Bool.xor
  sub := Bool.xor
  neg := id
  mul := Bool.and
  add_assoc := by intro a b c; cases a <;> cases b <;> cases c <;> rfl
  add_comm := by intro a b; cases a <;> cases b <;> rfl
  zero_add := by intro a; cases a <;> rfl
  add_left_neg := by intro a; cases a <;> rfl
  sub_eq_add_neg := by intro a b; cases a <;> cases b <;> rfl
  mul_assoc := by intro a b c; cases a <;> cases b <;> cases c <;> rfl
  mul_comm := by intro a b; cases a <;> cases b <;> rfl
  one_mul := by intro a; cases a <;> rfl
  left_distrib := by intro a b c; cases a <;> cases b <;> cases c <;> rfl

theorem F2.char_two (a : F2) : a + a = 0 := by
  cases a <;> rfl

theorem F2.add_self_cancel (a b : F2) : a + b + b = a := by
  cases a <;> cases b <;> rfl

theorem F2.zero_ne_one : (0 : F2) ≠ 1 := by
  decide

/-- Constructive Gaussian rationals `ℚ[i] = RatQ × RatQ` with exact conjugation. -/
@[ext]
structure GaussQ where
  re : RatQ
  im : RatQ

namespace GaussQ

def zero : GaussQ := ⟨0, 0⟩
def one : GaussQ := ⟨1, 0⟩
def add (a b : GaussQ) : GaussQ := ⟨a.re + b.re, a.im + b.im⟩
def neg (a : GaussQ) : GaussQ := ⟨-a.re, -a.im⟩
def sub (a b : GaussQ) : GaussQ := ⟨a.re - b.re, a.im - b.im⟩
def mul (a b : GaussQ) : GaussQ := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩

def conj (z : GaussQ) : GaussQ := ⟨z.re, -z.im⟩
def normSqQ (z : GaussQ) : RatQ := z.re * z.re + z.im * z.im
def inv (z : GaussQ) : GaussQ :=
  let d := OrderedField.inv (normSqQ z)
  ⟨z.re * d, -z.im * d⟩

instance : Zero GaussQ := ⟨zero⟩
instance : One GaussQ := ⟨one⟩
instance : Add GaussQ := ⟨add⟩
instance : Neg GaussQ := ⟨neg⟩
instance : Sub GaussQ := ⟨sub⟩
instance : Mul GaussQ := ⟨mul⟩

instance instCommRing : CommRing GaussQ where
  add_assoc := by
    intro a b c
    apply GaussQ.ext <;> exact CommRing.add_assoc _ _ _
  add_comm := by
    intro a b
    apply GaussQ.ext <;> exact CommRing.add_comm _ _
  zero_add := by
    intro a
    apply GaussQ.ext <;> exact CommRing.zero_add _
  add_left_neg := by
    intro a
    apply GaussQ.ext <;> exact CommRing.add_left_neg _
  sub_eq_add_neg := by
    intro a b
    apply GaussQ.ext <;> exact CommRing.sub_eq_add_neg _ _
  mul_assoc := by
    intro a b c
    apply GaussQ.ext
    · change (a.re * b.re - a.im * b.im) * c.re - (a.re * b.im + a.im * b.re) * c.im =
             a.re * (b.re * c.re - b.im * c.im) - a.im * (b.re * c.im + b.im * c.re)
      simp only [CommRing.sub_eq_add_neg, CommRing.right_distrib, CommRing.left_distrib,
                 CommRing.neg_add, CommRing.neg_mul, CommRing.mul_neg, CommRing.neg_neg,
                 CommRing.mul_assoc]
      calc a.re * (b.re * c.re) + -(a.im * (b.im * c.re)) +
            (-(a.re * (b.im * c.im)) + -(a.im * (b.re * c.im)))
          = a.re * (b.re * c.re) + (-(a.re * (b.im * c.im)) +
            (-(a.im * (b.im * c.re)) + -(a.im * (b.re * c.im)))) := by
              rw [CommRing.add_assoc, CommRing.add_left_comm (-(a.im * (b.im * c.re)))]
        _ = a.re * (b.re * c.re) + -(a.re * (b.im * c.im)) +
            (-(a.im * (b.re * c.im)) + -(a.im * (b.im * c.re))) := by
              rw [← CommRing.add_assoc, CommRing.add_comm (-(a.im * (b.im * c.re)))]
    · change (a.re * b.re - a.im * b.im) * c.im + (a.re * b.im + a.im * b.re) * c.re =
             a.re * (b.re * c.im + b.im * c.re) + a.im * (b.re * c.re - b.im * c.im)
      simp only [CommRing.sub_eq_add_neg, CommRing.right_distrib, CommRing.left_distrib,
                 CommRing.neg_mul, CommRing.mul_neg, CommRing.mul_assoc]
      calc a.re * (b.re * c.im) + -(a.im * (b.im * c.im)) +
            (a.re * (b.im * c.re) + a.im * (b.re * c.re))
          = a.re * (b.re * c.im) + (a.re * (b.im * c.re) +
            (-(a.im * (b.im * c.im)) + a.im * (b.re * c.re))) := by
              rw [CommRing.add_assoc, CommRing.add_left_comm (-(a.im * (b.im * c.im)))]
        _ = a.re * (b.re * c.im) + a.re * (b.im * c.re) +
            (a.im * (b.re * c.re) + -(a.im * (b.im * c.im))) := by
              rw [← CommRing.add_assoc, CommRing.add_comm (-(a.im * (b.im * c.im)))]
  mul_comm := by
    intro a b
    apply GaussQ.ext
    · change a.re * b.re - a.im * b.im = b.re * a.re - b.im * a.im
      rw [CommRing.mul_comm a.re b.re, CommRing.mul_comm a.im b.im]
    · change a.re * b.im + a.im * b.re = b.re * a.im + b.im * a.re
      rw [CommRing.mul_comm a.re b.im, CommRing.mul_comm a.im b.re, CommRing.add_comm]
  one_mul := by
    intro a
    apply GaussQ.ext
    · change (1 : RatQ) * a.re - 0 * a.im = a.re
      rw [CommRing.one_mul, CommRing.zero_mul, CommRing.sub_eq_add_neg,
          CommRing.neg_zero, CommRing.add_zero]
    · change (1 : RatQ) * a.im + 0 * a.re = a.im
      rw [CommRing.one_mul, CommRing.zero_mul, CommRing.add_zero]
  left_distrib := by
    intro a b c
    apply GaussQ.ext
    · change a.re * (b.re + c.re) - a.im * (b.im + c.im) =
             (a.re * b.re - a.im * b.im) + (a.re * c.re - a.im * c.im)
      simp only [CommRing.sub_eq_add_neg, CommRing.left_distrib, CommRing.neg_add]
      rw [CommRing.add_assoc, CommRing.add_left_comm (a.re * c.re), ← CommRing.add_assoc]
    · change a.re * (b.im + c.im) + a.im * (b.re + c.re) =
             (a.re * b.im + a.im * b.re) + (a.re * c.im + a.im * c.re)
      simp only [CommRing.left_distrib]
      rw [CommRing.add_assoc, CommRing.add_left_comm (a.re * c.im), ← CommRing.add_assoc]

theorem conj_mul (a b : GaussQ) : conj (a * b) = conj b * conj a := by
  apply GaussQ.ext
  · change a.re * b.re - a.im * b.im = b.re * a.re - (-b.im) * (-a.im)
    rw [CommRing.neg_mul_neg, CommRing.mul_comm a.re b.re, CommRing.mul_comm a.im b.im]
  · change -(a.re * b.im + a.im * b.re) = b.re * (-a.im) + (-b.im) * a.re
    rw [CommRing.neg_add, CommRing.mul_neg, CommRing.neg_mul,
        CommRing.mul_comm a.re b.im, CommRing.mul_comm a.im b.re, CommRing.add_comm]

theorem mul_conj_eq (z : GaussQ) : z * conj z = ⟨normSqQ z, 0⟩ := by
  apply GaussQ.ext
  · change z.re * z.re - z.im * (-z.im) = z.re * z.re + z.im * z.im
    rw [CommRing.sub_eq_add_neg, CommRing.mul_neg, CommRing.neg_neg]
  · change z.re * (-z.im) + z.im * z.re = 0
    rw [CommRing.mul_neg, CommRing.mul_comm z.im z.re, CommRing.add_left_neg]

theorem normSqQ_nonneg (z : GaussQ) : 0 ≤ normSqQ z :=
  OrderedCommRing.add_nonneg (OrderedCommRing.sq_nonneg z.re) (OrderedCommRing.sq_nonneg z.im)

theorem normSqQ_eq_zero_iff (z : GaussQ) : normSqQ z = 0 ↔ z = ⟨0, 0⟩ := by
  constructor
  · intro h
    obtain ⟨hr, hi⟩ := OrderedCommRing.add_eq_zero_of_nonneg
      (OrderedCommRing.sq_nonneg z.re) (OrderedCommRing.sq_nonneg z.im) h
    apply GaussQ.ext
    · exact OrderedCommRing.sq_eq_zero_iff.mp hr
    · exact OrderedCommRing.sq_eq_zero_iff.mp hi
  · intro h
    rw [h]
    change (0 : RatQ) * 0 + 0 * 0 = 0
    rw [CommRing.mul_zero, CommRing.add_zero]

theorem mul_inv_cancel {z : GaussQ} (hz : z ≠ ⟨0, 0⟩) : z * inv z = ⟨1, 0⟩ := by
  have hd : normSqQ z ≠ 0 := fun h0 => hz ((normSqQ_eq_zero_iff z).mp h0)
  let d := OrderedField.inv (normSqQ z)
  have hcancel : normSqQ z * d = 1 := OrderedField.mul_inv_cancel hd
  apply GaussQ.ext
  · change z.re * (z.re * d) - z.im * (-z.im * d) = 1
    calc z.re * (z.re * d) - z.im * (-z.im * d)
        = (z.re * z.re) * d + (z.im * z.im) * d := by
            rw [CommRing.sub_eq_add_neg, CommRing.neg_mul, CommRing.mul_neg,
                CommRing.neg_neg, CommRing.mul_assoc, CommRing.mul_assoc]
      _ = (z.re * z.re + z.im * z.im) * d := (CommRing.right_distrib _ _ _).symm
      _ = normSqQ z * d := rfl
      _ = 1 := hcancel
  · change z.re * (-z.im * d) + z.im * (z.re * d) = 0
    rw [CommRing.neg_mul, CommRing.mul_neg, ← CommRing.mul_assoc, ← CommRing.mul_assoc,
        CommRing.mul_comm z.im z.re, CommRing.add_left_neg]

end GaussQ

/-- Finite sum `∑_{i=0}^{n-1} f i` over pure `Init` (zero Mathlib). -/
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

theorem finSum_zero_fn {R : Type u} [CommRing R] (n : Nat) :
    finSum n (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, CommRing.zero_add]

theorem finSum_congr {R : Type u} [CommRing R] {n : Nat} {f g : Fin n → R}
    (h : ∀ i : Fin n, f i = g i) : finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, h ⟨0, Nat.zero_lt_succ k⟩, ih (fun i => h i.succ)]

theorem finSum_add {R : Type u} [CommRing R] (n : Nat) (f g : Fin n → R) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp only [finSum, CommRing.zero_add]
  | succ k ih =>
    simp only [finSum, ih]
    rw [CommRing.add_assoc, CommRing.add_left_comm (g ⟨0, Nat.zero_lt_succ k⟩),
        ← CommRing.add_assoc]

theorem finSum_neg {R : Type u} [CommRing R] (n : Nat) (f : Fin n → R) :
    finSum n (fun i => -(f i)) = -(finSum n f) := by
  induction n with
  | zero => exact CommRing.neg_zero.symm
  | succ k ih =>
    simp only [finSum, ih, CommRing.neg_add]

theorem finSum_sub {R : Type u} [CommRing R] (n : Nat) (f g : Fin n → R) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  simp only [CommRing.sub_eq_add_neg, finSum_add, finSum_neg]

theorem finSum_mul_left {R : Type u} [CommRing R] (n : Nat) (c : R) (f : Fin n → R) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp only [finSum, CommRing.mul_zero]
  | succ k ih =>
    simp only [finSum, ih, CommRing.left_distrib]

theorem finSum_mul_right {R : Type u} [CommRing R] (n : Nat) (f : Fin n → R) (c : R) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp only [finSum, CommRing.zero_mul]
  | succ k ih =>
    simp only [finSum, ih, CommRing.right_distrib]

/-- Exchange order of finite summation over any `CommRing R`. -/
theorem finSum_comm {R : Type u} [CommRing R] (m n : Nat) (f : Fin m → Fin n → R) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero_fn n).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.succ j), ← finSum_add]

theorem finSum_delta {R : Type u} [CommRing R] {n : Nat} (i : Fin n) (f : Fin n → R) :
    finSum n (fun j => (if j = i then (1 : R) else 0) * f j) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    cases i using Fin.cases with
    | zero =>
      simp only [finSum, ↓reduceIte, CommRing.one_mul]
      have hrest : finSum k (fun j : Fin k => (if j.succ = (0 : Fin (k + 1)) then (1 : R) else 0) * f j.succ) = 0 := by
        calc finSum k (fun j : Fin k => (if j.succ = (0 : Fin (k + 1)) then (1 : R) else 0) * f j.succ)
            = finSum k (fun _ : Fin k => (0 : R)) := by
                apply finSum_congr; intro j
                have hne : j.succ ≠ (0 : Fin (k + 1)) := Fin.succ_ne_zero j
                rw [if_neg hne, CommRing.zero_mul]
          _ = 0 := finSum_zero_fn k
      change (if (0 : Fin (k + 1)) = 0 then (1 : R) else 0) * f 0 + _ = f 0
      rw [if_pos rfl, CommRing.one_mul, hrest, CommRing.add_zero]
    | succ i' =>
      simp only [finSum]
      have hne0 : (⟨0, Nat.zero_lt_succ k⟩ : Fin (k + 1)) ≠ i'.succ := (Fin.succ_ne_zero i').symm
      rw [if_neg hne0, CommRing.zero_mul, CommRing.zero_add]
      have heq : (fun j : Fin k => (if j.succ = i'.succ then (1 : R) else 0) * f j.succ) =
                 (fun j : Fin k => (if j = i' then (1 : R) else 0) * f j.succ) := by
        funext j
        by_cases hj : j = i'
        · subst hj; simp
        · have hjs : j.succ ≠ i'.succ := fun h => hj (Fin.succ_inj.mp h)
          simp [hj, hjs]
      rw [heq]
      exact ih i' (fun j => f j.succ)

theorem finSum_delta_left {R : Type u} [CommRing R] {n : Nat} (i : Fin n) (f : Fin n → R) :
    finSum n (fun j => (if i = j then (1 : R) else 0) * f j) = f i := by
  have h : (fun j : Fin n => (if i = j then (1 : R) else 0) * f j) =
           (fun j : Fin n => (if j = i then (1 : R) else 0) * f j) := by
    funext j
    by_cases hij : j = i
    · subst hij; simp
    · have hji : i ≠ j := fun hh => hij hh.symm
      simp [hij, hji]
  rw [h]
  exact finSum_delta i f

theorem dotVec_comm {R : Type u} [CommRing R] {n : Nat} (u v : Vec R n) :
    dotVec u v = dotVec v u := by
  unfold dotVec
  apply finSum_congr
  intro i
  exact CommRing.mul_comm (u i) (v i)

theorem dotVec_zero_right {R : Type u} [CommRing R] {n : Nat} (u : Vec R n) :
    dotVec u (fun _ => 0) = 0 := by
  unfold dotVec
  calc finSum n (fun i => u i * 0)
      = finSum n (fun _ : Fin n => (0 : R)) := by
          apply finSum_congr; intro i; exact CommRing.mul_zero (u i)
    _ = 0 := finSum_zero_fn n

theorem dotVec_add_left {R : Type u} [CommRing R] {n : Nat} (u v w : Vec R n) :
    dotVec (vecAdd u v) w = dotVec u w + dotVec v w := by
  unfold dotVec vecAdd
  rw [← finSum_add]
  apply finSum_congr
  intro i
  exact CommRing.right_distrib (u i) (v i) (w i)

theorem dotVec_add_right {R : Type u} [CommRing R] {n : Nat} (u v w : Vec R n) :
    dotVec u (vecAdd v w) = dotVec u v + dotVec u w := by
  rw [dotVec_comm, dotVec_add_left, dotVec_comm v u, dotVec_comm w u]

theorem dotVec_smul_left {R : Type u} [CommRing R] {n : Nat} (c : R) (u v : Vec R n) :
    dotVec (vecSmul c u) v = c * dotVec u v := by
  unfold dotVec vecSmul
  rw [← finSum_mul_left]
  apply finSum_congr
  intro i
  exact CommRing.mul_assoc c (u i) (v i)

theorem dotVec_smul_right {R : Type u} [CommRing R] {n : Nat} (c : R) (u v : Vec R n) :
    dotVec u (vecSmul c v) = c * dotVec u v := by
  rw [dotVec_comm, dotVec_smul_left, dotVec_comm]

theorem dotVec_basisVec {R : Type u} [CommRing R] {n : Nat} (i : Fin n) (v : Vec R n) :
    dotVec (basisVec i) v = v i :=
  finSum_delta_left i v

theorem matVec_zero {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) :
    matVec A (fun _ => 0) = fun _ => 0 := by
  funext i
  unfold matVec
  calc finSum n (fun j => A i j * 0)
      = finSum n (fun _ : Fin n => (0 : R)) := by
          apply finSum_congr; intro j; exact CommRing.mul_zero (A i j)
    _ = 0 := finSum_zero_fn n

theorem matVec_add {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) (u v : Vec R n) :
    matVec A (vecAdd u v) = vecAdd (matVec A u) (matVec A v) := by
  funext i
  unfold matVec vecAdd
  rw [← finSum_add]
  apply finSum_congr
  intro j
  exact CommRing.left_distrib (A i j) (u j) (v j)

theorem matVec_smul {R : Type u} [CommRing R] {m n : Nat} (A : Mat R m n) (c : R) (v : Vec R n) :
    matVec A (vecSmul c v) = vecSmul c (matVec A v) := by
  funext i
  unfold matVec vecSmul
  rw [← finSum_mul_left]
  apply finSum_congr
  intro j
  rw [← CommRing.mul_assoc, CommRing.mul_comm (A i j) c, CommRing.mul_assoc]

theorem matVec_matMul {R : Type u} [CommRing R] {m k n : Nat}
    (A : Mat R m k) (B : Mat R k n) (v : Vec R n) :
    matVec (matMul A B) v = matVec A (matVec B v) := by
  funext i
  unfold matVec matMul
  calc finSum n (fun j => finSum k (fun r => A i r * B r j) * v j)
      = finSum n (fun j => finSum k (fun r => (A i r * B r j) * v j)) := by
          apply finSum_congr; intro j; exact (finSum_mul_right k _ (v j)).symm
    _ = finSum k (fun r => finSum n (fun j => (A i r * B r j) * v j)) :=
          finSum_comm n k _
    _ = finSum k (fun r => finSum n (fun j => A i r * (B r j * v j))) := by
          apply finSum_congr; intro r; apply finSum_congr; intro j
          exact CommRing.mul_assoc _ _ _
    _ = finSum k (fun r => A i r * finSum n (fun j => B r j * v j)) := by
          apply finSum_congr; intro r; exact finSum_mul_left n (A i r) _

theorem matVec_idMat {R : Type u} [CommRing R] {n : Nat} (v : Vec R n) :
    matVec (idMat n) v = v := by
  funext i
  exact finSum_delta_left i v

theorem transpose_transpose {R : Type u} {m n : Nat} (A : Mat R m n) :
    transpose (transpose A) = A := rfl

theorem transpose_matMul {R : Type u} [CommRing R] {m k n : Nat}
    (A : Mat R m k) (B : Mat R k n) :
    transpose (matMul A B) = matMul (transpose B) (transpose A) := by
  funext j i
  unfold transpose matMul
  apply finSum_congr
  intro r
  exact CommRing.mul_comm (A i r) (B r j)

theorem matMul_assoc {R : Type u} [CommRing R] {m k l n : Nat}
    (A : Mat R m k) (B : Mat R k l) (C : Mat R l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  calc finSum l (fun r => finSum k (fun s => A i s * B s r) * C r j)
      = finSum l (fun r => finSum k (fun s => (A i s * B s r) * C r j)) := by
          apply finSum_congr; intro r; exact (finSum_mul_right k _ _).symm
    _ = finSum k (fun s => finSum l (fun r => (A i s * B s r) * C r j)) :=
          finSum_comm l k _
    _ = finSum k (fun s => A i s * finSum l (fun r => B s r * C r j)) := by
          apply finSum_congr; intro s
          rw [← finSum_mul_left]
          apply finSum_congr; intro r
          exact CommRing.mul_assoc _ _ _

theorem dotVec_matVec_transpose {R : Type u} [CommRing R] {m n : Nat}
    (A : Mat R m n) (u : Vec R m) (v : Vec R n) :
    dotVec u (matVec A v) = dotVec (matVec (transpose A) u) v := by
  unfold dotVec matVec transpose
  calc finSum m (fun i => u i * finSum n (fun j => A i j * v j))
      = finSum m (fun i => finSum n (fun j => u i * (A i j * v j))) := by
          apply finSum_congr; intro i; exact (finSum_mul_left n (u i) _).symm
    _ = finSum n (fun j => finSum m (fun i => u i * (A i j * v j))) :=
          finSum_comm m n _
    _ = finSum n (fun j => finSum m (fun i => (A i j * u i) * v j)) := by
          apply finSum_congr; intro j; apply finSum_congr; intro i
          rw [← CommRing.mul_assoc, CommRing.mul_comm (u i) (A i j)]
    _ = finSum n (fun j => finSum m (fun i => A i j * u i) * v j) := by
          apply finSum_congr; intro j; exact finSum_mul_right m _ (v j)

theorem finSum_nonneg {R : Type u} [OrderedCommRing R] {n : Nat} {f : Fin n → R}
    (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum n f := by
  induction n with
  | zero => exact OrderedCommRing.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact OrderedCommRing.add_nonneg (hf ⟨0, Nat.zero_lt_succ k⟩) (ih (fun i => hf i.succ))

theorem finSum_eq_zero_of_nonneg {R : Type u} [OrderedCommRing R] {n : Nat} {f : Fin n → R}
    (hf : ∀ i, 0 ≤ f i) (hsum : finSum n f = 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ k ih =>
    simp only [finSum] at hsum
    have h0_nn : 0 ≤ f ⟨0, Nat.zero_lt_succ k⟩ := hf ⟨0, Nat.zero_lt_succ k⟩
    have hr_nn : 0 ≤ finSum k (fun i => f i.succ) := finSum_nonneg (fun i => hf i.succ)
    obtain ⟨h0, hr⟩ := OrderedCommRing.add_eq_zero_of_nonneg h0_nn hr_nn hsum
    intro i
    cases i using Fin.cases with
    | zero => exact h0
    | succ j => exact ih (fun t => hf t.succ) hr j

theorem two_mul_cancel_ord {R : Type u} [OrderedCommRing R] {a b : R}
    (h : ((1 : R) + 1) * a = ((1 : R) + 1) * b) : a = b := by
  have hdiff : ((1 : R) + 1) * (a - b) = 0 := by
    rw [CommRing.sub_eq_add_neg, CommRing.left_distrib, CommRing.mul_neg, h,
        CommRing.add_right_neg]
  have htwo : (0 : R) < (1 : R) + 1 := OrderedCommRing.zero_lt_two
  by_cases hab : a - b = 0
  · exact CommRing.sub_eq_zero.mp hab
  · exfalso
    rcases OrderedCommRing.le_total 0 (a - b) with hge | hle
    · have hpos : 0 < a - b := OrderedCommRing.lt_of_le_of_ne hge (fun heq => hab heq.symm)
      exact OrderedCommRing.ne_of_gt (OrderedCommRing.mul_pos htwo hpos) hdiff
    · have hneg : a - b < 0 := OrderedCommRing.lt_of_le_of_ne hle hab
      have hpos : 0 < -(a - b) := by
        have hp := OrderedCommRing.sub_pos.mpr hneg
        rwa [CommRing.sub_eq_add_neg, CommRing.zero_add] at hp
      have hm : 0 < ((1 : R) + 1) * -(a - b) := OrderedCommRing.mul_pos htwo hpos
      rw [CommRing.mul_neg, hdiff, CommRing.neg_zero] at hm
      exact OrderedCommRing.ne_of_lt hm rfl

/-- Order-preserving embedding `Fin n ↪ Fin (n + 1)` omitting `j` (pure `Init`). -/
def finSuccAbove {n : Nat} (j : Fin (n + 1)) (c : Fin n) : Fin (n + 1) :=
  if c.val < j.val then ⟨c.val, by omega⟩ else ⟨c.val + 1, by omega⟩

theorem finSuccAbove_zero {n : Nat} (c : Fin n) :
    finSuccAbove (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) c = c.succ := by
  unfold finSuccAbove
  have hn : ¬ (c.val < 0) := by omega
  rw [if_neg hn]; rfl

/-- Recursive Laplace determinant (exact over any `CommRing R`, used for `n`-dim Hadamard). -/
def detMat {R : Type u} [CommRing R] : (n : Nat) → Mat R n n → R
  | 0, _     => 1
  | n + 1, A =>
    finSum (n + 1) (fun j =>
      (if j.val % 2 = 0 then (1 : R) else -1) * A ⟨0, Nat.zero_lt_succ n⟩ j *
        detMat n (fun r c => A r.succ (finSuccAbove j c)))

end FrontierLab
