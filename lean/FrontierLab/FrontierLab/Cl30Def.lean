import FrontierLab.Algebra

/-!
# Even Clifford Algebra $\mathrm{Cl}^+_{3,0} \cong \mathbb{H}$ Core Definitions (`FrontierLab.Cl30Def`)

Shared core definitions so `CliffordMetriplectic` and `AlgebraAndSymmetry` operate on the
exact same `Cl30Even R` type with zero duplication.

Basis convention: `s` (grade-0 scalar `1`), `x` (`e_23`), `y` (`e_31`), `z` (`e_12`),
satisfying `e_23^2 = e_31^2 = e_12^2 = e_23 e_31 e_12 = -1` (isomorphic to Hamilton's $\mathbb{H}$).
-/

namespace FrontierLab

/-- Element of the even Clifford algebra $\mathrm{Cl}^+_{3,0}(R) \cong \mathbb{H}(R)$. -/
@[ext]
structure Cl30Even (R : Type u) where
  s : R
  x : R
  y : R
  z : R

namespace Cl30Even

variable {R : Type u} [CommRing R]

/-- Zero multivector. -/
def zero : Cl30Even R := ⟨0, 0, 0, 0⟩

/-- Scalar identity `1 ∈ Cl⁺(3,0)`. -/
def one : Cl30Even R := ⟨1, 0, 0, 0⟩

/-- Addition of even multivectors. -/
def add (a b : Cl30Even R) : Cl30Even R :=
  ⟨a.s + b.s, a.x + b.x, a.y + b.y, a.z + b.z⟩

/-- Negation of an even multivector. -/
def neg (a : Cl30Even R) : Cl30Even R :=
  ⟨-a.s, -a.x, -a.y, -a.z⟩

/-- Subtraction of even multivectors. -/
def sub (a b : Cl30Even R) : Cl30Even R :=
  ⟨a.s - b.s, a.x - b.x, a.y - b.y, a.z - b.z⟩

/-- Scalar multiplication `c • a`. -/
def smul (c : R) (a : Cl30Even R) : Cl30Even R :=
  ⟨c * a.s, c * a.x, c * a.y, c * a.z⟩

/-- Clifford geometric product in $\mathrm{Cl}^+_{3,0} \cong \mathbb{H}$. -/
def mul (a b : Cl30Even R) : Cl30Even R :=
  ⟨a.s * b.s - a.x * b.x - a.y * b.y - a.z * b.z,
   a.s * b.x + a.x * b.s + a.y * b.z - a.z * b.y,
   a.s * b.y - a.x * b.z + a.y * b.s + a.z * b.x,
   a.s * b.z + a.x * b.y - a.y * b.x + a.z * b.s⟩

/-- Clifford reversion $\tilde{a} = \langle a \rangle_0 - \langle a \rangle_2$. -/
def rev (a : Cl30Even R) : Cl30Even R :=
  ⟨a.s, -a.x, -a.y, -a.z⟩

/-- Scalar inner product $\langle a \tilde{b} \rangle_0 = s_a s_b + x_a x_b + y_a y_b + z_a z_b$. -/
def ip (a b : Cl30Even R) : R :=
  (mul a (rev b)).s

/-- Squared Clifford norm $\|a\|^2 = \langle a \tilde{a} \rangle_0$. -/
def normSq (a : Cl30Even R) : R :=
  ip a a

/-- Lie / bivector commutator $[A, B] = AB - BA$. -/
def comm (a b : Cl30Even R) : Cl30Even R :=
  sub (mul a b) (mul b a)

/-- Pure grade-2 bivector predicate ($\langle a \rangle_0 = 0$). -/
def IsPureBivector (a : Cl30Even R) : Prop :=
  a.s = 0

instance : Add (Cl30Even R) := ⟨add⟩
instance : Sub (Cl30Even R) := ⟨sub⟩
instance : Neg (Cl30Even R) := ⟨neg⟩
instance : Mul (Cl30Even R) := ⟨mul⟩

end Cl30Even

end FrontierLab
