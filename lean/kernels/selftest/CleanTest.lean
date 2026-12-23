/-!
Clean self-test module exercising:
1. Pure constructive proofs (no axioms at all)
2. Inductive types and structural recursion (Nat arithmetic)
3. Proofs relying on `propext`, `Quot.sound`, and `Classical.choice`
-/

namespace SelfTest

/-- Pure constructive theorem: implication transitivity. -/
theorem constructive_comp {α β γ : Prop} (h1 : α → β) (h2 : β → γ) : α → γ :=
  fun h => h2 (h1 h)

/-- Pure constructive theorem on Nat arithmetic. -/
theorem nat_add_comm_clean (a b : Nat) : a + b = b + a :=
  Nat.add_comm a b

/-- Inductive type and recursive function. -/
inductive MyTree (α : Type) where
  | leaf : α → MyTree α
  | node : MyTree α → MyTree α → MyTree α

def MyTree.size {α : Type} : MyTree α → Nat
  | .leaf _ => 1
  | .node l r => l.size + r.size

theorem mytree_size_pos {α : Type} (t : MyTree α) : 0 < t.size := by
  induction t with
  | leaf _ => exact Nat.succ_pos 0
  | node _ _ ihl ihr =>
    simp [MyTree.size]
    omega

/-- Proof using `propext`. -/
theorem uses_propext (P Q : Prop) (h : P ↔ Q) : P = Q :=
  propext h

/-- Proof using `Quot.sound` (via `funext`). -/
theorem uses_quot_sound (f g : Nat → Nat) (h : ∀ x, f x = g x) : f = g :=
  funext h

/-- Proof using `Classical.choice` (via `Classical.em`). -/
theorem uses_classical (P : Prop) : P ∨ ¬ P :=
  Classical.em P

/-- Combined theorem depending on standard axioms and Nat literals. -/
theorem combined_clean (n : Nat) : (n + 0 = n) ∧ (True = ¬False) ∧ (n = n ∨ ¬(n = n)) :=
  ⟨Nat.add_zero n, propext ⟨fun _ h => h, fun _ => trivial⟩, Classical.em (n = n)⟩

end SelfTest
