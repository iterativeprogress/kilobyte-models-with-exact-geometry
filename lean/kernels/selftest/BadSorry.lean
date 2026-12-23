/-!
Adversarial self-test: theorem containing `sorry` (`sorryAx`).
Must be REJECTED by the axiom gate and by `nanoda` (permitted_axioms restricted
to {propext, Classical.choice, Quot.sound}).
-/

namespace SelfTest

theorem bad_sorry_thm : False := by
  sorry

end SelfTest
