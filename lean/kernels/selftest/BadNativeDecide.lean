/-!
Adversarial self-test: uses `native_decide` (`Lean.ofReduceBool` / `Lean.trustCompiler`).
Must be REJECTED by the axiom gate and by `nanoda`.
-/

namespace SelfTest

theorem bad_native_decide : (2 + 2 : Nat) = 4 := by
  native_decide

end SelfTest
