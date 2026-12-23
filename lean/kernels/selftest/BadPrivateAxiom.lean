/-!
Adversarial self-test: declares a `private axiom` (both used and unused).
In Lean 4, `private axiom` is stored with `isInternal = true` (`_private.*`).
Must STILL be caught and REJECTED by the safety scan AND by `nanoda`!
-/

namespace SelfTest

private axiom priv_fake_false : False
private axiom unused_priv_fake : False

theorem bad_from_priv_axiom : 1 = 2 :=
  False.elim priv_fake_false

end SelfTest
