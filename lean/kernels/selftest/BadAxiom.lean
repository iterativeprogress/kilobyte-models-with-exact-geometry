/-!
Adversarial self-test: declares a custom unsound axiom `fake_false : False`.
Must be REJECTED by the axiom gate and by `nanoda`.
-/

namespace SelfTest

axiom fake_false : False

theorem bad_from_fake_axiom : 1 = 2 :=
  False.elim fake_false

end SelfTest
