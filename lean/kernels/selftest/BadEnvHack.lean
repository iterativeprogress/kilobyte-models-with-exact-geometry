import OpenPrivate

/-!
Adversarial self-test: environment-hacking attack modeled on
`lean4checker/Lean4CheckerTests/AddFalse.lean`.
Injects an ill-typed theorem `SelfTest.hacked_false : False := False` directly
into `env.constants`, bypassing Lean's kernel during `lake build`.
`lake build BadEnvHack` succeeds, proving that official `lake build` alone
cannot catch metaprogramming environment hacks; `lean4checker`, `lean4lean`,
and `nanoda` (via `lean4export`) MUST all catch and reject it!
-/

open private mk from Lean.Environment

namespace SelfTest

open Lean in
elab "inject_fake_false" : command => do
  modifyEnv fun env =>
    let constants := env.constants.insert `SelfTest.hacked_false <|
      ConstantInfo.thmInfo
        { name := `SelfTest.hacked_false
          levelParams := []
          type := .const ``False []
          value := .const ``False [] }
    mk env.const2ModIdx constants env.extensions env.extraConstNames env.header

inject_fake_false

theorem derived_from_hack : False :=
  SelfTest.hacked_false

end SelfTest
