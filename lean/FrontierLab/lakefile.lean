import Lake
open Lake DSL

package «FrontierLab» where
  moreLeanArgs := #[]

@[default_target]
lean_lib «FrontierLab» where
  roots := #[`FrontierLab]

lean_lib «FrontierLabVerify» where
  roots := #[`FrontierLabVerify]
