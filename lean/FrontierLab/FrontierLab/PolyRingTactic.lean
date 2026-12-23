import Lean
import FrontierLab.PolyRing

/-!
# Elaboration-Only `cring` Tactic (`FrontierLab.PolyRingTactic`)

Decoupled from the pure `Init` soundness kernel `FrontierLab.PolyRing` so exported
kernel proof terms depend strictly on `Init.*` and contain zero `Lean.*` constants.
-/

namespace FrontierLab.PolyRing

open FrontierLab

/-! ### `cring` Tactic (Automatic Reflection into `RExpr`) -/

section Tactic

open Lean Meta Elab Tactic

private structure ReflState where
  vars : Array Expr := #[]

private abbrev ReflM := StateT ReflState MetaM

private def getOrAddVar (e : Expr) : ReflM Nat := do
  let st ← get
  for i in [:st.vars.size] do
    if ← isDefEq st.vars[i]! e then
      return i
  let idx := st.vars.size
  set ({ vars := st.vars.push e } : ReflState)
  return idx

private def mkIntLit (z : Int) : Expr :=
  if z ≥ 0 then
    mkApp (mkConst ``Int.ofNat) (mkNatLit z.toNat)
  else
    mkApp (mkConst ``Int.negSucc) (mkNatLit ((-z - 1).toNat))

private def reflectExpr (fuel : Nat) (e : Expr) : ReflM Expr :=
  match fuel with
  | 0 => throwError "cring: expression depth exceeded"
  | fuel + 1 => do
  let e ← whnfR e
  -- Check `HAdd.hAdd`
  if e.isAppOfArity ``HAdd.hAdd 6 then
    let a ← reflectExpr fuel (e.getArg! 4)
    let b ← reflectExpr fuel (e.getArg! 5)
    return mkApp2 (mkConst ``RExpr.add) a b
  -- Check `Add.add`
  if e.isAppOfArity ``Add.add 4 then
    let a ← reflectExpr fuel (e.getArg! 2)
    let b ← reflectExpr fuel (e.getArg! 3)
    return mkApp2 (mkConst ``RExpr.add) a b
  -- Check `HSub.hSub`
  if e.isAppOfArity ``HSub.hSub 6 then
    let a ← reflectExpr fuel (e.getArg! 4)
    let b ← reflectExpr fuel (e.getArg! 5)
    return mkApp2 (mkConst ``RExpr.sub) a b
  -- Check `Sub.sub`
  if e.isAppOfArity ``Sub.sub 4 then
    let a ← reflectExpr fuel (e.getArg! 2)
    let b ← reflectExpr fuel (e.getArg! 3)
    return mkApp2 (mkConst ``RExpr.sub) a b
  -- Check `HMul.hMul`
  if e.isAppOfArity ``HMul.hMul 6 then
    let a ← reflectExpr fuel (e.getArg! 4)
    let b ← reflectExpr fuel (e.getArg! 5)
    return mkApp2 (mkConst ``RExpr.mul) a b
  -- Check `Mul.mul`
  if e.isAppOfArity ``Mul.mul 4 then
    let a ← reflectExpr fuel (e.getArg! 2)
    let b ← reflectExpr fuel (e.getArg! 3)
    return mkApp2 (mkConst ``RExpr.mul) a b
  -- Check `Neg.neg`
  if e.isAppOfArity ``Neg.neg 3 then
    let a ← reflectExpr fuel (e.getArg! 2)
    return mkApp (mkConst ``RExpr.neg) a
  -- Check `OfNat.ofNat` for 0, 1, or small Nat literal
  if e.isAppOfArity ``OfNat.ofNat 3 then
    if let some n := (e.getArg! 1).rawNatLit? then
      if n == 0 then return mkConst ``RExpr.zero
      else if n == 1 then return mkConst ``RExpr.one
      else return mkApp (mkConst ``RExpr.const) (mkIntLit (Int.ofNat n))
  -- Check `CommRing.ofNat`
  if e.isAppOfArity ``CommRing.ofNat 3 then
    if let some n := (e.getArg! 2).rawNatLit? then
      return mkApp (mkConst ``RExpr.const) (mkIntLit (Int.ofNat n))
  -- Check `CommRing.ofInt`
  if e.isAppOfArity ``CommRing.ofInt 3 then
    let arg := e.getArg! 2
    if arg.isAppOfArity ``Int.ofNat 1 then
      if let some n := (arg.getArg! 0).rawNatLit? then
        return mkApp (mkConst ``RExpr.const) (mkIntLit (Int.ofNat n))
  -- Otherwise atomic variable
  let idx ← getOrAddVar e
  return mkApp (mkConst ``RExpr.var) (mkNatLit idx)

private def buildEnv (zeroR : Expr) (vars : Array Expr) : MetaM Expr := do
  withLocalDeclD `i (mkConst ``Nat) fun i => do
    let mut body := zeroR
    for idx in [:vars.size] do
      let revIdx := vars.size - 1 - idx
      let v := vars[revIdx]!
      let cond ← mkAppM ``BEq.beq #[i, mkNatLit revIdx]
      body ← mkAppM ``cond #[cond, v, body]
    mkLambdaFVars #[i] body

/-- Close any polynomial equality `lhs = rhs` in a `[CommRing R]` by kernel reflection. -/
elab "cring" : tactic => withMainContext do
  let goal ← getMainGoal
  let target ← goal.getType
  let some (R, lhs, rhs) := target.eq? | throwError "cring: goal is not an equality"
  let ringInst ← synthInstance (← mkAppM ``CommRing #[R])
  let zeroInst ← synthInstance (← mkAppM ``OfNat #[R, mkNatLit 0])
  let u ← getDecLevel R
  let zeroR := mkApp3 (mkConst ``OfNat.ofNat [u]) R (mkNatLit 0) zeroInst
  let ((reL, reR), st) ← (do
    let l ← reflectExpr 1000 lhs
    let r ← reflectExpr 1000 rhs
    return (l, r)).run {}
  let env ← buildEnv zeroR st.vars
  let normL ← mkAppM ``norm #[reL]
  let normR ← mkAppM ``norm #[reR]
  unless ← isDefEq normL normR do
    let vL ← whnf normL
    let vR ← whnf normR
    throwError "cring: polynomials are not equal\n  lhs normal form: {vL}\n  rhs normal form: {vR}"
  let rflProof ← mkEqRefl normL
  let proof := mkAppN (mkConst ``eval_eq_of_norm_eq [u]) #[R, ringInst, env, reL, reR, rflProof]
  if ← isDefEq (← inferType proof) target then
    goal.assign proof
  else
    throwError "cring: reflected type mismatch\n  inferred: {← inferType proof}\n  expected: {target}"

end Tactic

end FrontierLab.PolyRing
