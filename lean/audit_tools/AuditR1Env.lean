import Lean

open Lean

namespace AuditR1

private def allowedAxioms : List Name :=
  [`propext, `Classical.choice, `Quot.sound]

private def forbiddenAxioms : List Name :=
  [`sorryAx, `Lean.ofReduceBool, `Lean.trustCompiler]

private def concreteHeadNames : List Name :=
  [ `Nat, `Int, `Bool, `String, `Unit, `PUnit, `Char, `Float, `Float32
  , `UInt8, `UInt16, `UInt32, `UInt64, `USize
  , `Int8, `Int16, `Int32, `Int64, `ISize
  , `BitVec, `Fin, `Rat, `RatQ, `Option, `List, `Array, `Prod, `Sum
  , `Vector, `Sigma, `Subtype, `Empty
  ]

private def isAllowedAxiom (n : Name) : Bool :=
  allowedAxioms.contains n

private def isForbiddenAxiom (n : Name) : Bool :=
  forbiddenAxioms.contains n

private def isAuxSuffix (s : String) : Bool :=
  s == "rec" || s == "recOn" || s == "casesOn" || s == "noConfusion" ||
  s == "noConfusionType" || s == "brecOn" || s == "below" || s == "ibelow" ||
  s == "binductionOn" || s == "ctorIdx" || s == "sizeOf_spec" ||
  s == "inj" || s == "injEq" || s == "eq_def" || s == "eq_unfold" ||
  s == "mk" || s == "elim" || s == "toCtorIdx" || s == "ofNat" ||
  s == "ind" || s == "ndrec" || s == "ndrecOn" || s == "recOnAux"

private def isEqnSuffix (s : String) : Bool :=
  if s.startsWith "eq_" then
    let rest := s.drop 3
    !rest.isEmpty && rest.all Char.isDigit
  else
    false

private def isAuxDecl (env : Environment) (name : Name) (info : ConstantInfo) : Bool :=
  match info with
  | .ctorInfo _ | .recInfo _ => true
  | _ =>
    let isPriv := isPrivateName name
    let clean := (privateToUserName? name).getD name
    if !isPriv && name.isInternalDetail then true
    else if isPriv && clean.isInternalDetail then true
    else if isAuxRecursor env name || isNoConfusion env name then true
    else
      match clean with
      | .str _ s =>
        if isAuxSuffix s || isEqnSuffix s then true
        else if s.startsWith "_proof_" || s.startsWith "_match_" || s.startsWith "_unsafe_rec" ||
                s.startsWith "_flat_ctor" || s.startsWith "_sunfold" then true
        else false
      | _ => false

private def isProjectModule (modName : Name) (rootMod : Name) (explicitMods : NameSet) : Bool :=
  modName == rootMod || rootMod.isPrefixOf modName || explicitMods.contains modName

private def nameKind (env : Environment) (name : Name) (info : ConstantInfo) : String :=
  match info with
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "def"
  | .thmInfo _ => "thm"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot"
  | .inductInfo _ =>
    if isClass env name then "class"
    else if isStructure env name then "structure"
    else "inductive"
  | .ctorInfo _ => "ctor"
  | .recInfo _ => "rec"

private def hasSubstr (s sub : String) : Bool :=
  (s.splitOn sub).length > 1

private def isDigitsNonEmpty (s : String) : Bool :=
  !s.isEmpty && s.all Char.isDigit

private def isCompilerIRNode (env : Environment) (name : Name) : Bool :=
  if !name.isInternalDetail then false
  else
    let s := name.toString
    match name with
    | .str parent seg =>
      if seg == "_boxed" then true
      else if seg.startsWith "_cstage" && isDigitsNonEmpty (seg.drop 7) then true
      else if seg.startsWith "_closed_" && isDigitsNonEmpty (seg.drop 8) then true
      else if seg == "_unsafe_rec" then
        match env.find? parent with
        | some (.defnInfo v) => v.safety == .safe
        | _ => false
      else if seg.startsWith "_elambda_" && isDigitsNonEmpty (seg.drop 9) then
        match env.find? parent with
        | some (.defnInfo v) => v.safety == .safe
        | _ => false
      else if seg.startsWith "_spec_" && isDigitsNonEmpty (seg.drop 6) then
        if hasSubstr s "._at." then true
        else
          match env.find? parent with
          | some (.defnInfo v) => v.safety == .safe
          | _ => false
      else if hasSubstr s "._closed_" && (seg == "_boxed" || seg.startsWith "_cstage") then true
      else false
    | _ => false

private def isElabOnlyModule (modName : Name) : Bool :=
  match modName with
  | .str _ s => s == "PolyRingTactic"
  | _ => false

private def isBadLeanRef (n : Name) : Bool :=
  n.getRoot == `Lean && !(`Lean.Omega).isPrefixOf n

private def isTacticRef (n : Name) : Bool :=
  (`PolyRingTactic).isPrefixOf n || (`FrontierLab.PolyRingTactic).isPrefixOf n ||
  hasSubstr n.toString ".PolyRingTactic."

private def isPartialDef (info : ConstantInfo) : Bool :=
  match info with
  | .defnInfo v => v.safety == .partial
  | _ => false

private def sortNames (xs : Array Name) : Array Name :=
  xs.qsort fun a b => a.toString < b.toString

private def stripForalls (e : Expr) : List (Name × Expr × BinderInfo) × Expr :=
  go e []
where
  go (cur : Expr) (acc : List (Name × Expr × BinderInfo)) : List (Name × Expr × BinderInfo) × Expr :=
    match cur with
    | .forallE n dom body bi => go body ((n, dom, bi) :: acc)
    | _ => (acc.reverse, cur)

private def isNegOf (a b : Expr) : Bool :=
  match a with
  | .app (.const ``Not _) x => x == b
  | .forallE _ x (.const ``False _) _ => x == b
  | _ => false

private def isContradictoryHyp (dom : Expr) : Bool :=
  if dom.isConstOf ``False then true
  else
    match dom with
    | .app (.const ``Not _) (.const ``True _) => true
    | .forallE _ (.const ``True _) (.const ``False _) _ => true
    | _ =>
      let (fn, args) := dom.getAppFnArgs
      if fn == ``Ne && args.size == 3 && args[1]! == args[2]! then true
      else
        match dom with
        | .app (.const ``Not _) inner =>
          let (ifn, iargs) := inner.getAppFnArgs
          ifn == ``Eq && iargs.size == 3 && iargs[1]! == iargs[2]!
        | _ => false

private def checkVacuity (typeExpr : Expr) : Array String := Id.run do
  let (binders, concl) := stripForalls typeExpr
  let n := binders.length
  let mut flags : Array String := #[]
  if concl.isConstOf ``True then
    flags := flags.push "conclusion_is_True"
  let mut idx := 0
  let mut hasFalseHyp := false
  let mut hasContraHyp := false
  let mut hasPToP := false
  for (_, dom, _) in binders do
    if dom.isConstOf ``False then
      hasFalseHyp := true
    else if isContradictoryHyp dom then
      hasContraHyp := true
    let lifted := dom.liftLooseBVars 0 (n - idx)
    if lifted == concl && !concl.isSort then
      hasPToP := true
    idx := idx + 1
  if hasFalseHyp then
    flags := flags.push "false_hypothesis"
  if hasContraHyp then
    flags := flags.push "contradictory_hypothesis"
  if hasPToP then
    flags := flags.push "trivial_implication_P_to_P"
  let (cfn, cargs) := concl.getAppFnArgs
  if cfn == ``Iff && cargs.size == 2 && cargs[0]! == cargs[1]! then
    flags := flags.push "trivial_iff_P_iff_P"
  if cfn == ``Eq && cargs.size == 3 && cargs[1]! == cargs[2]! then
    flags := flags.push "reflexive_eq_x_eq_x"
  if cfn == ``Or && cargs.size == 2 then
    let lhs := cargs[0]!
    let rhs := cargs[1]!
    if lhs.isConstOf ``True || rhs.isConstOf ``True then
      flags := flags.push "trivial_or_True"
    if isNegOf lhs rhs || isNegOf rhs lhs then
      flags := flags.push "excluded_middle_tautology"
  return flags

private def exprHasOnlyConcreteLeaves (e : Expr) (projectStructSet : NameSet) : Bool :=
  match e with
  | .bvar _ => false
  | .fvar _ => false
  | .mvar _ => false
  | .sort _ => false
  | .const n _ =>
    if concreteHeadNames.contains n then true
    else if projectStructSet.contains n then false
    else true
  | .lit _ => true
  | .app f a =>
    exprHasOnlyConcreteLeaves f projectStructSet && exprHasOnlyConcreteLeaves a projectStructSet
  | .lam _ _ b _ => exprHasOnlyConcreteLeaves b projectStructSet
  | .forallE _ d b _ =>
    exprHasOnlyConcreteLeaves d projectStructSet && exprHasOnlyConcreteLeaves b projectStructSet
  | .letE _ t v b _ =>
    exprHasOnlyConcreteLeaves t projectStructSet &&
    exprHasOnlyConcreteLeaves v projectStructSet &&
    exprHasOnlyConcreteLeaves b projectStructSet
  | .mdata _ x => exprHasOnlyConcreteLeaves x projectStructSet
  | .proj _ _ x => exprHasOnlyConcreteLeaves x projectStructSet

private def isConcreteWitnessType (typeExpr : Expr) (targetStruct : Name) (projectStructSet : NameSet) : Bool :=
  let (binders, concl) := stripForalls typeExpr
  let (fn, args) := concl.getAppFnArgs
  if fn != targetStruct then false
  else if !binders.isEmpty then false
  else args.all fun a => exprHasOnlyConcreteLeaves a projectStructSet

private def ppTypeCompact (e : Expr) : CoreM String := do
  let s ←
    try
      let fmt ← Meta.MetaM.run' <|
        withOptions (fun o => o.setNat `pp.maxSteps 50000 |>.setBool `pp.all false) do
          Meta.ppExpr e
      pure (fmt.pretty 120 |>.replace "\n" " ")
    catch _ =>
      pure (toString e |>.replace "\n" " ")
  if s.length > 400 then
    pure (s.take 397 ++ "...")
  else
    pure s

private def parseCsvNames (csv : String) : NameSet := Id.run do
  let mut ns : NameSet := {}
  if csv.trim.isEmpty then return ns
  for raw in csv.splitOn "," do
    let t := raw.trim
    if !t.isEmpty then
      ns := ns.insert (t.toName)
  return ns

private def forEachChunked {m : Type → Type} [Monad m] {α : Type}
    (arr : Array α) (chunkSize : Nat := 256) (f : α → m Unit) : m Unit := do
  let cs := if chunkSize == 0 then 256 else chunkSize
  let numChunks := (arr.size + cs - 1) / cs
  for c in [0:numChunks] do
    let start := c * cs
    let stop := Nat.min arr.size (start + cs)
    for i in [start:stop] do
      if h : i < arr.size then
        f arr[i]

private def runAudit (rootModStr : String) (outPath : String) (explicitModsCsv : String) : IO UInt32 := do
  let rootMod := rootModStr.toName
  let explicitMods := parseCsvNames explicitModsCsv
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := rootMod }] {} 0
  let modNames := env.header.moduleNames
  let modData := env.header.moduleData
  let mut projectModsArr : Array Name := #[]
  let mut projectModsSet : NameSet := {}
  let mut elabModsLoaded : Array Name := #[]

  -- Collect all constants belonging to project modules directly from moduleData (flat Array, zero Init scan)
  let mut rawDecls : Array (Name × Name × ConstantInfo) := #[]
  let mut projectStructSet : NameSet := {}
  let mut irSpecAxiomSet : NameSet := {}
  let mut elabModConstSet : NameSet := {}
  for i in [0:modNames.size] do
    let modName := modNames[i]!
    if isProjectModule modName rootMod explicitMods then
      if !projectModsSet.contains modName then
        projectModsSet := projectModsSet.insert modName
        projectModsArr := projectModsArr.push modName
        if isElabOnlyModule modName then
          elabModsLoaded := elabModsLoaded.push modName
      let md := modData[i]!
      let inElab := isElabOnlyModule modName
      for info in md.constants do
        let declName := info.name
        rawDecls := rawDecls.push (declName, modName, info)
        if inElab then
          elabModConstSet := elabModConstSet.insert declName
        match info with
        | .inductInfo _ =>
          if isStructure env declName || isClass env declName then
            projectStructSet := projectStructSet.insert declName
        | .axiomInfo _ =>
          if isCompilerIRNode env declName then
            irSpecAxiomSet := irSpecAxiomSet.insert declName
        | _ => pure ()
  projectModsArr := sortNames projectModsArr
  elabModsLoaded := sortNames elabModsLoaded

  rawDecls := rawDecls.qsort fun a b => a.1.toString < b.1.toString

  -- Pre-partition IR nodes and run direct purity reference checks using chunked loops (safe in lean --run)
  let irSpecAxiomsRef ← IO.mkRef (#[] : Array Json)
  let irSpecAxiomsCountRef ← IO.mkRef (0 : Nat)
  let irCodegenCountRef ← IO.mkRef (0 : Nat)
  let unsafeIrCountRef ← IO.mkRef (0 : Nat)
  let kernelDeclsRef ← IO.mkRef (#[] : Array (Name × Name × ConstantInfo))
  let directIrRefsRef ← IO.mkRef (#[] : Array Json)
  let badLeanMetaRefsRef ← IO.mkRef (#[] : Array Json)
  let badTacticRefsRef ← IO.mkRef (#[] : Array Json)

  forEachChunked rawDecls 256 fun (declName, modName, info) => do
    let isIrAxiom :=
      match info with
      | .axiomInfo _ => irSpecAxiomSet.contains declName
      | _ => false
    if isIrAxiom then
      irSpecAxiomsCountRef.modify (· + 1)
      irSpecAxiomsRef.modify fun a => a.push <| Json.mkObj [
        ("decl", Json.str declName.toString),
        ("module", Json.str modName.toString)
      ]
    else if isCompilerIRNode env declName then
      irCodegenCountRef.modify (· + 1)
      if info.isUnsafe then
        unsafeIrCountRef.modify (· + 1)
    else
      kernelDeclsRef.modify fun a => a.push (declName, modName, info)
      if !isElabOnlyModule modName then
        let kind := nameKind env declName info
        let used := info.type.getUsedConstants ++
          (match info.value? with | some v => v.getUsedConstants | none => #[])
        let mut irHits : Array String := #[]
        let mut leanHits : Array String := #[]
        let mut tacHits : Array String := #[]
        for u in used do
          if irSpecAxiomSet.contains u then irHits := irHits.push u.toString
          if isBadLeanRef u then leanHits := leanHits.push u.toString
          if isTacticRef u || elabModConstSet.contains u then tacHits := tacHits.push u.toString
        if !irHits.isEmpty then
          directIrRefsRef.modify fun a => a.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("refs", Json.arr (irHits.map Json.str))
          ]
        if !leanHits.isEmpty then
          badLeanMetaRefsRef.modify fun a => a.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("refs", Json.arr (leanHits.map Json.str))
          ]
        if !tacHits.isEmpty then
          badTacticRefsRef.modify fun a => a.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("refs", Json.arr (tacHits.map Json.str))
          ]

  let kernelDecls ← kernelDeclsRef.get
  let irSpecAxioms ← irSpecAxiomsRef.get
  let irSpecAxiomsCount ← irSpecAxiomsCountRef.get
  let irCodegenCount ← irCodegenCountRef.get
  let unsafeIrCount ← unsafeIrCountRef.get
  let directIrRefs ← directIrRefsRef.get
  let badLeanMetaRefs ← badLeanMetaRefsRef.get
  let badTacticRefs ← badTacticRefsRef.get

  let coreCtx : Core.Context := {
    fileName := "<audit_r1>"
    fileMap := FileMap.ofString ""
    maxHeartbeats := 0
  }
  let coreState : Core.State := { env := env }

  let (resultJson, _) ← (Core.CoreM.toIO (do
    let mut userTheorems : Nat := 0
    let mut auxTheorems : Nat := 0
    let mut userDefs : Nat := 0
    let mut auxDefs : Nat := 0
    let mut structuresCount : Nat := 0
    let mut classesCount : Nat := 0
    let mut inductivesCount : Nat := 0
    let mut ctorsCount : Nat := 0
    let mut recursorsCount : Nat := 0
    let mut opaquesCount : Nat := 0
    let mut axiomsCount : Nat := 0
    let mut quotsCount : Nat := 0
    let mut unsafeCount : Nat := 0
    let mut partialCount : Nat := 0

    let mut forbiddenFindings : Array Json := #[]
    let mut customAxioms : Array Json := #[]
    let mut irAxiomRefsFromProofs : Array Json := directIrRefs
    let mut quotsFound : Array Json := #[]
    let mut unsafeFound : Array Json := #[]
    let mut partialFound : Array Json := #[]
    let mut opaqueFound : Array Json := #[]
    let mut declJsonArr : Array Json := #[]
    let mut envErrors : Array String := #[]

    let mut histAll : Std.HashMap String Nat := {}
    let mut histUser : Std.HashMap String Nat := {}

    -- Track witnesses for every project structure/class
    let mut witnessMap : NameMap (Array String) := {}
    let mut concreteWitnessMap : NameMap (Array String) := {}
    let mut inhabitedSet : NameSet := {}
    let mut nonemptySet : NameSet := {}
    let mut structInfos : Array (Name × Name × Bool × Bool × Nat × Array String) := #[]

    let numKChunks := (kernelDecls.size + 255) / 256
    for kc in [0:numKChunks] do
      let kStart := kc * 256
      let kStop := Nat.min kernelDecls.size (kStart + 256)
      for ki in [kStart:kStop] do
        let (declName, modName, info) := kernelDecls[ki]!
        let kind := nameKind env declName info
        let isAux := isAuxDecl env declName info
        let isPriv := isPrivateName declName
        let displayName := ((privateToUserName? declName).getD declName).toString
        let isUns := info.isUnsafe
        let isPart := isPartialDef info
        let isInElabMod := isElabOnlyModule modName

        match info with
        | .thmInfo _ =>
          if isAux then auxTheorems := auxTheorems + 1 else userTheorems := userTheorems + 1
        | .defnInfo _ =>
          if isAux then auxDefs := auxDefs + 1 else userDefs := userDefs + 1
        | .inductInfo _ =>
          if kind == "class" then classesCount := classesCount + 1
          else if kind == "structure" then structuresCount := structuresCount + 1
          else inductivesCount := inductivesCount + 1
        | .ctorInfo _ => ctorsCount := ctorsCount + 1
        | .recInfo _ => recursorsCount := recursorsCount + 1
        | .opaqueInfo _ => opaquesCount := opaquesCount + 1
        | .axiomInfo _ => axiomsCount := axiomsCount + 1
        | .quotInfo _ => quotsCount := quotsCount + 1

        let mut axSorted : Array Name := #[]
        try
          let axs ← Lean.collectAxioms declName
          axSorted := sortNames axs
        catch e =>
          envErrors := envErrors.push s!"collectAxioms failed on {declName}: {← e.toMessageData.toString}"

        -- Also catch any transitive reference to a compiler-IR axiom via collectAxioms
        let transIr := axSorted.filter (fun a => irSpecAxiomSet.contains a)
        if !transIr.isEmpty && !isInElabMod then
          irAxiomRefsFromProofs := irAxiomRefsFromProofs.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("refs", Json.arr (transIr.map (Json.str ∘ Name.toString))),
            ("transitive", Json.bool true)
          ]

        let axStrs := axSorted.map Name.toString
        let axKey := String.intercalate "," axStrs.toList
        histAll := histAll.insert axKey (histAll.getD axKey 0 + 1)
        if !isAux then
          histUser := histUser.insert axKey (histUser.getD axKey 0 + 1)

        let nonStd := axSorted.filter fun a => !isAllowedAxiom a
        let badForb := axSorted.filter isForbiddenAxiom

        if !nonStd.isEmpty || !badForb.isEmpty then
          forbiddenFindings := forbiddenFindings.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("display_name", Json.str displayName),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("is_aux", Json.bool isAux),
            ("axioms", Json.arr (axStrs.map Json.str)),
            ("non_standard_axioms", Json.arr (nonStd.map (Json.str ∘ Name.toString))),
            ("explicit_forbidden_axioms", Json.arr (badForb.map (Json.str ∘ Name.toString)))
          ]

        if kind == "axiom" then
          let tpp ← ppTypeCompact info.type
          customAxioms := customAxioms.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("type_pp", Json.str tpp)
          ]

        if kind == "quot" then
          quotsFound := quotsFound.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString)
          ]

        if isUns then
          unsafeCount := unsafeCount + 1
          unsafeFound := unsafeFound.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("is_aux", Json.bool isAux)
          ]

        if isPart then
          partialCount := partialCount + 1
          partialFound := partialFound.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind)
          ]

        if kind == "opaque" then
          let tpp ← ppTypeCompact info.type
          opaqueFound := opaqueFound.push <| Json.mkObj [
            ("decl", Json.str declName.toString),
            ("module", Json.str modName.toString),
            ("is_unsafe", Json.bool isUns),
            ("axioms", Json.arr (axStrs.map Json.str)),
            ("type_pp", Json.str tpp)
          ]

        -- Structure/class collection and witness tracking
        match info with
        | .inductInfo iv =>
          let isCls := isClass env declName
          let isStr := isStructure env declName
          if isCls || isStr then
            let fields := (getStructureFields env declName).map Name.toString
            structInfos := structInfos.push (declName, modName, isCls, isStr, iv.numParams, fields)
        | .defnInfo _ | .thmInfo _ =>
          if !isAux then
            let (_, concl) := stripForalls info.type
            let (fn, args) := concl.getAppFnArgs
            if projectStructSet.contains fn then
              let cur := witnessMap.find? fn |>.getD #[]
              witnessMap := witnessMap.insert fn (cur.push declName.toString)
              if isConcreteWitnessType info.type fn projectStructSet then
                let ccur := concreteWitnessMap.find? fn |>.getD #[]
                concreteWitnessMap := concreteWitnessMap.insert fn (ccur.push declName.toString)
            else if fn == ``Inhabited && args.size >= 1 then
              let (ifn, _) := args[0]!.getAppFnArgs
              if projectStructSet.contains ifn then
                inhabitedSet := inhabitedSet.insert ifn
            else if fn == ``Nonempty && args.size >= 1 then
              let (nfn, _) := args[0]!.getAppFnArgs
              if projectStructSet.contains nfn then
                nonemptySet := nonemptySet.insert nfn
        | _ => pure ()

        let vacFlags :=
          if kind == "thm" && !isAux then
            checkVacuity info.type
          else
            #[]

        if !isAux || !nonStd.isEmpty || isUns || kind == "axiom" || kind == "quot" || kind == "opaque" then
          let tpp ←
            if kind == "thm" || kind == "def" || kind == "opaque" || kind == "axiom" || !vacFlags.isEmpty then
              ppTypeCompact info.type
            else
              pure ""
          declJsonArr := declJsonArr.push <| Json.mkObj [
            ("name", Json.str declName.toString),
            ("display_name", Json.str displayName),
            ("module", Json.str modName.toString),
            ("kind", Json.str kind),
            ("is_aux", Json.bool isAux),
            ("is_private", Json.bool isPriv),
            ("is_unsafe", Json.bool isUns),
            ("is_partial", Json.bool isPart),
            ("axioms", Json.arr (axStrs.map Json.str)),
            ("non_standard_axioms", Json.arr (nonStd.map (Json.str ∘ Name.toString))),
            ("vacuity_flags", Json.arr (vacFlags.map Json.str)),
            ("type_pp", Json.str tpp)
          ]

    let mut structJsonArr : Array Json := #[]
    for (sName, sMod, isCls, isStr, numParams, fields) in structInfos do
      let ws := witnessMap.find? sName |>.getD #[]
      let cws := concreteWitnessMap.find? sName |>.getD #[]
      let hasInh := inhabitedSet.contains sName
      let hasNon := nonemptySet.contains sName
      structJsonArr := structJsonArr.push <| Json.mkObj [
        ("name", Json.str sName.toString),
        ("module", Json.str sMod.toString),
        ("is_class", Json.bool isCls),
        ("is_structure", Json.bool isStr),
        ("num_params", Json.num numParams),
        ("fields", Json.arr (fields.map Json.str)),
        ("env_witnesses", Json.arr (ws.map Json.str)),
        ("concrete_env_witnesses", Json.arr (cws.map Json.str)),
        ("has_inhabited_instance", Json.bool hasInh),
        ("has_nonempty_instance", Json.bool hasNon)
      ]

    let histAllObj := Json.mkObj (histAll.toList.map fun (k, v) => (k, Json.num v))
    let histUserObj := Json.mkObj (histUser.toList.map fun (k, v) => (k, Json.num v))

    pure <| Json.mkObj [
      ("root_module", Json.str rootModStr),
      ("project_modules_loaded", Json.arr (projectModsArr.map (Json.str ∘ Name.toString))),
      ("all_modules_count", Json.num modNames.size),
      ("counts", Json.mkObj [
        ("total_project_constants", Json.num rawDecls.size),
        ("user_theorems", Json.num userTheorems),
        ("aux_theorems", Json.num auxTheorems),
        ("user_defs", Json.num userDefs),
        ("aux_defs", Json.num auxDefs),
        ("structures", Json.num structuresCount),
        ("classes", Json.num classesCount),
        ("inductives", Json.num inductivesCount),
        ("ctors", Json.num ctorsCount),
        ("recursors", Json.num recursorsCount),
        ("opaques", Json.num opaquesCount),
        ("axioms_introduced", Json.num axiomsCount),
        ("ir_spec_axioms", Json.num irSpecAxiomsCount),
        ("quots_introduced", Json.num quotsCount),
        ("unsafe_constants", Json.num unsafeCount),
        ("unsafe_compiler_ir", Json.num unsafeIrCount),
        ("compiler_ir_nodes", Json.num irCodegenCount),
        ("partial_defs", Json.num partialCount)
      ]),
      ("forbidden_axioms_found", Json.arr forbiddenFindings),
      ("custom_axioms", Json.arr customAxioms),
      ("ir_spec_axioms", Json.arr irSpecAxioms),
      ("ir_axiom_refs_from_proofs", Json.arr irAxiomRefsFromProofs),
      ("bad_lean_meta_refs", Json.arr badLeanMetaRefs),
      ("bad_tactic_refs", Json.arr badTacticRefs),
      ("elab_modules_loaded", Json.arr (elabModsLoaded.map (Json.str ∘ Name.toString))),
      ("quots_found", Json.arr quotsFound),
      ("unsafe_decls", Json.arr unsafeFound),
      ("partial_defs_found", Json.arr partialFound),
      ("opaque_decls", Json.arr opaqueFound),
      ("axiom_histogram_all", histAllObj),
      ("axiom_histogram_user", histUserObj),
      ("structures_and_classes", Json.arr structJsonArr),
      ("declarations", Json.arr declJsonArr),
      ("env_errors", Json.arr (envErrors.map Json.str))
    ]
  ) coreCtx coreState)

  IO.FS.writeFile outPath (resultJson.compress ++ "\n")
  return 0

end AuditR1

def main (args : List String) : IO UInt32 := do
  match args with
  | [rootMod, outPath] => AuditR1.runAudit rootMod outPath ""
  | [rootMod, outPath, explicitCsv] => AuditR1.runAudit rootMod outPath explicitCsv
  | _ =>
    IO.eprintln "Usage: AuditR1Env.lean <RootModule> <out.json> [explicit_modules_csv]"
    return 2
