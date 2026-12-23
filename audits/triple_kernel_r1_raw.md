# Round 1 Quad-Kernel Lean 4, Axiom, Spec-Fidelity & Non-Vacuity Audit (`FrontierLab`)

- **Audit Timestamp (UTC):** `2026-12-22T06:53:58Z`
- **Project:** `/Users/gavin/Desktop/deducing/lean/FrontierLab`
- **Root / Leaf Modules:** `FrontierLab` / `FrontierLabVerify` (`import FrontierLab`)
- **Spec Verified Against:** `/Users/gavin/Desktop/deducing/src/lean_theorem_spec.md` (**111 active theorems**: `75 Core + 36 Domain.MHD`)
- **Toolchain:** `Lean (version 4.14.0, arm64-apple-darwin23.6.0, commit 410fab728470, Release)` (pure `Init`, **0 Mathlib**, **0 `OrderedExpField`**)
- **Round 1 Verdict:** **PASS (`0 BLOCKER`, `0 MAJOR`, `3 MINOR` — cleared for independent Round 2 cold-replay `tl-audit-r2`)**
- **Machine-Readable Quad-Kernel Raw Output:** [r1_quad_kernel_raw.json](file:///Users/gavin/Desktop/deducing/audits/r1_quad_kernel_raw.json)

---

## 1. Executive Summary

| Gate | Status | Key Verified Metrics |
| :--- | :--- | :--- |
| **Static Hygiene Scan** | **PASS** | `14` `.lean` files scanned; **0** code hits for `sorry`, `sorryAx`, `admit`, `axiom`, `unsafe`, `implemented_by`, `extern`, `native_decide`, `partial`, `opaque`, `debug.skipKernelTC`, `trustCompiler`, `ofReduceBool`, `set_option linter`, `lcProof`, `lcCast`, `initialize`, `Mathlib`, `OrderedExpField`; `6` comment/docstring mentions reported separately; `0` string hits; `import Lean` strictly confined to `PolyRingTactic.lean` (`7` syntax-only `import FrontierLab.PolyRingTactic` hits verified harmless) |
| **Full-Environment Axiom Audit (`AuditR1Env.lean`)** | **PASS** | `3,367` total project constants (`1,078` user decls + `735` aux + `1,422` compiler-IR codegen + `60` compiler-IR `axiomInfo` + `47` ctors + `25` recs); **`0` custom `axiomInfo`**, **`0` `quotInfo`**, **`0` real `unsafe`**, **`0` `partial`**, **`0` `opaque`**, **`0` non-standard transitive axioms**, **`0` IR-axiom refs from proofs/user defs**, **`0` `bad_lean_meta_refs`**, **`0` `bad_tactic_refs`** |
| **Module Coverage** | **PASS** | `11/11` proof disk modules loaded (`FrontierLab.PolyRingTactic` tracked separately as syntax-only elaborator import); **`0` unimported modules** |
| **Active Spec Coverage (`lean_theorem_spec.md`)** | **PASS** | **`111/111` (100%)** active spec theorems present as public `theorem` declarations (`75/75 Core` + `36/36 Domain.MHD`, plus `validMhdStep_witness_ratQ` = `37` public theorems in `Domain.MHD`) |
| **Non-Vacuity & Witness Check** | **PASS (`3 MINOR`)** | **`0` hard vacuity flags** (`True`, `False → ...`, `P → P`, `P ↔ P`, contradictory hypotheses), **`0` warn vacuity flags** (`x = x`, `P ∨ ¬P`); `18/21` structures/classes have direct concrete witnesses; the `3` automated flags are 2 `Prop`-valued predicate structures (both witnessed!) + 1 `_private` tactic-state struct (see §6) |
| **Quad-Kernel Verification (`--fresh-leaf FrontierLabVerify`)** | **PASS (`4/4`)** | K1 `lean` C++ (`277 ms`), K2 `lean4export → nanoda_bin` Rust (`3,757` decls checked, `7,738 ms`), K3 `lean4checker` (`10,122 ms` + `--fresh FrontierLabVerify` `59,579 ms`), K4 `lean4lean` (`20,713 ms` + `--fresh FrontierLabVerify` `106,738 ms`); exported axioms strictly `["Classical.choice", "Quot.sound", "propext"]` |

---

## 2. Quad-Kernel Execution Results (Verbatim from `r1_quad_kernel_raw.json`)

Command executed:
```bash
export PATH="$HOME/.elan/bin:$PATH" MACOSX_DEPLOYMENT_TARGET=14.0
/Users/gavin/Desktop/deducing/lean/kernels/run_triple_kernel.sh \
  /Users/gavin/Desktop/deducing/lean/FrontierLab FrontierLab \
  --fresh-leaf FrontierLabVerify \
  --json /Users/gavin/Desktop/deducing/audits/r1_quad_kernel_raw.json
```
Exit code: **`0`** | Overall: **`PASS (4/4 kernels, 3757 decls checked by nanoda, axioms=["Classical.choice","Quot.sound","propext"])`**

| # | Kernel | Version / Git SHA | Mode | Exit | Runtime | Checked / Key Output |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| 1 | Official Lean 4 C++ (`lean` / `lake build`) | `4.14.0` (`410fab728470`) | `lake build FrontierLab` | `0` | `277 ms` | `Build completed successfully.` (`12` mods, `1,492` root decls, `axioms=0`, `ir_spec_axioms=60`, `unsafe=0`, `internal_ir_unsafe=1393`, `opaque=0`, `sorry_warning=false`) |
| 2 | `nanoda_bin` (Rust) + `lean4export` (NDJSON `3.1.0`) | `nanoda_lib v0.4.33` (`7aa17cf6d5ac`) / `lean4export v4.15.0` (`20c4a64aa1b7`) | Strict scoped export (`737,649` lines, `36,515,012 B`) | `0` / `0` | `7,738 ms` | `Checked 3757 declarations with no typechecker errors` (`permitted_axioms = exported_axioms = ["Classical.choice","Quot.sound","propext"]`; 1 harmless pretty-printer note `"Unable to print axioms"`) |
| 3 | `lean4checker` (`.olean` replayer) | `v4.14.0` (`bee437b6b858`) | `imports_prefix` + `--fresh FrontierLabVerify` | `0` / `0` | `10,122 ms` + `59,579 ms` | Replayed all `12` `FrontierLab*` modules + full transitive env from `mkEmptyEnvironment` via `FrontierLabVerify` |
| 4 | `lean4lean` (Lean-in-Lean kernel) | `a86111c30d1b` (`v4.14.0-compat`) | `imports_prefix` + `--fresh FrontierLabVerify` | `0` / `0` | `20,713 ms` + `106,738 ms` | Verified all `12` `FrontierLab*` modules + full transitive env from `mkEmptyEnvironment` via `FrontierLabVerify` |

---

## 3. Static Hygiene Scan (`audit_r1_scanner.py`)

- **Code hits outside comments/strings:** **`0`** (PASS)
- **String literal hits:** **`0`**
- **Raw scan of `set_option`, `OrderedExpField`, `Mathlib`, `lcProof`, `lcCast`, `initialize`, `builtin_initialize`:** **`0` code hits** (all `Mathlib` / `OrderedExpField` / `sorry` / `native_decide` mentions are strictly inside prose docstrings/comments).
- **Comment / docstring mentions (`6`, non-blocking, listed for transparency):**
  - `FrontierLab/AlgebraAndSymmetry.lean:9` (`sorry`, `native_decide`)
  - `FrontierLab/CliffordMetriplectic.lean:9` (`sorry`, `native_decide`)
  - `FrontierLab/Domain/MHD.lean:12` (`sorry`, `native_decide`)
- **Informational tactic-import hits (`8`, Lean 4.14.0 syntax-only imports verified pure):**
  - `FrontierLab/PolyRingTactic.lean:1` (`import Lean` — allowed strictly inside `PolyRingTactic.lean`; `partial=0`, `opaque=0`, fuel-bounded total `reflectExpr`)
  - `import FrontierLab.PolyRingTactic` in `AlgebraAndSymmetry.lean:3`, `CliffordMetriplectic.lean:3`, `CliffordV2.lean:3`, `Domain/MHD.lean:3`, `GenericMetriplectic.lean:3`, `MetriplecticV2.lean:3`, `SymmetryAndXRay.lean:3` — **verified `bad_lean_meta_refs=0` and `bad_tactic_refs=0`** across all proof modules (using `elabModConstSet` covering every constant defined in `PolyRingTactic`, regardless of namespace!).

---

## 4. Full-Environment Declaration & Transitive Axiom Audit (`AuditR1Env.lean`)

- **Elapsed:** `19.657 s` (`3,367` total constants inspected across `12` modules)
- **Global Safety Counts:**
  - `axioms_introduced` (non-IR `axiomInfo`, public or `private`): **`0`**
  - `ir_spec_axioms` (compiler-generated `._spec_*` / `._elambda_*` / `._cstage*` / `._closed_*` / `._boxed` with `isInternalDetail=true` and safe parent check): `60` (matches `run_triple_kernel.sh` **`60/60`** exactly; **`0` referenced by any proof or user def**; **`0` exported to `nanoda`**)
  - `quots_introduced`: **`0`**
  - `unsafe_constants` (non-IR): **`0`** (`unsafe_compiler_ir`: `1,393`, matches `run_triple_kernel.sh` **`1,393/1,393`** exactly)
  - `partial_defs`: **`0`** (including `PolyRingTactic.lean`!)
  - `opaques`: **`0`** (including `PolyRingTactic.lean`!)
  - `forbidden_axioms_found` (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, or anything outside `{propext, Classical.choice, Quot.sound}`): **`0`**
  - `bad_lean_meta_refs` (any non-`Lean.Omega` `Lean.*` constant ref from non-elab modules): **`0`**
  - `bad_tactic_refs` (any ref to any constant declared in `PolyRingTactic.lean` from non-elab modules): **`0`**
  - `env_errors`: **`[]`**

### Transitive Axiom Histogram (All `1,078` User Declarations)

| Transitive Axiom Set | Count |
| :--- | ---: |
| `(none / constructive)` | `444` |
| `Quot.sound,propext` | `423` |
| `Classical.choice,Quot.sound,propext` | `108` |
| `propext` | `102` |
| `Quot.sound` | `1` |
| **Total (`694` user thms + `359` user defs + `16` structs + `5` classes + `4` inductives)** | **`1,078`** |

### Per-Module Breakdown

| Module | Lines | Explicit Pub `theorem` | Private `theorem` | Env User `thmInfo` | Env User `defnInfo` | Structs | Classes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FrontierLab` | 48 | 0 | 0 | 0 | 0 | 0 | 0 |
| `FrontierLab.Algebra` | 1,509 | 115 | 0 | 137 | 77 | 2 | 5 |
| `FrontierLab.AlgebraAndSymmetry` | 1,791 | 98 | 19 | 126 | 57 | 2 | 0 |
| `FrontierLab.Cl30Def` | 83 | 0 | 0 | 2 | 20 | 1 | 0 |
| `FrontierLab.CliffordMetriplectic` | 344 | 25 | 7 | 32 | 3 | 0 | 0 |
| `FrontierLab.CliffordV2` | 1,403 | 34 | 11 | 47 | 40 | 2 | 0 |
| `FrontierLab.Domain.MHD` | 2,731 | 37 | 72 | 119 | 39 | 3 | 0 |
| `FrontierLab.GenericMetriplectic` | 575 | 11 | 6 | 22 | 14 | 1 | 0 |
| `FrontierLab.MetriplecticV2` | 1,943 | 142 | 0 | 158 | 60 | 4 | 0 |
| `FrontierLab.PolyRing` | 273 | 10 | 0 | 10 | 22 | 0 | 0 |
| `FrontierLab.PolyRingTactic` | 139 | 0 | 0 | 0 | 7 | 1 | 0 |
| `FrontierLab.SymmetryAndXRay` | 1,774 | 16 | 25 | 41 | 20 | 0 | 0 |
| **Total (`FrontierLab` + `1` line `FrontierLabVerify.lean` + `12` line `lakefile.lean`)** | **12,625** | **488** | **140** | **694** | **359** | **16** | **5** |

*(Also: `473` aux `thmInfo`, `262` aux `defnInfo`, `4` non-struct inductives, `47` ctors, `25` recs, `1,422` compiler-IR codegen nodes, `60` compiler-IR `axiomInfo` nodes.)*

---

## 5. Active Spec Coverage (`111/111`) & Zero-Trust `Domain.MHD` Fidelity Audit

### 5.1 Active Theorem Coverage vs `src/lean_theorem_spec.md`
- **Core (`75/75` active theorems):** All `75` theorems present as public `theorem` declarations across `Algebra.lean` (incl. `F2.char_two`, `F2.add_self_cancel`, `F2.zero_ne_one`), `PolyRing.lean` (`PolyRing.eval_eq_of_norm_eq`), `GenericMetriplectic.lean` (`11`), `CliffordV2.lean` (`34`), and `SymmetryAndXRay.lean` (`16`).
- **Domain Slot B `FrontierLab.Domain.MHD` (`36/36` active theorems + `validMhdStep_witness_ratQ` = `37` public theorems):**
  - `B1–B5 (13)`: `centralDiff1D_isSkew`, `centralDiff1D_normSq_le`, `splitAdvection_isSkew`, `advection_energy_conservation`, `curl_h_normSq_le`, `lorentz_induction_energy_cancel`, `faraday_preserves_solenoidal`, `faraday_multistep_solenoidal` (cleanly refactored to top-level `def faradaySeq` avoiding Lean 4.14.0's `let rec`-in-type metavariable bug; identical mathematical statement!), `cross_helicity_conservation`, `magnetic_helicity_conservation`, `sgs_dissipation_nonpos`, `sgs_dissipation_strict_neg`, `sgs_adjoint_form_eq`.
  - `B6 (3)`: `mhd_cl30_contractions_exact` (Hamilton dual `(e32, e13, e21)` basis, `I B = +b`, `B⌊j = +(b×j)`, `j⌋B = +(j×b)`, `u∧B = -(u·b)I`), `mhd_cl30_grade_parity_equivariance`, `mhd_damping_convention_equiv` (`α̃ = 2α_avx = 4α_cl`).
  - `B7 (12)`: `rank2Cayley_denom_pos`, `rank2Cayley_norm_preserving`, `rank2Cayley_reversible`, `rank2Cayley_implicit_midpoint`, `factoredPSD_cauchy_schwarz`, `blockSkewMhd_isSkew`, `skewRelaxRK2_gamma_bounds`, `skewRelaxRK2_norm_preserving`, `mhd_s3_curlCurl_bound` (`4 * dxInv² * M_max`, `N`-independent pure `OrderedField` proof inspected line-by-line at `MHD.lean:1447–1505`), `mhd_reservoir_first_second_law_discrete` (`MHD.lean:1892–2022`: exact `V_fd.divOp (Δu) = 0 ∧ V_fd.divOp (Δb) = 0` increments, `mhdTotalEnergy` conservation, `0 ≤ z2.eSgs`, `z2.eSgs ≤ z3.eSgs`), `mhd_s3_rho_diss_bounds` (`MHD.lean:1706–1775`: **ONE shared `τ_eff = τ/(1 + τ Λ_max)`**, cancellation-free `diss = τEff * sumD - ½ τEff² (‖Du‖² + ‖Db‖²)`, `½ τEff ≤ ρ ≤ τEff`), `orthProj_energy_nonincreasing` (`MHD.lean:2025–2051`: `Q_filt ≥ 0`).
  - `B8/B8b/B8c (6)`: `relaxation_rk4_energy_exact`, `crankNicolson_contraction`, `mhd_les_global_non_blowup`, `mhd_full_4stage_valid` (`MHD.lean:2152–2202`: explicit `V_fd.divOp` vs step-boundary `divSpec` separation and `hS1`/`hS2b`/`hS4` spectral interface hypotheses), `mhd_les_global_non_blowup_composed` (`MHD.lean:2205–2241`), `mhd_les_forced_energy_budget` (`MHD.lean:2245–2276`: explicitly finite-horizon linear `O(T_n)` energy budget).
  - `B9 (2)`: `mhd_reversible_backscatter_helicity_neutral` (`MHD.lean:2282–2289`: scoped strictly to `rank2CayleyStep` `S2b`), `mhd_backscatter_witness_ratQ` (`MHD.lean:2294–2601`: concrete `RatQ` witnesses for both `S2a` `skewRelaxRK2` and `S2b` `rank2CayleyStep`!).

### 5.2 Core Witness Spot-Checks (Directly Inspected)
- `generic_witness_ratQ` & `generic_witness_int` (`GenericMetriplectic.lean:542–573`): construct explicit `mkWitness3` with `⟨∇E, RHS⟩ = 0`, `⟨∇S, RHS⟩ = 1 > 0`, `RHS ≠ 0`.
- `clifford_v2_witness_ratQ` (`CliffordV2.lean:1359–1401`): constructs explicit `h = 1/2, γ = 1, α = 1, J = 0, hext = (0,1,0), m = (1,0,0)` with strict descent and non-fixed `rodriguesCayley` step.
- `symmetry_xray_witness_ratQ` (`SymmetryAndXRay.lean:1675–1771`): constructs explicit 3×3 SPD matrix `A` with `A_{01} = A_{10} = 1/2`, `det A < prodDiag A`, and explicit non-identity orthogonal swap matrix `Q`.

---

## 6. Non-Vacuity & 21-Structure/Class Witness Matrix

- **Hard vacuity flags** (`True`, `False → ...`, `P → P`, `P ↔ P`, contradictory hyps, `True ∨ _`): **`0`**
- **Warning vacuity flags** (`x = x`, `P ∨ ¬P`): **`0`**
- **Structures & Classes (`21` total: `16` structures + `5` classes):**
  - **18/21** have direct concrete witnesses in env/source (`D4Action`, `Cl30Even`, `Cl30`, `CommRing`, `DiscreteVecCalc`, `MhdState`, `GaussQ`, `GenericOp`, `GenericSystem`, `SymQuadOperator`, `Vec3`, `Vec4`, `One`, `OrderedCommRing`, `OrderedField`, `RawRat`, `Zero`, private `CliffordV2.RI`).
  - **3/21** flagged by the automated concrete-return heuristic (all manually verified benign):
    1. `FrontierLab.AlgebraAndSymmetry.IsOrbitReps` (`Prop`-valued predicate structure): witnessed by `canonicalReps_isOrbitReps`.
    2. `FrontierLab.Domain.MHD.ValidMhdStep` (`Prop`-valued predicate structure): witnessed concretely by `validMhdStep_witness_ratQ` (`MHD.lean:2627`, over `RatQ`, `N=4`, `0 < mhdTotalEnergy z0`).
    3. `_private.FrontierLab.PolyRingTactic.0.FrontierLab.PolyRing.ReflState`: internal elaborator-only state struct in `PolyRingTactic.lean` (never enters any proof term).

---

## 7. Itemized Findings (`0 BLOCKER`, `0 MAJOR`, `3 MINOR`)

- **`R1-LEAN-M01` (MINOR — witness richness note):** `validMhdStep_witness_ratQ` (`FrontierLab/Domain/MHD.lean:2627–2729`) instantiates `Bu = 0, Bb = 0, r = 0, Dy = Dz = 0` (`S2a = id`, though `S3` is genuinely nontrivial with `Dx u_1 ≠ 0` and `Bf = I_3`, and `0 < mhdTotalEnergy z0`). Strictly nontrivial `S2a` and `S2b` `RatQ` backscatter witnesses are already proved separately in `mhd_backscatter_witness_ratQ` (`MHD.lean:2294–2601`). Non-blocking; no change required unless stronger coupled witness is desired.
- **`R1-LEAN-M02` (MINOR — redundant hypotheses):** `mhd_s3_curlCurl_bound` (`MHD.lean:1461`: `have _ := hMnn`) and `mhd_reservoir_first_second_law_discrete` (`MHD.lean:1916`: `have _ := he`) carry two harmless hypotheses already implied by `hTr` (for `0 < N`) and `hr` + `sq_nonneg`, respectively. Zero soundness impact; optional cleanup.
- **`R1-LEAN-M03` (MINOR — scanner `--spec` prose filtering):** Passing full `src/lean_theorem_spec.md` directly to `audit_r1_scanner.py --spec` included markdown prose backticks (`nanoda_bin`, `lcProof`, `WARN_PATTERNS`, etc.) and archived `[ARCHIVED / NON-SELECTED]` Slots A/C (`Domain.QEC`, `Domain.SpinSystems`), yielding `232/362` raw. Filtering to active Lean code blocks confirmed **`111/111` (100%)** active spec theorems present as public `theorem` declarations (`75 Core + 36 Domain.MHD`).

---

## 8. Hand-Off Recommendation

**Round 1 Verdict: PASS (`0 BLOCKER`, `0 MAJOR`, `3 MINOR`).**
`FrontierLab` (Core v2 + `Domain.MHD`, `111/111` active spec theorems, `488` explicit public theorems, `694` kernel user `thmInfo`, `3,757` declarations checked by `nanoda_bin`) passed ALL **4 independent kernels** including `--fresh FrontierLabVerify` replay from `mkEmptyEnvironment` with transitive axioms strictly `⊆ {propext, Classical.choice, Quot.sound}`. Ready for independent cold-replay **Round 2 (`tl-audit-r2`)**.
