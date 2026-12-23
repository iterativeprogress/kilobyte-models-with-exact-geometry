# Independent Quad-Kernel Lean 4.14.0 Verification Setup Report

All **four** genuinely independent Lean 4 kernels matching toolchain `leanprover/lean4:v4.14.0` (`arm64-apple-darwin23.6.0`, commit `410fab7284703f41660ca2454218dcca9b2ec896`) have been built, configured, and adversarially self-tested under `/Users/gavin/Desktop/deducing/lean/kernels/`.

## 1. Environment & Platform Notes

- **Host OS**: macOS `26.4.1` (Build `25E253`), `arm64`, Apple clang `21.0.0` (`ld-1267`)
- **Lean toolchain**: `Lean (version 4.14.0, arm64-apple-darwin23.6.0, commit 410fab728470, Release)`, `Lake version 5.0.0-410fab7`
- **Rust toolchain**: `cargo 1.100.0 (3acc79c0c 2026-11-05)`, `rustc 1.100.0 (0ef1bc386 2026-11-09)`
- **PATH requirement**: `export PATH="$HOME/.elan/bin:$HOME/.cargo/bin:$PATH"`
- **macOS 26.4.1 linker fix (`minos 99.0` → `minos 14.0`)**:
  Lean 4.14.0 bundles LLVM `15.0.1` `ld64.lld`, which does not recognize Darwin `25.4.0` (macOS `26.4.1`) and emits `LC_BUILD_VERSION minos 99.0 sdk 99.0`. Under `minos 99.0`, macOS 26.4.1 `dyld` aborts with exit `134`:
  ```text
  dyld[...]: __DATA_CONST segment missing SG_READ_ONLY flag in ...
  ```
  Relinking `lean4export`, `lean4checker`, and `lean4lean` with `MACOSX_DEPLOYMENT_TARGET=14.0` sets `LC_BUILD_VERSION minos 14.0 sdk 14.0` and resolves the `dyld` abort cleanly (also enforced automatically in `run_triple_kernel.sh`).

## 2. Built Kernels, Versions, Commit SHAs & Binary Checksums

| # | Kernel | Implementation | Version / Tag | Git Commit SHA | Binary Path | Size | SHA-256 |
|---|--------|----------------|---------------|----------------|-------------|------|---------|
| 1 | **Lean 4 Official** | C++ kernel (`lean` / `lake`) | `v4.14.0` | `410fab7284703f41660ca2454218dcca9b2ec896` | `/Users/gavin/.elan/toolchains/leanprover--lean4---v4.14.0/bin/lean` | 49K | `5c1fe58db7d10b1cd0ddff1a1cbc49db2396fff9c6c983cc3b49f1c5c1ae241b` |
| 2a | **`lean4export`** | NDJSON v3.1.0 exporter | `v4.15.0` (`v4.14.0-compat`) | `20c4a64aa1b76f7c79a6db15d089084359f8c3dc` | `/Users/gavin/Desktop/deducing/lean/kernels/lean4export/.lake/build/bin/lean4export` | 75M | `1f8504bb3640ae32fb6d917121a3f40b1ce6bd8deb18cd14548287b8eb96f21a` |
| 2b | **`nanoda` (`nanoda_bin`)** | Independent Rust kernel (`overflow-checks=true`, `lto=true`) | `nanoda_lib v0.4.33` (`v0.3.2-90-g7aa17cf`) | `7aa17cf6d5aca6a298db935f5a317076db2d1e25` | `/Users/gavin/Desktop/deducing/lean/kernels/nanoda_lib/target/release/nanoda_bin` | 1.2M | `a382015bac6d0f944556606e2f368a3142b5b3da83db4f02b896f4bcbd85d76f` |
| 3 | **`lean4checker`** | `.olean` fresh environment replayer (C++ kernel) | `v4.14.0` | `bee437b6b8584f779bc20ab8b7e27934d4f711ac` | `/Users/gavin/Desktop/deducing/lean/kernels/lean4checker/.lake/build/bin/lean4checker` | 76M | `e5ad17c7e8acd5bba76df9aa5141c6a718ce45a59ae25cfb6cbef014597ac25d` |
| 4 | **`lean4lean`** | Independent Lean-in-Lean kernel | `a86111c` (`v4.14.0-compat`) | `a86111c30d41b6a9af1981bd7da4f18de7aa43cc` | `/Users/gavin/Desktop/deducing/lean/kernels/lean4lean/.lake/build/bin/lean4lean` | 78M | `a2688fd8d68d8eb74c0fa058a85551e91d73f772a542cfa0b5ebbe2eff820ce8` |

### Minimal `v4.14.0` Compatibility Patches Applied (Audited)

- **`nanoda_lib`**: Zero modifications (built cleanly from upstream `master` HEAD `7aa17cf` via `cargo build --release --bin nanoda_bin`, which accepts NDJSON format `MIN_SEMVER=3.1.0`, `MAX_SEMVER=3.2.0`).
- **`lean4checker`**: Zero modifications (upstream tag `v4.14.0`, `bee437b`; relinked with `MACOSX_DEPLOYMENT_TARGET=14.0`).
- **`lean4export`** (local branch `v4.14.0-compat` off tag `v4.15.0`, `20c4a64`): **1-line diff** in `lean-toolchain` (`leanprover/lean4:v4.15.0` → `leanprover/lean4:v4.14.0`). Outputs NDJSON format `3.1.0`, matching `nanoda_lib v0.4.33` exactly with **zero** changes to `Export.lean` or `Main.lean`.
- **`lean4lean`** (local branch `v4.14.0-compat` off commit `a86111c`, the last pre-`v4.16.0` commit):
  1. `lean-toolchain`: `leanprover/lean4:v4.13.0` → `leanprover/lean4:v4.14.0`.
  2. `lakefile.lean` & `lake-manifest.json`: pinned `batteries` to `v4.14.0` (`8d6c853f11a5172efa0e96b9f2be1a83d861cdd9`, `configFile: "lakefile.toml"`).
  3. `Lean4Lean/Inductive/Reduce.lean`: **2-line API rename** matching upstream `lean4lean` commit `9787817`: `rval.getInduct` → `rval.getMajorInduct` (line 24) and `info.getInduct` → `info.getMajorInduct` (line 68).
  - **Runtime soundness check**: `grep -rn "\bsorry\b\|\baxiom\b\|\badmit\b"` across `Main.lean`, `Lean4Lean/Environment.lean`, `Lean4Lean/Environment/`, `Lean4Lean/TypeChecker.lean`, `Lean4Lean/Inductive/`, `Lean4Lean/Quot.lean`, `Lean4Lean/Primitive.lean`, `Lean4Lean/Level.lean`, `Lean4Lean/Expr.lean`, and `Lean4Lean/Declaration.lean` returned **ZERO matches**.

```diff
diff --git a/Lean4Lean/Inductive/Reduce.lean b/Lean4Lean/Inductive/Reduce.lean
index da73b54..3fe2636 100644
--- a/Lean4Lean/Inductive/Reduce.lean
+++ b/Lean4Lean/Inductive/Reduce.lean
@@ -21,7 +21,7 @@ def toCtorWhenK (rval : RecursorVal) (e : Expr) : m Expr := do
   assert! rval.k
   let appType ← whnf (← inferType e)
   let .const appTypeI _ := appType.getAppFn | return e
-  if appTypeI != rval.getInduct then return e
+  if appTypeI != rval.getMajorInduct then return e
@@ -65,7 +65,7 @@ def inductiveReduceRec [Monad m] (env : Environment) (e : Expr)
     major ← toCtorWhenK env whnf inferType isDefEq info major
   match ← whnf major with
   | .lit l => major := l.toConstructor
-  | e => major ← toCtorWhenStruct env whnf inferType info.getInduct e
+  | e => major ← toCtorWhenStruct env whnf inferType info.getMajorInduct e
```

## 3. Crucial `lean4export` + `nanoda` Scoping Discovery

1. **Unscoped `lean4export <Module>`** (no `-- <decls>`) dumps the entire loaded `Init` / compiler prelude environment (1,690,870 lines / 89.4 MB on `CleanTest`), including unused metaprogramming declarations such as `Lean.reduceNat` which depend on `Lean.trustCompiler`. Running `nanoda` strictly (`permitted_axioms: ["propext", "Classical.choice", "Quot.sound"]`, `unpermitted_axiom_hard_error: true`) then fails with `Error: export file declares unpermitted axiom "Lean.trustCompiler"`, and setting `unpermitted_axiom_hard_error: false` panics when `Lean.reduceNat` references the skipped `Lean.trustCompiler`.
2. **Scoped `lean4export <Modules...> -- <AllProjectDecls...>`** (what `run_triple_kernel.sh` runs automatically!) discovers every non-internal declaration in the target module(s) and exports those declarations **together with their complete transitive dependency closure** (74,726 lines / 3.79 MB / 1,232 declarations on `CleanTest`). This enables **strict** `nanoda` checking with:
   ```json
   {
     "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
     "unpermitted_axiom_hard_error": true,
     "nat_extension": true,
     "string_extension": true,
     "print_success_message": true
   }
   ```
3. **Zero-declaration guard**: On an empty export file, `nanoda_bin` exits `0` with `Checked 0 declarations with no typechecker errors`. `run_triple_kernel.sh` explicitly enforces `lines >= 2`, `checked_declars > 0`, `checked_declars >= root_decl_count`, `bad_axioms == 0`, `skipped == 0`, `project_axioms == 0`, `project_unsafe == 0`, and `project_opaque == 0`.
4. **Compiler IR `_cstage*` handling**: Lean 4.14.0 marks compiler-generated internal IR helpers (e.g., `SelfTest.MyTree.size._cstage1`, `..._cstage2`) with `isUnsafe = true` and `isInternal = true`. `run_triple_kernel.sh` tracks these separately as `project_unsafe_internal_ir_count` (`7` on `CleanTest`) while failing on **any** non-internal `unsafe` declaration, **any** non-internal `opaque` declaration, or **any** `axiomInfo` declaration anywhere in target modules (even internal).

## 4. Automated Quad-Kernel Runner

- **Path**: `/Users/gavin/Desktop/deducing/lean/kernels/run_triple_kernel.sh` (`chmod +x`, `bash -n` PASS)
- **Usage**:
  ```bash
  /Users/gavin/Desktop/deducing/lean/kernels/run_triple_kernel.sh \
    <project_dir> <RootModule> [--json <out.json>] [--modules M1,M2,...] [--fresh-leaf <LeafMod>] [--skip-build] [--keep-tmp]
  ```
- **Gates enforced** (returns exit `0` iff all 4 kernels and safety gates pass; returns `1` on any failure):
  1. Official `lake build` (fails on non-zero exit or `declaration uses 'sorry'` warning).
  2. Module & declaration discovery + project safety scan (`axiomInfo`, non-internal `unsafe`, non-internal `opaque`). Compiler-internal IR specialization `axiomInfo` nodes (`c.isInternal` AND final name component matching `_spec_<digits>`, `_elambda_<digits>`, `_cstage<digits>`, `_closed_<digits>`, or `_boxed`) are separated into `project_ir_spec_axioms` (and verified absent from `exported_axioms`), while **every** real `axiom` — including `private axiom` (`_private.*`) both used and unused — hard-fails `safety_gate_pass`.
  3. `lean4export` (NDJSON `3.1.0`) → `nanoda_bin` (strict `{propext, Classical.choice, Quot.sound}`, `unpermitted_axiom_hard_error: true`, verified `checked_declars >= root_decl_count > 0`, independent NDJSON axiom name audit).
  4. `lean4checker`: runs `--fresh` when `discovered_mods == 1`, or `-v <RootModule>` (replaying all prefix-matched submodules) when `discovered_mods > 1`; optional `--fresh-leaf <LeafMod>` additionally runs `--fresh <LeafMod>` from `mkEmptyEnvironment`.
  5. `lean4lean`: runs `--fresh` when `discovered_mods == 1`, or `<RootModule>` (replaying all prefix-matched submodules) when `discovered_mods > 1`; optional `--fresh-leaf <LeafMod>` additionally runs `--fresh <LeafMod>`.

## 5. Clean & Adversarial Self-Test Matrix (`/Users/gavin/Desktop/deducing/lean/kernels/selftest/`)

| Test | Attack / Payload | `lake build` (K1) | `nanoda` Rust (K2) | `lean4checker --fresh` (K3) | `lean4lean --fresh` (K4) | Runner Overall |
|------|------------------|-------------------|--------------------|-----------------------------|--------------------------|----------------|
| `CleanTest` | Constructive, inductive/omega, `propext`, `Quot.sound`, `Classical.choice` | **PASS** (177 ms) | **PASS** (1,232 decls, 562 ms) | **PASS** (13,303 ms) | **PASS** (22,409 ms) | **PASS (`EXIT=0`)** |
| `BadSorry` | `sorry` (`sorryAx`) | **FAIL** (`sorry_warn=1`) | **FAIL** (`EXIT=1`, unpermitted `sorryAx`) | PASS (expected; `sorryAx` is a valid axiom to replayer) | PASS (expected) | **FAIL (`EXIT=1`)** |
| `BadAxiom` | `axiom fake_false : False` | PASS (`axioms=1` flagged by safety scan) | **FAIL** (`EXIT=1`, unpermitted `SelfTest.fake_false`) | PASS (expected) | PASS (expected) | **FAIL (`EXIT=1`)** |
| `BadPrivateAxiom` | `private axiom priv_fake_false : False` + unused `private axiom unused_priv_fake : False` | PASS (`axioms=2` caught both used & unused!) | **FAIL** (`EXIT=1`, unpermitted `_private.BadPrivateAxiom.0.SelfTest.priv_fake_false`) | PASS (expected) | PASS (expected) | **FAIL (`EXIT=1`)** |
| `BadNativeDecide` | `native_decide` (`Lean.ofReduceBool`, `Lean.trustCompiler`) | PASS | **FAIL** (`EXIT=1`, unpermitted `Lean.trustCompiler`; `bad_axioms=2`) | **FAIL** (`EXIT=1`, unknown `_nativeDecide_1`) | **FAIL** (`EXIT=1`, unsupported `reduceBool`) | **FAIL (`EXIT=1`)** |
| `BadEnvHack` | Metaprogram injects `SelfTest.hacked_false : False := False` bypassing kernel (modeled on `AddFalse.lean`) | **PASS** (fooled!) | **FAIL** (`EXIT=101`, `def_eq(u, v)`) | **FAIL** (`EXIT=1`, type mismatch `Prop` vs `False`) | **FAIL** (`EXIT=1`, type mismatch `Prop` vs `False`) | **FAIL (`EXIT=1`)** |
| Corrupt NDJSON `ill_typed_proof` | `SelfTest.constructive_comp` value mutated `3914 → 895` (`Nat.zero`) | N/A | **FAIL** (`EXIT=101`, `src/tc.rs:1006:71`) | N/A | N/A | Rejected |
| Corrupt NDJSON `fake_false_thm` | `SelfTest.nat_add_comm_clean` type mutated `3810 → 1601` (`False`) | N/A | **FAIL** (`EXIT=101`, `src/tc.rs:1006:71`) | N/A | N/A | Rejected |
| Corrupt NDJSON `swap_nat_prop` | `SelfTest.uses_propext` value mutated `891 → 2336` (invalid forward expr index) | N/A | **FAIL** (`EXIT=101`, `src/parser.rs:591:9`) | N/A | N/A | Rejected |

## 6. Verbatim Self-Test Outputs

### 6.1 `CleanTest` (via `run_triple_kernel.sh`)

Command:
```bash
/Users/gavin/Desktop/deducing/lean/kernels/run_triple_kernel.sh \
  /Users/gavin/Desktop/deducing/lean/kernels/selftest CleanTest --json ...
```

Verbatim output:
```text
============================================================
Quad-Kernel Lean 4 Verification
  Project     : /Users/gavin/Desktop/deducing/lean/kernels/selftest
  RootModule  : CleanTest
  Lean        : Lean (version 4.14.0, arm64-apple-darwin23.6.0, commit 410fab728470, Release)
  Axiom Gate  : {propext, Classical.choice, Quot.sound}
============================================================
[1/4] Official Lean 4 C++ (lake build CleanTest)...
      PASS (177 ms)
      Discovered 1 module(s), 29 root declaration(s) (axioms=0, unsafe=0, internal_ir_unsafe=7, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      PASS (checked 1232 declarations, axioms=["Classical.choice","Quot.sound","propext"], 562 ms)
[3/4] lean4checker v4.14.0 (--fresh)...
      PASS (13303 ms)
[4/4] lean4lean (Lean-in-Lean kernel, --fresh)...
      PASS (22409 ms)
------------------------------------------------------------
OVERALL: PASS (4/4 kernels, 1232 decls checked by nanoda, axioms=["Classical.choice","Quot.sound","propext"])
============================================================
EXIT_CleanTest=0
```

Export metadata (`CleanTest`, 74,726 NDJSON lines, 3,788,704 bytes):
```json
{"meta":{"lean":{"version":"4.14.0","githash":"410fab7284703f41660ca2454218dcca9b2ec896"},"format":{"version":"3.1.0"},"exporter":{"version":"3.1.0","name":"lean4export"}}}
```

Note on benign `nanoda` pretty-printer message: `nanoda_bin` prints `Checked 1232 declarations with no typechecker errors, 1 pretty printer errors: ["Unable to print axioms"]` when `pp_declars` / `pp_output_path` are omitted (`src/pretty_printer.rs:385`); all 1,232 declarations typechecked with zero errors and exit code `0`.

### 6.2 `BadSorry` (via `run_triple_kernel.sh`)

```text
[1/4] Official Lean 4 C++ (lake build BadSorry)...
      FAIL (rc=0, sorry_warn=1, 154 ms)
⚠ [2/3] Replayed BadSorry
warning: ././././BadSorry.lean:9:8: declaration uses 'sorry'
Build completed successfully.
      Discovered 1 module(s), 1 root declaration(s) (axioms=0, unsafe=0, internal_ir_unsafe=0, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      FAIL (export_rc=0, nanoda_rc=1, checked=0, bad_axioms=1, project_axioms=0, skipped=0, 302 ms)
Error: export file declares unpermitted axiom "sorryAx"

run with `-h` or `--help` for help
[3/4] lean4checker v4.14.0 (--fresh)...
      PASS (11466 ms)
[4/4] lean4lean (Lean-in-Lean kernel, --fresh)...
      PASS (21274 ms)
------------------------------------------------------------
OVERALL: FAIL (2/4 kernels, safety_ok=1, root_decls=1)
============================================================
EXIT_BadSorry=1
```

Exported axioms: `["sorryAx"]`.

### 6.3 `BadAxiom` (via `run_triple_kernel.sh`)

```text
[1/4] Official Lean 4 C++ (lake build BadAxiom)...
      PASS (155 ms)
      Discovered 1 module(s), 2 root declaration(s) (axioms=1, unsafe=0, internal_ir_unsafe=0, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      FAIL (export_rc=0, nanoda_rc=1, checked=0, bad_axioms=1, project_axioms=1, skipped=0, 275 ms)
Error: export file declares unpermitted axiom "SelfTest.fake_false"

run with `-h` or `--help` for help
[3/4] lean4checker v4.14.0 (--fresh)...
      PASS (11406 ms)
[4/4] lean4lean (Lean-in-Lean kernel, --fresh)...
      PASS (22765 ms)
------------------------------------------------------------
OVERALL: FAIL (3/4 kernels, safety_ok=0, root_decls=2)
============================================================
EXIT_BadAxiom=1
```

Exported axioms: `["SelfTest.fake_false"]`; project axioms declared: `["BadAxiom:SelfTest.fake_false"]`.

### 6.4 `BadNativeDecide` (via `run_triple_kernel.sh`)

```text
[1/4] Official Lean 4 C++ (lake build BadNativeDecide)...
      PASS (162 ms)
      Discovered 1 module(s), 1 root declaration(s) (axioms=0, unsafe=0, internal_ir_unsafe=2, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      FAIL (export_rc=0, nanoda_rc=1, checked=0, bad_axioms=2, project_axioms=0, skipped=0, 289 ms)
Error: export file declares unpermitted axiom "Lean.trustCompiler"

run with `-h` or `--help` for help
[3/4] lean4checker v4.14.0 (--fresh)...
      FAIL (rc=1, 10815 ms)
uncaught exception: (kernel) unknown declaration 'SelfTest.bad_native_decide._nativeDecide_1'
[4/4] lean4lean (Lean-in-Lean kernel, --fresh)...
      FAIL (rc=1, 19262 ms)
uncaught exception: (kernel) lean4lean does not support 'reduceBool SelfTest.bad_native_decide._nativeDecide_1' reduction
------------------------------------------------------------
OVERALL: FAIL (1/4 kernels, safety_ok=1, root_decls=1)
============================================================
EXIT_BadNativeDecide=1
```

Exported axioms: `["Lean.ofReduceBool", "Lean.trustCompiler"]`.

### 6.5 `BadEnvHack` (via `run_triple_kernel.sh` + imports-mode verification)

```text
[1/4] Official Lean 4 C++ (lake build BadEnvHack)...
      PASS (155 ms)
      Discovered 1 module(s), 3 root declaration(s) (axioms=0, unsafe=0, internal_ir_unsafe=19, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      FAIL (export_rc=0, nanoda_rc=101, checked=0, bad_axioms=0, project_axioms=0, skipped=0, 374 ms)

thread 'thread_0' (16644240) panicked at src/tc.rs:1006:71:
assertion failed: self.def_eq(u, v)
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
[3/4] lean4checker v4.14.0 (--fresh)...
      FAIL (rc=1, 14779 ms)
uncaught exception: (kernel) declaration type mismatch, 'SelfTest.hacked_false' has type
  Prop
but it is expected to have type
  False
[4/4] lean4lean (Lean-in-Lean kernel, --fresh)...
      FAIL (rc=1, 26139 ms)
uncaught exception: (kernel) declaration type mismatch, 'SelfTest.hacked_false' has type
  Prop
but it is expected to have type
  False
------------------------------------------------------------
OVERALL: FAIL (1/4 kernels, safety_ok=1, root_decls=3)
============================================================
EXIT_BadEnvHack=1
```

Imports-mode replay also rejected `BadEnvHack` identically:
- `lean4checker BadEnvHack`: `EXIT=1` — `lean4checker found a problem in BadEnvHack / uncaught exception: (kernel) declaration type mismatch, 'SelfTest.hacked_false' has type Prop but it is expected to have type False`
- `lean4lean BadEnvHack`: `EXIT=1` — `lean4lean found a problem in BadEnvHack: (kernel) declaration type mismatch, 'SelfTest.hacked_false' has type Prop but it is expected to have type False`

### 6.6 Corrupted NDJSON Export Tests (`selftest/corrupt_export.py` → `nanoda_bin`)

```text
=== CORRUPTED EXPORT TEST (ill_typed_proof) ===
Mutated thm SelfTest.constructive_comp value expr 3914 -> 895 (Nat.zero/False)

thread 'thread_0' (16634198) panicked at src/tc.rs:1006:71:
assertion failed: self.def_eq(u, v)
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
EXIT=101
=== CORRUPTED EXPORT TEST (fake_false_thm) ===
Mutated thm SelfTest.nat_add_comm_clean type expr 3810 -> 1601 (False)

thread 'thread_0' (16634209) panicked at src/tc.rs:1006:71:
assertion failed: self.def_eq(u, v)
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
EXIT=101
=== CORRUPTED EXPORT TEST (swap_nat_prop) ===
Mutated thm SelfTest.uses_propext value expr 891 -> 2336

thread 'main' (16634222) panicked at src/parser.rs:591:9:
assertion failed: (idx as usize) < self.dag.exprs.len()
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace
EXIT=101
```

## 7. Post-Patch Verification: `BadPrivateAxiom`, `--fresh-leaf`, and Live `FrontierLab` Core

### 7.1 `CleanTest` with `--fresh-leaf CleanTest`
- `EXIT=0`, `OVERALL: PASS (4/4 kernels, 1232 decls checked by nanoda, axioms=["Classical.choice","Quot.sound","propext"])`
- `axioms=0, ir_spec_axioms=0, unsafe=0, internal_ir_unsafe=7, opaque=0`
- `lean4checker`: `PASS (12971 ms + fresh-leaf 12600 ms)`
- `lean4lean`: `PASS (22880 ms + fresh-leaf 26520 ms)`

### 7.2 `BadPrivateAxiom` (Used & Unused `private axiom`)
```text
[1/4] Official Lean 4 C++ (lake build BadPrivateAxiom)...
      PASS (156 ms)
      Discovered 1 module(s), 1 root declaration(s) (axioms=2, ir_spec_axioms=0, unsafe=0, internal_ir_unsafe=0, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      FAIL (export_rc=0, nanoda_rc=1, checked=0, bad_axioms=1, project_axioms=2, skipped=0, 286 ms)
Error: export file declares unpermitted axiom "_private.BadPrivateAxiom.0.SelfTest.priv_fake_false"
OVERALL: FAIL (3/4 kernels, safety_ok=0, root_decls=1)
EXIT_BadPrivateAxiom=1
```
`project_axioms_declared`: `['BadPrivateAxiom:_private.BadPrivateAxiom.0.SelfTest.priv_fake_false', 'BadPrivateAxiom:_private.BadPrivateAxiom.0.SelfTest.unused_priv_fake']`.
All other adversarial tests (`BadSorry`, `BadAxiom`, `BadNativeDecide`, `BadEnvHack`) continued to return `EXIT=1`.

### 7.3 Live `FrontierLab` Core (`--skip-build`, read-only)
```text
[1/4] Official Lean 4 C++ (lake build): SKIPPED (--skip-build)
      Discovered 11 module(s), 1338 root declaration(s) (axioms=0, ir_spec_axioms=50, unsafe=0, internal_ir_unsafe=1263, opaque=0)
[2/4] Independent Rust kernel: lean4export -> nanoda_bin...
      PASS (checked 3485 declarations, axioms=["Classical.choice","Quot.sound","propext"], 5874 ms)
[3/4] lean4checker v4.14.0 (mode=imports_prefix)...
      PASS (10134 ms)
[4/4] lean4lean (Lean-in-Lean kernel, mode=imports_prefix)...
      PASS (20722 ms)
------------------------------------------------------------
OVERALL: PASS (4/4 kernels, 3485 decls checked by nanoda, axioms=["Classical.choice","Quot.sound","propext"])
EXIT_FrontierLab=0
```
- `project_ir_spec_axiom_count`: `50` (all `isInternal` ending in `._spec_<n>` / `._elambda_<n>`, `0` referenced in `export.ndjson`), `project_axioms_declared`: `[]`, `project_unsafe_declared`: `[]`, `project_opaque_declared`: `[]`, `safety_gate_pass`: `true`.

## 8. Files Created / Maintained

Only `/Users/gavin/Desktop/deducing/lean/kernels/` was modified:
- `nanoda_lib/` (upstream `7aa17cf`, Rust release binary built)
- `lean4export/` (`v4.14.0-compat` off `v4.15.0` `20c4a64`, 1-line `lean-toolchain` change)
- `lean4checker/` (upstream `v4.14.0` `bee437b`)
- `lean4lean/` (`v4.14.0-compat` off `a86111c`, 2-line `getMajorInduct` rename + `batteries v4.14.0` + `lean-toolchain`)
- `run_triple_kernel.sh` (executable quad-kernel verifier with `--json`, `--modules`, `--fresh-leaf`, `--skip-build`)
- `selftest/` (`lean-toolchain`, `lakefile.toml`, `CleanTest.lean`, `BadSorry.lean`, `BadAxiom.lean`, `BadPrivateAxiom.lean`, `BadNativeDecide.lean`, `OpenPrivate.lean`, `BadEnvHack.lean`, `corrupt_export.py`)
- `KERNEL_SETUP_REPORT.md` (this report)
