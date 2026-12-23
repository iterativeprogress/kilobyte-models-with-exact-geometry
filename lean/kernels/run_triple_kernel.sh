#!/usr/bin/env bash
set -uo pipefail

# Multi-Kernel Independent Lean 4.14.0 Verification Runner
# Runs ALL FOUR genuinely independent Lean 4 kernels:
#   1. Official Lean 4 C++ kernel (`lake build`)
#   2. `lean4export` (NDJSON 3.1.0) -> `nanoda_bin` (Rust kernel, v0.4.33)
#   3. `lean4checker` (v4.14.0 `.olean` fresh environment replayer)
#   4. `lean4lean` (independent Lean-in-Lean kernel, v4.14.0-compat)
#
# Usage:
#   run_triple_kernel.sh <project_dir> <RootModule> [--json <out.json>] [--modules M1,M2,...] [--fresh-leaf <LeafMod>] [--skip-build] [--keep-tmp]

export PATH="$HOME/.elan/bin:$HOME/.cargo/bin:$PATH"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

KERNELS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEAN4EXPORT="$KERNELS_DIR/lean4export/.lake/build/bin/lean4export"
NANODA="$KERNELS_DIR/nanoda_lib/target/release/nanoda_bin"
LEAN4CHECKER="$KERNELS_DIR/lean4checker/.lake/build/bin/lean4checker"
LEAN4LEAN="$KERNELS_DIR/lean4lean/.lake/build/bin/lean4lean"

usage() {
  echo "Usage: $0 <project_dir> <RootModule> [--json <out.json>] [--modules M1,M2,...] [--fresh-leaf <LeafMod>] [--skip-build] [--keep-tmp]" >&2
  exit 2
}

if [[ $# -lt 2 ]]; then
  usage
fi

PROJECT_DIR="$(cd "$1" && pwd)"
ROOT_MODULE="$2"
shift 2

JSON_OUT=""
MODULES_CSV=""
FRESH_LEAF=""
SKIP_BUILD=0
KEEP_TMP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json)
      [[ $# -ge 2 ]] || usage
      JSON_OUT="$2"
      shift 2
      ;;
    --modules)
      [[ $# -ge 2 ]] || usage
      MODULES_CSV="$2"
      shift 2
      ;;
    --fresh-leaf)
      [[ $# -ge 2 ]] || usage
      FRESH_LEAF="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --keep-tmp)
      KEEP_TMP=1
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      ;;
  esac
done

for bin in "$LEAN4EXPORT" "$NANODA" "$LEAN4CHECKER" "$LEAN4LEAN"; do
  if [[ ! -x "$bin" ]]; then
    echo "ERROR: Required kernel binary not found or not executable: $bin" >&2
    exit 2
  fi
done

if ! command -v lean >/dev/null 2>&1 || ! command -v lake >/dev/null 2>&1; then
  echo "ERROR: lean / lake not found on PATH" >&2
  exit 2
fi

if [[ -n "$JSON_OUT" ]]; then
  case "$JSON_OUT" in
    /*) ;;
    *) JSON_OUT="$PWD/$JSON_OUT" ;;
  esac
  mkdir -p "$(dirname "$JSON_OUT")"
fi

TMPDIR_WORK="$(mktemp -d -t triple_kernel.XXXXXX)"
cleanup() {
  if [[ "$KEEP_TMP" -eq 0 ]]; then
    rm -rf "$TMPDIR_WORK"
  else
    echo "Kept temp dir: $TMPDIR_WORK"
  fi
}
trap cleanup EXIT

now_ms() {
  python3 -c 'import time; print(int(time.time() * 1000))'
}

# Resolve target modules list
TARGET_MODULES=()
if [[ -n "$MODULES_CSV" ]]; then
  IFS=',' read -r -a TARGET_MODULES <<< "$MODULES_CSV"
else
  TARGET_MODULES=("$ROOT_MODULE")
fi

# Collect git SHAs of kernel repos
SHA_NANODA="$(git -C "$KERNELS_DIR/nanoda_lib" rev-parse HEAD 2>/dev/null || echo unknown)"
SHA_LEAN4EXPORT="$(git -C "$KERNELS_DIR/lean4export" rev-parse HEAD 2>/dev/null || echo unknown)"
SHA_LEAN4CHECKER="$(git -C "$KERNELS_DIR/lean4checker" rev-parse HEAD 2>/dev/null || echo unknown)"
SHA_LEAN4LEAN="$(git -C "$KERNELS_DIR/lean4lean" rev-parse HEAD 2>/dev/null || echo unknown)"
LEAN_VERSION="$(lean --version | head -n 1)"

cd "$PROJECT_DIR"

echo "============================================================"
echo "Quad-Kernel Lean 4 Verification"
echo "  Project     : $PROJECT_DIR"
echo "  RootModule  : $ROOT_MODULE"
echo "  Lean        : $LEAN_VERSION"
echo "  Axiom Gate  : {propext, Classical.choice, Quot.sound}"
echo "============================================================"

# ------------------------------------------------------------------
# Kernel 1: Official Lean 4 C++ Kernel (`lake build`)
# ------------------------------------------------------------------
K1_LOG="$TMPDIR_WORK/k1_lake_build.log"
K1_PASS=0
K1_RC=0
K1_MS=0
K1_SORRY_WARN=0

if [[ "$SKIP_BUILD" -eq 1 ]]; then
  echo "[1/4] Official Lean 4 C++ (lake build): SKIPPED (--skip-build)"
  K1_PASS=1
  echo "SKIPPED (--skip-build)" > "$K1_LOG"
else
  echo "[1/4] Official Lean 4 C++ (lake build ${TARGET_MODULES[*]})..."
  T0="$(now_ms)"
  lake build "${TARGET_MODULES[@]}" >"$K1_LOG" 2>&1
  K1_RC=$?
  T1="$(now_ms)"
  K1_MS=$((T1 - T0))
  if grep -q "declaration uses 'sorry'" "$K1_LOG"; then
    K1_SORRY_WARN=1
  fi
  if [[ "$K1_RC" -eq 0 && "$K1_SORRY_WARN" -eq 0 ]]; then
    K1_PASS=1
    echo "      PASS (${K1_MS} ms)"
  else
    echo "      FAIL (rc=$K1_RC, sorry_warn=$K1_SORRY_WARN, ${K1_MS} ms)"
    tail -n 20 "$K1_LOG" >&2
  fi
fi

# ------------------------------------------------------------------
# Discover target modules + all declarations (incl. safety scan)
# ------------------------------------------------------------------
DISCOVER_LOG="$TMPDIR_WORK/discover.log"
DISCOVER_ERR="$TMPDIR_WORK/discover.err"
DISCOVER_LEAN="$TMPDIR_WORK/discover.lean"

MODS_LEAN_LIST="["
for i in "${!TARGET_MODULES[@]}"; do
  if [[ "$i" -gt 0 ]]; then MODS_LEAN_LIST+=", "; fi
  MODS_LEAN_LIST+="\"${TARGET_MODULES[$i]}\""
done
MODS_LEAN_LIST+="]"

cat > "$DISCOVER_LEAN" <<EOF
import Lean
open Lean

def isInTargets (targets : List Name) (m : Name) : Bool :=
  targets.any (fun t => m == t || t.isPrefixOf m)

def allDigits (s : String) : Bool :=
  !s.isEmpty && s.all Char.isDigit

def isCompilerIrSuffix (part : String) : Bool :=
  if part == "_boxed" then true
  else if part.startsWith "_spec_" then allDigits (part.drop 6)
  else if part.startsWith "_elambda_" then allDigits (part.drop 9)
  else if part.startsWith "_cstage" then allDigits (part.drop 7)
  else if part.startsWith "_closed_" then allDigits (part.drop 8)
  else false

def isCompilerIrSpecAxiom (c : Name) : Bool :=
  if !c.isInternal then false
  else
    match c with
    | .str _ s => isCompilerIrSuffix s
    | _ => false

def discover (targetStrs : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let targets := targetStrs.map (fun s => (Syntax.decodeNameLit ("\`" ++ s)).get!)
  let imports := targets.toArray.map (fun m => { module := m : Import })
  let env ← importModules imports {}
  for h : i in [:env.header.moduleNames.size] do
    let m := env.header.moduleNames[i]
    if isInTargets targets m then
      IO.println s!"___MOD___:{m}"
      let md := env.header.moduleData[i]!
      for c in md.constNames do
        let ci? := env.find? c
        match ci? with
        | some (.axiomInfo _) =>
          if isCompilerIrSpecAxiom c then
            IO.println s!"___IR_SPEC_AXIOM___:{m}:{c}"
          else
            IO.println s!"___AXIOM___:{m}:{c}"
        | some (.opaqueInfo _) =>
          if !c.isInternal then
            IO.println s!"___OPAQUE___:{m}:{c}"
        | some ci =>
          if ci.isUnsafe then
            if c.isInternal then
              IO.println s!"___UNSAFE_INTERNAL___:{m}:{c}"
            else
              IO.println s!"___UNSAFE___:{m}:{c}"
        | none => pure ()
        if !c.isInternal then
          IO.println s!"___DECL___:{c}"

#eval discover $MODS_LEAN_LIST
EOF

DISCOVER_OK=0
if lake env lean "$DISCOVER_LEAN" >"$DISCOVER_LOG" 2>"$DISCOVER_ERR"; then
  DISCOVER_OK=1
fi

DISCOVERED_MODS=()
ROOT_DECLS=()
PROJECT_AXIOMS=()
PROJECT_IR_SPEC_AXIOMS=()
PROJECT_UNSAFE=()
PROJECT_UNSAFE_INTERNAL=()
PROJECT_OPAQUE=()

if [[ "$DISCOVER_OK" -eq 1 ]]; then
  while IFS= read -r line; do
    case "$line" in
      ___MOD___:*) DISCOVERED_MODS+=("${line#___MOD___:}") ;;
      ___DECL___:*) ROOT_DECLS+=("${line#___DECL___:}") ;;
      ___AXIOM___:*) PROJECT_AXIOMS+=("${line#___AXIOM___:}") ;;
      ___IR_SPEC_AXIOM___:*) PROJECT_IR_SPEC_AXIOMS+=("${line#___IR_SPEC_AXIOM___:}") ;;
      ___UNSAFE___:*) PROJECT_UNSAFE+=("${line#___UNSAFE___:}") ;;
      ___UNSAFE_INTERNAL___:*) PROJECT_UNSAFE_INTERNAL+=("${line#___UNSAFE_INTERNAL___:}") ;;
      ___OPAQUE___:*) PROJECT_OPAQUE+=("${line#___OPAQUE___:}") ;;
    esac
  done < "$DISCOVER_LOG"
fi

# Deduplicate ROOT_DECLS while preserving order
UNIQUE_DECLS_FILE="$TMPDIR_WORK/root_decls.txt"
printf "%s\n" "${ROOT_DECLS[@]+"${ROOT_DECLS[@]}"}" | awk 'NF && !seen[$0]++' > "$UNIQUE_DECLS_FILE"
ROOT_DECLS=()
while IFS= read -r line; do
  [[ -n "$line" ]] && ROOT_DECLS+=("$line")
done < "$UNIQUE_DECLS_FILE"
ROOT_DECL_COUNT="${#ROOT_DECLS[@]}"

printf "%s\n" "${DISCOVERED_MODS[@]+"${DISCOVERED_MODS[@]}"}" > "$TMPDIR_WORK/discovered_mods.txt"
printf "%s\n" "${PROJECT_AXIOMS[@]+"${PROJECT_AXIOMS[@]}"}" > "$TMPDIR_WORK/project_axioms.txt"
printf "%s\n" "${PROJECT_IR_SPEC_AXIOMS[@]+"${PROJECT_IR_SPEC_AXIOMS[@]}"}" > "$TMPDIR_WORK/project_ir_spec_axioms.txt"
printf "%s\n" "${PROJECT_UNSAFE[@]+"${PROJECT_UNSAFE[@]}"}" > "$TMPDIR_WORK/project_unsafe.txt"
printf "%s\n" "${PROJECT_UNSAFE_INTERNAL[@]+"${PROJECT_UNSAFE_INTERNAL[@]}"}" > "$TMPDIR_WORK/project_unsafe_internal.txt"
printf "%s\n" "${PROJECT_OPAQUE[@]+"${PROJECT_OPAQUE[@]}"}" > "$TMPDIR_WORK/project_opaque.txt"

echo "      Discovered ${#DISCOVERED_MODS[@]} module(s), ${ROOT_DECL_COUNT} root declaration(s) (axioms=${#PROJECT_AXIOMS[@]}, ir_spec_axioms=${#PROJECT_IR_SPEC_AXIOMS[@]}, unsafe=${#PROJECT_UNSAFE[@]}, internal_ir_unsafe=${#PROJECT_UNSAFE_INTERNAL[@]}, opaque=${#PROJECT_OPAQUE[@]})"

# ------------------------------------------------------------------
# Kernel 2: lean4export (NDJSON 3.1.0) -> nanoda_bin (Rust v0.4.33)
# ------------------------------------------------------------------
K2_EXPORT_NDJSON="$TMPDIR_WORK/export.ndjson"
K2_EXPORT_ERR="$TMPDIR_WORK/k2_export.err"
K2_NANODA_CFG="$TMPDIR_WORK/nanoda_config.json"
K2_NANODA_LOG="$TMPDIR_WORK/k2_nanoda.log"
K2_PASS=0
K2_EXPORT_RC=1
K2_NANODA_RC=1
K2_MS=0
K2_LINES=0
K2_BYTES=0
K2_CHECKED_DECLARS=0
K2_AXIOMS_JSON="[]"
K2_META_JSON="{}"
K2_BAD_AXIOMS=0

echo "[2/4] Independent Rust kernel: lean4export -> nanoda_bin..."
T0="$(now_ms)"
if [[ "$DISCOVER_OK" -eq 1 && "$ROOT_DECL_COUNT" -gt 0 ]]; then
  lake env "$LEAN4EXPORT" "${TARGET_MODULES[@]}" -- "${ROOT_DECLS[@]}" >"$K2_EXPORT_NDJSON" 2>"$K2_EXPORT_ERR"
  K2_EXPORT_RC=$?
  K2_LINES="$(wc -l < "$K2_EXPORT_NDJSON" | tr -d ' ')"
  K2_BYTES="$(wc -c < "$K2_EXPORT_NDJSON" | tr -d ' ')"
  if grep -q "PANIC" "$K2_EXPORT_ERR"; then
    K2_EXPORT_RC=99
  fi
else
  echo "Discovery failed or 0 root declarations found (discover_ok=$DISCOVER_OK, root_decls=$ROOT_DECL_COUNT)" > "$K2_EXPORT_ERR"
fi

if [[ "$K2_EXPORT_RC" -eq 0 && "$K2_LINES" -ge 2 ]]; then
  # Extract metadata + exported axiom names from NDJSON
  INSPECT_PY="$TMPDIR_WORK/inspect_ndjson.py"
  cat > "$INSPECT_PY" <<'PY'
import json, sys
p = sys.argv[1]
permitted = {"propext", "Classical.choice", "Quot.sound"}
names = {0: ""}
axioms = []
meta = {}
with open(p, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if i == 0 and "meta" in obj:
            meta = obj["meta"]
        if "in" in obj:
            idx = obj["in"]
            if "str" in obj:
                pre = names.get(obj["str"]["pre"], "")
                s = obj["str"]["str"]
                names[idx] = f"{pre}.{s}" if pre else s
            elif "num" in obj:
                pre = names.get(obj["num"]["pre"], "")
                n = obj["num"]["i"]
                names[idx] = f"{pre}.{n}" if pre else str(n)
        if "axiom" in obj:
            axioms.append(names.get(obj["axiom"]["name"], f"<id:{obj['axiom']['name']}>"))
bad = [a for a in axioms if a not in permitted]
print(json.dumps(meta, separators=(",", ":")))
print(json.dumps(sorted(set(axioms)), separators=(",", ":")))
print(len(bad))
PY
  INSPECT_OUT="$TMPDIR_WORK/inspect_out.txt"
  python3 "$INSPECT_PY" "$K2_EXPORT_NDJSON" > "$INSPECT_OUT"
  K2_META_JSON="$(sed -n '1p' "$INSPECT_OUT")"
  K2_AXIOMS_JSON="$(sed -n '2p' "$INSPECT_OUT")"
  K2_BAD_AXIOMS="$(sed -n '3p' "$INSPECT_OUT")"
  cat > "$K2_NANODA_CFG" <<EOF
{
  "export_file_path": "$K2_EXPORT_NDJSON",
  "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
  "unpermitted_axiom_hard_error": true,
  "nat_extension": true,
  "string_extension": true,
  "print_success_message": true
}
EOF
  "$NANODA" "$K2_NANODA_CFG" >"$K2_NANODA_LOG" 2>&1
  K2_NANODA_RC=$?
  T1="$(now_ms)"
  K2_MS=$((T1 - T0))

  COUNT_PY="$TMPDIR_WORK/count_nanoda.py"
  cat > "$COUNT_PY" <<'PY'
import re, sys
txt = open(sys.argv[1], "r", encoding="utf-8", errors="replace").read()
m = re.search(r"Checked\s+(\d+)\s+declarations\s+with\s+no\s+(?:typechecker\s+)?errors", txt)
print(m.group(1) if m else 0)
PY
  K2_CHECKED_DECLARS="$(python3 "$COUNT_PY" "$K2_NANODA_LOG")"
  K2_SKIPPED=0
  if grep -q "skipping exported but unpermitted axioms" "$K2_NANODA_LOG"; then
    K2_SKIPPED=1
  fi
  if [[ "$K2_NANODA_RC" -eq 0 && "$K2_CHECKED_DECLARS" -gt 0 && "$K2_CHECKED_DECLARS" -ge "$ROOT_DECL_COUNT" && "$K2_BAD_AXIOMS" -eq 0 && "$K2_SKIPPED" -eq 0 && "${#PROJECT_AXIOMS[@]}" -eq 0 ]]; then
    K2_PASS=1
    echo "      PASS (checked $K2_CHECKED_DECLARS declarations, axioms=$K2_AXIOMS_JSON, ${K2_MS} ms)"
  else
    echo "      FAIL (export_rc=$K2_EXPORT_RC, nanoda_rc=$K2_NANODA_RC, checked=$K2_CHECKED_DECLARS, bad_axioms=$K2_BAD_AXIOMS, project_axioms=${#PROJECT_AXIOMS[@]}, skipped=$K2_SKIPPED, ${K2_MS} ms)"
    tail -n 20 "$K2_NANODA_LOG" >&2
  fi
else
  T1="$(now_ms)"
  K2_MS=$((T1 - T0))
  echo "      FAIL (lean4export rc=$K2_EXPORT_RC, lines=$K2_LINES, ${K2_MS} ms)"
  cat "$K2_EXPORT_ERR" >&2
fi

# ------------------------------------------------------------------
# Kernel 3: lean4checker v4.14.0 (`--fresh` single-mod / `-v` multi-mod + optional `--fresh-leaf`)
# ------------------------------------------------------------------
K3_LOG="$TMPDIR_WORK/k3_lean4checker.log"
K3_PASS=1
K3_RC=0
K3_MODE="fresh"
K3_FRESH_LEAF_PASS=1
K3_FRESH_LEAF_RC=0
K3_FRESH_LEAF_MS=0
K3_FRESH_LEAF_LOG="$TMPDIR_WORK/k3_fresh_leaf.log"

if [[ "${#DISCOVERED_MODS[@]}" -gt 1 || "${#TARGET_MODULES[@]}" -gt 1 ]]; then
  K3_MODE="imports_prefix"
fi

echo "[3/4] lean4checker v4.14.0 (mode=$K3_MODE)..."
T0="$(now_ms)"
: > "$K3_LOG"
for mod in "${TARGET_MODULES[@]}"; do
  if [[ "$K3_MODE" == "fresh" ]]; then
    lake env "$LEAN4CHECKER" --fresh "$mod" >>"$K3_LOG" 2>&1
  else
    lake env "$LEAN4CHECKER" -v "$mod" >>"$K3_LOG" 2>&1
  fi
  rc=$?
  if [[ "$rc" -ne 0 ]]; then
    K3_PASS=0
    K3_RC=$rc
  fi
done
T1="$(now_ms)"
K3_MS=$((T1 - T0))

if [[ -n "$FRESH_LEAF" ]]; then
  echo "      lean4checker --fresh $FRESH_LEAF..."
  T0L="$(now_ms)"
  lake env "$LEAN4CHECKER" --fresh "$FRESH_LEAF" >"$K3_FRESH_LEAF_LOG" 2>&1
  K3_FRESH_LEAF_RC=$?
  T1L="$(now_ms)"
  K3_FRESH_LEAF_MS=$((T1L - T0L))
  if [[ "$K3_FRESH_LEAF_RC" -ne 0 ]]; then
    K3_FRESH_LEAF_PASS=0
    K3_PASS=0
    K3_RC=$K3_FRESH_LEAF_RC
  fi
fi

if [[ "$K3_PASS" -eq 1 ]]; then
  if [[ -n "$FRESH_LEAF" ]]; then
    echo "      PASS (${K3_MS} ms + fresh-leaf ${K3_FRESH_LEAF_MS} ms)"
  else
    echo "      PASS (${K3_MS} ms)"
  fi
else
  echo "      FAIL (rc=$K3_RC, ${K3_MS} ms)"
  tail -n 20 "$K3_LOG" >&2
  [[ -s "$K3_FRESH_LEAF_LOG" ]] && tail -n 20 "$K3_FRESH_LEAF_LOG" >&2
fi

# ------------------------------------------------------------------
# Kernel 4: lean4lean (Independent Lean-in-Lean kernel)
# ------------------------------------------------------------------
K4_LOG="$TMPDIR_WORK/k4_lean4lean.log"
K4_PASS=1
K4_RC=0
K4_MODE="fresh"
K4_FRESH_LEAF_PASS=1
K4_FRESH_LEAF_RC=0
K4_FRESH_LEAF_MS=0
K4_FRESH_LEAF_LOG="$TMPDIR_WORK/k4_fresh_leaf.log"

if [[ "${#DISCOVERED_MODS[@]}" -gt 1 || "${#TARGET_MODULES[@]}" -gt 1 ]]; then
  K4_MODE="imports_prefix"
fi

echo "[4/4] lean4lean (Lean-in-Lean kernel, mode=$K4_MODE)..."
T0="$(now_ms)"
: > "$K4_LOG"
for mod in "${TARGET_MODULES[@]}"; do
  if [[ "$K4_MODE" == "fresh" ]]; then
    lake env "$LEAN4LEAN" --fresh "$mod" >>"$K4_LOG" 2>&1
  else
    lake env "$LEAN4LEAN" "$mod" >>"$K4_LOG" 2>&1
  fi
  rc=$?
  if [[ "$rc" -ne 0 ]]; then
    K4_PASS=0
    K4_RC=$rc
  fi
done
T1="$(now_ms)"
K4_MS=$((T1 - T0))

if [[ -n "$FRESH_LEAF" ]]; then
  echo "      lean4lean --fresh $FRESH_LEAF..."
  T0L="$(now_ms)"
  lake env "$LEAN4LEAN" --fresh "$FRESH_LEAF" >"$K4_FRESH_LEAF_LOG" 2>&1
  K4_FRESH_LEAF_RC=$?
  T1L="$(now_ms)"
  K4_FRESH_LEAF_MS=$((T1L - T0L))
  if [[ "$K4_FRESH_LEAF_RC" -ne 0 ]]; then
    K4_FRESH_LEAF_PASS=0
    K4_PASS=0
    K4_RC=$K4_FRESH_LEAF_RC
  fi
fi

if [[ "$K4_PASS" -eq 1 ]]; then
  if [[ -n "$FRESH_LEAF" ]]; then
    echo "      PASS (${K4_MS} ms + fresh-leaf ${K4_FRESH_LEAF_MS} ms)"
  else
    echo "      PASS (${K4_MS} ms)"
  fi
else
  echo "      FAIL (rc=$K4_RC, ${K4_MS} ms)"
  tail -n 20 "$K4_LOG" >&2
  [[ -s "$K4_FRESH_LEAF_LOG" ]] && tail -n 20 "$K4_FRESH_LEAF_LOG" >&2
fi

# ------------------------------------------------------------------
# Overall Gate & JSON Report
# ------------------------------------------------------------------
OVERALL_PASS=0
PASSED_COUNT=$((K1_PASS + K2_PASS + K3_PASS + K4_PASS))
SAFETY_OK=1
if [[ "${#PROJECT_AXIOMS[@]}" -gt 0 || "${#PROJECT_UNSAFE[@]}" -gt 0 || "${#PROJECT_OPAQUE[@]}" -gt 0 ]]; then
  SAFETY_OK=0
fi

if [[ "$PASSED_COUNT" -eq 4 && "$SAFETY_OK" -eq 1 && "$DISCOVER_OK" -eq 1 && "$ROOT_DECL_COUNT" -gt 0 ]]; then
  OVERALL_PASS=1
fi

echo "------------------------------------------------------------"
if [[ "$OVERALL_PASS" -eq 1 ]]; then
  echo "OVERALL: PASS ($PASSED_COUNT/4 kernels, $K2_CHECKED_DECLARS decls checked by nanoda, axioms=$K2_AXIOMS_JSON)"
else
  echo "OVERALL: FAIL ($PASSED_COUNT/4 kernels, safety_ok=$SAFETY_OK, root_decls=$ROOT_DECL_COUNT)"
fi
echo "============================================================"

if [[ -n "$JSON_OUT" ]]; then
  TK_PROJECT_DIR="$PROJECT_DIR" \
  TK_ROOT_MODULE="$ROOT_MODULE" \
  TK_TARGET_MODULES="${TARGET_MODULES[*]}" \
  TK_ROOT_DECL_COUNT="$ROOT_DECL_COUNT" \
  TK_AXIOMS_JSON="$K2_AXIOMS_JSON" \
  TK_META_JSON="$K2_META_JSON" \
  TK_K2_LINES="$K2_LINES" \
  TK_K2_BYTES="$K2_BYTES" \
  TK_SAFETY_OK="$SAFETY_OK" \
  TK_PASSED_COUNT="$PASSED_COUNT" \
  TK_OVERALL_PASS="$OVERALL_PASS" \
  TK_LEAN_VERSION="$LEAN_VERSION" \
  TK_SKIP_BUILD="$SKIP_BUILD" \
  TK_K1_PASS="$K1_PASS" TK_K1_RC="$K1_RC" TK_K1_SORRY_WARN="$K1_SORRY_WARN" TK_K1_MS="$K1_MS" \
  TK_NANODA="$NANODA" TK_SHA_NANODA="$SHA_NANODA" \
  TK_LEAN4EXPORT="$LEAN4EXPORT" TK_SHA_LEAN4EXPORT="$SHA_LEAN4EXPORT" \
  TK_K2_PASS="$K2_PASS" TK_K2_EXPORT_RC="$K2_EXPORT_RC" TK_K2_NANODA_RC="$K2_NANODA_RC" \
  TK_K2_CHECKED="$K2_CHECKED_DECLARS" TK_K2_MS="$K2_MS" \
  TK_LEAN4CHECKER="$LEAN4CHECKER" TK_SHA_LEAN4CHECKER="$SHA_LEAN4CHECKER" \
  TK_K3_PASS="$K3_PASS" TK_K3_RC="$K3_RC" TK_K3_MS="$K3_MS" TK_K3_MODE="$K3_MODE" \
  TK_FRESH_LEAF="$FRESH_LEAF" \
  TK_K3_LEAF_PASS="$K3_FRESH_LEAF_PASS" TK_K3_LEAF_RC="$K3_FRESH_LEAF_RC" TK_K3_LEAF_MS="$K3_FRESH_LEAF_MS" \
  TK_LEAN4LEAN="$LEAN4LEAN" TK_SHA_LEAN4LEAN="$SHA_LEAN4LEAN" \
  TK_K4_PASS="$K4_PASS" TK_K4_RC="$K4_RC" TK_K4_MS="$K4_MS" TK_K4_MODE="$K4_MODE" \
  TK_K4_LEAF_PASS="$K4_FRESH_LEAF_PASS" TK_K4_LEAF_RC="$K4_FRESH_LEAF_RC" TK_K4_LEAF_MS="$K4_FRESH_LEAF_MS" \
  python3 - "$JSON_OUT" "$TMPDIR_WORK" <<'PY'
import json, os, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

e = os.environ
out_path = Path(sys.argv[1])
work = Path(sys.argv[2])

def read_excerpt(p: Path, limit: int = 2000) -> str:
    if not p.exists():
        return ""
    txt = p.read_text(encoding="utf-8", errors="replace").strip()
    return txt[-limit:] if len(txt) > limit else txt

def read_lines(p: Path) -> list[str]:
    if not p.exists():
        return []
    return [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "project_dir": e["TK_PROJECT_DIR"],
    "root_module": e["TK_ROOT_MODULE"],
    "target_modules": e["TK_TARGET_MODULES"].split(),
    "discovered_modules": read_lines(work / "discovered_mods.txt"),
    "root_decl_count": int(e["TK_ROOT_DECL_COUNT"]),
    "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
    "exported_axioms": json.loads(e["TK_AXIOMS_JSON"]),
    "export_meta": json.loads(e["TK_META_JSON"]),
    "exported_ndjson_lines": int(e["TK_K2_LINES"]),
    "exported_ndjson_bytes": int(e["TK_K2_BYTES"]),
    "project_axioms_declared": read_lines(work / "project_axioms.txt"),
    "project_ir_spec_axioms": read_lines(work / "project_ir_spec_axioms.txt"),
    "project_ir_spec_axiom_count": len(read_lines(work / "project_ir_spec_axioms.txt")),
    "project_unsafe_declared": read_lines(work / "project_unsafe.txt"),
    "project_unsafe_internal_ir_count": len(read_lines(work / "project_unsafe_internal.txt")),
    "project_opaque_declared": read_lines(work / "project_opaque.txt"),
    "fresh_leaf": e["TK_FRESH_LEAF"] or None,
    "safety_gate_pass": bool(int(e["TK_SAFETY_OK"])),
    "kernel_count_passed": int(e["TK_PASSED_COUNT"]),
    "kernel_count_total": 4,
    "overall_pass": bool(int(e["TK_OVERALL_PASS"])),
    "kernels": {
        "lean_cpp": {
            "name": "Lean 4 Official C++ Kernel",
            "version": e["TK_LEAN_VERSION"],
            "binary": shutil.which("lean") or "",
            "skipped_build": bool(int(e["TK_SKIP_BUILD"])),
            "pass": bool(int(e["TK_K1_PASS"])),
            "exit_code": int(e["TK_K1_RC"]),
            "sorry_warning": bool(int(e["TK_K1_SORRY_WARN"])),
            "elapsed_ms": int(e["TK_K1_MS"]),
            "output_excerpt": read_excerpt(work / "k1_lake_build.log"),
        },
        "nanoda_rust": {
            "name": "nanoda (Rust) + lean4export (NDJSON 3.1.0)",
            "version": "nanoda_lib v0.4.33 / lean4export v4.15.0 (v4.14.0-compat)",
            "nanoda_binary": e["TK_NANODA"],
            "nanoda_git_sha": e["TK_SHA_NANODA"],
            "lean4export_binary": e["TK_LEAN4EXPORT"],
            "lean4export_git_sha": e["TK_SHA_LEAN4EXPORT"],
            "pass": bool(int(e["TK_K2_PASS"])),
            "export_exit_code": int(e["TK_K2_EXPORT_RC"]),
            "nanoda_exit_code": int(e["TK_K2_NANODA_RC"]),
            "checked_declars": int(e["TK_K2_CHECKED"]),
            "elapsed_ms": int(e["TK_K2_MS"]),
            "export_stderr_excerpt": read_excerpt(work / "k2_export.err"),
            "nanoda_output_excerpt": read_excerpt(work / "k2_nanoda.log"),
        },
        "lean4checker": {
            "name": "lean4checker (.olean replayer)",
            "version": "v4.14.0",
            "binary": e["TK_LEAN4CHECKER"],
            "git_sha": e["TK_SHA_LEAN4CHECKER"],
            "mode": e["TK_K3_MODE"],
            "pass": bool(int(e["TK_K3_PASS"])),
            "exit_code": int(e["TK_K3_RC"]),
            "elapsed_ms": int(e["TK_K3_MS"]),
            "fresh_leaf_pass": bool(int(e["TK_K3_LEAF_PASS"])) if e["TK_FRESH_LEAF"] else None,
            "fresh_leaf_exit_code": int(e["TK_K3_LEAF_RC"]) if e["TK_FRESH_LEAF"] else None,
            "fresh_leaf_elapsed_ms": int(e["TK_K3_LEAF_MS"]) if e["TK_FRESH_LEAF"] else None,
            "output_excerpt": read_excerpt(work / "k3_lean4checker.log"),
        },
        "lean4lean": {
            "name": "lean4lean (Lean-in-Lean kernel)",
            "version": "a86111c + v4.14.0-compat (getMajorInduct, batteries v4.14.0)",
            "binary": e["TK_LEAN4LEAN"],
            "git_sha": e["TK_SHA_LEAN4LEAN"],
            "mode": e["TK_K4_MODE"],
            "pass": bool(int(e["TK_K4_PASS"])),
            "exit_code": int(e["TK_K4_RC"]),
            "elapsed_ms": int(e["TK_K4_MS"]),
            "fresh_leaf_pass": bool(int(e["TK_K4_LEAF_PASS"])) if e["TK_FRESH_LEAF"] else None,
            "fresh_leaf_exit_code": int(e["TK_K4_LEAF_RC"]) if e["TK_FRESH_LEAF"] else None,
            "fresh_leaf_elapsed_ms": int(e["TK_K4_LEAF_MS"]) if e["TK_FRESH_LEAF"] else None,
            "output_excerpt": read_excerpt(work / "k4_lean4lean.log"),
        },
    },
}

tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
tmp_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
os.replace(tmp_out, out_path)
PY
fi

if [[ "$OVERALL_PASS" -eq 1 ]]; then
  exit 0
else
  exit 1
fi
