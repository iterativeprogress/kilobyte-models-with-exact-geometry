#!/usr/bin/env python3
"""Create corrupted NDJSON export files from a valid Lean 4.14.0 CleanTest export.

Modes:
  1. ill_typed_proof: Replaces the value expression of `SelfTest.constructive_comp`
     (a valid theorem) with a completely wrong proof expression (referencing
     `SelfTest.MyTree.size`, a Nat-returning function, or `Nat.zero` where a Prop
     proof is expected), proving `nanoda` genuinely typechecks proof terms.
  2. fake_false_thm: Mutates `SelfTest.nat_add_comm_clean` so its type is `False`
     while keeping its Nat equality proof value.
  3. bad_def_type: Mutates the `type` field of `SelfTest.MyTree.size` to a wrong
     expression index while keeping the valid body.

All mutations preserve valid NDJSON syntax and valid back-references so only a
real kernel typechecker catches the error (not merely the JSON parser).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def build_name_table(lines: list[dict]) -> dict[int, str]:
    names: dict[int, str] = {0: ""}
    for obj in lines:
        if "in" not in obj:
            continue
        idx = obj["in"]
        if "str" in obj:
            pre = names.get(obj["str"]["pre"], "")
            s = obj["str"]["str"]
            names[idx] = f"{pre}.{s}" if pre else s
        elif "num" in obj:
            pre = names.get(obj["num"]["pre"], "")
            n = obj["num"]["i"]
            names[idx] = f"{pre}.{n}" if pre else str(n)
    return names


def find_const_expr_id(lines: list[dict], name_to_id: dict[str, int], target: str) -> int | None:
    if target not in name_to_id:
        return None
    nid = name_to_id[target]
    for obj in lines:
        if "ie" in obj and "const" in obj:
            if obj["const"]["name"] == nid and obj["const"]["us"] == []:
                return obj["ie"]
    return None


def main() -> int:
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <clean.ndjson> <mode> <out.ndjson>", file=sys.stderr)
        return 2

    src = Path(sys.argv[1])
    mode = sys.argv[2]
    dst = Path(sys.argv[3])

    raw_lines = [line for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    objs = [json.loads(line) for line in raw_lines]
    names = build_name_table(objs)
    name_to_id = {v: k for k, v in names.items()}

    mutated = False
    detail = ""

    if mode == "ill_typed_proof":
        # Find a theorem value to corrupt with a valid constant expr of wrong type (e.g. Nat.zero or False)
        replacement_expr = find_const_expr_id(objs, name_to_id, "Nat.zero")
        if replacement_expr is None:
            replacement_expr = find_const_expr_id(objs, name_to_id, "False")
        if replacement_expr is None:
            raise RuntimeError("Could not find Nat.zero or False const expr in export")
        for obj in objs:
            if "thm" in obj and names.get(obj["thm"]["name"]) == "SelfTest.constructive_comp":
                old_val = obj["thm"]["value"]
                obj["thm"]["value"] = replacement_expr
                detail = f"Mutated thm SelfTest.constructive_comp value expr {old_val} -> {replacement_expr} (Nat.zero/False)"
                mutated = True
                break
    elif mode == "fake_false_thm":
        false_expr = find_const_expr_id(objs, name_to_id, "False")
        if false_expr is None:
            raise RuntimeError("Could not find False const expr in export")
        for obj in objs:
            if "thm" in obj and names.get(obj["thm"]["name"]) == "SelfTest.nat_add_comm_clean":
                old_ty = obj["thm"]["type"]
                obj["thm"]["type"] = false_expr
                detail = f"Mutated thm SelfTest.nat_add_comm_clean type expr {old_ty} -> {false_expr} (False)"
                mutated = True
                break
    elif mode == "swap_nat_prop":
        # Swap a valid Prop type expr into a Nat def type
        bool_expr = find_const_expr_id(objs, name_to_id, "Bool.true")
        if bool_expr is None:
            bool_expr = find_const_expr_id(objs, name_to_id, "True.intro")
        if bool_expr is None:
            raise RuntimeError("Could not find Bool.true or True.intro const expr in export")
        for obj in objs:
            if "thm" in obj and names.get(obj["thm"]["name"]) == "SelfTest.uses_propext":
                old_val = obj["thm"]["value"]
                obj["thm"]["value"] = bool_expr
                detail = f"Mutated thm SelfTest.uses_propext value expr {old_val} -> {bool_expr}"
                mutated = True
                break
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not mutated:
        raise RuntimeError(f"Target declaration not found for mode={mode}")

    dst.write_text("\n".join(json.dumps(o, separators=(",", ":")) for o in objs) + "\n", encoding="utf-8")
    print(detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
