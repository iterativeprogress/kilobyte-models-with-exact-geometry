#!/usr/bin/env python3
"""Audit compiled Metriplectic Clifford v2 ELF/Mach-O binaries.

Checks:
  1. Exact static read-only weights section size:
     - Linux ELF:   .rodata.cl_v2_weights (must be SHF_ALLOC, NOT SHF_WRITE)
     - macOS Mach-O: __TEXT,__rodata_clv2 (must live in read-only __TEXT segment)
  2. Zero unexpected writable .data/.bss weight tables (<= configurable CRT threshold).
  3. Zero dynamic heap allocator symbols/calls (malloc, calloc, realloc, free, etc.)
     in undefined symbol table AND inside disassembled hot kernel functions (cl30_v2_*).
  4. Optional x86_64 SIMD disassembly stats (zmm, ymm, vfmadd, vsqrt).
  5. Strict RFC 8259 JSON output with allow_nan=False.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_EXPECTED_WEIGHTS_BYTES = 4416
ELF_SECTION_NAME = ".rodata.cl_v2_weights"
MACHO_SEGMENT_NAME = "__TEXT"
MACHO_SECTION_NAME = "__rodata_clv2"

FORBIDDEN_ALLOC_FUNCS = {
    "malloc",
    "calloc",
    "realloc",
    "free",
    "aligned_alloc",
    "posix_memalign",
    "valloc",
    "mmap",
    "sbrk",
    "_Znwm",
    "_Znam",
}

ELF_WRITABLE_SECTIONS = {".data", ".data.rel.ro", ".bss", ".tdata", ".tbss"}
MACHO_WRITABLE_SECTIONS = {
    ("__DATA", "__data"),
    ("__DATA", "__bss"),
    ("__DATA", "__common"),
    ("__DATA", "__thread_data"),
    ("__DATA", "__thread_bss"),
}


def _run_cmd(cmd: List[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def detect_binary_format(path: Path) -> str:
    data = path.read_bytes()[:8]
    if data[:4] == b"\x7fELF":
        return "elf"
    magic32 = data[:4]
    if magic32 in (
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xce",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    ):
        return "macho"
    raise ValueError(f"Unsupported binary format for {path} (magic={data[:4].hex()})")


def _norm_sym(name: str) -> str:
    s = name.strip()
    if s.startswith("_") and s[1:] in FORBIDDEN_ALLOC_FUNCS:
        return s[1:]
    return s


def _audit_nm_undefined(path: Path) -> Tuple[List[str], List[str], Optional[str]]:
    if shutil.which("nm") is None:
        return [], [], "nm not found"
    rc, out, err = _run_cmd(["nm", "-u", str(path)])
    if rc != 0:
        return [], [], err.strip() or f"nm exited {rc}"
    undef: List[str] = []
    hits: List[str] = []
    for line in out.splitlines():
        toks = line.strip().split()
        if not toks:
            continue
        sym = toks[-1].split("@")[0]
        undef.append(sym)
        if _norm_sym(sym) in FORBIDDEN_ALLOC_FUNCS:
            hits.append(sym)
    return undef, sorted(set(hits)), None


def _scan_disasm_for_alloc_and_simd(
    disasm_text: str, is_macho: bool
) -> Tuple[List[str], Dict[str, int]]:
    call_hits: List[str] = []
    cur_func: Optional[str] = None
    hot_kernel_insns = 0
    hot_zmm = 0
    hot_ymm = 0
    hot_vfmadd = 0
    hot_vsqrt = 0
    rational_hot_vsqrt = 0

    elf_func_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")
    macho_func_re = re.compile(r"^([_a-zA-Z0-9$.]+):$")
    call_re = re.compile(r"\b(?:callq?|jmpq?|bl|b)\s+.*?\b([_a-zA-Z0-9$.]+)(?:@PLT|@plt)?\s*$")
    macho_stub_re = re.compile(r"symbol stub for:\s*([_a-zA-Z0-9$.]+)")
    insn_re = re.compile(r"^[0-9a-fA-F]+[\t:]")

    for line in disasm_text.splitlines():
        stripped = line.strip()
        m_func = macho_func_re.match(stripped) if is_macho else elf_func_re.match(stripped)
        if m_func:
            fname = m_func.group(1)
            cur_func = fname.lstrip("_") if is_macho else fname
            continue

        in_hot = cur_func is not None and cur_func.startswith("cl30_v2_")
        if not in_hot:
            continue

        is_optional_norm = cur_func is not None and (
            "normalized" in cur_func or cur_func == "cl30_v2_sample_scalar"
        )
        if insn_re.match(stripped):
            hot_kernel_insns += 1
        lower = line.lower()
        if "zmm" in lower:
            hot_zmm += 1
        if "ymm" in lower:
            hot_ymm += 1
        if "vfmadd" in lower or "vfmsub" in lower or "vfnmadd" in lower:
            hot_vfmadd += 1
        if "vsqrt" in lower or "vrsqrt" in lower or "fsqrt" in lower:
            hot_vsqrt += 1
            if not is_optional_norm:
                rational_hot_vsqrt += 1

        m_stub = macho_stub_re.search(line)
        if m_stub:
            target = _norm_sym(m_stub.group(1))
            if target in FORBIDDEN_ALLOC_FUNCS:
                call_hits.append(f"{cur_func}->{m_stub.group(1)}")
        elif re.search(r"\b(?:callq?|jmpq?|bl)\b", lower):
            m_call = call_re.search(stripped)
            if m_call:
                target = _norm_sym(m_call.group(1))
                if target in FORBIDDEN_ALLOC_FUNCS:
                    call_hits.append(f"{cur_func}->{m_call.group(1)}")

    return sorted(set(call_hits)), {
        "hot_kernel_insn_lines": hot_kernel_insns,
        "hot_zmm_refs": hot_zmm,
        "hot_ymm_refs": hot_ymm,
        "hot_vfmadd_insns": hot_vfmadd,
        "hot_sqrt_insns_all_cl30_v2": hot_vsqrt,
        "rational_hot_sqrt_insns": rational_hot_vsqrt,
    }


def _audit_elf(path: Path, section_name: str = ELF_SECTION_NAME) -> Dict[str, Any]:
    tools_run: Dict[str, bool] = {}
    sections: Dict[str, Dict[str, Any]] = {}
    raw_outputs: Dict[str, str] = {}

    if shutil.which("size") is not None:
        rc, out, err = _run_cmd(["size", "-A", str(path)])
        tools_run["size_-A"] = rc == 0
        raw_outputs["size_A"] = out if rc == 0 else err
        if rc == 0:
            for line in out.splitlines():
                m = re.match(r"^(\S+)\s+(\d+)\s+(\d+)", line.strip())
                if m:
                    sec, sz, addr = m.group(1), int(m.group(2)), int(m.group(3))
                    sections.setdefault(sec, {})["size_bytes"] = sz
                    sections[sec]["addr"] = addr

    if shutil.which("objdump") is not None:
        rc, out, err = _run_cmd(["objdump", "-h", str(path)])
        tools_run["objdump_-h"] = rc == 0
        raw_outputs["objdump_h"] = out if rc == 0 else err
        if rc == 0:
            lines = out.splitlines()
            for idx, line in enumerate(lines):
                m = re.match(r"^\s*\d+\s+(\S+)\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+", line)
                if m:
                    sec, sz_hex = m.group(1), m.group(2)
                    entry = sections.setdefault(sec, {})
                    entry["objdump_size_bytes"] = int(sz_hex, 16)
                    if idx + 1 < len(lines):
                        flags_line = lines[idx + 1].strip()
                        entry["objdump_flags"] = flags_line
                        entry["readonly_by_objdump"] = "READONLY" in flags_line

    if shutil.which("readelf") is not None:
        rc, out, err = _run_cmd(["readelf", "-SW", str(path)])
        tools_run["readelf_-S"] = rc == 0
        raw_outputs["readelf_S"] = out if rc == 0 else err
        if rc == 0:
            for line in out.splitlines():
                # Example: [14] .rodata.cl_v2_weights PROGBITS 0000... off size ES Flg ...
                m = re.match(
                    r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+(\S*)",
                    line,
                )
                if m:
                    sec, typ, sz_hex, flg = m.group(1), m.group(2), m.group(3), m.group(4)
                    entry = sections.setdefault(sec, {})
                    entry["type"] = typ
                    entry["readelf_size_bytes"] = int(sz_hex, 16)
                    entry["elf_flags"] = flg
                    entry["is_writable"] = "W" in flg
                    entry["is_alloc"] = "A" in flg

    weights_entry = sections.get(section_name)
    weights_bytes: Optional[int] = None
    weights_readonly: Optional[bool] = None
    if weights_entry is not None:
        weights_bytes = (
            weights_entry.get("readelf_size_bytes")
            or weights_entry.get("objdump_size_bytes")
            or weights_entry.get("size_bytes")
        )
        if "is_writable" in weights_entry:
            weights_readonly = bool(weights_entry.get("is_alloc", True) and not weights_entry["is_writable"])
        elif "readonly_by_objdump" in weights_entry:
            weights_readonly = bool(weights_entry["readonly_by_objdump"])

    writable_sections: Dict[str, int] = {}
    for sec, info in sections.items():
        if sec.startswith((".debug", ".comment", ".note", ".shstrtab", ".strtab", ".symtab")):
            continue
        is_w = info.get("is_writable")
        sz = info.get("size_bytes") or info.get("readelf_size_bytes") or info.get("objdump_size_bytes") or 0
        if sec in ELF_WRITABLE_SECTIONS or (is_w is True and not sec.startswith((".init_array", ".fini_array", ".got", ".dynamic", ".ctors", ".dtors", ".eh_frame", ".data.rel.ro"))):
            if sz > 0:
                writable_sections[sec] = int(sz)

    undef, undef_hits, nm_err = _audit_nm_undefined(path)
    disasm_hits: List[str] = []
    simd_stats: Dict[str, int] = {}
    if shutil.which("objdump") is not None:
        rc, out, _ = _run_cmd(["objdump", "-d", str(path)])
        tools_run["objdump_-d"] = rc == 0
        if rc == 0:
            disasm_hits, simd_stats = _scan_disasm_for_alloc_and_simd(out, is_macho=False)

    return {
        "binary_format": "elf",
        "tools_run": tools_run,
        "weights_section_name": section_name,
        "weights_section_found": weights_entry is not None,
        "weights_section_bytes": weights_bytes,
        "weights_section_readonly": weights_readonly,
        "writable_data_bss_sections": writable_sections,
        "writable_data_bss_total_bytes": int(sum(writable_sections.values())),
        "undefined_symbols_count": len(undef),
        "forbidden_alloc_undef_hits": undef_hits,
        "forbidden_alloc_disasm_hits": disasm_hits,
        "nm_error": nm_err,
        "simd_stats": simd_stats,
        "sections_summary": sections,
    }


def _resolve_macho_section(section: Optional[str]) -> Tuple[str, str]:
    if not section:
        return MACHO_SEGMENT_NAME, MACHO_SECTION_NAME
    if "," in section:
        seg, sec = section.split(",", 1)
        return seg.strip(), sec.strip()
    return MACHO_SEGMENT_NAME, section.strip()


def _audit_macho(path: Path, section_name: Optional[str] = None) -> Dict[str, Any]:
    tools_run: Dict[str, bool] = {}
    sections: Dict[str, Dict[str, Any]] = {}

    if shutil.which("size") is not None:
        rc, out, _ = _run_cmd(["size", "-m", str(path)])
        tools_run["size_-m"] = rc == 0
        if rc == 0:
            cur_seg: Optional[str] = None
            for line in out.splitlines():
                m_seg = re.match(r"^Segment\s+(\S+):\s+(\d+)", line.strip())
                if m_seg:
                    cur_seg = m_seg.group(1)
                    continue
                m_sec = re.match(r"^Section\s+(\S+):\s+(\d+)", line.strip())
                if m_sec and cur_seg is not None:
                    key = f"{cur_seg},{m_sec.group(1)}"
                    sections.setdefault(key, {})["size_bytes"] = int(m_sec.group(2))
                    sections[key]["segment"] = cur_seg
                    sections[key]["section"] = m_sec.group(1)

    if shutil.which("otool") is not None:
        rc, out, _ = _run_cmd(["otool", "-l", str(path)])
        tools_run["otool_-l"] = rc == 0
        if rc == 0:
            in_section = False
            sec_name: Optional[str] = None
            seg_name: Optional[str] = None
            sec_size: Optional[int] = None
            sec_align: Optional[int] = None
            seg_perms: Dict[str, str] = {}
            cur_lc_seg: Optional[str] = None

            def _flush() -> None:
                if sec_name and seg_name and sec_size is not None:
                    key = f"{seg_name},{sec_name}"
                    entry = sections.setdefault(key, {})
                    entry["otool_size_bytes"] = sec_size
                    entry["segment"] = seg_name
                    entry["section"] = sec_name
                    if sec_align is not None:
                        entry["align_pow2"] = sec_align

            for line in out.splitlines():
                s = line.strip()
                if s == "Section":
                    _flush()
                    in_section = True
                    sec_name = seg_name = None
                    sec_size = sec_align = None
                    continue
                if s.startswith("Load command "):
                    _flush()
                    in_section = False
                    cur_lc_seg = None
                    continue
                if in_section:
                    if s.startswith("sectname "):
                        sec_name = s.split(None, 1)[1]
                    elif s.startswith("segname "):
                        seg_name = s.split(None, 1)[1]
                    elif s.startswith("size "):
                        sec_size = int(s.split(None, 1)[1], 16)
                    elif s.startswith("align "):
                        m_al = re.search(r"2\^(\d+)", s)
                        if m_al:
                            sec_align = int(m_al.group(1))
                else:
                    if s.startswith("segname "):
                        cur_lc_seg = s.split(None, 1)[1]
                    elif s.startswith("maxprot ") and cur_lc_seg:
                        seg_perms[cur_lc_seg] = s.split(None, 1)[1]
            _flush()
            for info in sections.values():
                seg = info.get("segment")
                if seg in seg_perms:
                    info["seg_maxprot"] = seg_perms[seg]

    macho_seg, macho_sec = _resolve_macho_section(section_name)
    weights_key = f"{macho_seg},{macho_sec}"
    weights_entry = sections.get(weights_key)
    weights_bytes: Optional[int] = None
    weights_readonly: Optional[bool] = None
    if weights_entry is not None:
        weights_bytes = weights_entry.get("otool_size_bytes") or weights_entry.get("size_bytes")
        weights_readonly = weights_entry.get("segment") == "__TEXT"

    writable_sections: Dict[str, int] = {}
    for key, info in sections.items():
        seg = info.get("segment", "")
        sec = info.get("section", "")
        sz = info.get("otool_size_bytes") or info.get("size_bytes") or 0
        if (seg, sec) in MACHO_WRITABLE_SECTIONS and sz > 0:
            writable_sections[key] = int(sz)

    undef, undef_hits, nm_err = _audit_nm_undefined(path)
    disasm_hits: List[str] = []
    simd_stats: Dict[str, int] = {}
    if shutil.which("otool") is not None:
        rc, out, _ = _run_cmd(["otool", "-tV", str(path)])
        tools_run["otool_-tV"] = rc == 0
        if rc == 0:
            disasm_hits, simd_stats = _scan_disasm_for_alloc_and_simd(out, is_macho=True)

    return {
        "binary_format": "macho",
        "tools_run": tools_run,
        "weights_section_name": weights_key,
        "weights_section_found": weights_entry is not None,
        "weights_section_bytes": weights_bytes,
        "weights_section_readonly": weights_readonly,
        "writable_data_bss_sections": writable_sections,
        "writable_data_bss_total_bytes": int(sum(writable_sections.values())),
        "undefined_symbols_count": len(undef),
        "forbidden_alloc_undef_hits": undef_hits,
        "forbidden_alloc_disasm_hits": disasm_hits,
        "nm_error": nm_err,
        "simd_stats": simd_stats,
        "sections_summary": sections,
    }


def audit_binary(
    binary_path: Path,
    expected_weights_bytes: int = DEFAULT_EXPECTED_WEIGHTS_BYTES,
    max_writable_bytes: int = 256,
    section: Optional[str] = None,
) -> Dict[str, Any]:
    path = binary_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Binary not found: {path}")

    fmt = detect_binary_format(path)
    if fmt == "elf":
        details = _audit_elf(path, section_name=section or ELF_SECTION_NAME)
    else:
        details = _audit_macho(path, section_name=section)

    checks: Dict[str, bool] = {
        "weights_section_found": bool(details["weights_section_found"]),
        "weights_section_exact_bytes": details["weights_section_bytes"] == expected_weights_bytes,
        "weights_section_readonly": bool(details["weights_section_readonly"] is True),
        "writable_data_bss_within_budget": int(details["writable_data_bss_total_bytes"]) <= max_writable_bytes,
        "zero_forbidden_alloc_undef": len(details["forbidden_alloc_undef_hits"]) == 0,
        "zero_forbidden_alloc_disasm": len(details["forbidden_alloc_disasm_hits"]) == 0,
    }
    failures = [k for k, ok in checks.items() if not ok]

    return {
        "status": "PASS" if not failures else "FAIL",
        "binary_path": str(path),
        "file_size_bytes": int(path.stat().st_size),
        "expected_weights_bytes": int(expected_weights_bytes),
        "max_writable_bytes": int(max_writable_bytes),
        "checks": checks,
        "failures": failures,
        **details,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit compiled Cl+(3,0) v2 binary sections & symbols.")
    parser.add_argument("--binary", required=True, type=Path, help="Path to .so, .dylib, or .o binary")
    parser.add_argument(
        "--expected-weights-bytes",
        type=int,
        default=DEFAULT_EXPECTED_WEIGHTS_BYTES,
        help="Expected exact byte count of compiled weights section (default: 4416)",
    )
    parser.add_argument(
        "--max-writable-bytes",
        type=int,
        default=256,
        help="Maximum allowed writable .data/.bss bytes (default: 256; use 0 for .o)",
    )
    parser.add_argument(
        "--section",
        type=str,
        default=None,
        help=(
            "Custom read-only weights section name to audit (default: "
            f"'{ELF_SECTION_NAME}' on ELF, '{MACHO_SEGMENT_NAME},{MACHO_SECTION_NAME}' on Mach-O; "
            "e.g. '--section .rodata.weights_v2' or '--section __TEXT,__rodata_v2')."
        ),
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    result = audit_binary(
        binary_path=args.binary,
        expected_weights_bytes=args.expected_weights_bytes,
        max_writable_bytes=args.max_writable_bytes,
        section=args.section,
    )
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
