#!/usr/bin/env python3
"""Verify LaTeX cross-references, citations, tables, numbers, math hygiene, and Lean mentions.

Standard-library-only audit tool for Round 1 paper verification.
Invoke with `python3 -B` to avoid creating `__pycache__` directories.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SKIP_VERBATIM_ENVS = {"verbatim", "verbatim*", "lstlisting", "minted", "comment"}
MATH_ENVS = {
    "equation",
    "equation*",
    "align",
    "align*",
    "alignat",
    "alignat*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "flalign",
    "flalign*",
    "eqnarray",
    "eqnarray*",
    "displaymath",
    "math",
}
STARRED_NO_LABEL_MATH = {
    "equation*",
    "align*",
    "alignat*",
    "gather*",
    "multline*",
    "flalign*",
    "eqnarray*",
    "displaymath",
}
TABLE_ENVS = {"tabular", "tabular*", "tabularx", "tabulary", "longtable"}
REF_COMMANDS = {
    "ref",
    "eqref",
    "autoref",
    "cref",
    "Cref",
    "pageref",
    "nameref",
    "vref",
    "Vref",
    "cpageref",
    "Cpageref",
    "namecref",
    "nameCref",
    "labelcref",
}
REF_RANGE_COMMANDS = {"crefrange", "Crefrange", "cpagerefrange", "Cpagerefrange", "vrefrange"}
CITE_COMMANDS = {
    "cite",
    "citep",
    "citet",
    "citealp",
    "citealt",
    "citeauthor",
    "citeyear",
    "citeyearpar",
    "citetext",
    "citenum",
    "citeonline",
    "parencite",
    "textcite",
    "autocite",
    "footcite",
    "fullcite",
    "smartcite",
    "supercite",
    "nocite",
    "citeA",
    "shortcite",
    "shortciteA",
    "shortciteN",
    "citeN",
    "citeNP",
}
LEAN_DECL_KEYWORDS = {
    "theorem",
    "lemma",
    "def",
    "abbrev",
    "structure",
    "inductive",
    "class",
    "instance",
    "axiom",
    "constant",
    "opaque",
}
PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z\\])(?:TODO|TBD|FIXME|XXX|PLACEHOLDER|LOREM\s+IPSUM|CITE\s+NEEDED|REF\s+NEEDED)(?![A-Za-z])"
    r"|\?\?"
    r"|\[\?\]",
    re.IGNORECASE,
)
CASE_SENSITIVE_PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z\\])(?:TODO|TBD|FIXME|XXX|HACK|PLACEHOLDER)(?![A-Za-z])"
    r"|(?<![A-Za-z\\])(?:NaN|-inf|\+inf)(?![A-Za-z])"
)
# Bare "inf" only in numeric contexts (never matching LaTeX \inf operator or words like info/infinite)
BARE_INF_NUMERIC_RE = re.compile(
    r"(?:(?:=|<|>|\\le|\\ge|\\approx|\\pm|&)\s*(?:[-+]\s*)?(?<!\\)inf(?![A-Za-z]))"
    r"|(?:\(\s*[-+]?inf\s*,)"
    r"|(?:,\s*[-+]?inf\s*\))"
)
DDOF_RE = re.compile(
    r"\b(?:ddof\s*=\s*[01]|sample\s+std(?:ev|\.?|andard\s+deviation)?|"
    r"population\s+std(?:ev|\.?|andard\s+deviation)?|Bessel'?s?\s+correction|"
    r"\bSEM\b|\bIQR\b|standard\s+error\s+of\s+the\s+mean|standard\s+deviation)\b",
    re.IGNORECASE,
)
UNIT_SUFFIX_RE_STR = (
    r"(?:GFLOPs|TFLOPs|MFLOPs|FLOPs|GHz|MHz|kHz|Hz|GiB|MiB|KiB|GB|MB|KB|TB|"
    r"bytes|byte|params|parameters|bits|nats|bpp|msec|usec|nsec|sec|ms|us|\\mu\s*s|ns|dB|"
    r"M\b|K\b|G\b|T\b|B\b|s\b|W\b)"
)
STOPWORDS_LEAN = {
    "theorem",
    "lemma",
    "def",
    "definition",
    "proposition",
    "corollary",
    "remark",
    "example",
    "proof",
    "axiom",
    "sorry",
    "admit",
    "lean",
    "lean4",
    "mathlib",
    "nanoda",
    "lean4checker",
    "true",
    "false",
    "none",
    "some",
    "null",
    "main",
    "paper",
    "table",
    "figure",
    "section",
    "appendix",
    "equation",
    "python",
    "gcc",
    "clang",
    "nvcc",
    "cuda",
    "pytorch",
    "numpy",
    "scipy",
    "json",
    "csv",
    "pdf",
    "tex",
    "bib",
    "sha256",
    "utf8",
    "ascii",
    "http",
    "https",
    "arxiv",
    "doi",
    "github",
    "stdout",
    "stderr",
}
LEAN_CONTEXT_RE = re.compile(
    r"\b(?:lean(?:\s*4)?|theorem|lemma|axiom|sorry|admit|kernel|triple[- ]kernel|"
    r"formaliz\w*|proof|nanoda|lean4checker|mathlib|\.lean|def\b|abbrev\b|verified\s+in)\b",
    re.IGNORECASE,
)
CODE_LIKE_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.'-]{2,}$")


@dataclasses.dataclass
class DocLine:
    file: str
    line_no: int
    raw: str
    text: str  # comment-stripped (and verbatim-masked when appropriate)


def strip_tex_comment(line: str) -> str:
    """Strip unescaped % comments while preserving escaped \\% and handling \\\\ before %."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\":
            if i + 1 < n:
                out.append(line[i : i + 2])
                i += 2
                continue
            out.append(ch)
            i += 1
        elif ch == "%":
            break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def mask_verb_commands(text: str) -> str:
    """Replace \\verb<delim>...<delim> spans with spaces of equal length."""
    result: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("\\verb", i) and (i + 5 < n):
            nxt = text[i + 5]
            if nxt == "*" and i + 6 < n:
                delim = text[i + 6]
                start = i + 7
            elif not nxt.isalpha():
                delim = nxt
                start = i + 6
            else:
                result.append(text[i])
                i += 1
                continue
            end = text.find(delim, start)
            if end != -1:
                result.append(" " * (end + 1 - i))
                i = end + 1
                continue
        result.append(text[i])
        i += 1
    return "".join(result)


def read_balanced_group(text: str, pos: int, open_ch: str = "{", close_ch: str = "}") -> tuple[str | None, int]:
    """Read a balanced {...} or [...] group starting at pos. Returns (content, next_pos)."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n or text[pos] != open_ch:
        return None, pos
    depth = 0
    i = pos
    start = pos + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return None, pos


def skip_optional_star_and_brackets(text: str, pos: int) -> tuple[list[str], int]:
    """Skip optional * and any number of [...] arguments after a LaTeX macro."""
    n = len(text)
    opts: list[str] = []
    while pos < n and text[pos].isspace():
        pos += 1
    if pos < n and text[pos] == "*":
        pos += 1
    while True:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos < n and text[pos] == "[":
            content, nxt = read_balanced_group(text, pos, "[", "]")
            if content is None:
                break
            opts.append(content)
            pos = nxt
        else:
            break
    return opts, pos


def iter_macro_calls(text: str, names: set[str]) -> list[tuple[str, list[str], str, int, int]]:
    """Find LaTeX macro calls matching `names` with optional * and [...] args and one {...} arg."""
    calls: list[tuple[str, list[str], str, int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find("\\", i)
        if idx == -1:
            break
        if idx > 0 and text[idx - 1] == "\\":
            i = idx + 1
            continue
        j = idx + 1
        while j < n and text[j].isalpha():
            j += 1
        macro = text[idx + 1 : j]
        if macro in names:
            opts, p = skip_optional_star_and_brackets(text, j)
            arg, end = read_balanced_group(text, p, "{", "}")
            if arg is not None:
                calls.append((macro, opts, arg, idx, end))
                i = end
                continue
        i = j if j > idx + 1 else idx + 1
    return calls


def iter_two_arg_macro_calls(text: str, names: set[str]) -> list[tuple[str, str, str, int]]:
    """Find LaTeX macro calls taking two {...} arguments (e.g., \\crefrange{a}{b})."""
    calls: list[tuple[str, str, str, int]] = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find("\\", i)
        if idx == -1:
            break
        j = idx + 1
        while j < n and text[j].isalpha():
            j += 1
        macro = text[idx + 1 : j]
        if macro in names:
            _, p = skip_optional_star_and_brackets(text, j)
            arg1, p1 = read_balanced_group(text, p, "{", "}")
            if arg1 is not None:
                arg2, p2 = read_balanced_group(text, p1, "{", "}")
                if arg2 is not None:
                    calls.append((macro, arg1, arg2, idx))
                    i = p2
                    continue
        i = j if j > idx + 1 else idx + 1
    return calls


def resolve_tex_path(target: str, current_dir: Path, paper_dir: Path) -> Path | None:
    cleaned = target.strip()
    if not cleaned:
        return None
    candidates: list[Path] = []
    for base in (current_dir, paper_dir):
        p = base / cleaned
        candidates.append(p)
        if p.suffix != ".tex":
            candidates.append(Path(str(p) + ".tex"))
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def load_tex_tree(
    main_tex: Path,
    paper_dir: Path,
) -> tuple[list[DocLine], list[str], list[dict[str, Any]]]:
    """Recursively load main.tex and any \\input/\\include/\\subfile files."""
    lines: list[DocLine] = []
    visited: set[Path] = set()
    included_files: list[str] = []
    missing_inputs: list[dict[str, Any]] = []

    def rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(paper_dir.resolve()))
        except ValueError:
            return str(p)

    input_re = re.compile(r"\\(input|include|subfile)\s*\{([^}]+)\}")

    def visit(path: Path) -> None:
        rp = path.resolve()
        if rp in visited:
            missing_inputs.append(
                {
                    "kind": "circular_input",
                    "target": rel(rp),
                    "file": rel(rp),
                    "line": 0,
                }
            )
            return
        visited.add(rp)
        included_files.append(rel(rp))
        raw_text = rp.read_text(encoding="utf-8", errors="replace")
        in_verbatim_env: str | None = None
        for idx, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = strip_tex_comment(raw_line)
            if in_verbatim_env is not None:
                end_pat = f"\\end{{{in_verbatim_env}}}"
                if end_pat in stripped:
                    in_verbatim_env = None
                lines.append(DocLine(file=rel(rp), line_no=idx, raw=raw_line, text=""))
                continue
            begin_match = re.search(r"\\begin\{([^}]+)\}", stripped)
            if begin_match and begin_match.group(1).strip() in SKIP_VERBATIM_ENVS:
                env_name = begin_match.group(1).strip()
                end_pat = f"\\end{{{env_name}}}"
                lines.append(DocLine(file=rel(rp), line_no=idx, raw=raw_line, text=""))
                if end_pat not in stripped[begin_match.end() :]:
                    in_verbatim_env = env_name
                continue
            masked = mask_verb_commands(stripped)
            # Check for \input / \include / \subfile
            matches = list(input_re.finditer(masked))
            if matches:
                last = 0
                for m in matches:
                    before = masked[last : m.start()]
                    if before.strip():
                        lines.append(DocLine(file=rel(rp), line_no=idx, raw=raw_line, text=before))
                    cmd, target = m.group(1), m.group(2).strip()
                    if "#" in target:
                        last = m.end()
                        continue
                    resolved = resolve_tex_path(target, rp.parent, paper_dir)
                    if resolved is None:
                        missing_inputs.append(
                            {
                                "kind": "missing_input",
                                "command": f"\\{cmd}",
                                "target": target,
                                "file": rel(rp),
                                "line": idx,
                            }
                        )
                    else:
                        visit(resolved)
                    last = m.end()
                after = masked[last:]
                if after.strip():
                    lines.append(DocLine(file=rel(rp), line_no=idx, raw=raw_line, text=after))
            else:
                lines.append(DocLine(file=rel(rp), line_no=idx, raw=raw_line, text=masked))

    visit(main_tex)
    return lines, included_files, missing_inputs


def extract_bib_keys_from_file(bib_path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract citation keys (preserving duplicates) from a .bib file."""
    text = bib_path.read_text(encoding="utf-8", errors="replace")
    keys: list[str] = []
    dups: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    i = 0
    n = len(text)
    line_no = 1
    non_entry = {"comment", "string", "preamble"}
    while i < n:
        ch = text[i]
        if ch == "\n":
            line_no += 1
            i += 1
            continue
        if ch == "%":
            nl = text.find("\n", i)
            if nl == -1:
                break
            i = nl
            continue
        if ch == "@":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_-"):
                j += 1
            entry_type = text[i + 1 : j].lower()
            k = j
            while k < n and text[k].isspace():
                if text[k] == "\n":
                    line_no += 1
                k += 1
            if entry_type and k < n and text[k] in "{(":
                close_delim = "}" if text[k] == "{" else ")"
                open_delim = text[k]
                entry_line = line_no
                if entry_type not in non_entry:
                    p = k + 1
                    while p < n and text[p].isspace():
                        if text[p] == "\n":
                            line_no += 1
                        p += 1
                    key_start = p
                    while p < n and text[p] not in ",\r\n}) \t":
                        p += 1
                    key = text[key_start:p].strip()
                    if key:
                        keys.append(key)
                        if key in seen:
                            dups.append(
                                {
                                    "key": key,
                                    "first_line": seen[key],
                                    "duplicate_line": entry_line,
                                    "file": str(bib_path),
                                }
                            )
                        else:
                            seen[key] = entry_line
                # Skip to matching close delimiter
                depth = 1
                p = k + 1
                while p < n and depth > 0:
                    c = text[p]
                    if c == "\n":
                        line_no += 1
                    if c == "\\":
                        p += 2
                        continue
                    if c == open_delim:
                        depth += 1
                    elif c == close_delim:
                        depth -= 1
                    p += 1
                i = p
                continue
        i += 1
    return keys, dups


def discover_bib_files(lines: list[DocLine], paper_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    bib_re = re.compile(r"\\(?:bibliography|addbibresource)(?:\[[^\]]*\])?\s*\{([^}]+)\}")
    for dl in lines:
        for m in bib_re.finditer(dl.text):
            raw_list = m.group(1)
            for part in raw_list.split(","):
                name = part.strip()
                if not name or "#" in name:
                    continue
                candidates = [paper_dir / name]
                if not name.endswith(".bib"):
                    candidates.append(paper_dir / f"{name}.bib")
                for c in candidates:
                    if c.is_file() and c.resolve() not in seen:
                        seen.add(c.resolve())
                        found.append(c.resolve())
                        break
    if not found:
        default_bib = paper_dir / "references.bib"
        if default_bib.is_file():
            found.append(default_bib.resolve())
    return found


def is_macro_definition_line(text: str) -> bool:
    return bool(
        re.search(
            r"\\(?:re)?newcommand\*?\s*\{|\\providecommand\*?\s*\{|\\def\\|\\DeclareRobustCommand",
            text,
        )
    )


def check_refs_and_labels(lines: list[DocLine]) -> dict[str, Any]:
    labels: list[dict[str, Any]] = []
    label_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    refs: list[dict[str, Any]] = []
    ref_counts: Counter[str] = Counter()

    for dl in lines:
        if is_macro_definition_line(dl.text) and "#1" in dl.text:
            continue
        for macro, opts, arg, _, _ in iter_macro_calls(dl.text, {"label"}):
            key = arg.strip()
            if not key or "#" in key:
                continue
            rec = {"key": key, "file": dl.file, "line": dl.line_no, "opts": opts}
            labels.append(rec)
            label_map[key].append(rec)
        for macro, opts, arg, _, _ in iter_macro_calls(dl.text, REF_COMMANDS):
            for part in arg.split(","):
                key = part.strip()
                if not key or "#" in key:
                    continue
                refs.append({"key": key, "macro": f"\\{macro}", "file": dl.file, "line": dl.line_no})
                ref_counts[key] += 1
        for macro, arg1, arg2, _ in iter_two_arg_macro_calls(dl.text, REF_RANGE_COMMANDS):
            for key in (arg1.strip(), arg2.strip()):
                if not key or "#" in key:
                    continue
                refs.append({"key": key, "macro": f"\\{macro}", "file": dl.file, "line": dl.line_no})
                ref_counts[key] += 1

    duplicate_labels = [
        {"key": k, "occurrences": v} for k, v in sorted(label_map.items()) if len(v) > 1
    ]
    undefined_refs = [r for r in refs if r["key"] not in label_map]
    unreferenced_labels = [
        v[0] for k, v in sorted(label_map.items()) if ref_counts[k] == 0
    ]
    return {
        "total_labels": len(labels),
        "unique_labels": len(label_map),
        "total_refs": len(refs),
        "undefined_refs": undefined_refs,
        "duplicate_labels": duplicate_labels,
        "unreferenced_labels": unreferenced_labels,
        "bijection_ok": not (undefined_refs or duplicate_labels or unreferenced_labels),
    }


def check_citations_and_bib(lines: list[DocLine], paper_dir: Path) -> dict[str, Any]:
    bib_files = discover_bib_files(lines, paper_dir)
    bib_keys_all: list[str] = []
    duplicate_bib_keys: list[dict[str, Any]] = []
    for bf in bib_files:
        keys, dups = extract_bib_keys_from_file(bf)
        bib_keys_all.extend(keys)
        duplicate_bib_keys.extend(dups)
    bib_key_set = set(bib_keys_all)

    citations: list[dict[str, Any]] = []
    cited_counts: Counter[str] = Counter()
    nocite_star_used = False

    for dl in lines:
        if is_macro_definition_line(dl.text) and "#1" in dl.text:
            continue
        for macro, opts, arg, _, _ in iter_macro_calls(dl.text, CITE_COMMANDS):
            if macro == "nocite" and arg.strip() == "*":
                nocite_star_used = True
                continue
            for part in arg.split(","):
                key = part.strip()
                if not key or "#" in key:
                    continue
                citations.append(
                    {"key": key, "macro": f"\\{macro}", "file": dl.file, "line": dl.line_no}
                )
                cited_counts[key] += 1

    undefined_citations = [c for c in citations if c["key"] not in bib_key_set]
    uncited_bib_entries = (
        []
        if nocite_star_used
        else sorted(k for k in bib_key_set if cited_counts[k] == 0)
    )
    return {
        "bib_files": [str(p) for p in bib_files],
        "total_bib_entries": len(bib_keys_all),
        "unique_bib_keys": len(bib_key_set),
        "total_citation_uses": len(citations),
        "unique_cited_keys": len(cited_counts),
        "nocite_star_used": nocite_star_used,
        "undefined_citations": undefined_citations,
        "duplicate_bib_keys": duplicate_bib_keys,
        "uncited_bib_entries": uncited_bib_entries,
        "bijection_ok": not (undefined_citations or duplicate_bib_keys or uncited_bib_entries or nocite_star_used),
    }


def split_unescaped(text: str, sep: str) -> list[str]:
    """Split text on `sep` only when brace depth is 0 and not preceded by backslash."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(text)
    slen = len(sep)
    while i < n:
        ch = text[i]
        if ch == "\\":
            if sep == "\\\\" and depth == 0 and text.startswith("\\\\", i):
                parts.append("".join(buf))
                buf = []
                i += 2
                continue
            if i + 1 < n:
                buf.append(text[i : i + 2])
                i += 2
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        if depth == 0 and sep != "\\\\" and text.startswith(sep, i):
            parts.append("".join(buf))
            buf = []
            i += slen
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def safe_float(s: str) -> float | None:
    cleaned = s.replace(",", "").replace("−", "-").replace("\u2212", "-").strip()
    try:
        v = float(cleaned)
        if math.isfinite(v):
            return v
        return None
    except ValueError:
        return None


def decimal_places(s: str) -> int:
    cleaned = s.replace(",", "").strip()
    m = re.search(r"\.(\d+)", cleaned)
    return len(m.group(1)) if m else 0


def extract_numbers_from_text(
    text: str,
    file: str,
    line_no: int,
    in_table: bool = False,
) -> list[dict[str, Any]]:
    """Extract numerical tokens with category, normalized value, and context."""
    tokens: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= x or a >= y) for x, y in occupied)

    def add_tok(
        span: tuple[int, int],
        category: str,
        raw: str,
        value: float | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        a, b = span
        occupied.append((a, b))
        ctx_a = max(0, a - 40)
        ctx_b = min(len(text), b + 40)
        rec: dict[str, Any] = {
            "file": file,
            "line": line_no,
            "in_table": in_table,
            "category": category,
            "raw": raw.strip(),
            "value": value,
            "decimal_places": decimal_places(raw),
            "context": text[ctx_a:ctx_b].strip(),
        }
        if extra:
            rec.update(extra)
        tokens.append(rec)

    # 1. p-values (e.g., p = 1.2 \times 10^{-4}, p < 0.001, p < 10^{-5}, p = 3.2e-5)
    p_re = re.compile(
        r"(?<![A-Za-z])\$?p\$?\s*(?:\\text\{-value\})?\s*(=|<|>|\\le|\\leq|\\ge|\\geq|\\approx)\s*\$?\s*"
        r"(10\^\{?[+-]?\d+\}?|[+-]?\d+(?:\.\d+)?(?:\s*(?:\\times|\\cdot)\s*10\^\{?[+-]?\d+\}?|[eE][+-]?\d+)?)",
        re.IGNORECASE,
    )
    for m in p_re.finditer(text):
        val_str = m.group(2)
        val = parse_sci_or_float(val_str)
        add_tok(m.span(), "p_value", m.group(0), val, {"relation": m.group(1), "number_raw": val_str})

    # 2. Plus-minus / error bars (e.g., 1.23 \pm 0.04 or 1.23 ± 0.04)
    pm_re = re.compile(
        r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:\\pm|±)\s*"
        r"(\d+(?:\.\d+)?(?:\s*(?:\\times|\\cdot)\s*10\^\{?[+-]?\d+\}?|[eE][+-]?\d+)?)"
    )
    for m in pm_re.finditer(text):
        if overlaps(*m.span()):
            continue
        v1 = safe_float(m.group(1))
        v2 = parse_sci_or_float(m.group(2))
        add_tok(
            m.span(),
            "plus_minus",
            m.group(0),
            v1,
            {"uncertainty": v2, "mean_raw": m.group(1), "err_raw": m.group(2)},
        )

    # 3. Confidence intervals like [0.91, 0.96] near CI/confidence/%
    ci_re = re.compile(
        r"(?:CI|confidence\s+interval|95\s*\\%|99\s*\\%|90\s*\\%)[^.\n;]{0,30}?"
        r"[\[\(]\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*[\]\)]",
        re.IGNORECASE,
    )
    for m in ci_re.finditer(text):
        if overlaps(*m.span()):
            continue
        lo = safe_float(m.group(1))
        hi = safe_float(m.group(2))
        add_tok(m.span(), "ci", m.group(0), lo, {"ci_low": lo, "ci_high": hi})

    # 4. Scientific notation: 1.23 \times 10^{-4} or 1.23e-4 or 10^{-5}
    sci_re = re.compile(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:\\times|\\cdot)\s*10\^\{?([+-]?\d+)\}?"
        r"|(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)(?![A-Za-z0-9_])"
        r"|(?<![\d\\])10\^\{([+-]?\d+)\}"
    )
    for m in sci_re.finditer(text):
        if overlaps(*m.span()):
            continue
        val = parse_sci_or_float(m.group(0))
        add_tok(m.span(), "sci_notation", m.group(0), val)

    # 5. Percentages: 94.2\% or 94.2%
    pct_re = re.compile(r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\\%")
    for m in pct_re.finditer(text):
        if overlaps(*m.span()):
            continue
        add_tok(m.span(), "percentage", m.group(0), safe_float(m.group(1)), {"unit": "%"})

    # 6. Speedups: 12.4\times, 12.4$\times$, 12.4x, or 12.4-fold
    spd_re = re.compile(
        r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(?:\\times\b|\$\s*\\times\b\s*\$|x(?![A-Za-z0-9_])|-fold\b)"
    )
    for m in spd_re.finditer(text):
        if overlaps(*m.span()):
            continue
        add_tok(m.span(), "speedup", m.group(0), safe_float(m.group(1)), {"unit": "x"})

    # 7. Quantities with latency/size/count units
    unit_re = re.compile(
        rf"(?<![A-Za-z0-9_\\])([+-]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*(?:~|\\,| )?\s*({UNIT_SUFFIX_RE_STR})"
    )
    for m in unit_re.finditer(text):
        if overlaps(*m.span()):
            continue
        unit = m.group(2).strip()
        add_tok(m.span(), "quantity_with_unit", m.group(0), safe_float(m.group(1)), {"unit": unit})

    # 8. Lean counts
    lean_cnt_re = re.compile(
        r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+)\s+(?:verified\s+|formal\s+|Lean(?:\s*4)?\s+)?"
        r"(theorems?|lemmas?|defs?|definitions?|axioms?|sorr(?:y|ies)|admits?|lines?\s+of\s+Lean|declarations?|proofs?|tactics?)\b",
        re.IGNORECASE,
    )
    for m in lean_cnt_re.finditer(text):
        if overlaps(*m.span()):
            continue
        add_tok(m.span(), "lean_count", m.group(0), safe_float(m.group(1)), {"unit": m.group(2)})

    # 9. Standalone floats
    flt_re = re.compile(r"(?<![A-Za-z0-9_\\])([+-]?\d+\.\d+)(?![A-Za-z0-9_])")
    for m in flt_re.finditer(text):
        if overlaps(*m.span()):
            continue
        add_tok(m.span(), "float", m.group(1), safe_float(m.group(1)))

    # 10. Comma-formatted integers (e.g., 1,000,000)
    int_re = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+)(?![A-Za-z0-9_])")
    for m in int_re.finditer(text):
        if overlaps(*m.span()):
            continue
        add_tok(m.span(), "integer_formatted", m.group(1), safe_float(m.group(1)))

    return tokens


def parse_sci_or_float(s: str) -> float | None:
    s_clean = s.strip().replace(",", "").replace("−", "-")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*(?:\\times|\\cdot)\s*10\^\{?([+-]?\d+)\}?$", s_clean)
    if m:
        try:
            mant = float(m.group(1))
            exp = int(m.group(2))
            if abs(exp) > 300:
                return None
            v = mant * (10.0 ** exp)
            return v if math.isfinite(v) else None
        except (ValueError, OverflowError):
            return None
    m2 = re.match(r"^10\^\{?([+-]?\d+)\}?$", s_clean)
    if m2:
        try:
            exp = int(m2.group(1))
            if abs(exp) > 300:
                return None
            v = 10.0 ** exp
            return v if math.isfinite(v) else None
        except (ValueError, OverflowError):
            return None
    return safe_float(s_clean)


def extract_tables(lines: list[DocLine]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract LaTeX tabular environments with parsed rows/cells and sig-fig hints."""
    tables: list[dict[str, Any]] = []
    sig_fig_hints: list[dict[str, Any]] = []

    current_table_meta: dict[str, Any] | None = None
    in_tabular: dict[str, Any] | None = None
    tabular_depth = 0
    buf: list[DocLine] = []

    begin_env_re = re.compile(r"\\begin\{([^}]+)\}")
    end_env_re = re.compile(r"\\end\{([^}]+)\}")

    for dl in lines:
        begins = [m.group(1).strip() for m in begin_env_re.finditer(dl.text)]
        ends = [m.group(1).strip() for m in end_env_re.finditer(dl.text)]

        if "table" in begins or "table*" in begins:
            current_table_meta = {"caption": None, "label": None, "start_line": dl.line_no, "file": dl.file}

        if current_table_meta is not None:
            for _, _, arg, _, _ in iter_macro_calls(dl.text, {"caption"}):
                current_table_meta["caption"] = arg.strip()
            for _, _, arg, _, _ in iter_macro_calls(dl.text, {"label"}):
                if current_table_meta["label"] is None:
                    current_table_meta["label"] = arg.strip()

        for env in begins:
            if env in TABLE_ENVS:
                if in_tabular is None:
                    in_tabular = {
                        "env": env,
                        "file": dl.file,
                        "start_line": dl.line_no,
                        "end_line": dl.line_no,
                        "caption": current_table_meta["caption"] if current_table_meta else None,
                        "label": current_table_meta["label"] if current_table_meta else None,
                    }
                    buf = []
                    tabular_depth = 1
                else:
                    tabular_depth += 1

        if in_tabular is not None:
            buf.append(dl)

        for env in ends:
            if env in TABLE_ENVS and in_tabular is not None:
                tabular_depth -= 1
                if tabular_depth == 0:
                    in_tabular["end_line"] = dl.line_no
                    if current_table_meta:
                        if in_tabular["caption"] is None:
                            in_tabular["caption"] = current_table_meta["caption"]
                        if in_tabular["label"] is None:
                            in_tabular["label"] = current_table_meta["label"]
                    raw_body = "\n".join(x.text for x in buf)
                    # Strip \begin{tabular...}{spec} and \end{tabular...}
                    body = re.sub(
                        r"\\begin\{(?:tabular\*?|tabularx|tabulary|longtable)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?(?:\{[^}]*\})?",
                        "",
                        raw_body,
                        count=1,
                    )
                    body = re.sub(
                        r"\\end\{(?:tabular\*?|tabularx|tabulary|longtable)\}\s*$",
                        "",
                        body,
                    )
                    raw_rows = split_unescaped(body, "\\\\")
                    parsed_rows: list[list[str]] = []
                    row_numbers: list[list[list[dict[str, Any]]]] = []
                    col_decimals: dict[int, set[int]] = defaultdict(set)
                    for rr in raw_rows:
                        cleaned_row = re.sub(
                            r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|addlinespace(?:\[[^\]]*\])?)\b",
                            "",
                            rr,
                        ).strip()
                        if not cleaned_row:
                            continue
                        # Strip trailing optional [2pt] row spacing
                        cleaned_row = re.sub(r"^\s*\[[^\]]*\]", "", cleaned_row).strip()
                        if not cleaned_row:
                            continue
                        cells = [c.strip() for c in split_unescaped(cleaned_row, "&")]
                        parsed_rows.append(cells)
                        cell_toks_row: list[list[dict[str, Any]]] = []
                        for ci, cell in enumerate(cells):
                            ctoks = extract_numbers_from_text(
                                cell, in_tabular["file"], in_tabular["start_line"], in_table=True
                            )
                            cell_toks_row.append(ctoks)
                            for tok in ctoks:
                                if tok["category"] in {"float", "percentage", "plus_minus"} and tok["decimal_places"] > 0:
                                    col_decimals[ci].add(tok["decimal_places"])
                        row_numbers.append(cell_toks_row)

                    for ci, decs in sorted(col_decimals.items()):
                        if len(decs) > 1:
                            sig_fig_hints.append(
                                {
                                    "file": in_tabular["file"],
                                    "start_line": in_tabular["start_line"],
                                    "label": in_tabular["label"],
                                    "column_index": ci,
                                    "decimal_places_seen": sorted(decs),
                                    "message": f"Inconsistent decimal precision in column {ci}: {sorted(decs)}",
                                }
                            )

                    in_tabular["row_count"] = len(parsed_rows)
                    in_tabular["rows"] = parsed_rows
                    in_tabular["cell_numbers"] = row_numbers
                    tables.append(in_tabular)
                    in_tabular = None
                    buf = []

        if "table" in ends or "table*" in ends:
            # Attach caption/label appearing after tabular inside table float
            if current_table_meta and tables and tables[-1]["file"] == current_table_meta["file"]:
                if tables[-1]["start_line"] >= current_table_meta["start_line"]:
                    if tables[-1]["caption"] is None:
                        tables[-1]["caption"] = current_table_meta["caption"]
                    if tables[-1]["label"] is None:
                        tables[-1]["label"] = current_table_meta["label"]
            current_table_meta = None

    return tables, sig_fig_hints


def check_brace_balance(text: str) -> int:
    """Return final brace balance (0 means balanced). Ignores escaped braces \\{ \\}."""
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return depth
        i += 1
    return depth


def count_left_right(text: str) -> tuple[int, int]:
    lefts = len(re.findall(r"\\left(?![A-Za-z])", text))
    rights = len(re.findall(r"\\right(?![A-Za-z])", text))
    return lefts, rights


def extract_math_and_hygiene(lines: list[DocLine]) -> dict[str, Any]:
    """Check environments, braces, math delimiters, placeholders, and ddof hints."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    math_blocks: list[dict[str, Any]] = []
    placeholders: list[dict[str, Any]] = []
    ddof_mentions: list[dict[str, Any]] = []

    env_stack: list[tuple[str, str, int]] = []
    env_token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")

    # Track global brace balance across document
    global_brace_depth = 0
    first_negative_brace: tuple[str, int] | None = None

    # Track display math environments and \[...\] / \(...\) / $$...$$
    active_math_env: dict[str, Any] | None = None
    in_bracket_math: dict[str, Any] | None = None
    in_double_dollar: dict[str, Any] | None = None

    for dl in lines:
        t = dl.text

        # Placeholders
        if PLACEHOLDER_RE.search(t) or CASE_SENSITIVE_PLACEHOLDER_RE.search(t) or BARE_INF_NUMERIC_RE.search(t):
            hits = [m.group(0) for m in PLACEHOLDER_RE.finditer(t)]
            hits += [m.group(0) for m in CASE_SENSITIVE_PLACEHOLDER_RE.finditer(t) if m.group(0) not in hits]
            hits += [m.group(0) for m in BARE_INF_NUMERIC_RE.finditer(t)]
            if hits:
                placeholders.append(
                    {"file": dl.file, "line": dl.line_no, "tokens": hits, "context": t.strip()[:160]}
                )

        # ddof / dispersion terminology hints
        for m in DDOF_RE.finditer(t):
            ddof_mentions.append(
                {"file": dl.file, "line": dl.line_no, "term": m.group(0), "context": t.strip()[:140]}
            )

        # Environment stack
        for m in env_token_re.finditer(t):
            kind, env = m.group(1), m.group(2).strip()
            if env in SKIP_VERBATIM_ENVS:
                continue
            if kind == "begin":
                env_stack.append((env, dl.file, dl.line_no))
                if env in MATH_ENVS and active_math_env is None:
                    active_math_env = {
                        "kind": env,
                        "file": dl.file,
                        "start_line": dl.line_no,
                        "content_parts": [],
                    }
            else:
                if not env_stack:
                    errors.append(
                        {
                            "kind": "unmatched_end_env",
                            "env": env,
                            "file": dl.file,
                            "line": dl.line_no,
                            "message": f"\\end{{{env}}} without matching \\begin{{{env}}}",
                        }
                    )
                elif env_stack[-1][0] != env:
                    top_env, top_f, top_l = env_stack[-1]
                    errors.append(
                        {
                            "kind": "mismatched_env",
                            "expected": top_env,
                            "got": env,
                            "open_file": top_f,
                            "open_line": top_l,
                            "file": dl.file,
                            "line": dl.line_no,
                            "message": f"Expected \\end{{{top_env}}} (opened {top_f}:{top_l}), got \\end{{{env}}}",
                        }
                    )
                    # Attempt stack recovery
                    idx_match = None
                    for k in range(len(env_stack) - 1, -1, -1):
                        if env_stack[k][0] == env:
                            idx_match = k
                            break
                    if idx_match is not None:
                        env_stack = env_stack[:idx_match]
                else:
                    env_stack.pop()

                if active_math_env is not None and env == active_math_env["kind"]:
                    active_math_env["content_parts"].append(t)
                    body = "\n".join(active_math_env["content_parts"])
                    if env in STARRED_NO_LABEL_MATH and "\\label{" in body:
                        warnings.append(
                            {
                                "kind": "label_in_starred_math",
                                "env": env,
                                "file": active_math_env["file"],
                                "line": active_math_env["start_line"],
                                "message": f"\\label inside unnumbered {env} environment",
                            }
                        )
                    bal = check_brace_balance(body)
                    if bal != 0:
                        errors.append(
                            {
                                "kind": "unmatched_braces_in_math",
                                "env": env,
                                "file": active_math_env["file"],
                                "line": active_math_env["start_line"],
                                "balance": bal,
                                "message": f"Unmatched braces (balance={bal}) inside {env}",
                            }
                        )
                    lc, rc = count_left_right(body)
                    if lc != rc:
                        errors.append(
                            {
                                "kind": "unmatched_left_right",
                                "env": env,
                                "file": active_math_env["file"],
                                "line": active_math_env["start_line"],
                                "left_count": lc,
                                "right_count": rc,
                                "message": f"Unmatched \\left ({lc}) vs \\right ({rc}) in {env}",
                            }
                        )
                    math_blocks.append(
                        {
                            "kind": env,
                            "file": active_math_env["file"],
                            "start_line": active_math_env["start_line"],
                            "end_line": dl.line_no,
                            "preview": re.sub(r"\s+", " ", body)[:140],
                        }
                    )
                    active_math_env = None

        if active_math_env is not None:
            active_math_env["content_parts"].append(t)

        # Global brace tracking
        i = 0
        n = len(t)
        while i < n:
            ch = t[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                global_brace_depth += 1
            elif ch == "}":
                global_brace_depth -= 1
                if global_brace_depth < 0 and first_negative_brace is None:
                    first_negative_brace = (dl.file, dl.line_no)
            i += 1

        # Scan \[ ... \], \( ... \), $$ ... $$, and inline $ ... $
        i = 0
        in_inline_dollar = False
        inline_start = 0
        while i < n:
            if t[i] == "\\":
                if i + 1 < n and t[i + 1] == "[":
                    if in_bracket_math is not None:
                        errors.append(
                            {
                                "kind": "nested_bracket_math",
                                "file": dl.file,
                                "line": dl.line_no,
                                "message": "Nested \\[ inside unclosed display math",
                            }
                        )
                    in_bracket_math = {"file": dl.file, "start_line": dl.line_no, "parts": []}
                    i += 2
                    continue
                if i + 1 < n and t[i + 1] == "]":
                    if in_bracket_math is None:
                        errors.append(
                            {
                                "kind": "unmatched_close_bracket_math",
                                "file": dl.file,
                                "line": dl.line_no,
                                "message": "\\] without matching \\[",
                            }
                        )
                    else:
                        body = "".join(in_bracket_math["parts"])
                        bal = check_brace_balance(body)
                        if bal != 0:
                            errors.append(
                                {
                                    "kind": "unmatched_braces_in_math",
                                    "env": "\\[\\]",
                                    "file": in_bracket_math["file"],
                                    "line": in_bracket_math["start_line"],
                                    "balance": bal,
                                    "message": f"Unmatched braces (balance={bal}) inside \\[...\\]",
                                }
                            )
                        lc, rc = count_left_right(body)
                        if lc != rc:
                            errors.append(
                                {
                                    "kind": "unmatched_left_right",
                                    "env": "\\[\\]",
                                    "file": in_bracket_math["file"],
                                    "line": in_bracket_math["start_line"],
                                    "left_count": lc,
                                    "right_count": rc,
                                    "message": f"Unmatched \\left ({lc}) vs \\right ({rc}) in \\[...\\]",
                                }
                            )
                        math_blocks.append(
                            {
                                "kind": "display_brackets",
                                "file": in_bracket_math["file"],
                                "start_line": in_bracket_math["start_line"],
                                "end_line": dl.line_no,
                                "preview": re.sub(r"\s+", " ", body)[:140],
                            }
                        )
                        in_bracket_math = None
                    i += 2
                    continue
                if in_bracket_math is not None:
                    in_bracket_math["parts"].append(t[i : i + 2])
                if in_double_dollar is not None:
                    in_double_dollar["parts"].append(t[i : i + 2])
                i += 2
                continue
            if t.startswith("$$", i):
                if in_double_dollar is None:
                    in_double_dollar = {"file": dl.file, "start_line": dl.line_no, "parts": []}
                    warnings.append(
                        {
                            "kind": "double_dollar_display_math",
                            "file": dl.file,
                            "line": dl.line_no,
                            "message": "Prefer \\[...\\] or equation environment over $$...$$ in LaTeX",
                        }
                    )
                else:
                    body = "".join(in_double_dollar["parts"])
                    bal = check_brace_balance(body)
                    if bal != 0:
                        errors.append(
                            {
                                "kind": "unmatched_braces_in_math",
                                "env": "$$",
                                "file": in_double_dollar["file"],
                                "line": in_double_dollar["start_line"],
                                "balance": bal,
                                "message": f"Unmatched braces (balance={bal}) inside $$...$$",
                            }
                        )
                    lc, rc = count_left_right(body)
                    if lc != rc:
                        errors.append(
                            {
                                "kind": "unmatched_left_right",
                                "env": "$$",
                                "file": in_double_dollar["file"],
                                "line": in_double_dollar["start_line"],
                                "left_count": lc,
                                "right_count": rc,
                                "message": f"Unmatched \\left ({lc}) vs \\right ({rc}) in $$...$$",
                            }
                        )
                    math_blocks.append(
                        {
                            "kind": "double_dollar",
                            "file": in_double_dollar["file"],
                            "start_line": in_double_dollar["start_line"],
                            "end_line": dl.line_no,
                            "preview": re.sub(r"\s+", " ", body)[:140],
                        }
                    )
                    in_double_dollar = None
                i += 2
                continue
            if t[i] == "$":
                if not in_inline_dollar:
                    in_inline_dollar = True
                    inline_start = i + 1
                else:
                    seg = t[inline_start:i]
                    in_inline_dollar = False
                    if seg.strip():
                        bal = check_brace_balance(seg)
                        if bal != 0:
                            errors.append(
                                {
                                    "kind": "unmatched_braces_in_inline_math",
                                    "file": dl.file,
                                    "line": dl.line_no,
                                    "balance": bal,
                                    "message": f"Unmatched braces inside inline math: ${seg[:60]}$",
                                }
                            )
                        lc, rc = count_left_right(seg)
                        if lc != rc:
                            errors.append(
                                {
                                    "kind": "unmatched_left_right_inline",
                                    "file": dl.file,
                                    "line": dl.line_no,
                                    "left_count": lc,
                                    "right_count": rc,
                                    "message": f"Unmatched \\left ({lc}) vs \\right ({rc}) in inline math: ${seg[:60]}$",
                                }
                            )
                        math_blocks.append(
                            {
                                "kind": "inline_dollar",
                                "file": dl.file,
                                "start_line": dl.line_no,
                                "end_line": dl.line_no,
                                "preview": seg[:120],
                            }
                        )
                i += 1
                continue
            if in_bracket_math is not None:
                in_bracket_math["parts"].append(t[i])
            if in_double_dollar is not None:
                in_double_dollar["parts"].append(t[i])
            i += 1

        if in_bracket_math is not None:
            in_bracket_math["parts"].append("\n")
        if in_double_dollar is not None:
            in_double_dollar["parts"].append("\n")
        if in_inline_dollar:
            # Allow multi-line inline math? Usually a sign of an unclosed `$` in academic prose.
            errors.append(
                {
                    "kind": "unclosed_inline_dollar",
                    "file": dl.file,
                    "line": dl.line_no,
                    "message": f"Odd number of unescaped '$' on line (likely unclosed inline math): {t.strip()[:100]}",
                }
            )

        # Inline \( ... \) check per line
        lp = len(re.findall(r"(?<!\\)\\\(", t))
        rp = len(re.findall(r"(?<!\\)\\\)", t))
        if lp != rp:
            errors.append(
                {
                    "kind": "unmatched_paren_math",
                    "file": dl.file,
                    "line": dl.line_no,
                    "message": f"Unmatched \\( ({lp}) vs \\) ({rp}) on line",
                }
            )

    if env_stack:
        for env, ef, el in env_stack:
            errors.append(
                {
                    "kind": "unclosed_env",
                    "env": env,
                    "file": ef,
                    "line": el,
                    "message": f"Unclosed \\begin{{{env}}} opened at {ef}:{el}",
                }
            )
    if in_bracket_math is not None:
        errors.append(
            {
                "kind": "unclosed_bracket_math",
                "file": in_bracket_math["file"],
                "line": in_bracket_math["start_line"],
                "message": "Unclosed \\[ display math environment",
            }
        )
    if in_double_dollar is not None:
        errors.append(
            {
                "kind": "unclosed_double_dollar",
                "file": in_double_dollar["file"],
                "line": in_double_dollar["start_line"],
                "message": "Unclosed $$ display math environment",
            }
        )
    if global_brace_depth != 0 or first_negative_brace is not None:
        errors.append(
            {
                "kind": "unbalanced_document_braces",
                "final_depth": global_brace_depth,
                "first_negative": first_negative_brace,
                "message": f"Unbalanced braces across document (final_depth={global_brace_depth}, first_negative={first_negative_brace})",
            }
        )

    # Check ddof consistency hint
    ddof_terms = {m["term"].lower().replace(" ", "") for m in ddof_mentions}
    has_ddof0 = any("ddof=0" in t or "population" in t for t in ddof_terms)
    has_ddof1 = any("ddof=1" in t or "sample" in t or "bessel" in t for t in ddof_terms)
    if has_ddof0 and has_ddof1:
        warnings.append(
            {
                "kind": "mixed_ddof_terminology",
                "message": "Both ddof=0/population and ddof=1/sample dispersion terms appear; verify consistency across all tables/text.",
            }
        )

    return {
        "math_block_count": len(math_blocks),
        "math_blocks_sample": math_blocks[:200],
        "syntax_errors": errors,
        "hygiene_warnings": warnings,
        "placeholders": placeholders,
        "ddof_mentions": ddof_mentions,
    }


def strip_lean_comments(source: str) -> str:
    """Strip Lean 4 line comments (`--`) and nested block comments (`/- ... -/`)."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_str = False
    while i < n:
        if block_depth > 0:
            if source.startswith("/-", i):
                block_depth += 1
                i += 2
            elif source.startswith("-/", i):
                block_depth -= 1
                i += 2
            else:
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            out.append(source[i])
            if source[i] == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if source[i] == '"':
                in_str = False
            i += 1
            continue
        if source[i] == '"':
            in_str = True
            out.append(source[i])
            i += 1
        elif source.startswith("/-", i):
            block_depth = 1
            i += 2
        elif source.startswith("--", i):
            nl = source.find("\n", i)
            if nl == -1:
                break
            i = nl
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def scan_lean_directory(lean_dir: Path) -> dict[str, Any]:
    """Scan lean/**/*.lean for declarations and sorry/admit/axiom/native_decide counts."""
    decls_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    lean_files: list[str] = []
    counts = Counter()

    if not lean_dir.is_dir():
        return {
            "lean_files": [],
            "declaration_count": 0,
            "declarations": {},
            "hygiene_counts": {},
        }

    decl_re = re.compile(
        r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe|meta)\s+)*"
        r"(theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|constant|opaque)\s+"
        r"([A-Za-z_][A-Za-z0-9_.']*)"
    )
    ns_re = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.]*)")
    end_re = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_.]*))?\s*$")

    for lf in sorted(lean_dir.rglob("*.lean")):
        if ".lake" in lf.parts:
            continue
        rel = str(lf.relative_to(lean_dir))
        lean_files.append(rel)
        cleaned = strip_lean_comments(lf.read_text(encoding="utf-8", errors="replace"))
        ns_stack: list[str] = []
        for lno, line in enumerate(cleaned.splitlines(), start=1):
            nm = ns_re.match(line)
            if nm:
                ns_stack.append(nm.group(1))
                continue
            em = end_re.match(line)
            if em and ns_stack:
                if em.group(1) is None or em.group(1) == ns_stack[-1]:
                    ns_stack.pop()
                continue
            dm = decl_re.match(line)
            if dm:
                kind, name = dm.group(1), dm.group(2)
                full_name = ".".join(ns_stack + [name]) if ns_stack else name
                rec = {"kind": kind, "name": name, "full_name": full_name, "file": rel, "line": lno}
                decls_by_name[name].append(rec)
                if full_name != name:
                    decls_by_name[full_name].append(rec)
                short = full_name.split(".")[-1]
                if short != name:
                    decls_by_name[short].append(rec)
                if kind == "axiom":
                    counts["axiom"] += 1
            counts["sorry"] += len(re.findall(r"\bsorry\b", line))
            counts["admit"] += len(re.findall(r"\badmit\b", line))
            counts["native_decide"] += len(re.findall(r"\bnative_decide\b", line))
            counts["unsafe"] += len(re.findall(r"\bunsafe\b", line))

    return {
        "lean_files": lean_files,
        "declaration_count": len(decls_by_name),
        "declarations": dict(sorted(decls_by_name.items())),
        "hygiene_counts": dict(counts),
    }


def extract_audit_lean_identifiers(audits_dir: Path) -> tuple[bool, set[str], list[float]]:
    audit_path = audits_dir / "TRIPLE_KERNEL_AUDIT_R1_R2.md"
    if not audit_path.is_file():
        return False, set(), []
    txt = audit_path.read_text(encoding="utf-8", errors="replace")
    ids = {m.group(1) for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_.']{2,})`", txt)}
    nums = []
    for m in re.finditer(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])", txt):
        v = safe_float(m.group(1))
        if v is not None:
            nums.append(v)
    return True, ids, nums


def cross_check_lean_mentions(
    lines: list[DocLine],
    lean_info: dict[str, Any],
    audits_dir: Path,
) -> dict[str, Any]:
    decls = lean_info["declarations"]
    audit_present, audit_ids, _ = extract_audit_lean_identifiers(audits_dir)

    matched_in_lean: list[dict[str, Any]] = []
    matched_in_audit_only: list[dict[str, Any]] = []
    unmatched_likely_lean: list[dict[str, Any]] = []
    sorry_claim_warnings: list[dict[str, Any]] = []

    zero_sorry_re = re.compile(r"\b(?:0|zero|no)\s+sorr(?:y|ies)\b", re.IGNORECASE)
    zero_axiom_re = re.compile(r"\b(?:0|zero|no)\s+(?:custom\s+)?axioms?\b", re.IGNORECASE)
    has_lean = bool(lean_info["lean_files"])
    sorry_cnt = lean_info["hygiene_counts"].get("sorry", 0) + lean_info["hygiene_counts"].get("admit", 0)
    axiom_cnt = lean_info["hygiene_counts"].get("axiom", 0)

    seen_unmatched: set[tuple[str, int, str]] = set()
    for dl in lines:
        if has_lean and sorry_cnt > 0 and zero_sorry_re.search(dl.text):
            sorry_claim_warnings.append(
                {
                    "kind": "zero_sorry_claim_mismatch",
                    "file": dl.file,
                    "line": dl.line_no,
                    "lean_sorry_plus_admit": sorry_cnt,
                    "context": dl.text.strip()[:140],
                }
            )
        if has_lean and axiom_cnt > 0 and zero_axiom_re.search(dl.text):
            sorry_claim_warnings.append(
                {
                    "kind": "zero_axiom_claim_mismatch",
                    "file": dl.file,
                    "line": dl.line_no,
                    "lean_axiom_count": axiom_cnt,
                    "context": dl.text.strip()[:140],
                }
            )

        in_lean_ctx = bool(LEAN_CONTEXT_RE.search(dl.text))
        candidates: list[str] = []
        for _, _, arg, _, _ in iter_macro_calls(dl.text, {"texttt", "lean", "code"}):
            cleaned = arg.replace("\\_", "_").strip()
            for tok in re.split(r"[\s,;()\[\]]+", cleaned):
                if CODE_LIKE_TOKEN_RE.match(tok):
                    candidates.append(tok)
        for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_.']{2,})`", dl.text):
            candidates.append(m.group(1))

        for cand in candidates:
            low = cand.lower()
            if low in STOPWORDS_LEAN or cand.endswith((".py", ".json", ".csv", ".tex", ".bib", ".pdf", ".sh", ".md", ".c", ".cpp", ".cu", ".png", ".svg")):
                continue
            if cand.startswith(("-", "--", "/", "http")):
                continue
            short = cand.split(".")[-1]
            if cand in decls or short in decls:
                matched_in_lean.append(
                    {"name": cand, "file": dl.file, "line": dl.line_no, "via": "exact_lean_decl"}
                )
            elif cand in audit_ids or short in audit_ids:
                matched_in_audit_only.append(
                    {"name": cand, "file": dl.file, "line": dl.line_no, "via": "triple_kernel_audit_only"}
                )
            elif in_lean_ctx and ("_" in cand or "." in cand or re.match(r"^[a-z]+[A-Z]", cand)):
                key = (dl.file, dl.line_no, cand)
                if key not in seen_unmatched:
                    seen_unmatched.add(key)
                    unmatched_likely_lean.append(
                        {"name": cand, "file": dl.file, "line": dl.line_no, "context": dl.text.strip()[:140]}
                    )

    return {
        "lean_files_count": len(lean_info["lean_files"]),
        "lean_declaration_keys": lean_info["declaration_count"],
        "lean_hygiene_counts": lean_info["hygiene_counts"],
        "triple_kernel_audit_present": audit_present,
        "matched_in_lean": matched_in_lean,
        "matched_in_audit_only": matched_in_audit_only,
        "unmatched_likely_lean": unmatched_likely_lean,
        "claim_mismatches": sorry_claim_warnings,
    }


def collect_raw_json_numbers(exp_dir: Path) -> tuple[list[tuple[float, str]], list[dict[str, Any]], list[str]]:
    """Collect finite floats from experiments/raw/**/*.json and flag any NaN/Inf."""
    entries: list[tuple[float, str]] = []
    non_finite: list[dict[str, Any]] = []
    files: list[str] = []
    raw_dir = exp_dir / "raw"
    if not raw_dir.is_dir():
        return entries, non_finite, files

    def walk(obj: Any, path_str: str, fname: str) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            fv = float(obj)
            if math.isfinite(fv):
                entries.append((fv, f"{fname}:{path_str}"))
            else:
                non_finite.append({"file": fname, "key_path": path_str, "value": str(obj)})
        elif isinstance(obj, str):
            if obj.strip().lower() in {"nan", "inf", "-inf", "+inf", "infinity", "-infinity"}:
                non_finite.append({"file": fname, "key_path": path_str, "value": obj})
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path_str}.{k}" if path_str else str(k), fname)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{path_str}[{idx}]", fname)

    for jf in sorted(raw_dir.rglob("*.json")):
        rel = str(jf.relative_to(raw_dir))
        files.append(rel)
        try:
            data = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            non_finite.append({"file": rel, "key_path": "<root>", "value": f"JSONDecodeError: {exc}"})
            continue
        walk(data, "", rel)
    return entries, non_finite, files


def collect_audit_md_numbers(audits_dir: Path) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for name in ("EXPERIMENT_AUDIT_R1_R2.md", "TRIPLE_KERNEL_AUDIT_R1_R2.md"):
        p = audits_dir / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for lno, line in enumerate(txt.splitlines(), start=1):
            for m in re.finditer(r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])", line):
                v = safe_float(m.group(1))
                if v is not None:
                    out.append((v, f"{name}:L{lno}"))
    return out


def match_number_against_sources(
    tok: dict[str, Any],
    sources: list[tuple[float, str]],
) -> list[str]:
    val = tok.get("value")
    if val is None or not math.isfinite(val):
        return []
    dp = tok.get("decimal_places", 0)
    cat = tok.get("category", "")
    candidates = [val]
    if cat == "percentage":
        candidates.append(val / 100.0)
    tol = 0.55 * (10.0 ** (-dp)) if dp > 0 else 1e-9
    matches: list[str] = []
    seen_src: set[str] = set()
    for s_val, s_ref in sources:
        for c_val in candidates:
            rel_tol = max(tol if c_val == val else tol / 100.0, 1e-9 * max(1.0, abs(s_val)))
            if abs(c_val - s_val) <= rel_tol:
                if s_ref not in seen_src:
                    seen_src.add(s_ref)
                    matches.append(s_ref)
                break
        if len(matches) >= 5:
            break
    return matches


def build_report(
    paper_dir: Path,
    exp_dir: Path,
    lean_dir: Path,
    audits_dir: Path,
    strict: bool = False,
) -> tuple[dict[str, Any], int]:
    main_tex = paper_dir / "main.tex"
    raw_entries, raw_non_finite, raw_files = collect_raw_json_numbers(exp_dir)
    lean_info = scan_lean_directory(lean_dir)
    audit_nums = collect_audit_md_numbers(audits_dir)

    if not main_tex.is_file():
        report = {
            "status": "dry_run_missing_main_tex",
            "paper_dir": str(paper_dir),
            "main_tex_exists": False,
            "discovered_inputs": {
                "raw_json_files": len(raw_files),
                "raw_numeric_leaves": len(raw_entries),
                "raw_non_finite": raw_non_finite,
                "lean_files": len(lean_info["lean_files"]),
                "lean_declaration_keys": lean_info["declaration_count"],
                "exp_audit_present": (audits_dir / "EXPERIMENT_AUDIT_R1_R2.md").is_file(),
                "triple_kernel_audit_present": (audits_dir / "TRIPLE_KERNEL_AUDIT_R1_R2.md").is_file(),
            },
            "errors": [],
            "warnings": [],
        }
        return report, 0

    lines, included_files, missing_inputs = load_tex_tree(main_tex, paper_dir)
    refs_report = check_refs_and_labels(lines)
    cite_report = check_citations_and_bib(lines, paper_dir)
    tables, sig_fig_hints = extract_tables(lines)
    math_report = extract_math_and_hygiene(lines)
    lean_check = cross_check_lean_mentions(lines, lean_info, audits_dir)

    # Extract all numerical tokens across entire document
    all_sources = raw_entries + audit_nums
    all_numbers: list[dict[str, Any]] = []
    unmatched_high_priority: list[dict[str, Any]] = []
    table_line_ranges = {
        (t["file"], lno)
        for t in tables
        for lno in range(t["start_line"], t["end_line"] + 1)
    }
    for dl in lines:
        in_tbl = (dl.file, dl.line_no) in table_line_ranges
        toks = extract_numbers_from_text(dl.text, dl.file, dl.line_no, in_table=in_tbl)
        for tok in toks:
            if all_sources:
                matches = match_number_against_sources(tok, all_sources)
                tok["source_matches"] = matches
                missing_part = not matches
                if tok["category"] == "plus_minus" and tok.get("uncertainty") is not None:
                    u_tok = {
                        "value": tok["uncertainty"],
                        "decimal_places": decimal_places(tok.get("err_raw", "")),
                        "category": "float",
                    }
                    u_matches = match_number_against_sources(u_tok, all_sources)
                    tok["uncertainty_matches"] = u_matches
                    if not u_matches:
                        missing_part = True
                if tok["category"] == "ci":
                    hi_tok = {
                        "value": tok.get("ci_high"),
                        "decimal_places": tok.get("decimal_places", 2),
                        "category": "float",
                    }
                    hi_matches = match_number_against_sources(hi_tok, all_sources)
                    tok["ci_high_matches"] = hi_matches
                    if not hi_matches:
                        missing_part = True
                if missing_part and tok["category"] in {
                    "float",
                    "percentage",
                    "p_value",
                    "plus_minus",
                    "sci_notation",
                    "ci",
                    "speedup",
                }:
                    unmatched_high_priority.append(tok)
            else:
                tok["source_matches"] = []
            all_numbers.append(tok)

    # Collect structured errors vs warnings
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for mi in missing_inputs:
        errors.append({"category": "input", **mi})
    for ur in refs_report["undefined_refs"]:
        errors.append({"category": "undefined_ref", **ur})
    for dl in refs_report["duplicate_labels"]:
        errors.append({"category": "duplicate_label", **dl})
    for uc in cite_report["undefined_citations"]:
        errors.append({"category": "undefined_citation", **uc})
    for db in cite_report["duplicate_bib_keys"]:
        errors.append({"category": "duplicate_bib_key", **db})
    for se in math_report["syntax_errors"]:
        errors.append({"category": "math_or_env_syntax", **se})
    for ph in math_report["placeholders"]:
        errors.append({"category": "placeholder", **ph})
    for nf in raw_non_finite:
        errors.append({"category": "raw_json_non_finite", **nf})
    for cm in lean_check["claim_mismatches"]:
        errors.append({"category": "lean_claim_mismatch", **cm})

    for ul in refs_report["unreferenced_labels"]:
        warnings.append({"category": "unreferenced_label", **ul})
    for ub in cite_report["uncited_bib_entries"]:
        warnings.append({"category": "uncited_bib_entry", "key": ub})
    if cite_report["nocite_star_used"]:
        warnings.append({"category": "nocite_star", "message": "\\nocite{*} hides uncited bibliography entries"})
    for hw in math_report["hygiene_warnings"]:
        warnings.append({"category": "hygiene", **hw})
    for sf in sig_fig_hints:
        warnings.append({"category": "sig_fig_hint", **sf})
    for ml in lean_check["unmatched_likely_lean"]:
        warnings.append({"category": "unmatched_likely_lean", **ml})
    for ao in lean_check["matched_in_audit_only"]:
        warnings.append({"category": "lean_in_audit_only", **ao})

    has_fail = bool(errors) or (strict and bool(warnings))
    report = {
        "status": "FAIL" if has_fail else "PASS",
        "paper_dir": str(paper_dir),
        "main_tex_exists": True,
        "included_files": included_files,
        "summary": {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "undefined_refs": len(refs_report["undefined_refs"]),
            "duplicate_labels": len(refs_report["duplicate_labels"]),
            "unreferenced_labels": len(refs_report["unreferenced_labels"]),
            "undefined_citations": len(cite_report["undefined_citations"]),
            "duplicate_bib_keys": len(cite_report["duplicate_bib_keys"]),
            "uncited_bib_entries": len(cite_report["uncited_bib_entries"]),
            "table_count": len(tables),
            "number_token_count": len(all_numbers),
            "unmatched_high_priority_numbers": len(unmatched_high_priority),
            "math_block_count": math_report["math_block_count"],
            "placeholder_count": len(math_report["placeholders"]),
            "raw_json_files": len(raw_files),
            "lean_files": len(lean_info["lean_files"]),
        },
        "refs_and_labels": refs_report,
        "citations_and_bib": cite_report,
        "tables": tables,
        "numbers_manifest": all_numbers,
        "unmatched_high_priority_numbers": unmatched_high_priority,
        "sig_fig_hints": sig_fig_hints,
        "math_and_hygiene": math_report,
        "lean_cross_check": lean_check,
        "raw_json_non_finite": raw_non_finite,
        "errors": errors,
        "warnings": warnings,
    }
    return report, (1 if has_fail else 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit LaTeX refs, citations, numbers, math hygiene, and Lean mentions.")
    parser.add_argument("--paper-dir", type=Path, default=Path("/Users/gavin/Desktop/deducing/paper"))
    parser.add_argument("--exp-dir", type=Path, default=Path("/Users/gavin/Desktop/deducing/experiments"))
    parser.add_argument("--lean-dir", type=Path, default=Path("/Users/gavin/Desktop/deducing/lean"))
    parser.add_argument("--audits-dir", type=Path, default=Path("/Users/gavin/Desktop/deducing/audits"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors.")
    args = parser.parse_args(argv)

    report, exit_code = build_report(
        paper_dir=args.paper_dir,
        exp_dir=args.exp_dir,
        lean_dir=args.lean_dir,
        audits_dir=args.audits_dir,
        strict=args.strict,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if report["status"] == "dry_run_missing_main_tex":
        di = report["discovered_inputs"]
        print(
            f"[DRY-RUN] main.tex not found in {args.paper_dir} | "
            f"raw_json={di['raw_json_files']} lean_files={di['lean_files']} "
            f"exp_audit={di['exp_audit_present']} lean_audit={di['triple_kernel_audit_present']}"
        )
        return exit_code

    s = report["summary"]
    print(
        f"[{report['status']}] errors={s['error_count']} warnings={s['warning_count']} | "
        f"undef_refs={s['undefined_refs']} dup_labels={s['duplicate_labels']} unref_labels={s['unreferenced_labels']} | "
        f"undef_cites={s['undefined_citations']} dup_bib={s['duplicate_bib_keys']} uncited_bib={s['uncited_bib_entries']} | "
        f"tables={s['table_count']} nums={s['number_token_count']} unmatched_nums={s['unmatched_high_priority_numbers']} "
        f"math={s['math_block_count']} placeholders={s['placeholder_count']}"
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
