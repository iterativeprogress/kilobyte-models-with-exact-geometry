#!/usr/bin/env python3
"""Verify BibTeX syntax, completeness, arXiv/year consistency, duplicates, and emit a web-verification checklist.

Standard-library-only audit tool for Round 1 citation integrity checking.
Invoke with `python3 -B` to avoid creating `__pycache__` directories.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


CURRENT_MAX_PLAUSIBLE_YEAR = 2027
MIN_PLAUSIBLE_YEAR = 1800

REQUIRED_FIELDS: dict[str, list[tuple[str, ...]]] = {
    "article": [("author",), ("title",), ("year", "date"), ("journal", "journaltitle", "eprint")],
    "inproceedings": [("author",), ("title",), ("year", "date"), ("booktitle", "eventtitle")],
    "conference": [("author",), ("title",), ("year", "date"), ("booktitle", "eventtitle")],
    "proceedings": [("title",), ("year", "date")],
    "book": [("author", "editor"), ("title",), ("year", "date"), ("publisher",)],
    "inbook": [("author", "editor"), ("title",), ("year", "date"), ("publisher",)],
    "incollection": [("author",), ("title",), ("booktitle",), ("year", "date"), ("publisher",)],
    "phdthesis": [("author",), ("title",), ("year", "date"), ("school", "institution")],
    "mastersthesis": [("author",), ("title",), ("year", "date"), ("school", "institution")],
    "techreport": [("author",), ("title",), ("year", "date"), ("institution",)],
    "manual": [("title",)],
    "unpublished": [("author",), ("title",), ("note", "eprint", "url")],
    "misc": [("author", "organization"), ("title",), ("year", "date"), ("eprint", "url", "doi", "howpublished", "journal", "note")],
    "online": [("author", "organization"), ("title",), ("year", "date"), ("url", "eprint", "doi")],
    "software": [("author", "organization"), ("title",), ("year", "date"), ("url", "doi")],
    "dataset": [("author", "organization"), ("title",), ("year", "date"), ("url", "doi")],
    "preprint": [("author",), ("title",), ("year", "date"), ("eprint", "doi", "url")],
    "booklet": [("title",)],
}

RECOMMENDED_FIELDS: dict[str, list[str]] = {
    "article": ["volume", "pages", "doi"],
    "inproceedings": ["pages", "doi"],
}

PLACEHOLDER_VALUE_RE = re.compile(
    r"(?<![A-Za-z])(?:TBD|TODO|FIXME|XXX|PLACEHOLDER|UNKNOWN|N/A|LOREM\s+IPSUM|INSERT\s+HERE)(?![A-Za-z])|\?\?",
    re.IGNORECASE,
)
FORTHCOMING_RE = re.compile(r"\b(?:to\s+appear|forthcoming|in\s+press|submitted\s+to|under\s+review)\b", re.IGNORECASE)
ANON_AUTHOR_RE = re.compile(r"\b(?:anonymous|anon\.?)\b", re.IGNORECASE)
ET_AL_AUTHOR_RE = re.compile(r"\bet\s+al\.?(?![A-Za-z])|\band\s+others\b", re.IGNORECASE)
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
NEW_ARXIV_RE = re.compile(r"^(?:arXiv:)?(\d{2})(\d{2})\.(\d{4,5})(?:v(\d+))?$", re.IGNORECASE)
OLD_ARXIV_RE = re.compile(r"^(?:arXiv:)?([a-z-]+(?:\.[A-Z]{2})?)/(\d{2})(\d{2})(\d{3})(?:v(\d+))?$", re.IGNORECASE)
ARXIV_EXTRACT_NEW_RE = re.compile(
    r"(?:arXiv[:/\s]+|arxiv\.org/(?:abs|pdf)/)(\d{2}\d{2}\.\d{4,5}(?:v\d+)?)",
    re.IGNORECASE,
)
ARXIV_EXTRACT_OLD_RE = re.compile(
    r"(?:arXiv[:/\s]+|arxiv\.org/(?:abs|pdf)/)([a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)",
    re.IGNORECASE,
)
PLACEHOLDER_DOMAINS = {"example.com", "example.org", "example.net", "localhost", "xxx.com", "todo.com"}


def _read_braced(text: str, pos: int) -> tuple[str, int, bool]:
    """Read {...} starting at pos (pointing to '{'). Returns (content, next_pos, closed)."""
    n = len(text)
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1, True
        i += 1
    return text[start:], n, False


def _read_quoted(text: str, pos: int) -> tuple[str, int, bool]:
    """Read \"...\" starting at pos (pointing to '\"'), tracking nested brace depth."""
    n = len(text)
    depth = 0
    start = pos + 1
    i = pos + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == '"' and depth == 0:
            return text[start:i], i + 1, True
        i += 1
    return text[start:], n, False


def _count_lines(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


def _strip_outer_braces_and_latex(s: str) -> str:
    s = re.sub(r"\\[A-Za-z]+\s*", " ", s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def _normalize_title(title: str) -> str:
    t = title.lower()
    t = re.sub(r"\\[A-Za-z]+", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _normalize_doi(doi: str) -> str:
    d = doi.strip()
    d = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", d, flags=re.IGNORECASE)
    d = re.sub(r"^doi:\s*", "", d, flags=re.IGNORECASE)
    return d.strip().rstrip(".,;")


def _strip_arxiv_version(aid: str) -> str:
    return re.sub(r"v\d+$", "", aid.strip(), flags=re.IGNORECASE)


def _check_balanced_braces(val: str) -> bool:
    depth = 0
    i = 0
    n = len(val)
    while i < n:
        if val[i] == "\\":
            i += 2
            continue
        if val[i] == "{":
            depth += 1
        elif val[i] == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def parse_bibtex(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse BibTeX content cleanly, resolving @string macros and recording syntax issues."""
    entries: list[dict[str, Any]] = []
    parse_issues: list[dict[str, Any]] = []
    strings: dict[str, str] = {}

    i = 0
    n = len(text)
    while i < n:
        at = text.find("@", i)
        if at == -1:
            break
        # Ignore @ inside % comment lines
        line_start = text.rfind("\n", 0, at) + 1
        if "%" in text[line_start:at]:
            i = text.find("\n", at)
            if i == -1:
                break
            continue

        j = at + 1
        while j < n and (text[j].isalnum() or text[j] in "_-"):
            j += 1
        entry_type = text[at + 1 : j].strip().lower()
        k = j
        while k < n and text[k].isspace():
            k += 1
        if not entry_type or k >= n or text[k] not in "{(":
            parse_issues.append(
                {
                    "severity": "error",
                    "line": _count_lines(text, at),
                    "message": f"Malformed '@' construct near '@{entry_type}'",
                }
            )
            i = j + 1
            continue

        open_delim = text[k]
        close_delim = "}" if open_delim == "{" else ")"
        entry_line = _count_lines(text, at)

        # Read full body matching open_delim..close_delim (respecting quotes & nested braces)
        p = k + 1
        depth = 1
        in_quote = False
        while p < n and depth > 0:
            ch = text[p]
            if ch == "\\":
                p += 2
                continue
            if ch == '"' and depth == 1:
                in_quote = not in_quote
                p += 1
                continue
            if not in_quote:
                if ch == open_delim:
                    depth += 1
                elif ch == close_delim:
                    depth -= 1
            p += 1

        if depth != 0:
            parse_issues.append(
                {
                    "severity": "error",
                    "line": entry_line,
                    "message": f"Unclosed '@{entry_type}' entry starting at line {entry_line}",
                }
            )
            body = text[k + 1 :]
            i = n
        else:
            body = text[k + 1 : p - 1]
            i = p

        if entry_type in {"comment", "preamble"}:
            continue

        if entry_type == "string":
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_:-]*)\s*=\s*(.+?)\s*$", body, flags=re.DOTALL)
            if m:
                val, _ = _parse_value_expr(m.group(2), strings)
                strings[m.group(1).lower()] = val
            continue

        # Split citation key from fields
        comma_idx = -1
        for idx_c, ch in enumerate(body):
            if ch == ",":
                comma_idx = idx_c
                break
        if comma_idx == -1:
            parse_issues.append(
                {
                    "severity": "error",
                    "line": entry_line,
                    "message": f"Entry '@{entry_type}' missing comma after citation key",
                }
            )
            continue

        key = body[:comma_idx].strip()
        if not key or re.search(r"\s", key):
            parse_issues.append(
                {
                    "severity": "error",
                    "line": entry_line,
                    "message": f"Invalid or empty citation key '{key}' in '@{entry_type}'",
                }
            )
            continue

        fields_raw = body[comma_idx + 1 :]
        fields, raw_fields, field_issues = _parse_fields(fields_raw, strings, entry_line, key)
        parse_issues.extend(field_issues)

        entries.append(
            {
                "key": key,
                "entry_type": entry_type,
                "line": entry_line,
                "fields": fields,
                "raw_fields": raw_fields,
            }
        )

    return entries, parse_issues


def _parse_value_expr(expr: str, strings: dict[str, str]) -> tuple[str, list[str]]:
    """Parse concatenated BibTeX field values separated by '#'."""
    parts: list[str] = []
    issues: list[str] = []
    p = 0
    m = len(expr)
    while p < m:
        while p < m and expr[p].isspace():
            p += 1
        if p >= m:
            break
        ch = expr[p]
        if ch == "{":
            val, nxt, closed = _read_braced(expr, p)
            if not closed:
                issues.append("Unclosed brace in field value")
            parts.append(val)
            p = nxt
        elif ch == '"':
            val, nxt, closed = _read_quoted(expr, p)
            if not closed:
                issues.append("Unclosed quote in field value")
            parts.append(val)
            p = nxt
        else:
            q = p
            while q < m and expr[q] not in "#,\n\r\t ":
                q += 1
            tok = expr[p:q].strip()
            if tok.isdigit():
                parts.append(tok)
            elif tok.lower() in strings:
                parts.append(strings[tok.lower()])
            else:
                parts.append(tok)
            p = q
        while p < m and expr[p].isspace():
            p += 1
        if p < m and expr[p] == "#":
            p += 1
            continue
        break
    return "".join(parts), issues


def _parse_fields(
    fields_raw: str,
    strings: dict[str, str],
    entry_line: int,
    key: str,
) -> tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]:
    fields: dict[str, str] = {}
    raw_fields: dict[str, str] = {}
    issues: list[dict[str, Any]] = []
    p = 0
    m = len(fields_raw)
    while p < m:
        while p < m and (fields_raw[p].isspace() or fields_raw[p] == ","):
            p += 1
        if p >= m:
            break
        if fields_raw[p] == "%":
            nl = fields_raw.find("\n", p)
            if nl == -1:
                break
            p = nl + 1
            continue
        name_start = p
        while p < m and (fields_raw[p].isalnum() or fields_raw[p] in "_-"):
            p += 1
        fname = fields_raw[name_start:p].strip().lower()
        while p < m and fields_raw[p].isspace():
            p += 1
        if not fname or p >= m or fields_raw[p] != "=":
            snippet = fields_raw[name_start : min(m, name_start + 30)].replace("\n", " ")
            issues.append(
                {
                    "severity": "error",
                    "key": key,
                    "line": entry_line + _count_lines(fields_raw, name_start) - 1,
                    "message": f"Malformed field assignment near '{snippet}'",
                }
            )
            break
        p += 1
        # Collect expression until top-level comma or end
        val_parts: list[str] = []
        raw_start = p
        while p < m:
            while p < m and fields_raw[p].isspace():
                p += 1
            if p >= m or fields_raw[p] == ",":
                break
            ch = fields_raw[p]
            if ch == "{":
                val, nxt, closed = _read_braced(fields_raw, p)
                if not closed:
                    issues.append(
                        {
                            "severity": "error",
                            "key": key,
                            "line": entry_line,
                            "message": f"Unclosed brace in field '{fname}'",
                        }
                    )
                val_parts.append(val)
                p = nxt
            elif ch == '"':
                val, nxt, closed = _read_quoted(fields_raw, p)
                if not closed:
                    issues.append(
                        {
                            "severity": "error",
                            "key": key,
                            "line": entry_line,
                            "message": f"Unclosed quote in field '{fname}'",
                        }
                    )
                val_parts.append(val)
                p = nxt
            else:
                q = p
                while q < m and fields_raw[q] not in "#,\n\r\t ":
                    q += 1
                tok = fields_raw[p:q].strip()
                if tok.isdigit():
                    val_parts.append(tok)
                elif tok.lower() in strings:
                    val_parts.append(strings[tok.lower()])
                else:
                    val_parts.append(tok)
                    if tok and not re.match(r"^[A-Za-z]+$", tok):
                        issues.append(
                            {
                                "severity": "warning",
                                "key": key,
                                "line": entry_line,
                                "message": f"Unquoted non-numeric token '{tok}' in field '{fname}'",
                            }
                        )
                p = q
            while p < m and fields_raw[p].isspace():
                p += 1
            if p < m and fields_raw[p] == "#":
                p += 1
                continue
            break

        val_joined = re.sub(r"\s+", " ", "".join(val_parts)).strip()
        raw_joined = fields_raw[raw_start:p].strip()
        if fname in fields:
            issues.append(
                {
                    "severity": "error",
                    "key": key,
                    "line": entry_line,
                    "message": f"Duplicate field '{fname}' in entry '{key}'",
                }
            )
        fields[fname] = val_joined
        raw_fields[fname] = raw_joined
    return fields, raw_fields, issues


def parse_arxiv_id(raw_id: str) -> dict[str, Any]:
    s = raw_id.strip().rstrip(".,;")
    m_new = NEW_ARXIV_RE.match(s)
    if m_new:
        yy, mm, num, ver = int(m_new.group(1)), int(m_new.group(2)), m_new.group(3), m_new.group(4)
        year = 2000 + yy
        valid_date = (7 <= yy <= 27) and (1 <= mm <= 12)
        valid_digits = (len(num) == 4 if (yy, mm) < (15, 1) else len(num) == 5)
        return {
            "style": "new",
            "id": f"{m_new.group(1)}{m_new.group(2)}.{num}",
            "full_id": s,
            "year": year,
            "month": mm,
            "version": f"v{ver}" if ver else None,
            "valid_format": valid_date and valid_digits,
            "reason": None if (valid_date and valid_digits) else f"invalid arXiv date/digits for {s}",
        }
    m_old = OLD_ARXIV_RE.match(s)
    if m_old:
        archive, yy, mm, num, ver = m_old.group(1), int(m_old.group(2)), int(m_old.group(3)), m_old.group(4), m_old.group(5)
        year = (1900 + yy) if yy >= 91 else (2000 + yy)
        valid_date = (1991 <= year <= 2007) and (1 <= mm <= 12) and (not (year == 2007 and mm > 3))
        return {
            "style": "legacy",
            "id": f"{archive.lower()}/{m_old.group(2)}{m_old.group(3)}{num}",
            "full_id": s,
            "year": year,
            "month": mm,
            "version": f"v{ver}" if ver else None,
            "valid_format": valid_date,
            "reason": None if valid_date else f"invalid legacy arXiv date for {s}",
        }
    return {"style": "unknown", "id": s, "full_id": s, "year": None, "month": None, "valid_format": False, "reason": f"malformed arXiv ID '{s}'"}


def extract_all_arxiv_ids(fields: dict[str, str]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if "eprint" in fields and fields["eprint"].strip():
        ap = fields.get("archiveprefix", fields.get("eprinttype", "")).strip().lower()
        ep = fields["eprint"].strip()
        if not ap or "arxiv" in ap or NEW_ARXIV_RE.match(ep) or OLD_ARXIV_RE.match(ep):
            found.append(("eprint", ep))
    for fname in ("doi", "url", "journal", "journaltitle", "note", "howpublished"):
        val = fields.get(fname, "")
        if not val:
            continue
        for m in ARXIV_EXTRACT_NEW_RE.finditer(val):
            found.append((fname, m.group(1)))
        for m in ARXIV_EXTRACT_OLD_RE.finditer(val):
            found.append((fname, m.group(1)))
        if fname == "doi" and "10.48550/arxiv." in val.lower():
            part = re.split(r"10\.48550/arxiv\.", val, flags=re.IGNORECASE)[-1].strip()
            found.append(("doi", part))
    # Deduplicate exact (field, raw) pairs while preserving order
    seen: set[tuple[str, str]] = set()
    uniq: list[tuple[str, str]] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def validate_url(url: str) -> list[str]:
    problems: list[str] = []
    u = url.strip()
    if any(ch.isspace() for ch in u):
        problems.append(f"URL contains whitespace: '{u}'")
    parsed = urlparse(u)
    if parsed.scheme not in {"http", "https"}:
        problems.append(f"URL missing http/https scheme: '{u}'")
    host = (parsed.hostname or "").lower()
    if not host or "." not in host:
        problems.append(f"URL has invalid host: '{u}'")
    if host in PLACEHOLDER_DOMAINS:
        problems.append(f"URL uses placeholder domain '{host}': '{u}'")
    if "..." in u or "TODO" in u.upper() or "TBD" in u.upper() or "XXX" in u.upper():
        problems.append(f"URL looks truncated/placeholder: '{u}'")
    return problems


def audit_bib_file(bib_path: Path) -> tuple[dict[str, Any], int]:
    if not bib_path.is_file():
        return (
            {
                "status": "dry_run_missing_bib",
                "bib_path": str(bib_path),
                "entry_count": 0,
                "errors": [],
                "warnings": [],
                "duplicates": {},
                "verification_checklist": [],
            },
            0,
        )

    raw_text = bib_path.read_text(encoding="utf-8", errors="replace")
    entries, parse_issues = parse_bibtex(raw_text)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for pi in parse_issues:
        (errors if pi["severity"] == "error" else warnings).append({"category": "syntax", **pi})

    key_seen: dict[str, int] = {}
    key_ci_seen: dict[str, tuple[str, int]] = {}
    titles_map: dict[str, list[str]] = defaultdict(list)
    title_tokens: dict[str, set[str]] = {}
    dois_map: dict[str, list[str]] = defaultdict(list)
    arxiv_map: dict[str, list[str]] = defaultdict(list)
    checklist: list[dict[str, Any]] = []

    for ent in entries:
        key = ent["key"]
        etype = ent["entry_type"]
        line = ent["line"]
        fields = ent["fields"]
        entry_errors: list[str] = []
        entry_warnings: list[str] = []

        def add_err(cat: str, msg: str) -> None:
            entry_errors.append(msg)
            errors.append({"category": cat, "key": key, "line": line, "message": msg})

        def add_warn(cat: str, msg: str) -> None:
            entry_warnings.append(msg)
            warnings.append({"category": cat, "key": key, "line": line, "message": msg})

        # Duplicate key checks
        if key in key_seen:
            add_err("duplicate_key", f"Duplicate BibTeX key '{key}' (first defined line {key_seen[key]})")
        else:
            key_seen[key] = line
            kl = key.lower()
            if kl in key_ci_seen and key_ci_seen[kl][0] != key:
                add_err(
                    "duplicate_key_case",
                    f"Case-colliding BibTeX key '{key}' collides with '{key_ci_seen[kl][0]}' (line {key_ci_seen[kl][1]})",
                )
            else:
                key_ci_seen[kl] = (key, line)

        # Empty & placeholder checks across all fields
        for fname, val in fields.items():
            if not val.strip():
                add_err("empty_field", f"Empty field '{fname}'")
                continue
            if not _check_balanced_braces(val):
                add_err("unbalanced_braces", f"Unbalanced braces in field '{fname}'")
            if PLACEHOLDER_VALUE_RE.search(val):
                add_err("placeholder", f"Placeholder text in field '{fname}': '{val[:80]}'")
            if FORTHCOMING_RE.search(val):
                add_warn("forthcoming", f"Forthcoming/unfinalized venue wording in '{fname}': '{val[:80]}'")

        # Required fields
        req_groups = REQUIRED_FIELDS.get(etype, [("title",), ("year", "date")])
        for group in req_groups:
            if not any(fields.get(f, "").strip() for f in group):
                add_err("missing_required_field", f"Entry type '@{etype}' missing required field ({' | '.join(group)})")
        is_arxiv_preprint = bool(fields.get("eprint")) and (
            not fields.get("journal") or "arxiv" in fields.get("journal", "").lower()
        )
        for rf in RECOMMENDED_FIELDS.get(etype, []):
            if not fields.get(rf, "").strip():
                if rf == "doi" and (fields.get("url") or fields.get("eprint")):
                    continue
                if rf in {"volume", "pages"} and is_arxiv_preprint:
                    continue
                add_warn("missing_recommended_field", f"Entry type '@{etype}' missing recommended field '{rf}'")

        # Year plausibility
        year_val: int | None = None
        year_raw = fields.get("year", "") or fields.get("date", "")
        if year_raw:
            ym = re.search(r"\b(\d{4})\b", year_raw)
            if not ym:
                add_err("invalid_year", f"Cannot parse 4-digit year from '{year_raw}'")
            else:
                year_val = int(ym.group(1))
                if year_val < MIN_PLAUSIBLE_YEAR or year_val > CURRENT_MAX_PLAUSIBLE_YEAR:
                    add_err("implausible_year", f"Implausible publication year {year_val}")
                elif year_val == CURRENT_MAX_PLAUSIBLE_YEAR:
                    add_warn("forthcoming_year", f"Future/forthcoming year {year_val}; verify acceptance/publication date")

        # Author hygiene
        author_raw = fields.get("author", "")
        if author_raw:
            if ANON_AUTHOR_RE.search(author_raw):
                add_err("suspicious_author", f"Anonymous/placeholder author: '{author_raw[:80]}'")
            if ET_AL_AUTHOR_RE.search(author_raw):
                add_err("truncated_author", f"Truncated author list ('et al.'/'and others'): '{author_raw[:80]}'")
            if re.search(r"\band\s+and\b|^\s*and\b|\band\s*$", author_raw, flags=re.IGNORECASE):
                add_err("malformed_author", f"Malformed 'and' separator in author field: '{author_raw[:80]}'")
            if len(author_raw.strip()) < 3:
                add_err("suspicious_author", f"Suspiciously short author field: '{author_raw}'")

        # Title hygiene & duplicate tracking
        title_raw = fields.get("title", "")
        if title_raw:
            norm_title = _normalize_title(title_raw)
            if norm_title:
                titles_map[norm_title].append(key)
                toks = {t for t in norm_title.split() if len(t) > 2}
                if len(toks) >= 4:
                    title_tokens[key] = toks
            if len(norm_title.split()) < 2:
                add_warn("short_title", f"Suspiciously short title: '{title_raw}'")

        # DOI hygiene & duplicate tracking
        doi_raw = fields.get("doi", "")
        norm_doi = ""
        if doi_raw:
            norm_doi = _normalize_doi(doi_raw)
            if not DOI_RE.match(norm_doi):
                add_err("malformed_doi", f"Malformed DOI '{doi_raw}'")
            else:
                dois_map[norm_doi.lower()].append(key)

        # URL hygiene
        url_raw = fields.get("url", "")
        if url_raw:
            for prob in validate_url(url_raw):
                add_err("malformed_url", prob)

        # arXiv ID format & year cross-check
        arxiv_hits = extract_all_arxiv_ids(fields)
        parsed_arxiv_ids: list[dict[str, Any]] = []
        base_arxiv_ids_in_entry: set[str] = set()
        for src_field, raw_aid in arxiv_hits:
            info = parse_arxiv_id(raw_aid)
            info["source_field"] = src_field
            parsed_arxiv_ids.append(info)
            if not info["valid_format"]:
                add_err("invalid_arxiv_id", f"Invalid arXiv ID in '{src_field}': {info['reason']}")
            else:
                base_id = _strip_arxiv_version(info["id"]).lower()
                base_arxiv_ids_in_entry.add(base_id)
                if year_val is not None and info["year"] is not None:
                    if info["year"] > year_val:
                        add_err(
                            "arxiv_year_mismatch",
                            f"arXiv ID {info['full_id']} implies year {info['year']} > entry year {year_val}",
                        )
                    elif year_val - info["year"] > 3:
                        add_warn(
                            "arxiv_year_gap",
                            f"Large gap between arXiv year {info['year']} ({info['full_id']}) and entry year {year_val}; verify venue publication year",
                        )
        if len(base_arxiv_ids_in_entry) > 1:
            add_err(
                "conflicting_arxiv_ids",
                f"Conflicting arXiv IDs within single entry: {sorted(base_arxiv_ids_in_entry)}",
            )
        for bid in base_arxiv_ids_in_entry:
            arxiv_map[bid].append(key)

        venue = (
            fields.get("journal")
            or fields.get("journaltitle")
            or fields.get("booktitle")
            or fields.get("eventtitle")
            or fields.get("publisher")
            or fields.get("school")
            or fields.get("institution")
            or fields.get("howpublished")
            or ""
        )
        clean_title = _strip_outer_braces_and_latex(title_raw)
        clean_authors = _strip_outer_braces_and_latex(author_raw)
        primary_arxiv = parsed_arxiv_ids[0]["full_id"] if parsed_arxiv_ids else ""
        search_query = f'"{clean_title}" {year_val or ""}'.strip()
        checklist.append(
            {
                "key": key,
                "entry_type": etype,
                "line": line,
                "title": clean_title,
                "authors": clean_authors,
                "year": year_val if year_val is not None else year_raw,
                "venue": _strip_outer_braces_and_latex(venue),
                "arxiv_id": primary_arxiv,
                "doi": norm_doi,
                "url": url_raw,
                "static_error_count": len(entry_errors),
                "static_warning_count": len(entry_warnings),
                "static_errors": entry_errors,
                "static_warnings": entry_warnings,
                "live_web_status": "PENDING_LIVE_WEB_VERIFY",
                "search_query": search_query,
            }
        )

    # Global duplicate checks
    dup_titles = {t: ks for t, ks in titles_map.items() if len(ks) > 1}
    for t, ks in sorted(dup_titles.items()):
        errors.append({"category": "duplicate_title", "keys": ks, "message": f"Duplicate normalized title across {ks}: '{t[:80]}'"})

    dup_dois = {d: ks for d, ks in dois_map.items() if len(ks) > 1}
    for d, ks in sorted(dup_dois.items()):
        errors.append({"category": "duplicate_doi", "keys": ks, "message": f"Duplicate DOI '{d}' across {ks}"})

    dup_arxiv = {a: ks for a, ks in arxiv_map.items() if len(ks) > 1}
    for a, ks in sorted(dup_arxiv.items()):
        errors.append({"category": "duplicate_arxiv", "keys": ks, "message": f"Duplicate arXiv ID '{a}' across {ks}"})

    # Near-duplicate title warnings (Jaccard >= 0.85)
    near_dups: list[dict[str, Any]] = []
    keys_for_jacc = sorted(title_tokens.keys())
    for i_idx in range(len(keys_for_jacc)):
        k1 = keys_for_jacc[i_idx]
        s1 = title_tokens[k1]
        for j_idx in range(i_idx + 1, len(keys_for_jacc)):
            k2 = keys_for_jacc[j_idx]
            s2 = title_tokens[k2]
            inter = len(s1 & s2)
            union = len(s1 | s2)
            if union > 0 and inter / union >= 0.85 and inter < union:
                score = round(inter / union, 3)
                near_dups.append({"keys": [k1, k2], "jaccard": score})
                warnings.append(
                    {
                        "category": "near_duplicate_title",
                        "keys": [k1, k2],
                        "jaccard": score,
                        "message": f"Near-duplicate titles (Jaccard={score}) between {k1} and {k2}",
                    }
                )

    status = "FAIL" if errors else "PASS"
    report = {
        "status": status,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bib_path": str(bib_path),
        "summary": {
            "entry_count": len(entries),
            "error_count": len(errors),
            "warning_count": len(warnings),
            "duplicate_titles": len(dup_titles),
            "duplicate_dois": len(dup_dois),
            "duplicate_arxiv_ids": len(dup_arxiv),
            "near_duplicate_titles": len(near_dups),
        },
        "duplicates": {
            "titles": dup_titles,
            "dois": dup_dois,
            "arxiv_ids": dup_arxiv,
            "near_duplicate_titles": near_dups,
        },
        "errors": errors,
        "warnings": warnings,
        "verification_checklist": checklist,
    }
    return report, (1 if errors else 0)


def render_markdown_checklist(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# BibTeX Integrity & Live Web Verification Checklist",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Bib file:** `{report['bib_path']}`",
    ]
    if report["status"] == "dry_run_missing_bib":
        lines.append("- **Note:** `.bib` file not yet created (dry-run mode).")
        return "\n".join(lines) + "\n"

    s = report["summary"]
    lines.extend(
        [
            f"- **Generated (UTC):** `{report['generated_utc']}`",
            f"- **Entries:** {s['entry_count']} | **Errors:** {s['error_count']} | **Warnings:** {s['warning_count']}",
            f"- **Duplicates:** titles={s['duplicate_titles']}, dois={s['duplicate_dois']}, arXiv={s['duplicate_arxiv_ids']}, near-dup={s['near_duplicate_titles']}",
            "",
        ]
    )

    if report["errors"]:
        lines.extend(["## Static Errors", ""])
        for err in report["errors"]:
            where = f"`{err.get('key', '?')}` L{err.get('line', '?')}" if "key" in err else f"`{err.get('keys', '')}`"
            lines.append(f"- [ ] **[{err['category']}]** ({where}): {err['message']}")
        lines.append("")

    if report["warnings"]:
        lines.extend(["## Static Warnings", ""])
        for warn in report["warnings"]:
            where = f"`{warn.get('key', '?')}` L{warn.get('line', '?')}" if "key" in warn else f"`{warn.get('keys', '')}`"
            lines.append(f"- [ ] **[{warn['category']}]** ({where}): {warn['message']}")
        lines.append("")

    lines.extend(
        [
            "## Per-Citation Live `search_web` Verification Table",
            "",
            "| Verified | Key | Type | Year | Title | Authors | Venue | arXiv / DOI | Static Flags |",
            "| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for item in report["verification_checklist"]:
        id_parts = []
        if item["arxiv_id"]:
            id_parts.append(f"arXiv:{item['arxiv_id']}")
        if item["doi"]:
            id_parts.append(f"doi:{item['doi']}")
        id_str = "; ".join(id_parts) or (item["url"] or "—")
        flags = f"E:{item['static_error_count']} W:{item['static_warning_count']}"
        esc = lambda x: str(x).replace("|", "\\|")
        lines.append(
            f"| [ ] | `{esc(item['key'])}` | `{esc(item['entry_type'])}` | {esc(item['year'])} | "
            f"{esc(item['title'])} | {esc(item['authors'])} | {esc(item['venue'])} | {esc(id_str)} | `{flags}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check BibTeX integrity and generate a live verification checklist.")
    parser.add_argument("--bib", type=Path, default=Path("/Users/gavin/Desktop/deducing/paper/references.bib"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors.")
    args = parser.parse_args(argv)

    report, exit_code = audit_bib_file(args.bib)
    if args.strict and report.get("warnings"):
        exit_code = 1
        report["status"] = "FAIL"

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_checklist(report), encoding="utf-8")

    if report["status"] == "dry_run_missing_bib":
        print(f"[DRY-RUN] bib file not found: {args.bib}")
        return 0

    s = report["summary"]
    print(
        f"[{report['status']}] entries={s['entry_count']} errors={s['error_count']} warnings={s['warning_count']} | "
        f"dup_titles={s['duplicate_titles']} dup_dois={s['duplicate_dois']} dup_arxiv={s['duplicate_arxiv_ids']} "
        f"near_dup={s['near_duplicate_titles']}"
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
