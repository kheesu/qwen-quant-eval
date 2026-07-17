"""Objectively-checkable instruction constraints (evaluation suite spec
section 9.3): required script, forbidden words, exact list-item count,
required prefix/suffix, JSON fields, character-length bands. Pure functions —
no LLM judging, per spec ("Do not use LLM judging as the primary scorer for
this subset").
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

_SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "han": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "hangul": [(0xAC00, 0xD7A3), (0x1100, 0x11FF)],
    "hiragana_katakana": [(0x3040, 0x30FF)],
    "latin": [(0x0041, 0x007A)],
}


@dataclass(frozen=True)
class ConstraintResult:
    constraint_type: str
    passed: bool
    detail: str = ""


def check_required_script(text: str, script: str) -> ConstraintResult:
    ranges = _SCRIPT_RANGES.get(script)
    if ranges is None:
        return ConstraintResult("required_script", False, f"unknown script '{script}'")
    normalized = unicodedata.normalize("NFKC", text)
    has_script = any(
        any(lo <= ord(ch) <= hi for lo, hi in ranges) for ch in normalized if not ch.isspace()
    )
    return ConstraintResult("required_script", has_script, f"script={script}")


def check_forbidden_words(text: str, forbidden: list[str]) -> ConstraintResult:
    lowered = text.lower()
    found = [w for w in forbidden if w.lower() in lowered]
    return ConstraintResult("forbidden_words", not found, f"found={found}" if found else "")


def check_list_item_count(text: str, expected_count: int, marker: str = "-") -> ConstraintResult:
    count = sum(1 for line in text.splitlines() if line.strip().startswith(marker))
    return ConstraintResult(
        "list_item_count", count == expected_count, f"expected={expected_count} actual={count}"
    )


def check_prefix_suffix(text: str, prefix: str | None, suffix: str | None) -> ConstraintResult:
    stripped = text.strip()
    ok = True
    detail_parts = []
    if prefix is not None:
        ok = ok and stripped.startswith(prefix)
        detail_parts.append(f"prefix={prefix!r}")
    if suffix is not None:
        ok = ok and stripped.endswith(suffix)
        detail_parts.append(f"suffix={suffix!r}")
    return ConstraintResult("prefix_suffix", ok, ", ".join(detail_parts))


def check_char_length_band(text: str, min_chars: int, max_chars: int) -> ConstraintResult:
    length = len(text.strip())
    ok = min_chars <= length <= max_chars
    return ConstraintResult(
        "char_length_band", ok, f"length={length} band=[{min_chars},{max_chars}]"
    )


_CHECKERS = {
    "required_script": lambda text, params: check_required_script(text, params["script"]),
    "forbidden_words": lambda text, params: check_forbidden_words(text, params["words"]),
    "list_item_count": lambda text, params: check_list_item_count(
        text, params["count"], params.get("marker", "-")
    ),
    "prefix_suffix": lambda text, params: check_prefix_suffix(
        text, params.get("prefix"), params.get("suffix")
    ),
    "char_length_band": lambda text, params: check_char_length_band(
        text, params["min_chars"], params["max_chars"]
    ),
}


def check_all_constraints(text: str, constraints: list[dict[str, Any]]) -> list[ConstraintResult]:
    results = []
    for constraint in constraints:
        constraint_type = constraint["type"]
        checker = _CHECKERS.get(constraint_type)
        if checker is None:
            results.append(
                ConstraintResult(
                    constraint_type, False, f"unknown constraint type '{constraint_type}'"
                )
            )
            continue
        results.append(checker(text, constraint))
    return results
