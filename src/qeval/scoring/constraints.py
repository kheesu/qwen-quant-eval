"""Objectively-checkable instruction constraints (evaluation suite spec
section 9.3): required script, forbidden words, exact list-item count,
required prefix/suffix, JSON fields, character-length bands. Pure functions —
no LLM judging, per spec ("Do not use LLM judging as the primary scorer for
this subset").
"""

from __future__ import annotations

import re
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


# --------------------------------------------------------------------------- #
# IFEval verifiable-instruction checkers (project map 7.5). A focused subset of
# google-research/instruction_following_eval's instruction types, keyed by the
# upstream instruction id so the converter can pass (instruction_id, kwargs)
# through unchanged. Rows whose instruction types are NOT in this table are
# skipped by the converter (never silently partially-scored), so what runs is
# always fully checkable. Semantics mirror IFEval's own checkers.
# --------------------------------------------------------------------------- #


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _sentence_count(text: str) -> int:
    return len([s for s in re.split(r"[.!?]+", text) if s.strip()])


def _paragraph_count(text: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()])


def _relation_ok(actual: int, relation: str, target: int) -> bool:
    if relation in ("at least", "at_least"):
        return actual >= target
    if relation in ("less than", "less_than"):
        return actual < target
    if relation in ("at most", "at_most"):
        return actual <= target
    if relation in ("exactly",):
        return actual == target
    return False


def _keyword_occurrences(text: str, keyword: str) -> int:
    return len(re.findall(re.escape(keyword), text, flags=re.IGNORECASE))


def _ifeval_keywords_existence(text: str, p: dict[str, Any]) -> ConstraintResult:
    keywords = p.get("keywords") or []
    missing = [k for k in keywords if _keyword_occurrences(text, k) == 0]
    return ConstraintResult(
        "ifeval:keywords:existence", not missing, f"missing={missing}" if missing else ""
    )


def _ifeval_keywords_frequency(text: str, p: dict[str, Any]) -> ConstraintResult:
    keyword = p.get("keyword", "")
    relation = p.get("relation", "at least")
    freq = int(p.get("frequency", 1))
    actual = _keyword_occurrences(text, keyword)
    return ConstraintResult(
        "ifeval:keywords:frequency",
        _relation_ok(actual, relation, freq),
        f"{keyword!r} x{actual} {relation} {freq}",
    )


def _ifeval_forbidden_words(text: str, p: dict[str, Any]) -> ConstraintResult:
    res = check_forbidden_words(text, p.get("forbidden_words") or [])
    return ConstraintResult("ifeval:keywords:forbidden_words", res.passed, res.detail)


def _ifeval_number_words(text: str, p: dict[str, Any]) -> ConstraintResult:
    actual = _word_count(text)
    return ConstraintResult(
        "ifeval:length_constraints:number_words",
        _relation_ok(actual, p.get("relation", "at least"), int(p.get("num_words", 0))),
        f"words={actual}",
    )


def _ifeval_number_sentences(text: str, p: dict[str, Any]) -> ConstraintResult:
    actual = _sentence_count(text)
    return ConstraintResult(
        "ifeval:length_constraints:number_sentences",
        _relation_ok(actual, p.get("relation", "at least"), int(p.get("num_sentences", 0))),
        f"sentences={actual}",
    )


def _ifeval_number_paragraphs(text: str, p: dict[str, Any]) -> ConstraintResult:
    actual = _paragraph_count(text)
    return ConstraintResult(
        "ifeval:length_constraints:number_paragraphs",
        actual == int(p.get("num_paragraphs", 0)),
        f"paragraphs={actual}",
    )


def _ifeval_lowercase(text: str, p: dict[str, Any]) -> ConstraintResult:
    return ConstraintResult(
        "ifeval:change_case:english_lowercase", text == text.lower(), "no uppercase allowed"
    )


def _ifeval_uppercase(text: str, p: dict[str, Any]) -> ConstraintResult:
    return ConstraintResult(
        "ifeval:change_case:english_capital", text == text.upper(), "all caps required"
    )


def _ifeval_no_comma(text: str, p: dict[str, Any]) -> ConstraintResult:
    return ConstraintResult("ifeval:punctuation:no_comma", "," not in text, "no commas allowed")


def _ifeval_end_checker(text: str, p: dict[str, Any]) -> ConstraintResult:
    phrase = str(p.get("end_phrase", ""))
    return ConstraintResult(
        "ifeval:startend:end_checker", text.strip().endswith(phrase), f"end={phrase!r}"
    )


def _ifeval_quotation(text: str, p: dict[str, Any]) -> ConstraintResult:
    stripped = text.strip()
    ok = len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"')
    return ConstraintResult("ifeval:startend:quotation", ok, "wrap in double quotes")


def _ifeval_placeholders(text: str, p: dict[str, Any]) -> ConstraintResult:
    actual = len(re.findall(r"\[.+?\]", text))
    return ConstraintResult(
        "ifeval:detectable_content:number_placeholders",
        actual >= int(p.get("num_placeholders", 0)),
        f"placeholders={actual}",
    )


def _ifeval_postscript(text: str, p: dict[str, Any]) -> ConstraintResult:
    marker = str(p.get("postscript_marker", "P.S.")).lower()
    return ConstraintResult(
        "ifeval:detectable_content:postscript", marker in text.lower(), f"marker={marker!r}"
    )


def _ifeval_bullet_lists(text: str, p: dict[str, Any]) -> ConstraintResult:
    actual = len([ln for ln in text.splitlines() if ln.strip().startswith(("* ", "- "))])
    return ConstraintResult(
        "ifeval:detectable_format:number_bullet_lists",
        actual == int(p.get("num_bullets", 0)),
        f"bullets={actual}",
    )


_IFEVAL_CHECKERS: dict[str, Any] = {
    "ifeval:keywords:existence": _ifeval_keywords_existence,
    "ifeval:keywords:frequency": _ifeval_keywords_frequency,
    "ifeval:keywords:forbidden_words": _ifeval_forbidden_words,
    "ifeval:length_constraints:number_words": _ifeval_number_words,
    "ifeval:length_constraints:number_sentences": _ifeval_number_sentences,
    "ifeval:length_constraints:number_paragraphs": _ifeval_number_paragraphs,
    "ifeval:change_case:english_lowercase": _ifeval_lowercase,
    "ifeval:change_case:english_capital": _ifeval_uppercase,
    "ifeval:punctuation:no_comma": _ifeval_no_comma,
    "ifeval:startend:end_checker": _ifeval_end_checker,
    "ifeval:startend:quotation": _ifeval_quotation,
    "ifeval:detectable_content:number_placeholders": _ifeval_placeholders,
    "ifeval:detectable_content:postscript": _ifeval_postscript,
    "ifeval:detectable_format:number_bullet_lists": _ifeval_bullet_lists,
}

# Instruction ids (without the "ifeval:" prefix) this harness can score. The
# IFEval converter skips any row that uses an id outside this set.
IFEVAL_SUPPORTED_INSTRUCTIONS: frozenset[str] = frozenset(
    k[len("ifeval:") :] for k in _IFEVAL_CHECKERS
)


def check_all_constraints(text: str, constraints: list[dict[str, Any]]) -> list[ConstraintResult]:
    results = []
    for constraint in constraints:
        constraint_type = constraint["type"]
        checker = _CHECKERS.get(constraint_type)
        if checker is not None:
            results.append(checker(text, constraint))
            continue
        ifeval_checker = _IFEVAL_CHECKERS.get(constraint_type)
        if ifeval_checker is not None:
            results.append(ifeval_checker(text, constraint))
            continue
        results.append(
            ConstraintResult(constraint_type, False, f"unknown constraint type '{constraint_type}'")
        )
    return results
