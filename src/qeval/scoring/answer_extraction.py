"""Answer extraction for math/multiple-choice benchmarks (evaluation suite
spec sections 8.1, 8.3). Pure functions, no model calls.
"""

from __future__ import annotations

import re

_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")
_LETTER_ANSWER = re.compile(r"\b([A-J])\b")
_FINAL_ANSWER_LINE = re.compile(r"(?i)final answer\s*[:=]\s*(.+)")
_TRAILING_INT = re.compile(r"-?\d+")


def extract_boxed_answer(text: str) -> str | None:
    matches = _BOXED.findall(text)
    return matches[-1].strip() if matches else None


def extract_final_answer_line(text: str) -> str | None:
    matches = _FINAL_ANSWER_LINE.findall(text)
    return matches[-1].strip() if matches else None


def extract_integer_answer(text: str) -> int | None:
    """Prefers a boxed or 'final answer:' value; falls back to the last
    integer literal in the text, matching AIME-style responses (spec 8.3:
    boxed answers, plain integers, explanatory final lines)."""
    for candidate in (extract_boxed_answer(text), extract_final_answer_line(text)):
        if candidate is not None:
            match = _TRAILING_INT.search(candidate)
            if match:
                return int(match.group())
    all_ints = _TRAILING_INT.findall(text)
    return int(all_ints[-1]) if all_ints else None


def extract_letter_answer(text: str, num_choices: int) -> str | None:
    """Extracts a single multiple-choice letter (A..). Prefers a boxed or
    'final answer:' value; falls back to the last standalone capital letter
    within the valid range."""
    valid_letters = {chr(ord("A") + i) for i in range(num_choices)}
    for candidate in (extract_boxed_answer(text), extract_final_answer_line(text)):
        if candidate:
            match = _LETTER_ANSWER.search(candidate.strip().upper())
            if match and match.group(1) in valid_letters:
                return match.group(1)
    matches = [m for m in _LETTER_ANSWER.findall(text.upper()) if m in valid_letters]
    return matches[-1] if matches else None


def normalize_numeric_answer(value: str) -> str:
    """Modular/whitespace/leading-zero normalization for numeric answers
    (spec 8.3: 'modular answer normalization where required')."""
    stripped = value.strip().lstrip("+")
    if stripped.lstrip("-").isdigit():
        return str(int(stripped))
    return stripped
