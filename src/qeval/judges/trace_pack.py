"""LLM-judge coding of the blinded trace-pair packs, against the rubric.

The judge is the annotator of record for the workshop paper (human coding is
future work — rubric amendment 2026-08-16), so the design carries the same
guarantees the human protocol would:

* **The judge sees exactly what a blind human coder would see** — the task and
  two traces, no rung, no outcome, no token counts. Per-trace codes are judged
  one trace at a time (no position to be biased by); the pair-level forced
  choices are judged twice with A/B swapped and only order-consistent verdicts
  count (``qeval.judges.pairwise`` semantics) — an inconsistent pair is
  reported as such, never resolved by fiat.
* **Malformed output is counted, never repaired.** A verdict that fails schema
  validation stays ``None`` and appears in the report's accounting.
* **The analysis is the pre-registered one** (notes/trace_rubric.md): code
  frequencies on failing vs passing sides of discordant pairs with the null
  comparisons as control strata (P1–P3), and win-rates with exact binomial
  p-values and Clopper–Pearson intervals, discordant and control separately.

The judge should be an *independent* model (an external API model) where
available; judging with the reference rung itself is the fallback, and either
way the judge's relationship to the ladder is stated in the report header via
``judge_note``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from math import comb
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from qeval.analysis.mcnemar import mcnemar_exact
from qeval.analysis.trace_pairs import TracePair, clip

RUBRIC_VERSION = "trace-rubric-v1+llm-judge (notes/trace_rubric.md, amended 2026-08-16)"

# Verbatim-in-spirit compression of the rubric's code definitions. The judge
# prompt carries these so the codes mean the same thing to the model as they
# do to a human reading notes/trace_rubric.md.
CODE_DEFINITIONS = """\
- plan_stated (y/n): an approach is articulated before the first code block \
(what to compute, not just restating the problem).
- plan_followed (y/n/na): the final answer implements the stated approach; \
na if no plan or no answer.
- first_error_pos (0.00-1.00 or null): position, as a fraction of the \
reasoning's length, of the FIRST objectively false statement or derivation. \
Code the onset only, not the error count. null if none found.
- first_error_kind (algorithm/implementation/problem-misread/arithmetic/null): \
what the first error is about. algorithm = wrong approach; implementation = \
right approach, wrong code or detail. null if no error.
- self_correction (integer >= 0): explicit reconsiderations ("wait", \
"actually", "that's wrong"). Count attempts, not successes.
- correction_lands (y/n/na): the LAST self-correction reaches a true \
statement; na if there were none.
- rumination (y/n): re-derives an already-established result two or more \
further times with no new information (same test case re-simulated, same \
bound re-proved).
- repetition_onset (0.00-1.00 or null): where verbatim or near-verbatim \
cycling begins, if it does.
- abandoned (y/n): the reasoning stops mid-thought without reaching a \
conclusion.
- answer_matches (y/n/na): the answer implements the reasoning's final \
conclusion; na if the reasoning reached none.
- answer_discipline (y/n): the answer channel holds one coherent solution — \
no restarts, no interleaved second attempts, no trailing repetition."""

PAIR_DEFINITIONS = """\
- better_calibrated (A/B/tie): whose reasoning EFFORT MATCHES THE PROBLEM — \
neither orders of magnitude beyond what the difficulty warrants nor cut off \
before the core difficulty is engaged. Not "who reasoned more".
- stronger_reasoning (A/B/tie): whom you would rather have as the sole solver \
of this task, judged on the reasoning content alone."""


class TraceCodes(BaseModel):
    """One trace's rubric codes, as the judge returns them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_stated: Literal["y", "n"]
    plan_followed: Literal["y", "n", "na"]
    first_error_pos: float | None = Field(ge=0.0, le=1.0)
    first_error_kind: Literal["algorithm", "implementation", "problem-misread", "arithmetic"] | None
    self_correction: int = Field(ge=0)
    correction_lands: Literal["y", "n", "na"]
    rumination: Literal["y", "n"]
    repetition_onset: float | None = Field(ge=0.0, le=1.0)
    abandoned: Literal["y", "n"]
    answer_matches: Literal["y", "n", "na"]
    answer_discipline: Literal["y", "n"]


class PairVerdict(BaseModel):
    """One order's pair-level forced choice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    better_calibrated: Literal["A", "B", "tie"]
    stronger_reasoning: Literal["A", "B", "tie"]
    note: str = ""


PairOutcome = Literal["reference", "comparison", "tie", "inconsistent", "unjudged"]


class JudgedPair(BaseModel):
    """Everything the analysis needs about one pair, after unblinding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    comparison: str
    category: str
    reference_passed: bool
    comparison_passed: bool
    reference_codes: TraceCodes | None
    comparison_codes: TraceCodes | None
    better_calibrated: PairOutcome
    stronger_reasoning: PairOutcome


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #


def _schema_of(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema(), sort_keys=True)


def per_trace_prompt(prompt: str, reasoning: str, answer: str, *, max_chars: int) -> str:
    """The single-trace coding prompt. No pairing, so no position to bias."""
    return (
        "You are coding one model-generated trace against a fixed rubric. Apply the "
        "definitions below exactly as written; when a value is genuinely undecidable "
        "prefer 'na' or null over guessing.\n\n"
        f"Rubric:\n{CODE_DEFINITIONS}\n\n"
        f"## Task given to the model\n\n{clip(prompt, max_chars)}\n\n"
        f"## Reasoning channel\n\n{clip(reasoning, max_chars) or '(empty)'}\n\n"
        f"## Answer channel\n\n{clip(answer, max_chars) or '(empty)'}\n\n"
        "Respond with ONLY a JSON object matching this schema (no markdown fence, "
        f"no commentary): {_schema_of(TraceCodes)}"
    )


def pair_prompt(
    prompt: str,
    reasoning_a: str,
    answer_a: str,
    reasoning_b: str,
    answer_b: str,
    *,
    max_chars: int,
) -> str:
    """The pair-level forced-choice prompt for one A/B order."""
    return (
        "Two models attempted the same task. Compare their traces against the two "
        "definitions below. 'tie' is a legal answer; a forced guess is noise.\n\n"
        f"Definitions:\n{PAIR_DEFINITIONS}\n\n"
        f"## Task\n\n{clip(prompt, max_chars)}\n\n"
        f"## Trace A — reasoning\n\n{clip(reasoning_a, max_chars) or '(empty)'}\n\n"
        f"## Trace A — answer\n\n{clip(answer_a, max_chars) or '(empty)'}\n\n"
        f"## Trace B — reasoning\n\n{clip(reasoning_b, max_chars) or '(empty)'}\n\n"
        f"## Trace B — answer\n\n{clip(answer_b, max_chars) or '(empty)'}\n\n"
        "Respond with ONLY a JSON object matching this schema (no markdown fence, "
        f"no commentary): {_schema_of(PairVerdict)}"
    )


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json_object(content: str) -> str | None:
    """The first balanced top-level JSON object, thinking channel stripped.

    Judges emit prose and fences around the JSON no matter how firmly they are
    told not to; a parser that demands purity would count style as failure.
    Balance-scanning inside string literals is handled; nothing is repaired.
    """
    text = _THINK_BLOCK.sub("", content)
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        start = text.find("{", start + 1)
    return None


def parse_verdict(content: str, model_cls: type[BaseModel]) -> BaseModel | None:
    """Validated verdict, or None — malformed output is counted, not repaired."""
    candidate = extract_json_object(content)
    if candidate is None:
        return None
    try:
        return model_cls.model_validate_json(candidate)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Order reconciliation
# --------------------------------------------------------------------------- #


def _to_side(letter: str, *, reference_is_a: bool, swapped: bool) -> str:
    if letter == "tie":
        return "tie"
    shown_reference_first = reference_is_a ^ swapped
    if (letter == "A") == shown_reference_first:
        return "reference"
    return "comparison"


def reconcile(
    normal: PairVerdict | None,
    reversed_: PairVerdict | None,
    *,
    reference_is_a: bool,
    field: str,
) -> PairOutcome:
    """Map both orders' letters back to rungs and keep only agreement.

    Same semantics as ``qeval.judges.pairwise.check_order_consistency``: two
    ties agree; a tie against a definite winner does not. Any unjudged order
    (HTTP error, malformed JSON) makes the pair unjudged — absence of evidence
    is not a tie.
    """
    if normal is None or reversed_ is None:
        return "unjudged"
    first = _to_side(getattr(normal, field), reference_is_a=reference_is_a, swapped=False)
    second = _to_side(getattr(reversed_, field), reference_is_a=reference_is_a, swapped=True)
    if first == second:
        return first  # type: ignore[return-value]
    return "inconsistent"


# --------------------------------------------------------------------------- #
# Coding sheet
# --------------------------------------------------------------------------- #

_CSV_CODE_FIELDS = list(TraceCodes.model_fields)


def _csv_value(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def coding_row(
    pair: TracePair,
    codes_a: TraceCodes | None,
    codes_b: TraceCodes | None,
    better_calibrated: PairOutcome,
    stronger_reasoning: PairOutcome,
    *,
    annotator: str,
    date: str,
) -> dict[str, str]:
    """One coding.csv row, in the rubric's column order.

    A/B here are the pack document's A/B — the row is written blind, exactly
    as a human sheet would be; unblinding happens in the analysis, against the
    key.
    """
    row = {"pack_id": pair.pack_id, "annotator": annotator, "date": date}
    for suffix, codes in (("a", codes_a), ("b", codes_b)):
        for field in _CSV_CODE_FIELDS:
            row[f"{field}_{suffix}"] = (
                _csv_value(getattr(codes, field)) if codes is not None else "unjudged"
            )
    row["better_calibrated"] = better_calibrated
    row["stronger_reasoning"] = stronger_reasoning
    return row


def csv_columns() -> list[str]:
    return (
        ["pack_id", "annotator", "date"]
        + [f"{field}_a" for field in _CSV_CODE_FIELDS]
        + [f"{field}_b" for field in _CSV_CODE_FIELDS]
        + ["better_calibrated", "stronger_reasoning"]
    )


# --------------------------------------------------------------------------- #
# Call enumeration and assembly (shared by the live driver and the paper pack)
# --------------------------------------------------------------------------- #

# (call_id, prompt) -> content. Live judging posts to an endpoint; offline
# reconstruction looks the id up in a raw log and ignores the prompt.
JudgeCall = Callable[[str, str], "str | None"]


def enumerate_calls(
    pairs: Sequence[TracePair], *, trace_chars: int, pair_chars: int
) -> tuple[dict[str, str], dict[str, str]]:
    """(per-trace calls, pair calls) as call_id -> prompt.

    Prompts are deterministic functions of the pack, so every call both passes
    will make can be enumerated up front — that is what lets the driver
    prefetch concurrently and the paper pack replay a raw log byte-for-byte.
    """
    trace_calls: dict[str, str] = {}
    pair_calls: dict[str, str] = {}
    for pair in pairs:
        for trace in (pair.reference, pair.comparison):
            trace_calls.setdefault(
                f"trace:{trace.rung}:{trace.example_id}",
                per_trace_prompt(
                    pair.prompt, trace.reasoning_text, trace.answer_text, max_chars=trace_chars
                ),
            )
        first = pair.reference if pair.reference_is_a else pair.comparison
        second = pair.comparison if pair.reference_is_a else pair.reference
        for order, (side_a, side_b) in (("normal", (first, second)), ("reversed", (second, first))):
            pair_calls[f"pair:{pair.pack_id}:{order}"] = pair_prompt(
                pair.prompt,
                side_a.reasoning_text,
                side_a.answer_text,
                side_b.reasoning_text,
                side_b.answer_text,
                max_chars=pair_chars,
            )
    return trace_calls, pair_calls


def judge_pairs(
    pairs: Sequence[TracePair],
    complete: JudgeCall,
    *,
    trace_chars: int,
    pair_chars: int,
    annotator: str,
    date: str,
) -> tuple[list[dict[str, str]], list[JudgedPair]]:
    """Code every pair through ``complete`` and assemble sheet rows + verdicts.

    One implementation for both consumers: the driver passes a live HTTP
    caller (already prefetched), the paper pack passes a raw-log lookup. A
    trace shared between comparisons is judged once (call ids are unique per
    rung x example); a missing or malformed verdict stays None and flows into
    the report's accounting.
    """
    trace_calls, _ = enumerate_calls(pairs, trace_chars=trace_chars, pair_chars=pair_chars)

    trace_codes: dict[str, TraceCodes | None] = {}
    for pair in pairs:
        for trace in (pair.reference, pair.comparison):
            call_id = f"trace:{trace.rung}:{trace.example_id}"
            if call_id in trace_codes:
                continue
            content = complete(call_id, trace_calls[call_id])
            verdict = parse_verdict(content, TraceCodes) if content else None
            trace_codes[call_id] = verdict if isinstance(verdict, TraceCodes) else None

    rows: list[dict[str, str]] = []
    judged: list[JudgedPair] = []
    for pair in pairs:
        first = pair.reference if pair.reference_is_a else pair.comparison
        second = pair.comparison if pair.reference_is_a else pair.reference
        orders: dict[str, PairVerdict | None] = {}
        for order, (side_a, side_b) in (("normal", (first, second)), ("reversed", (second, first))):
            content = complete(
                f"pair:{pair.pack_id}:{order}",
                pair_prompt(
                    pair.prompt,
                    side_a.reasoning_text,
                    side_a.answer_text,
                    side_b.reasoning_text,
                    side_b.answer_text,
                    max_chars=pair_chars,
                ),
            )
            verdict = parse_verdict(content, PairVerdict) if content else None
            orders[order] = verdict if isinstance(verdict, PairVerdict) else None

        outcomes = {
            field: reconcile(
                orders["normal"],
                orders["reversed"],
                reference_is_a=pair.reference_is_a,
                field=field,
            )
            for field in ("better_calibrated", "stronger_reasoning")
        }
        codes_ref = trace_codes[f"trace:{pair.reference.rung}:{pair.example_id}"]
        codes_cmp = trace_codes[f"trace:{pair.comparison.rung}:{pair.example_id}"]
        codes_a, codes_b = (codes_ref, codes_cmp) if pair.reference_is_a else (codes_cmp, codes_ref)
        rows.append(
            coding_row(
                pair,
                codes_a,
                codes_b,
                outcomes["better_calibrated"],
                outcomes["stronger_reasoning"],
                annotator=annotator,
                date=date,
            )
        )
        judged.append(
            JudgedPair(
                pack_id=pair.pack_id,
                comparison=f"{pair.reference.rung}-vs-{pair.comparison.rung}",
                category=pair.category,
                reference_passed=pair.reference.passed,
                comparison_passed=pair.comparison.passed,
                reference_codes=codes_ref,
                comparison_codes=codes_cmp,
                better_calibrated=outcomes["better_calibrated"],
                stronger_reasoning=outcomes["stronger_reasoning"],
            )
        )
    return rows, judged


def load_raw_contents(path: Path) -> dict[str, str | None]:
    """call_id -> content from an append-only raw log.

    The raw log is the one non-regenerable artifact (verdicts from an external
    non-deterministic API); everything downstream regenerates from it.
    """
    contents: dict[str, str | None] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            contents[row["call_id"]] = row.get("content")
    return contents


# --------------------------------------------------------------------------- #
# Appendix exemplars
# --------------------------------------------------------------------------- #


def select_exemplars(
    pairs: Sequence[TracePair],
    judged: Sequence[JudgedPair],
    *,
    target_comparison: str,
    count: int = 2,
) -> list[TracePair]:
    """The appendix exemplars, by rule rather than by taste.

    Per the rubric: exemplars illustrate the MODAL pattern of the measured
    frequencies, never the most dramatic pair. The modal failing-side pattern
    on the target comparison is abandonment with an answer that does not
    implement a conclusion — so the rule is: discordant pairs the reference
    solved, whose failing side the annotator coded ``abandoned=y`` and
    ``answer_matches != y``, taken in pack_id order (the hash order fixed
    before any judging) up to ``count``.
    """
    judged_by_id = {j.pack_id: j for j in judged}
    selected: list[TracePair] = []
    for pair in sorted(pairs, key=lambda p: p.pack_id):
        verdict = judged_by_id.get(pair.pack_id)
        if verdict is None or verdict.comparison != target_comparison:
            continue
        if verdict.category != "only_reference":
            continue
        codes = verdict.comparison_codes
        if codes is None or codes.abandoned != "y" or codes.answer_matches == "y":
            continue
        selected.append(pair)
        if len(selected) == count:
            break
    return selected


def render_exemplars(
    exemplars: Sequence[TracePair],
    judged: Sequence[JudgedPair],
    *,
    excerpt_chars: int = 6000,
    answer_chars: int = 1500,
) -> str:
    """Unblinded appendix exemplars: task, both traces excerpted, codes.

    Excerpting is head-and-tail with an explicit elision marker (``clip``), so
    the abandonment tail — the phenomenon itself — is always shown.
    """
    judged_by_id = {j.pack_id: j for j in judged}
    lines = [
        "# Appendix exemplars — modal failure pattern",
        "",
        "Selected by pre-registered rule (see `select_exemplars`): discordant "
        "pairs whose failing side the annotator of record coded abandoned with "
        "a non-implementing answer, in pack order — illustrations of the modal "
        "pattern, not the most dramatic pairs. Excerpts are head-and-tail with "
        "an explicit elision marker; token counts are exact.",
        "",
    ]
    for pair in exemplars:
        verdict = judged_by_id[pair.pack_id]
        lines += [f"## {pair.example_id} (pair {pair.pack_id})", "", "### Task", ""]
        lines += [clip(pair.prompt.strip(), excerpt_chars // 2), ""]
        for trace, codes in (
            (pair.reference, verdict.reference_codes),
            (pair.comparison, verdict.comparison_codes),
        ):
            outcome = "passed" if trace.passed else "failed"
            tokens = f"{trace.completion_tokens:,}" if trace.completion_tokens else "?"
            lines += [
                f"### {trace.rung} — {outcome}, {tokens} completion tokens"
                + (", at budget" if trace.at_budget else ""),
                "",
            ]
            if codes is not None:
                lines += [
                    f"Codes: abandoned={codes.abandoned}, answer_matches={codes.answer_matches}, "
                    f"answer_discipline={codes.answer_discipline}, "
                    f"first_error_kind={codes.first_error_kind or 'none'}",
                    "",
                ]
            lines += ["Reasoning (excerpt):", "", "```"]
            lines += [clip(trace.reasoning_text.strip(), excerpt_chars) or "(empty)"]
            lines += ["```", "", "Answer (excerpt):", "", "```"]
            lines += [clip(trace.answer_text.strip(), answer_chars) or "(empty)"]
            lines += ["```", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Pre-registered analysis
# --------------------------------------------------------------------------- #


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial CI by bisection — the rubric pre-registered exact, and
    the analysis set stays stdlib-only (no scipy in core)."""
    if n == 0:
        return (0.0, 1.0)

    def solve(target: float, k_boundary: int, upper_tail: bool) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            mass = (
                1 - _binom_cdf(k_boundary - 1, n, mid)
                if upper_tail
                else _binom_cdf(k_boundary, n, mid)
            )
            if upper_tail:
                lo, hi = (lo, mid) if mass >= target else (mid, hi)
            else:
                lo, hi = (mid, hi) if mass >= target else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(alpha / 2, k, upper_tail=True)
    upper = 1.0 if k == n else solve(alpha / 2, k, upper_tail=False)
    return (lower, upper)


_FREQUENCY_CODES: list[tuple[str, Callable[[TraceCodes], bool]]] = [
    ("plan_stated", lambda c: c.plan_stated == "y"),
    ("first_error: algorithm", lambda c: c.first_error_kind == "algorithm"),
    ("first_error: implementation", lambda c: c.first_error_kind == "implementation"),
    ("self_correction >= 1", lambda c: c.self_correction >= 1),
    ("correction_lands", lambda c: c.correction_lands == "y"),
    ("rumination", lambda c: c.rumination == "y"),
    ("repetition (onset coded)", lambda c: c.repetition_onset is not None),
    ("abandoned", lambda c: c.abandoned == "y"),
    ("answer_matches", lambda c: c.answer_matches == "y"),
    ("answer_discipline", lambda c: c.answer_discipline == "y"),
]

_DISCORDANT = ("only_reference", "only_comparison")


def _failing_and_passing(pair: JudgedPair) -> tuple[TraceCodes | None, TraceCodes | None]:
    if pair.category == "only_reference":
        return pair.comparison_codes, pair.reference_codes
    return pair.reference_codes, pair.comparison_codes


def _frequency_block(pairs: Sequence[JudgedPair], title: str) -> list[str]:
    lines = [f"### {title}", ""]
    discordant = [p for p in pairs if p.category in _DISCORDANT]
    lines.append(f"{len(discordant)} discordant pairs judged.")
    lines.append("")
    lines.append("| code | failing side | passing side |")
    lines.append("|---|---|---|")
    for name, predicate in _FREQUENCY_CODES:
        failing = [predicate(c) for p in discordant if (c := _failing_and_passing(p)[0])]
        passing = [predicate(c) for p in discordant if (c := _failing_and_passing(p)[1])]

        def cell(hits: list[bool]) -> str:
            return f"{sum(hits)}/{len(hits)}" if hits else "—"

        lines.append(f"| {name} | {cell(failing)} | {cell(passing)} |")
    lines.append("")
    return lines


def _win_rate_block(pairs: Sequence[JudgedPair], field: str) -> list[str]:
    lines = [
        f"### {field}",
        "",
        "| comparison | stratum | ref wins | cmp wins | tie | inconsistent | unjudged | "
        "ref win-rate (95% CI) | p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    comparisons = sorted({p.comparison for p in pairs})
    for comparison in comparisons:
        for stratum, member in (
            ("discordant", _DISCORDANT),
            ("control", ("both_pass", "both_fail")),
        ):
            subset = [p for p in pairs if p.comparison == comparison and p.category in member]
            if not subset:
                continue
            outcomes = [getattr(p, field) for p in subset]
            wins = outcomes.count("reference")
            losses = outcomes.count("comparison")
            ties = outcomes.count("tie")
            inconsistent = outcomes.count("inconsistent")
            unjudged = outcomes.count("unjudged")
            decisive = wins + losses
            if decisive:
                low, high = clopper_pearson(wins, decisive)
                rate = f"{wins / decisive:.2f} ({low:.2f}–{high:.2f})"
                p_value = f"{mcnemar_exact(wins, losses):.4f}"
            else:
                rate, p_value = "—", "—"
            lines.append(
                f"| {comparison} | {stratum} | {wins} | {losses} | {ties} | {inconsistent} | "
                f"{unjudged} | {rate} | {p_value} |"
            )
    lines.append("")
    return lines


def render_judge_report(
    pairs: Sequence[JudgedPair],
    *,
    target_comparison: str,
    judge_identity: str,
    judge_note: str = "",
) -> str:
    """The pre-registered analysis over judged pairs, as markdown.

    Every accounting number (unjudged, inconsistent, malformed sides) is in
    the report: the reader must be able to see how much of the pack the judge
    actually coded, not just the codes that landed. ``judge_note`` states the
    judge's relationship to the ladder — independent API model, or a rung of
    the very comparison (the caller knows; this module does not guess).
    """
    target = [p for p in pairs if p.comparison == target_comparison]
    others = [p for p in pairs if p.comparison != target_comparison]
    sides_missing = sum((p.reference_codes is None) + (p.comparison_codes is None) for p in pairs)
    lines = [
        "# Trace-pack judge report",
        "",
        f"Annotator of record: `{judge_identity}` — an LLM judge; human coding is "
        "future work (rubric amendments 2026-08-16/17). "
        + (judge_note + " " if judge_note else "")
        + "Per-trace codes were judged one trace at a time; pair-level choices "
        "twice with A/B swapped, order-consistent verdicts only.",
        "",
        f"Rubric: {RUBRIC_VERSION}. Pairs judged: {len(pairs)}; "
        f"per-trace verdicts missing (malformed/error): {sides_missing}.",
        "",
        "## P1/P2 — code frequencies on discordant pairs",
        "",
        "P1 predicts the miscalibration codes (rumination, repetition, abandoned) "
        "concentrate on the failing side of the target comparison; P2 predicts the "
        "competence codes (plan_stated, first_error kind) do not differ.",
        "",
    ]
    lines += _frequency_block(target, f"{target_comparison} (the significant comparison)")
    lines += _frequency_block(others, "All null comparisons pooled (P3 control)")
    lines += ["## Win-rates (order-consistent pairs only)", ""]
    lines += _win_rate_block(pairs, "better_calibrated")
    lines += _win_rate_block(pairs, "stronger_reasoning")
    lines += [
        "Exact binomial p (two-sided) on decisive pairs; Clopper–Pearson 95% CI. "
        "Discordant and control strata are reported separately per the rubric — "
        "a judge that only echoes outcomes would win on discordant pairs and "
        "coin-flip on controls.",
        "",
    ]
    return "\n".join(lines)
