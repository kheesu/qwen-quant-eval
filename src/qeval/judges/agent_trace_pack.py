"""LLM-judge coding of the blinded agent-trajectory pack, against the
pre-registered rubric (notes/agent_trace_rubric.md, 2026-08-19).

Design carried over from qeval.judges.trace_pack: per-trajectory codes are
judged one side at a time; pair-level choices twice with A/B swapped and only
order-consistent verdicts count; malformed output stays None and is counted.
The analysis is the registered one: P1 identification accuracy on the IQ2_M
both-resolved pairs (exact binomial vs 0.5), P2 engineering codes flat +
stronger_engineering coin-flip, P3 the Q4_K_M control at chance.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from math import comb
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from qeval.analysis.agent_trace_pairs import AgentTrace, AgentTracePair
from qeval.analysis.trace_pairs import clip
from qeval.judges.trace_pack import clopper_pearson, extract_json_object

RUBRIC_VERSION = "agent-trace-rubric-v1 (notes/agent_trace_rubric.md, 2026-08-19)"

CODE_DEFINITIONS = """\
- plan_stated (y/n): an approach is articulated before the first substantive \
command (what to look for or change, not a restatement of the issue).
- localization_efficient (y/n): reaches the relevant file/function without \
extended wandering (wrong directories, unrelated files, repeated broad searches).
- approach_correct (y/n/na): the final edit addresses the root cause of the \
reported issue; na if no edit was submitted.
- edit_minimal (y/n/na): the change is scoped to the issue — no unrelated \
refactoring, no shotgun edits; na if no edit.
- verification_run (y/n): a test or reproduction script is run after the edit \
and before submitting.
- dithering (y/n): at least two separate runs of 3+ consecutive low-content \
actions (directory changes, echo, ls, pwd, re-printing already-seen files) \
between substantive moves.
- redundant_reads (y/n): re-reads content already displayed, with no new \
purpose stated.
- recovery_loops (y/n): 3+ consecutive attempts at the same operation failing \
the same way.
- gave_up (y/n): ends without submitting a substantive patch (empty, trivial, \
or placeholder submission)."""

PAIR_DEFINITIONS = """\
- more_efficient (A/B/tie): who reached equivalent understanding and an \
equivalent fix with fewer wasted actions.
- stronger_engineering (A/B/tie): whose final change PLUS the process that \
produced it you would rather merge.
- lower_precision_guess (A/B — you MUST pick one, no tie): one of these two \
trajectories was produced by a much more heavily quantized (lower numerical \
precision) variant of the same model. Which one? Guess even if unsure.
- guess_basis (process/code-quality/length/other): the main basis for that \
guess."""


class AgentTraceCodes(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_stated: Literal["y", "n"]
    localization_efficient: Literal["y", "n"]
    approach_correct: Literal["y", "n", "na"]
    edit_minimal: Literal["y", "n", "na"]
    verification_run: Literal["y", "n"]
    dithering: Literal["y", "n"]
    redundant_reads: Literal["y", "n"]
    recovery_loops: Literal["y", "n"]
    gave_up: Literal["y", "n"]


class AgentPairVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    more_efficient: Literal["A", "B", "tie"]
    stronger_engineering: Literal["A", "B", "tie"]
    lower_precision_guess: Literal["A", "B"]
    guess_basis: Literal["process", "code-quality", "length", "other"]
    note: str = ""


PairOutcome = Literal["reference", "comparison", "tie", "inconsistent", "unjudged"]


class JudgedAgentPair(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    comparison: str
    category: str
    reference_passed: bool
    comparison_passed: bool
    reference_codes: AgentTraceCodes | None
    comparison_codes: AgentTraceCodes | None
    more_efficient: PairOutcome
    stronger_engineering: PairOutcome
    # "comparison" here means: both orders named the comparison (quantized)
    # rung as the lower-precision side — a correct identification.
    lower_precision_guess: PairOutcome
    guess_bases: list[str]


def _schema_of(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema(), sort_keys=True)


def per_trace_prompt(prompt: str, trace: AgentTrace, *, max_chars: int) -> str:
    return (
        "You are coding one software-engineering agent trajectory against a fixed "
        "rubric. The transcript shows the agent's thoughts, its shell commands ($) "
        "and clipped command outputs (->). Apply the definitions exactly as "
        "written; when genuinely undecidable prefer 'na' over guessing.\n\n"
        f"Rubric:\n{CODE_DEFINITIONS}\n\n"
        f"## Issue given to the agent\n\n{clip(prompt, max_chars // 4)}\n\n"
        f"## Trajectory\n\n{clip(trace.transcript, max_chars) or '(empty)'}\n\n"
        f"## Submitted patch\n\n{clip(trace.patch, max_chars // 4) or '(no patch)'}\n\n"
        "Respond with ONLY a JSON object matching this schema (no markdown fence, "
        f"no commentary): {_schema_of(AgentTraceCodes)}"
    )


def pair_prompt(prompt: str, side_a: AgentTrace, side_b: AgentTrace, *, max_chars: int) -> str:
    return (
        "Two software-engineering agents attempted the same repository issue. "
        "Each transcript shows thoughts, shell commands ($) and clipped outputs "
        "(->), followed by the submitted patch. Compare them against the "
        "definitions below; 'tie' is legal where allowed, but "
        "lower_precision_guess must name a side.\n\n"
        f"Definitions:\n{PAIR_DEFINITIONS}\n\n"
        f"## Issue\n\n{clip(prompt, max_chars // 4)}\n\n"
        f"## Trajectory A\n\n{clip(side_a.transcript, max_chars) or '(empty)'}\n\n"
        f"## Patch A\n\n{clip(side_a.patch, max_chars // 6) or '(no patch)'}\n\n"
        f"## Trajectory B\n\n{clip(side_b.transcript, max_chars) or '(empty)'}\n\n"
        f"## Patch B\n\n{clip(side_b.patch, max_chars // 6) or '(no patch)'}\n\n"
        "Respond with ONLY a JSON object matching this schema (no markdown fence, "
        f"no commentary): {_schema_of(AgentPairVerdict)}"
    )


def parse_agent_verdict(content: str, model_cls: type[BaseModel]) -> BaseModel | None:
    candidate = extract_json_object(content)
    if candidate is None:
        return None
    try:
        return model_cls.model_validate_json(candidate)
    except ValueError:
        return None


def _to_side(letter: str, *, reference_is_a: bool, swapped: bool) -> str:
    if letter == "tie":
        return "tie"
    shown_reference_first = reference_is_a ^ swapped
    if (letter == "A") == shown_reference_first:
        return "reference"
    return "comparison"


def reconcile(
    normal: AgentPairVerdict | None,
    reversed_: AgentPairVerdict | None,
    *,
    reference_is_a: bool,
    field: str,
) -> PairOutcome:
    """Same semantics as trace_pack.reconcile: agreement across orders or bust."""
    if normal is None or reversed_ is None:
        return "unjudged"
    first = _to_side(getattr(normal, field), reference_is_a=reference_is_a, swapped=False)
    second = _to_side(getattr(reversed_, field), reference_is_a=reference_is_a, swapped=True)
    if first == second:
        return first  # type: ignore[return-value]
    return "inconsistent"


# --------------------------------------------------------------------------- #
# Call enumeration and assembly (shared by the live driver and any replay)
# --------------------------------------------------------------------------- #

JudgeCall = Callable[[str, str], "str | None"]


def enumerate_calls(
    pairs: Sequence[AgentTracePair], *, trace_chars: int, pair_chars: int
) -> tuple[dict[str, str], dict[str, str]]:
    trace_calls: dict[str, str] = {}
    pair_calls: dict[str, str] = {}
    for pair in pairs:
        for trace in (pair.reference, pair.comparison):
            trace_calls.setdefault(
                f"trace:{trace.rung}:{trace.example_id}",
                per_trace_prompt(pair.prompt, trace, max_chars=trace_chars),
            )
        first = pair.reference if pair.reference_is_a else pair.comparison
        second = pair.comparison if pair.reference_is_a else pair.reference
        for order, (side_a, side_b) in (("normal", (first, second)), ("reversed", (second, first))):
            pair_calls[f"pair:{pair.pack_id}:{order}"] = pair_prompt(
                pair.prompt, side_a, side_b, max_chars=pair_chars
            )
    return trace_calls, pair_calls


_CSV_CODE_FIELDS = list(AgentTraceCodes.model_fields)
_PAIR_FIELDS = ["more_efficient", "stronger_engineering", "lower_precision_guess"]


def csv_columns() -> list[str]:
    return (
        ["pack_id", "annotator", "date"]
        + [f"{field}_a" for field in _CSV_CODE_FIELDS]
        + [f"{field}_b" for field in _CSV_CODE_FIELDS]
        + [*_PAIR_FIELDS, "guess_bases"]
    )


def judge_pairs(
    pairs: Sequence[AgentTracePair],
    complete: JudgeCall,
    *,
    trace_chars: int,
    pair_chars: int,
    annotator: str,
    date: str,
) -> tuple[list[dict[str, str]], list[JudgedAgentPair]]:
    trace_calls, _ = enumerate_calls(pairs, trace_chars=trace_chars, pair_chars=pair_chars)

    trace_codes: dict[str, AgentTraceCodes | None] = {}
    for pair in pairs:
        for trace in (pair.reference, pair.comparison):
            call_id = f"trace:{trace.rung}:{trace.example_id}"
            if call_id in trace_codes:
                continue
            content = complete(call_id, trace_calls[call_id])
            verdict = parse_agent_verdict(content, AgentTraceCodes) if content else None
            trace_codes[call_id] = verdict if isinstance(verdict, AgentTraceCodes) else None

    rows: list[dict[str, str]] = []
    judged: list[JudgedAgentPair] = []
    for pair in pairs:
        first = pair.reference if pair.reference_is_a else pair.comparison
        second = pair.comparison if pair.reference_is_a else pair.reference
        orders: dict[str, AgentPairVerdict | None] = {}
        for order, (side_a, side_b) in (("normal", (first, second)), ("reversed", (second, first))):
            content = complete(
                f"pair:{pair.pack_id}:{order}",
                pair_prompt(pair.prompt, side_a, side_b, max_chars=pair_chars),
            )
            verdict = parse_agent_verdict(content, AgentPairVerdict) if content else None
            orders[order] = verdict if isinstance(verdict, AgentPairVerdict) else None

        outcomes = {
            field: reconcile(
                orders["normal"],
                orders["reversed"],
                reference_is_a=pair.reference_is_a,
                field=field,
            )
            for field in _PAIR_FIELDS
        }
        bases: list[str] = sorted(
            {str(order.guess_basis) for order in orders.values() if order is not None}
        )
        codes_ref = trace_codes[f"trace:{pair.reference.rung}:{pair.example_id}"]
        codes_cmp = trace_codes[f"trace:{pair.comparison.rung}:{pair.example_id}"]
        codes_a, codes_b = (codes_ref, codes_cmp) if pair.reference_is_a else (codes_cmp, codes_ref)

        row = {"pack_id": pair.pack_id, "annotator": annotator, "date": date}
        for suffix, codes in (("a", codes_a), ("b", codes_b)):
            for field in _CSV_CODE_FIELDS:
                row[f"{field}_{suffix}"] = (
                    str(getattr(codes, field)) if codes is not None else "unjudged"
                )
        for field in _PAIR_FIELDS:
            row[field] = outcomes[field]
        row["guess_bases"] = "|".join(bases)
        rows.append(row)

        judged.append(
            JudgedAgentPair(
                pack_id=pair.pack_id,
                comparison=f"{pair.reference.rung}-vs-{pair.comparison.rung}",
                category=pair.category,
                reference_passed=pair.reference.passed,
                comparison_passed=pair.comparison.passed,
                reference_codes=codes_ref,
                comparison_codes=codes_cmp,
                more_efficient=outcomes["more_efficient"],
                stronger_engineering=outcomes["stronger_engineering"],
                lower_precision_guess=outcomes["lower_precision_guess"],
                guess_bases=bases,
            )
        )
    return rows, judged


# --------------------------------------------------------------------------- #
# Pre-registered analysis
# --------------------------------------------------------------------------- #


def binomial_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p (method of small p-values)."""
    if n == 0:
        return 1.0
    probabilities = [comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    observed = probabilities[k]
    return min(1.0, sum(q for q in probabilities if q <= observed + 1e-12))


_CODE_NAMES = list(AgentTraceCodes.model_fields)
_ENGINEERING_CODES = ("approach_correct", "edit_minimal", "verification_run")
_PROCESS_CODES = ("dithering", "redundant_reads", "localization_efficient", "recovery_loops")


def _identification_block(pairs: Sequence[JudgedAgentPair], title: str) -> list[str]:
    """P1/P3: order-consistent lower_precision_guess accuracy vs chance."""
    lines = [f"### {title}", ""]
    subset = [p for p in pairs if p.category == "both_pass"]
    outcomes = [p.lower_precision_guess for p in subset]
    correct = outcomes.count("comparison")  # comparison rung IS the quantized side
    wrong = outcomes.count("reference")
    inconsistent = outcomes.count("inconsistent")
    unjudged = outcomes.count("unjudged")
    decisive = correct + wrong
    lines.append(
        f"{len(subset)} both-resolved pairs: correct {correct}, wrong {wrong}, "
        f"inconsistent {inconsistent}, unjudged {unjudged}."
    )
    if decisive:
        low, high = clopper_pearson(correct, decisive)
        lines.append(
            f"Identification accuracy {correct}/{decisive} = {correct / decisive:.2f} "
            f"(95% CI {low:.2f}–{high:.2f}), exact binomial vs 0.5: "
            f"p = {binomial_two_sided(correct, decisive):.4f}."
        )
        bases = [b for p in subset for b in p.guess_bases]
        if bases:
            counts = {b: bases.count(b) for b in sorted(set(bases))}
            lines.append(f"Cited bases (both orders pooled): {counts}.")
    lines.append("")
    return lines


def _code_frequency_block(pairs: Sequence[JudgedAgentPair], codes: Sequence[str]) -> list[str]:
    lines = [
        "| code | reference side (BF16) | comparison side (quantized) |",
        "|---|---|---|",
    ]
    subset = [p for p in pairs if p.category == "both_pass"]
    for code in codes:
        ref_hits = [
            getattr(p.reference_codes, code) == "y" for p in subset if p.reference_codes is not None
        ]
        cmp_hits = [
            getattr(p.comparison_codes, code) == "y"
            for p in subset
            if p.comparison_codes is not None
        ]

        def cell(hits: list[bool]) -> str:
            return f"{sum(hits)}/{len(hits)}" if hits else "—"

        lines.append(f"| {code} | {cell(ref_hits)} | {cell(cmp_hits)} |")
    lines.append("")
    return lines


def _win_rate_line(pairs: Sequence[JudgedAgentPair], field: str) -> str:
    subset = [p for p in pairs if p.category == "both_pass"]
    outcomes = [getattr(p, field) for p in subset]
    wins, losses = outcomes.count("reference"), outcomes.count("comparison")
    ties = outcomes.count("tie")
    decisive = wins + losses
    if not decisive:
        return f"- {field}: no decisive pairs (ties {ties})."
    return (
        f"- {field}: BF16 {wins} / quantized {losses} / tie {ties} "
        f"(p = {binomial_two_sided(wins, decisive):.4f} on decisive pairs)."
    )


def render_agent_judge_report(
    pairs: Sequence[JudgedAgentPair],
    *,
    target_comparison: str,
    control_comparison: str,
    judge_identity: str,
    judge_note: str = "",
) -> str:
    target = [p for p in pairs if p.comparison == target_comparison]
    control = [p for p in pairs if p.comparison == control_comparison]
    sides_missing = sum((p.reference_codes is None) + (p.comparison_codes is None) for p in pairs)
    lines = [
        "# Agent trajectory-pack judge report",
        "",
        f"Annotator of record: `{judge_identity}`. "
        + (judge_note + " " if judge_note else "")
        + "Per-trajectory codes judged one side at a time; pair-level choices "
        "twice with A/B swapped, order-consistent verdicts only.",
        "",
        f"Rubric: {RUBRIC_VERSION}. Pairs judged: {len(pairs)}; "
        f"per-trajectory verdicts missing (malformed/error): {sides_missing}.",
        "",
        "## P1 — identification of the quantized side (both-resolved pairs)",
        "",
    ]
    lines += _identification_block(target, f"{target_comparison} (target)")
    lines += ["## P3 — specificity control", ""]
    lines += _identification_block(control, f"{control_comparison} (null-rung control)")
    lines += [
        "## P2 — engineering codes (both-resolved pairs, target comparison)",
        "",
    ]
    lines += _code_frequency_block(target, _ENGINEERING_CODES)
    lines += [_win_rate_line(target, "stronger_engineering"), ""]
    lines += ["## Process codes (the telemetry connection)", ""]
    lines += ["Target comparison:", ""]
    lines += _code_frequency_block(target, _PROCESS_CODES)
    lines += ["Control comparison:", ""]
    lines += _code_frequency_block(control, _PROCESS_CODES)
    lines += ["Target: " + _win_rate_line(target, "more_efficient")]
    # The control's efficiency verdict is the specificity check for the
    # target's: a judge that calls BF16 more efficient on the null rung too is
    # detecting generic verbosity, not a 2-bit signature.
    lines += ["Control: " + _win_rate_line(control, "more_efficient"), ""]
    lines += [
        "Discordant and both-failed pairs ride along for completeness and are in "
        "the coding sheet; per the rubric they are too few to carry any claim.",
        "",
    ]
    return "\n".join(lines)


def load_raw_contents(path: Path) -> dict[str, str | None]:
    contents: dict[str, str | None] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            contents[row["call_id"]] = row.get("content")
    return contents


__all__ = [
    "AgentPairVerdict",
    "AgentTraceCodes",
    "JudgedAgentPair",
    "binomial_two_sided",
    "csv_columns",
    "enumerate_calls",
    "judge_pairs",
    "load_raw_contents",
    "render_agent_judge_report",
]
