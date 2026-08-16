"""Extract paired traces for qualitative comparison, blinded before reading.

At temperature 0.6 two rungs' traces diverge token-by-token almost immediately,
so "read the two traces side by side" degenerates into anecdote-picking unless
the sample is chosen by outcome and the reader is blind to which rung wrote
what. Three rules, enforced by construction:

* **Sample by discordance.** The pairs worth reading are the ones McNemar
  counts — items one rung solved and the other did not. Concordant controls
  (both-pass and both-fail, a seeded sample) ride along so a coder cannot
  learn the rubric on discordant pairs alone and start seeing pathology
  everywhere.
* **Blind the identity, keep the key elsewhere.** The annotation pack shows
  Trace A against Trace B with rung identity, outcomes and mechanical features
  withheld; the unblinding key is a separate file that is not to be opened
  until coding is finished. Which side is A is decided by hash, per pair, so
  neither position leaks the rung.
* **Carry the base rates.** Every pack ships the category counts it was drawn
  from, so a quoted trace illustrates a measured frequency instead of floating
  free as evidence.

Scope: single-shot boards (code, BFCL), whose traces are one reasoning channel
plus one answer. Agent trajectories record a different shape (multi-turn tool
transcripts) and need their own pack builder.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.ladder import AT_BUDGET_FRACTION, LadderCell, pool_metric
from qeval.analysis.paper_pack import LadderSpec, spec_cells
from qeval.analysis.reasoning_length import ngram_duplication

# Sampling salt. Part of the pre-registered design: changing it re-rolls the
# control sample and the A/B assignments, so it must not be tuned after any
# trace has been read.
DEFAULT_SALT = "qeval-trace-pack-v1"

CATEGORIES = ("only_reference", "only_comparison", "both_pass", "both_fail")


class Trace(BaseModel):
    """One rung's trace for one example, with its mechanical features.

    The features live here — next to the identity, on the key side of the
    blind — because completion-token counts and duplication ratios identify
    the rung about as well as its name does.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    rung: str
    passed: bool
    reasoning_text: str
    answer_text: str
    completion_tokens: int | None
    finish_reason: str | None
    latency_seconds: float | None
    at_budget: bool
    reasoning_duplication: float
    answer_duplication: float


class TracePair(BaseModel):
    """A blinded reference/comparison pair for one example."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    benchmark: str
    example_id: str
    category: str
    prompt: str
    reference: Trace
    comparison: Trace
    # Which side the annotation pack shows first. Hash-assigned per pair.
    reference_is_a: bool


def classify_pairs(
    reference: dict[str, float],
    comparison: dict[str, float],
    *,
    threshold: float = 0.5,
) -> dict[str, list[str]]:
    """Sort the examples both rungs scored into the four outcome categories.

    Inputs are pooled (and, for code metrics, binarized) per-example values —
    the same dictionaries `paired_mcnemar` consumes, so the discordant lists
    here are exactly the items the published p-values count.
    """
    categories: dict[str, list[str]] = {name: [] for name in CATEGORIES}
    for example_id in sorted(set(reference) & set(comparison)):
        ref_pass = reference[example_id] >= threshold
        cmp_pass = comparison[example_id] >= threshold
        if ref_pass and not cmp_pass:
            categories["only_reference"].append(example_id)
        elif cmp_pass and not ref_pass:
            categories["only_comparison"].append(example_id)
        elif ref_pass:
            categories["both_pass"].append(example_id)
        else:
            categories["both_fail"].append(example_id)
    return categories


def _digest(salt: str, *parts: str) -> str:
    return hashlib.sha256(":".join((salt, *parts)).encode()).hexdigest()


def assignment(
    salt: str, benchmark: str, reference_rung: str, comparison_rung: str, example_id: str
) -> tuple[str, bool]:
    """(pack_id, reference_is_a) for one pair — deterministic, not guessable.

    Deterministic so the pack regenerates identically from the runs on disk;
    hash-based so knowing the scheme does not tell a reader which side is the
    reference.
    """
    digest = _digest(salt, benchmark, reference_rung, comparison_rung, example_id)
    return digest[:10], int(digest[-1], 16) % 2 == 0


def _sample_controls(
    example_ids: Sequence[str], count: int, *, salt: str, category: str, label: str
) -> list[str]:
    """A seeded sample of concordant examples, stable across regenerations."""
    if len(example_ids) <= count:
        return list(example_ids)
    seed = int(_digest(salt, "controls", category, label)[:16], 16)
    return sorted(random.Random(seed).sample(list(example_ids), count))


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _last_user_message(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    contents = [
        m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"
    ]
    return str(contents[-1]) if contents else ""


def load_traces(
    cells: Sequence[LadderCell],
    wanted: set[str],
    *,
    rung: str,
    outcomes: dict[str, float],
    reasoning_budget: int | None,
    threshold: float = 0.5,
) -> tuple[dict[str, Trace], dict[str, str]]:
    """(example_id -> Trace, example_id -> prompt) for the wanted examples.

    Joins requests.jsonl (request_id -> example_id) with responses.jsonl.
    Only ``repetition_index == 0`` is read: every board on disk ran a single
    repetition, and once repeats are real draws a pack has to pick one
    deterministically rather than mix trajectories from different seeds.
    """
    traces: dict[str, Trace] = {}
    prompts: dict[str, str] = {}
    budget_floor = reasoning_budget * AT_BUDGET_FRACTION if reasoning_budget else None
    for cell in cells:
        request_to_example: dict[str, str] = {}
        for request in _iter_jsonl(cell.run_dir / "requests.jsonl"):
            example_id = request.get("example_id")
            if example_id in wanted and (request.get("repetition_index") or 0) == 0:
                request_to_example[str(request.get("request_id"))] = str(example_id)
                prompts[str(example_id)] = _last_user_message(request.get("messages"))
        if not request_to_example:
            continue
        for response in _iter_jsonl(cell.run_dir / "responses.jsonl"):
            example_id = request_to_example.get(str(response.get("request_id")))
            if example_id is None or example_id in traces:
                continue
            reasoning = str(response.get("reasoning_text") or "")
            answer = str(response.get("text") or "")
            tokens = response.get("completion_tokens")
            traces[example_id] = Trace(
                example_id=example_id,
                rung=rung,
                passed=outcomes.get(example_id, 0.0) >= threshold,
                reasoning_text=reasoning,
                answer_text=answer,
                completion_tokens=tokens,
                finish_reason=response.get("finish_reason"),
                latency_seconds=response.get("latency_seconds"),
                at_budget=bool(
                    budget_floor is not None and tokens is not None and tokens >= budget_floor
                ),
                reasoning_duplication=ngram_duplication(reasoning),
                answer_duplication=ngram_duplication(answer),
            )
    return traces, prompts


def build_pairs(
    run_dirs: Sequence[Path],
    spec: LadderSpec,
    *,
    reference_rung: str,
    comparison_rung: str,
    controls_per_category: int = 6,
    salt: str = DEFAULT_SALT,
) -> tuple[list[TracePair], dict[str, int]]:
    """Every discordant pair plus seeded concordant controls, and base rates.

    The counts returned are the full category sizes — the denominators the
    paper must quote next to any excerpt — plus ``missing_traces`` for scored
    examples whose response rows could not be found on either side.
    """
    label = f"{reference_rung}-vs-{comparison_rung}"
    threshold = 0.5
    reference_cells = spec_cells(run_dirs, spec, reference_rung)
    comparison_cells = spec_cells(run_dirs, spec, comparison_rung)
    reference_pool = pool_metric(reference_cells, spec.metric, binarize_at=spec.binarize_at)
    comparison_pool = pool_metric(comparison_cells, spec.metric, binarize_at=spec.binarize_at)
    categories = classify_pairs(reference_pool, comparison_pool, threshold=threshold)

    counts = {name: len(ids) for name, ids in categories.items()}
    sampled: dict[str, list[str]] = {
        # Discordant pairs are the point; they are all read. Controls are a
        # sample — reading every both-pass pair of a saturated board would
        # drown the coder for no information.
        "only_reference": categories["only_reference"],
        "only_comparison": categories["only_comparison"],
        "both_pass": _sample_controls(
            categories["both_pass"],
            controls_per_category,
            salt=salt,
            category="both_pass",
            label=f"{spec.benchmark_id}:{label}",
        ),
        "both_fail": _sample_controls(
            categories["both_fail"],
            controls_per_category,
            salt=salt,
            category="both_fail",
            label=f"{spec.benchmark_id}:{label}",
        ),
    }

    wanted = {example_id for ids in sampled.values() for example_id in ids}
    reference_traces, prompts = load_traces(
        reference_cells,
        wanted,
        rung=reference_rung,
        outcomes=reference_pool,
        reasoning_budget=spec.reasoning_budget,
        threshold=threshold,
    )
    comparison_traces, comparison_prompts = load_traces(
        comparison_cells,
        wanted,
        rung=comparison_rung,
        outcomes=comparison_pool,
        reasoning_budget=spec.reasoning_budget,
        threshold=threshold,
    )
    prompts = {**comparison_prompts, **prompts}

    pairs: list[TracePair] = []
    missing = 0
    for category, ids in sampled.items():
        for example_id in ids:
            reference_trace = reference_traces.get(example_id)
            comparison_trace = comparison_traces.get(example_id)
            if reference_trace is None or comparison_trace is None:
                missing += 1
                continue
            pack_id, reference_is_a = assignment(
                salt, spec.benchmark_id, reference_rung, comparison_rung, example_id
            )
            pairs.append(
                TracePair(
                    pack_id=pack_id,
                    benchmark=spec.benchmark_id,
                    example_id=example_id,
                    category=category,
                    prompt=prompts.get(example_id, ""),
                    reference=reference_trace,
                    comparison=comparison_trace,
                    reference_is_a=reference_is_a,
                )
            )
    counts["missing_traces"] = missing
    return pairs, counts


def clip(text: str, max_chars: int | None) -> str:
    """Head-and-tail clip with an explicit elision marker.

    The rubric codes first-error position and repetition onset, which live in
    the head and the tail respectively — the middle is what can go. No marker,
    no clip: a silently truncated trace would read as a short one.
    """
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text
    head, tail = (max_chars * 2) // 3, max_chars // 3
    elided = len(text) - head - tail
    return f"{text[:head]}\n\n[... {elided} characters elided ...]\n\n{text[-tail:]}"


def render_pair_markdown(pair: TracePair, *, max_chars: int | None = None) -> str:
    """The blinded annotation document for one pair.

    Contains the task, Trace A and Trace B — and deliberately nothing else: no
    rungs, no pass/fail, no token counts, no category. Those live in the key.
    """
    if pair.reference_is_a:
        first, second = pair.reference, pair.comparison
    else:
        first, second = pair.comparison, pair.reference
    lines = [f"# Pair {pair.pack_id}", "", "## Task", "", pair.prompt.strip(), ""]
    for side, trace in (("A", first), ("B", second)):
        lines += [
            f"## Trace {side}",
            "",
            f"### Reasoning ({side})",
            "",
            clip(trace.reasoning_text, max_chars).strip() or "*(empty reasoning channel)*",
            "",
            f"### Answer ({side})",
            "",
            clip(trace.answer_text, max_chars).strip() or "*(empty answer)*",
            "",
        ]
    return "\n".join(lines)


def _key_side(trace: Trace) -> dict[str, Any]:
    return {
        "rung": trace.rung,
        "passed": trace.passed,
        "completion_tokens": trace.completion_tokens,
        "finish_reason": trace.finish_reason,
        "latency_seconds": trace.latency_seconds,
        "at_budget": trace.at_budget,
        "reasoning_duplication": round(trace.reasoning_duplication, 4),
        "answer_duplication": round(trace.answer_duplication, 4),
        "reasoning_chars": len(trace.reasoning_text),
        "answer_chars": len(trace.answer_text),
    }


def pack_key(pairs: Sequence[TracePair]) -> dict[str, Any]:
    """The unblinding key: pack_id -> identities, outcomes, features."""
    return {
        pair.pack_id: {
            "benchmark": pair.benchmark,
            "example_id": pair.example_id,
            "category": pair.category,
            "comparison": f"{pair.reference.rung}-vs-{pair.comparison.rung}",
            "A": _key_side(pair.reference if pair.reference_is_a else pair.comparison),
            "B": _key_side(pair.comparison if pair.reference_is_a else pair.reference),
        }
        for pair in sorted(pairs, key=lambda p: p.pack_id)
    }
