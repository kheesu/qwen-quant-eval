"""Blinded agent-trajectory pairs from the SWE-bench ladder (rubric:
notes/agent_trace_rubric.md, pre-registered 2026-08-19).

The single-shot pack builder (qeval.analysis.trace_pairs) reads a reasoning
channel and an answer from responses.jsonl; agent runs record multi-turn tool
transcripts instead. This module renders one trajectory into a step-by-step
transcript (thought, commands, clipped observations) and pairs it with the
submitted patch as the answer channel. Blinding, hash assignment, and seeded
control sampling are shared with the single-shot pack.

Unlike the LCB pack, the MAIN set is both-resolved pairs: the ladder60 board
is null on outcomes, so the pre-registered question is whether the 2-bit
*process* is identifiable when the outcome is equal — with the null-rung
Q4_K_M pairs as the specificity control (P3).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.ladder import LadderCell, pool_metric, select_cells
from qeval.analysis.trace_pairs import _sample_controls, assignment, classify_pairs, clip

# Part of the pre-registered design (notes/agent_trace_rubric.md): changing it
# re-rolls control samples and A/B assignments, so it must not be tuned after
# any pair has been read.
AGENT_SALT = "qeval-agent-trace-pack-v1"

# The ladder60 condition, pinned (same single-sourcing rule as paper_pack).
AGENT_BOARD_BENCHMARK = "swe_bench_lite_ladder60"
AGENT_BOARD_SEED = 42
AGENT_BOARD_BUDGET: int | None = None  # unbudgeted — 08-18 §2 condition note
AGENT_BOARD_HARNESS = "mini-swe-agent"
AGENT_BOARD_PROFILE = "calls75-wall3600s-tools300"

_THOUGHT_CHARS = 500
_OBSERVATION_CHARS = 320


class AgentTrace(BaseModel):
    """One rung's trajectory for one instance, rendered, with key-side features."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    rung: str
    passed: bool
    transcript: str
    patch: str
    model_calls: int
    generated_tokens: int
    commands: int
    failed_commands: int
    termination_reason: str


class AgentTracePair(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    benchmark: str
    example_id: str
    category: str
    prompt: str
    reference: AgentTrace
    comparison: AgentTrace
    reference_is_a: bool


def agent_board_cells(run_dirs: Sequence[Path], rung: str) -> list[LadderCell]:
    return select_cells(
        run_dirs,
        benchmark=AGENT_BOARD_BENCHMARK,
        seed=AGENT_BOARD_SEED,
        reasoning_budget=AGENT_BOARD_BUDGET,
        quantization=rung,
        harness=AGENT_BOARD_HARNESS,
        harness_profile=AGENT_BOARD_PROFILE,
    )


def _inline(text: str, max_chars: int) -> str:
    flattened = " ".join(text.split())
    if len(flattened) <= max_chars:
        return flattened
    head, tail = (max_chars * 2) // 3, max_chars // 3
    return f"{flattened[:head]} […] {flattened[-tail:]}"


def render_transcript(native: dict[str, Any]) -> str:
    """One trajectory as a numbered step transcript.

    Thoughts and observations are inline-clipped per step (the shape of the
    process is the object of judgment, not the full file contents the agent
    read); commands are kept verbatim — they ARE the process. The system and
    instance messages are omitted: identical across both sides of a pair.
    """
    lines: list[str] = []
    step = 0
    for message in native.get("messages") or []:
        role = message.get("role")
        if role == "assistant":
            step += 1
            lines.append(f"### Step {step}")
            thought = str(message.get("content") or "").strip()
            if thought:
                lines.append(f"THOUGHT: {_inline(thought, _THOUGHT_CHARS)}")
            for action in (message.get("extra") or {}).get("actions") or []:
                command = str(action.get("command", "")).strip()
                if command:
                    lines.append(f"$ {command}")
        elif role == "tool":
            extra = message.get("extra") or {}
            output = str(extra.get("raw_output") or message.get("content") or "").strip()
            returncode = extra.get("returncode")
            rendered = _inline(output, _OBSERVATION_CHARS) if output else "(no output)"
            lines.append(f"-> rc={returncode}: {rendered}")
    return "\n".join(lines)


def _command_stats(native: dict[str, Any]) -> tuple[int, int]:
    commands = failed = 0
    for message in native.get("messages") or []:
        if message.get("role") != "tool":
            continue
        returncode = (message.get("extra") or {}).get("returncode")
        if returncode is None:
            continue
        commands += 1
        if returncode != 0:
            failed += 1
    return commands, failed


def load_agent_traces(
    cells: Sequence[LadderCell],
    wanted: set[str],
    *,
    rung: str,
    outcomes: dict[str, float],
) -> dict[str, AgentTrace]:
    traces: dict[str, AgentTrace] = {}
    for cell in cells:
        results = {}
        results_path = cell.run_dir / "agent_results.jsonl"
        if results_path.exists():
            for line in results_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    results[row["task_id"]] = row
        for example_id in wanted:
            if example_id in traces:
                continue
            trajectory_path = cell.run_dir / f"trajectory_{example_id}.json"
            if not trajectory_path.exists():
                continue
            native = json.loads(trajectory_path.read_text()).get("native_trajectory") or {}
            patch_path = cell.run_dir / f"harness_artifacts_{example_id}" / "model_patch.diff"
            patch = patch_path.read_text() if patch_path.exists() else ""
            result = results.get(example_id, {})
            commands, failed = _command_stats(native)
            traces[example_id] = AgentTrace(
                example_id=example_id,
                rung=rung,
                passed=outcomes.get(example_id, 0.0) >= 0.5,
                transcript=render_transcript(native),
                patch=patch,
                model_calls=int(result.get("model_calls") or 0),
                generated_tokens=int(result.get("generated_tokens") or 0),
                commands=commands,
                failed_commands=failed,
                termination_reason=str(result.get("termination_reason") or ""),
            )
    return traces


def _task_prompts(cells: Sequence[LadderCell]) -> dict[str, str]:
    """instance_id -> problem statement, from the run's own recorded task file."""
    for cell in cells:
        config_path = cell.run_dir / "resolved_config.yaml"
        for line in config_path.read_text().splitlines():
            if "dataset_path:" in line:
                dataset_path = Path(line.split("dataset_path:", 1)[1].strip())
                if dataset_path.exists():
                    return {
                        row["id"]: row["prompt"]
                        for row in (
                            json.loads(raw)
                            for raw in dataset_path.read_text().splitlines()
                            if raw.strip()
                        )
                    }
    return {}


def build_agent_pairs(
    run_dirs: Sequence[Path],
    *,
    reference_rung: str,
    comparison_rung: str,
    both_pass_count: int | None,
    both_fail_count: int,
    include_discordant: bool,
    salt: str = AGENT_SALT,
) -> tuple[list[AgentTracePair], dict[str, int]]:
    """Pairs for one comparison, per the pre-registered pack design.

    ``both_pass_count=None`` takes every both-resolved pair (the IQ2_M main
    set); a number takes a seeded sample (the Q4_K_M specificity control).
    """
    label = f"{reference_rung}-vs-{comparison_rung}"
    reference_cells = agent_board_cells(run_dirs, reference_rung)
    comparison_cells = agent_board_cells(run_dirs, comparison_rung)
    reference_pool = pool_metric(reference_cells, "task_passed", binarize_at=0.5)
    comparison_pool = pool_metric(comparison_cells, "task_passed", binarize_at=0.5)
    categories = classify_pairs(reference_pool, comparison_pool)
    counts = {name: len(ids) for name, ids in categories.items()}

    sampled: dict[str, list[str]] = {
        "both_pass": (
            categories["both_pass"]
            if both_pass_count is None
            else _sample_controls(
                categories["both_pass"],
                both_pass_count,
                salt=salt,
                category="both_pass",
                label=f"{AGENT_BOARD_BENCHMARK}:{label}",
            )
        ),
        "both_fail": _sample_controls(
            categories["both_fail"],
            both_fail_count,
            salt=salt,
            category="both_fail",
            label=f"{AGENT_BOARD_BENCHMARK}:{label}",
        ),
    }
    if include_discordant:
        sampled["only_reference"] = categories["only_reference"]
        sampled["only_comparison"] = categories["only_comparison"]

    wanted = {example_id for ids in sampled.values() for example_id in ids}
    reference_traces = load_agent_traces(
        reference_cells, wanted, rung=reference_rung, outcomes=reference_pool
    )
    comparison_traces = load_agent_traces(
        comparison_cells, wanted, rung=comparison_rung, outcomes=comparison_pool
    )
    prompts = _task_prompts(reference_cells)

    pairs: list[AgentTracePair] = []
    missing = 0
    for category, ids in sampled.items():
        for example_id in ids:
            reference_trace = reference_traces.get(example_id)
            comparison_trace = comparison_traces.get(example_id)
            if reference_trace is None or comparison_trace is None:
                missing += 1
                continue
            pack_id, reference_is_a = assignment(
                salt, AGENT_BOARD_BENCHMARK, reference_rung, comparison_rung, example_id
            )
            pairs.append(
                AgentTracePair(
                    pack_id=pack_id,
                    benchmark=AGENT_BOARD_BENCHMARK,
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


def _key_side(trace: AgentTrace) -> dict[str, Any]:
    return {
        "rung": trace.rung,
        "passed": trace.passed,
        "model_calls": trace.model_calls,
        "generated_tokens": trace.generated_tokens,
        "commands": trace.commands,
        "failed_commands": trace.failed_commands,
        "termination_reason": trace.termination_reason,
        "transcript_chars": len(trace.transcript),
        "patch_chars": len(trace.patch),
    }


def pack_key(pairs: Sequence[AgentTracePair]) -> dict[str, Any]:
    """The unblinding key: pack_id -> identities, outcomes, telemetry."""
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


__all__ = [
    "AGENT_BOARD_BENCHMARK",
    "AGENT_SALT",
    "AgentTrace",
    "AgentTracePair",
    "build_agent_pairs",
    "clip",
    "pack_key",
    "render_transcript",
]
