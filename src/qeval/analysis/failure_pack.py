"""The blinded failure-attribution pack for the final Verified board.

Rubric: notes/failure_attribution_rubric.md (pre-registered 2026-10-14). One
item per trajectory. The transcript keeps EVERY step (attribution of a step
forbids clipping the middle); the per-step fields are clipped inline and the
clip tier is recorded. Nothing that identifies the rung is rendered: no model
name, no decode timings, no timestamps.

Inputs are Part A's artifacts — `features.jsonl` for selection and the
validation logs for the rule-based hints — plus the raw trajectory files for
the text the logs do not carry (reasoning, thoughts, observations).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.failure_stage import (
    CUT_STAGES,
    SUBMITTED_FAILED_STAGES,
    FailureStage,
)
from qeval.analysis.final_board import BOARD_PROFILE, FINAL_BENCHMARK, FINAL_RUNGS
from qeval.analysis.trace_pairs import _digest
from qeval.analysis.trajectory_features import Instance, TrajectoryFeatures, load_instances

FAILURE_SALT = "qeval-failure-attribution-v1"
CONTROL_PER_RUNG = 10
ABLATION_PER_RUNG = 10
CALIBRATION_PER_CELL = 4
CALIBRATION_CONTROLS = 4
# Rung names and the decode-speed fields; "timestamp" is deliberately absent —
# the word occurs in agent commands (Django code), and the metadata field it
# names is never rendered in the first place.
LEAK_MARKERS = ("bf16", "q8_0", "q4_k_m", "iq2_m", "tok/s", "predicted_per_second", "t/s,")

# (reasoning head, reasoning tail, thought, observation) per tier
CLIP_TIERS: tuple[tuple[int, int, int, int], ...] = (
    (400, 200, 300, 320),
    (300, 200, 240, 240),
    (150, 120, 160, 160),
)


class CutInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str  # none | wall_runaway | wall_pace | step
    cut_after_step: int | None
    killed_call_decoded_tokens: int | None


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    patch_applied: bool
    f2p_failed: list[str]
    f2p_passed: list[str]
    p2p_failed: list[str]


class PackItem(BaseModel):
    """One trajectory as the judge (and the human annotator) sees it, plus the key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    rung: str
    seed: int
    instance_id: str
    run_id: str
    resolved: bool
    stage: FailureStage
    cut: CutInfo
    n_steps: int
    transcript: str
    clip_tier: int
    problem_statement: str
    patch: str
    gold_patch: str
    gold_files: list[str]
    difficulty: str
    report: EvalReport | None
    violations: list[dict[str, Any]]
    gold_hints: dict[str, Any]
    sets: list[str]
    # telemetry for the key only
    model_calls: int
    generated_tokens: int
    wall_time_seconds: float


def pack_id_of(rung: str, seed: int, instance_id: str, *, salt: str = FAILURE_SALT) -> str:
    return _digest(salt, FINAL_BENCHMARK, rung, str(seed), instance_id)[:10]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _inline(text: str, max_chars: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    head, tail = (max_chars * 2) // 3, max_chars // 3
    return f"{flat[:head]} […] {flat[-tail:]}"


def _head_tail(text: str, head: int, tail: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= head + tail:
        return flat
    return f"{flat[:head]} […] {flat[-tail:]}"


def cut_notice(cut: CutInfo, *, wall_seconds: int = 3600, step_limit: int = 75) -> str:
    if cut.kind == "wall_runaway":
        tokens = (
            f"had decoded {cut.killed_call_decoded_tokens:,} tokens"
            if cut.killed_call_decoded_tokens
            else "had decoded an unknown number of tokens"
        )
        return (
            f"### Step {(cut.cut_after_step or 0) + 1} — CALL NEVER RETURNED\n"
            f"The model started generating and {tokens} when the run was stopped at the "
            f"{wall_seconds} s wall. No command was issued. Its text is unavailable."
        )
    if cut.kind == "wall_pace":
        return (
            f"### End — the {wall_seconds} s wall-clock limit was reached after step "
            f"{cut.cut_after_step}; no submission."
        )
    if cut.kind == "step":
        return f"### End — the {step_limit}-step limit was reached; no submission."
    return ""


_THOUGHT_PREFIX_RE = re.compile(r"^(?:\S{0,12}\s*)?THOUGHT:\s*")


def render_step_transcript(
    native: Mapping[str, Any],
    *,
    budget_chars: int = 72_000,
    cut: CutInfo | None = None,
) -> tuple[str, int, int]:
    """(transcript, n_steps, clip_tier). Every step is kept; fields clip per tier."""
    messages = native.get("messages") or []
    for tier, (r_head, r_tail, thought_chars, obs_chars) in enumerate(CLIP_TIERS):
        lines: list[str] = []
        step = 0
        i = 0
        while i < len(messages):
            message = messages[i]
            i += 1
            if message.get("role") != "assistant":
                continue
            step += 1
            lines.append(f"### Step {step}")
            reasoning = str(message.get("reasoning_content") or "")
            if reasoning.strip():
                lines.append(
                    f"REASONING ({len(reasoning)} chars): {_head_tail(reasoning, r_head, r_tail)}"
                )
            thought = str(message.get("content") or "").strip()
            while _THOUGHT_PREFIX_RE.match(thought):
                thought = _THOUGHT_PREFIX_RE.sub("", thought, count=1).strip()
            if thought:
                lines.append(f"THOUGHT: {_inline(thought, thought_chars)}")
            for action in (message.get("extra") or {}).get("actions") or []:
                command = str(action.get("command", "")).strip()
                if command:
                    lines.append(f"$ {command}")
            if i < len(messages) and messages[i].get("role") == "tool":
                tool = messages[i]
                i += 1
                extra = tool.get("extra") or {}
                output = str(extra.get("raw_output") or tool.get("content") or "").strip()
                rc = extra.get("returncode")
                if extra.get("exception_info"):
                    lines.append("-> (submission accepted)")
                else:
                    rendered = _inline(output, obs_chars) if output else "(no output)"
                    lines.append(f"-> rc={rc}: {rendered}")
        if cut is not None and cut.kind != "none":
            lines.append(cut_notice(cut))
        text = "\n".join(lines)
        if len(text) <= budget_chars or tier == len(CLIP_TIERS) - 1:
            return text, step, tier
    raise AssertionError("unreachable")


def assert_no_leak(text: str) -> None:
    lowered = text.lower()
    for marker in LEAK_MARKERS:
        if marker in lowered:
            raise ValueError(f"blinding leak: {marker!r} appears in a rendered item")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _load_validation_log(root: Path | None, row: TrajectoryFeatures) -> dict[str, Any] | None:
    if root is None:
        return None
    path = root / row.rung / f"seed{row.seed}" / f"{row.instance_id}.json"
    if not path.exists():
        return None
    loaded = json.loads(path.read_text())
    return loaded if isinstance(loaded, dict) else None


def _test_report(run_dir: Path, instance_id: str) -> EvalReport | None:
    from qeval.analysis.failure_stage import load_report

    report = load_report(run_dir, instance_id)
    if report is None:
        return None
    status = report.get("tests_status") or {}

    def tests(key: str, which: str) -> list[str]:
        return [str(x) for x in ((status.get(key) or {}).get(which) or [])]

    return EvalReport(
        patch_applied=bool(report.get("patch_successfully_applied")),
        f2p_failed=tests("FAIL_TO_PASS", "failure"),
        f2p_passed=tests("FAIL_TO_PASS", "success"),
        p2p_failed=tests("PASS_TO_PASS", "failure"),
    )


def build_item(
    row: TrajectoryFeatures,
    *,
    runs_root: Path,
    instances: Mapping[str, Instance],
    validation_root: Path | None,
    salt: str = FAILURE_SALT,
    budget_chars: int = 72_000,
) -> PackItem:
    run_dir = runs_root / row.run_id
    native = (
        json.loads((run_dir / f"trajectory_{row.instance_id}.json").read_text()).get(
            "native_trajectory"
        )
        or {}
    )
    cut_kind = {
        FailureStage.WALL_CUT_RUNAWAY: "wall_runaway",
        FailureStage.WALL_CUT_PACE: "wall_pace",
        FailureStage.STEP_CUT: "step",
    }.get(row.failure_stage, "none")
    cut = CutInfo(
        kind=cut_kind,
        cut_after_step=row.n_steps if cut_kind != "none" else None,
        killed_call_decoded_tokens=row.runaway_tokens if cut_kind == "wall_runaway" else None,
    )
    transcript, n_steps, tier = render_step_transcript(native, budget_chars=budget_chars, cut=cut)
    assert_no_leak(transcript)
    patch_path = run_dir / f"harness_artifacts_{row.instance_id}" / "model_patch.diff"
    patch = patch_path.read_text() if patch_path.exists() else ""
    instance = instances.get(row.instance_id)
    log = _load_validation_log(validation_root, row)
    violations = list(log.get("violations") or []) if log else []
    return PackItem(
        pack_id=pack_id_of(row.rung, row.seed, row.instance_id, salt=salt),
        rung=row.rung,
        seed=row.seed,
        instance_id=row.instance_id,
        run_id=row.run_id,
        resolved=row.resolved,
        stage=row.failure_stage,
        cut=cut,
        n_steps=n_steps,
        transcript=transcript,
        clip_tier=tier,
        problem_statement=instance.problem_statement if instance else "",
        patch=patch,
        gold_patch=instance.gold_patch if instance else "",
        gold_files=list(instance.gold_files) if instance else [],
        difficulty=instance.difficulty if instance else "",
        report=_test_report(run_dir, row.instance_id),
        violations=violations,
        gold_hints={
            "first_mention_step": row.first_gold_mention_step,
            "first_view_step": row.first_gold_view_step,
            "first_edit_step": row.first_gold_edit_step,
            "patch_touches_gold": row.patch_touches_gold,
        },
        sets=[],
        model_calls=row.model_calls,
        generated_tokens=row.generated_tokens,
        wall_time_seconds=row.wall_time_s,
    )


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


def _take_per_rung(items: Sequence[PackItem], per_rung: int) -> list[PackItem]:
    chosen: list[PackItem] = []
    for rung in FINAL_RUNGS:
        pool = sorted((it for it in items if it.rung == rung), key=lambda it: it.pack_id)
        chosen.extend(pool[:per_rung])
    return chosen


def assign_sets(items: Sequence[PackItem]) -> list[PackItem]:
    """The registered pack: main = all failed; blind/nolog/bisect/retest/calibration subsets."""
    failed = [it for it in items if not it.resolved]
    resolved = [it for it in items if it.resolved]
    submitted_failed = [it for it in failed if it.stage in SUBMITTED_FAILED_STAGES]
    cut = [it for it in failed if it.stage in CUT_STAGES]

    controls = {it.pack_id for it in _take_per_rung(resolved, CONTROL_PER_RUNG)}
    ablation = {it.pack_id for it in _take_per_rung(submitted_failed, ABLATION_PER_RUNG)}
    calibration = {it.pack_id for it in _take_per_rung(cut, CALIBRATION_PER_CELL)}
    calibration |= {it.pack_id for it in _take_per_rung(submitted_failed, CALIBRATION_PER_CELL)}
    calibration |= {
        it.pack_id for it in sorted(resolved, key=lambda it: it.pack_id)[:CALIBRATION_CONTROLS]
    }

    out: list[PackItem] = []
    for it in items:
        sets: list[str] = []
        if not it.resolved:
            sets.append("main")
        if it.pack_id in controls or it.pack_id in ablation:
            sets.append("blind")
        if it.pack_id in ablation:
            sets += ["nolog", "bisect", "retest"]
        if it.pack_id in calibration:
            sets.append("calibration")
        out.append(it.model_copy(update={"sets": sets}))
    return out


def build_failure_pack(
    features_path: Path,
    *,
    runs_root: Path,
    datasets_root: Path,
    validation_root: Path | None,
    salt: str = FAILURE_SALT,
    profile: str = BOARD_PROFILE,
    budget_chars: int = 72_000,
) -> list[PackItem]:
    from qeval.analysis.step_pipeline import load_features

    rows = [r for r in load_features(features_path) if r.profile == profile]
    instances = load_instances(datasets_root)
    items = [
        build_item(
            row,
            runs_root=runs_root,
            instances=instances,
            validation_root=validation_root,
            salt=salt,
            budget_chars=budget_chars,
        )
        for row in rows
    ]
    return assign_sets(items)


def pack_key(items: Sequence[PackItem]) -> dict[str, Any]:
    """The unblinding key: pack_id -> identity, outcome, telemetry, sets."""
    return {
        it.pack_id: {
            "rung": it.rung,
            "seed": it.seed,
            "instance_id": it.instance_id,
            "run_id": it.run_id,
            "resolved": it.resolved,
            "stage": it.stage.value,
            "cut": it.cut.model_dump(),
            "n_steps": it.n_steps,
            "clip_tier": it.clip_tier,
            "model_calls": it.model_calls,
            "generated_tokens": it.generated_tokens,
            "wall_time_seconds": it.wall_time_seconds,
            "transcript_chars": len(it.transcript),
            "has_validation_log": bool(it.violations)
            or it.gold_hints.get("first_view_step") is not None,
            "difficulty": it.difficulty,
            "gold_hints": it.gold_hints,
            "sets": it.sets,
        }
        for it in sorted(items, key=lambda i: i.pack_id)
    }


__all__ = [
    "CLIP_TIERS",
    "FAILURE_SALT",
    "CutInfo",
    "PackItem",
    "EvalReport",
    "assert_no_leak",
    "assign_sets",
    "build_failure_pack",
    "build_item",
    "cut_notice",
    "pack_id_of",
    "pack_key",
    "render_step_transcript",
]
