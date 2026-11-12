"""Extract the final-board step analysis: one feature row and one validation
log per (rung, seed, instance), plus per-run runaway accounting.

Reads run directories only; writes under an output root (never into runs/).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from qeval.analysis.constraint_checks import (
    CheckContext,
    Violation,
    run_checks,
    violations_by_check,
)
from qeval.analysis.failure_stage import (
    RUNAWAY_MIN_TOKENS,
    FailureStage,
    MatchAccounting,
    RunawayMatch,
    classify_failure_stage,
    expected_calls,
    f2p_pass_fraction,
    load_patch,
    load_report,
    match_runaways,
    parse_engine_requests,
)
from qeval.analysis.final_board import (
    BOARD_PROFILE,
    RAISED_WALL_PROFILE,
    VERIFIED_BOARD,
    BoardSpec,
    board_cells,
    read_agent_results,
)
from qeval.analysis.ladder import LadderCell
from qeval.analysis.trajectory_features import (
    Instance,
    TrajectoryFeatures,
    extract_features,
    load_instances,
    patch_files,
    percentile,
)
from qeval.analysis.trajectory_steps import Step, exit_info, parse_steps

VALIDATION_LOG_SCHEMA = "final-verified-validation-log-v1"
_OUTPUT_HEAD_CHARS = 320


class CellExtract(BaseModel):
    """Everything extracted from one run directory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cell: LadderCell
    rung: str
    seed: int
    profile: str
    features: list[TrajectoryFeatures]
    accounting: MatchAccounting
    runaway_threshold: int = RUNAWAY_MIN_TOKENS


def _native(run_dir: Path, task_id: str) -> dict[str, Any]:
    path = run_dir / f"trajectory_{task_id}.json"
    loaded = json.loads(path.read_text())
    native = loaded.get("native_trajectory") or {}
    return native if isinstance(native, dict) else {}


def _reasoning_texts(native: Mapping[str, Any]) -> list[str]:
    return [
        str(m.get("reasoning_content") or "")
        for m in (native.get("messages") or [])
        if m.get("role") == "assistant"
    ]


def rung_completion_p99(
    run_dirs: Sequence[Path],
    rung: str,
    *,
    seeds: Sequence[int],
    board: BoardSpec = VERIFIED_BOARD,
) -> float:
    """The per-rung completion-token p99 across the rung's board cells (a threshold)."""
    values: list[float] = []
    for seed in seeds:
        for cell in board_cells(run_dirs, rung=rung, seed=seed, profile=BOARD_PROFILE, board=board):
            for task_id in read_agent_results(cell.run_dir):
                for message in _native(cell.run_dir, task_id).get("messages") or []:
                    if message.get("role") != "assistant":
                        continue
                    usage = ((message.get("extra") or {}).get("response") or {}).get("usage") or {}
                    tokens = usage.get("completion_tokens")
                    if tokens is not None:
                        values.append(float(tokens))
    return percentile(values, 0.99) or 0.0


def _profile_of(cell: LadderCell) -> str:
    return str(cell.harness_profile or "")


def extract_cell(
    cell: LadderCell,
    *,
    rung: str,
    seed: int,
    instances: Mapping[str, Instance],
    completion_p99: float,
    output_dir: Path | None,
) -> CellExtract:
    run_dir = cell.run_dir
    profile = _profile_of(cell)
    results = read_agent_results(run_dir)
    task_order = list(results)

    natives = {task_id: _native(run_dir, task_id) for task_id in task_order}
    steps_by_task = {task_id: parse_steps(natives[task_id]) for task_id in task_order}
    exits = {task_id: exit_info(natives[task_id]) for task_id in task_order}

    backstop = {
        task_id
        for task_id, row in results.items()
        if row.get("termination_reason") == "budget_exhausted" and exits[task_id][0] == ""
    }
    predicted = {
        task_id: [s.completion_tokens or 0 for s in steps_by_task[task_id]]
        for task_id in task_order
    }
    engine_log = run_dir / "engine_stderr.log"
    requests = parse_engine_requests(engine_log.read_text()) if engine_log.exists() else []
    matches, accounting = match_runaways(
        requests, expected_calls(task_order, predicted, backstop), backstop
    )

    features: list[TrajectoryFeatures] = []
    for task_id in task_order:
        row = results[task_id]
        steps = steps_by_task[task_id]
        exit_status, submission = exits[task_id]
        patch_text = load_patch(run_dir, task_id, fallback=submission)
        report = load_report(run_dir, task_id)
        match: RunawayMatch | None = matches.get(task_id)
        runaway_tokens = match.n_decoded_last if match else None
        stage = classify_failure_stage(
            exit_status=exit_status,
            termination_reason=str(row.get("termination_reason") or ""),
            model_calls=int(row.get("model_calls") or 0),
            patch_text=patch_text,
            report=report,
            runaway_tokens=runaway_tokens,
            runaway_matched=bool(match and match.method == "sequence"),
        )
        instance = instances.get(task_id)
        submitted = patch_files(patch_text)
        reasoning = _reasoning_texts(natives[task_id])
        ctx = CheckContext(
            gold_files=instance.gold_files if instance else (),
            patch_files=submitted,
            problem_statement=instance.problem_statement if instance else "",
            rung_completion_p99=completion_p99,
            failure_stage=stage,
            exit_status=exit_status,
            reasoning_texts=tuple(reasoning),
            runaway_tokens=runaway_tokens,
        )
        violations = run_checks(steps, ctx)
        feature = extract_features(
            steps,
            rung=rung,
            seed=seed,
            run_id=cell.run_id,
            profile=profile,
            exit_status=exit_status,
            result_row=row,
            instance=instance,
            patch_text=patch_text,
            report=report,
            failure_stage=stage,
            runaway_tokens=runaway_tokens,
            runaway_match=match.method if match else None,
            reasoning_texts=reasoning,
            violations_by_check=violations_by_check(violations),
        )
        features.append(feature)
        if output_dir is not None:
            log = validation_log(
                feature=feature,
                steps=steps,
                violations=violations,
                instance=instance,
                report=report,
                profile=profile,
            )
            path = (
                validation_log_dir(output_dir, profile) / rung / f"seed{seed}" / f"{task_id}.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(log, indent=1, sort_keys=False) + "\n")
    return CellExtract(
        cell=cell, rung=rung, seed=seed, profile=profile, features=features, accounting=accounting
    )


def validation_log(
    *,
    feature: TrajectoryFeatures,
    steps: Sequence[Step],
    violations: Sequence[Violation],
    instance: Instance | None,
    report: Mapping[str, Any] | None,
    profile: str,
) -> dict[str, Any]:
    stage = feature.failure_stage
    cut_kind = {
        FailureStage.WALL_CUT_RUNAWAY: "wall_runaway",
        FailureStage.WALL_CUT_PACE: "wall_pace",
        FailureStage.STEP_CUT: "step",
    }.get(stage, "none")
    gold = list(instance.gold_files) if instance else []
    return {
        "schema_version": VALIDATION_LOG_SCHEMA,
        "rung": feature.rung,
        "seed": feature.seed,
        "instance_id": feature.instance_id,
        "run_id": feature.run_id,
        "profile": profile,
        "outcome": {
            "resolved": feature.resolved,
            "failure_stage": stage.value,
            "exit_status": feature.exit_status,
            "f2p_pass_fraction": f2p_pass_fraction(report),
            "p2p_fail_count": feature.p2p_fail_count,
        },
        "cut": {
            "kind": cut_kind,
            "cut_after_step": feature.n_steps if cut_kind != "none" else None,
            "killed_call_decoded_tokens": feature.runaway_tokens
            if cut_kind == "wall_runaway"
            else None,
        },
        "gold": {
            "files": gold,
            "first_mention_step": feature.first_gold_mention_step,
            "first_view_step": feature.first_gold_view_step,
            "first_edit_step": feature.first_gold_edit_step,
        },
        "patch": {"files": feature.patch_files, "touches_gold": feature.patch_touches_gold},
        "n_steps": feature.n_steps,
        "steps": [
            {
                "step": s.index,
                "action": s.action.value,
                "command": s.command,
                "returncode": s.returncode,
                "not_executed": s.not_executed,
                "completion_tokens": s.completion_tokens,
                "reasoning_chars": s.reasoning_chars,
                "latency_s": round(s.latency_s, 2) if s.latency_s is not None else None,
                "paths_read": list(s.paths_read),
                "paths_edited": list(s.paths_edited),
                "touches_gold": any(p in gold for p in (*s.paths_read, *s.paths_edited)),
                "test_outcome": s.test_outcome,
                "output_head": " ".join(s.output.split())[:_OUTPUT_HEAD_CHARS],
            }
            for s in steps
        ],
        "violations": [v.model_dump() for v in violations],
        "features": feature.model_dump(mode="json"),
    }


class ExtractResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cells: list[CellExtract]
    completion_p99_by_rung: dict[str, float]
    missing: list[str]
    board: str = VERIFIED_BOARD.name


def extract_board(
    run_dirs: Sequence[Path],
    *,
    datasets_root: Path,
    output_dir: Path | None,
    rungs: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    profiles: Sequence[str] = (BOARD_PROFILE,),
    board: BoardSpec = VERIFIED_BOARD,
) -> ExtractResult:
    rungs = tuple(rungs or board.rungs)
    seeds = tuple(seeds or board.seeds)
    instances = load_instances(datasets_root, board.benchmark)
    p99 = {rung: rung_completion_p99(run_dirs, rung, seeds=seeds, board=board) for rung in rungs}
    cells: list[CellExtract] = []
    missing: list[str] = []
    for profile in profiles:
        for rung in rungs:
            for seed in seeds:
                found = board_cells(run_dirs, rung=rung, seed=seed, profile=profile, board=board)
                if not found:
                    missing.append(f"{rung}/seed{seed}/{profile}")
                    continue
                for cell in found:
                    cells.append(
                        extract_cell(
                            cell,
                            rung=rung,
                            seed=seed,
                            instances=instances,
                            completion_p99=p99[rung],
                            output_dir=output_dir,
                        )
                    )
    return ExtractResult(cells=cells, completion_p99_by_rung=p99, missing=missing, board=board.name)


def validation_log_dir(output_dir: Path, profile: str) -> Path:
    """Board logs keep the registered path; any other profile gets its own root.

    The raised-wall cell re-runs the board's wall-cut tasks under the same
    (rung, seed, instance) key, so sharing one root would overwrite the board's
    logs that the judge pack reads.
    """
    if profile == BOARD_PROFILE:
        return output_dir / "validation_logs"
    return output_dir / f"validation_logs.{profile}"


def write_features(result: ExtractResult, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "features.jsonl"
    with path.open("w") as handle:
        for cell in result.cells:
            for feature in cell.features:
                handle.write(json.dumps(feature.model_dump(mode="json")) + "\n")
    return path


def write_provenance(
    result: ExtractResult,
    output_dir: Path,
    *,
    datasets_root: Path,
    board: BoardSpec = VERIFIED_BOARD,
) -> Path:
    manifest_path = datasets_root / "prepared" / board.benchmark / "prepare_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    provenance = {
        "board": board.model_dump(mode="json"),
        "runaway_min_tokens": RUNAWAY_MIN_TOKENS,
        "completion_p99_by_rung": result.completion_p99_by_rung,
        "missing_cells": result.missing,
        "dataset_manifest": manifest,
        "cells": [
            {
                "rung": c.rung,
                "seed": c.seed,
                "profile": c.profile,
                "run_id": c.cell.run_id,
                "run_dir": str(c.cell.run_dir),
                "n_tasks": len(c.features),
                "runaway_accounting": c.accounting.model_dump(),
            }
            for c in result.cells
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "provenance.json"
    path.write_text(json.dumps(provenance, indent=1) + "\n")
    return path


def load_features(path: Path) -> list[TrajectoryFeatures]:
    return [
        TrajectoryFeatures.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def cell_seed(cell: LadderCell) -> int:
    return int(cell.seed or 0)


def generation_seed(run_dir: Path) -> int | None:
    loaded = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    if not isinstance(loaded, dict):
        return None
    value = (loaded.get("generation") or {}).get("seed")
    return int(value) if value is not None else None


__all__ = [
    "RAISED_WALL_PROFILE",
    "validation_log_dir",
    "VALIDATION_LOG_SCHEMA",
    "CellExtract",
    "ExtractResult",
    "extract_board",
    "extract_cell",
    "load_features",
    "rung_completion_p99",
    "validation_log",
    "write_features",
    "write_provenance",
]
