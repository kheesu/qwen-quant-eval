"""Tests for the paper pack: run manifest, methods appendix, figures.

The manifest and appendix exist so that every number and setting the paper
cites is anchored to runs selected by condition. The property worth guarding
is the fail-loud one: cells that should share a condition but disagree on a
recorded setting must abort generation, never average.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from qeval.analysis.paper_pack import (
    CODE_SPECS,
    RUNGS,
    MethodsDrift,
    benchmark_methods_row,
    build_manifest,
    discover_agent_cells,
    model_methods_rows,
    render_methods_appendix,
)

SPEC = CODE_SPECS[0]  # humaneval-plus


def _make_run(
    root: Path,
    name: str,
    *,
    quantization: str = "BF16",
    subset: str = "third_0",
    reasoning_budget: int | None = SPEC.reasoning_budget,
    benchmark: str = SPEC.benchmark_id,
    harness: str | None = None,
    temperature: float = 0.6,
    dataset_sha256: str = "d" * 64,
    status: str = "COMPLETED",
    metrics: dict[str, float | None] | None = None,
    completion_tokens: list[int] | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    config: dict[str, Any] = {
        "model": {
            "quantization": quantization,
            "revision": "rev",
            "manifest_id": f"m-{quantization}",
        },
        "engine": {"manifest_id": "llama-cpp-cuda"},
        "generation": {
            "reasoning_budget_tokens": reasoning_budget,
            "context_length": SPEC.context_length,
            "seed": 42,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "max_output_tokens": 126976,
            "kv_cache_precision": "f16_f16",
        },
        "benchmark": {
            "id": benchmark,
            "subset_ids_file": f"datasets/prepared/{benchmark}/subsets/{subset}.json",
        },
    }
    if harness is not None:
        config["harness"] = harness
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "status": status,
                "started_at": "2026-08-10T00:00:00Z",
                "completed_at": "2026-08-10T01:00:00Z",
            }
        )
    )
    (run_dir / "dataset.json").write_text(
        json.dumps({"benchmark_id": benchmark, "dataset_sha256": dataset_sha256})
    )
    (run_dir / "engine.json").write_text(
        json.dumps({"engine_kind": "llama_cpp", "version": "b10060-635cdd5fc"})
    )
    (run_dir / "model.json").write_text(
        json.dumps(
            {
                "manifest": {
                    "id": f"m-{quantization}",
                    "source": {"repository": "org/repo", "revision": "abc123def456"},
                    "files": [{"path": "w.gguf", "sha256": "f" * 64, "size_bytes": 1024**3}],
                }
            }
        )
    )
    (run_dir / "hardware.json").write_text(
        json.dumps({"gpus": [{"name": "TestGPU", "driver_version": "1.0", "index": 0}]})
    )
    with (run_dir / "metrics.jsonl").open("w") as fh:
        for example_id, value in (metrics or {"ex-1": 1.0}).items():
            fh.write(
                json.dumps(
                    {
                        "run_id": name,
                        "request_id": example_id,
                        "example_id": example_id,
                        "metric": SPEC.metric,
                        "value": value,
                        "unit": "proportion",
                        "evaluator": "t",
                    }
                )
                + "\n"
            )
    with (run_dir / "responses.jsonl").open("w") as fh:
        for tokens in completion_tokens or [1000]:
            fh.write(json.dumps({"completion_tokens": tokens, "text": "answer"}) + "\n")
    return run_dir


def _make_prepared(datasets_root: Path, benchmark: str) -> None:
    prepared = datasets_root / "prepared" / benchmark
    prepared.mkdir(parents=True)
    (prepared / "prepare_manifest.json").write_text(
        json.dumps({"examples_sha256": "e" * 64, "row_count": 3})
    )
    (prepared / "examples.jsonl").write_text(
        json.dumps({"id": "ex-1", "metadata": {}, "expected": {}}) + "\n"
    )


def test_manifest_selects_cells_by_condition_and_excludes_probes(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _make_run(runs, "cell-a", subset="third_0")
    _make_run(runs, "cell-b", subset="third_1")
    # Same benchmark, no budget: the probe shape that contaminated 08-11.
    _make_run(runs, "probe", subset="third_0", reasoning_budget=None)
    _make_prepared(tmp_path / "datasets", SPEC.benchmark_id)

    manifest = build_manifest(runs, tmp_path / "datasets")
    rung = manifest["tables"][SPEC.benchmark_id]["rungs"]["BF16"]
    assert rung["run_ids"] == ["cell-a", "cell-b"]
    assert rung["subsets"] == ["third_0", "third_1"]
    assert rung["gpu_hours"] == 2.0
    assert manifest["datasets"][SPEC.benchmark_id]["examples_sha256"] == "e" * 64
    assert manifest["datasets"][SPEC.benchmark_id]["dataset_sha256_observed"] == ["d" * 64]


def test_manifest_discovers_agent_conditions(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _make_run(
        runs, "agent-1", benchmark="agent_repo_tasks", harness="mini-swe", reasoning_budget=8192
    )
    _make_run(
        runs, "agent-2", benchmark="agent_repo_tasks", harness="mini-swe", reasoning_budget=8192
    )
    _make_run(
        runs,
        "agent-unbudgeted",
        benchmark="agent_repo_tasks",
        harness="mini-swe",
        reasoning_budget=None,
    )
    _make_run(
        runs,
        "agent-failed",
        benchmark="agent_repo_tasks",
        harness="mini-swe",
        reasoning_budget=8192,
        status="RUN_FAILED",
    )
    groups = discover_agent_cells(sorted(runs.iterdir()))
    by_budget = {g["reasoning_budget"]: g for g in groups}
    # Budgeted and unbudgeted runs are different conditions, never one group —
    # and an incomplete run is not a cell.
    assert by_budget[8192]["run_ids"] == ["agent-1", "agent-2"]
    assert by_budget[None]["run_ids"] == ["agent-unbudgeted"]


def test_methods_row_extracts_uniform_settings(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _make_run(runs, "cell-a", subset="third_0")
    _make_run(runs, "cell-b", subset="third_1", quantization="IQ2_M")
    _make_prepared(tmp_path / "datasets", SPEC.benchmark_id)

    row = benchmark_methods_row(sorted(runs.iterdir()), SPEC, tmp_path / "datasets")
    assert row["temperature"] == 0.6
    assert row["max_output_tokens"] == 126976
    assert row["dataset_sha256"] == "d" * 64
    assert row["subsets"] == ["third_0", "third_1"]
    assert row["n_items"] == 3


def test_methods_row_fails_loud_on_drift(tmp_path: Path) -> None:
    """Two cells of one board with different temperatures is a broken condition;
    averaging over it would be the measurement-artifact failure shape."""
    runs = tmp_path / "runs"
    _make_run(runs, "cell-a", subset="third_0", temperature=0.6)
    _make_run(runs, "cell-b", subset="third_1", temperature=0.7)
    _make_prepared(tmp_path / "datasets", SPEC.benchmark_id)

    with pytest.raises(MethodsDrift, match="temperature"):
        benchmark_methods_row(sorted(runs.iterdir()), SPEC, tmp_path / "datasets")


def test_model_rows_report_the_exact_weights(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _make_run(runs, "cell-a", quantization="BF16")
    _make_run(runs, "cell-b", quantization="IQ2_M", subset="third_1")
    rows = model_methods_rows(sorted(runs.iterdir()))
    by_rung = {r["rung"]: r for r in rows}
    assert set(by_rung) == {"BF16", "IQ2_M"}
    assert by_rung["BF16"]["manifest_id"] == "m-BF16"
    assert by_rung["BF16"]["total_bytes"] == 1024**3
    assert by_rung["IQ2_M"]["file_sha256"] == ["f" * 64]


def test_appendix_renders_from_synthetic_runs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for spec in CODE_SPECS:
        _make_run(
            runs,
            f"cell-{spec.benchmark_id}",
            benchmark=spec.benchmark_id,
            reasoning_budget=spec.reasoning_budget,
        )
        _make_prepared(tmp_path / "datasets", spec.benchmark_id)
    # BFCL is absent on purpose: an unrun board must fail loud, not render as
    # an empty row that looks complete.
    with pytest.raises(MethodsDrift, match="BFCL"):
        render_methods_appendix(runs, tmp_path / "datasets")


def test_rungs_are_ordered_largest_to_smallest() -> None:
    assert RUNGS[0] == "BF16"
    assert RUNGS[-1] == "IQ2_M"


def test_agent_spec_selects_only_the_pinned_condition(tmp_path: Path) -> None:
    """The pilot (unbudgeted), the delivery probes (512/32), and any limit-test
    profile must all be invisible to the agent board."""
    from qeval.analysis.paper_pack import AGENT_SPEC, agent_termination_counts, spec_cells

    runs = tmp_path / "runs"

    def agent_run(name: str, *, budget: int | None, profile: str | None) -> Path:
        run_dir = _make_run(
            runs,
            name,
            benchmark=AGENT_SPEC.benchmark_id,
            harness="mini-swe-agent",
            reasoning_budget=budget,
            metrics={"t-1": 1.0, "t-2": 0.0},
        )
        if profile is not None:
            config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
            config["harness_profile"] = profile
            (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        return run_dir

    agent_run("pilot", budget=None, profile=AGENT_SPEC.harness_profile)
    agent_run("probe-512", budget=512, profile=AGENT_SPEC.harness_profile)
    agent_run("limit-test", budget=AGENT_SPEC.reasoning_budget, profile="calls3-wall900s-tools200")
    cell_dir = agent_run(
        "ladder-cell", budget=AGENT_SPEC.reasoning_budget, profile=AGENT_SPEC.harness_profile
    )
    # The ladder cell's metric rows carry termination metadata; rewrite them
    # with one budget_exhausted to check the counts.
    (cell_dir / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "run_id": "ladder-cell",
                    "request_id": t,
                    "example_id": t,
                    "metric": AGENT_SPEC.metric,
                    "value": v,
                    "unit": "boolean",
                    "evaluator": "task_validator",
                    "metadata": {"termination_reason": reason},
                }
            )
            for t, v, reason in [("t-1", 1.0, "success"), ("t-2", 0.0, "budget_exhausted")]
        )
        + "\n"
    )
    # The synthetic runs' configs lack a benchmark subset (agent runs have
    # none) and carry context 131072, matching the spec.
    cells = spec_cells(sorted(runs.iterdir()), AGENT_SPEC, "BF16")
    assert [c.run_id for c in cells] == ["ladder-cell"]
    assert agent_termination_counts(cells) == {"success": 1, "budget_exhausted": 1}
