"""End-to-end `qeval agent validate` / `qeval agent run` against the mock
engine and the reference tool loop harness."""

from __future__ import annotations

from pathlib import Path

import orjson
import yaml
from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_CONFIG = REPO_ROOT / "configs" / "harnesses" / "reference_tool_loop.yaml"
SMOKE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"
TASKS = REPO_ROOT / "datasets" / "fixtures" / "reference_tool_loop_tasks.jsonl"

runner = CliRunner()


def test_agent_validate_succeeds() -> None:
    result = runner.invoke(app, ["agent", "validate", "--harness", str(HARNESS_CONFIG)])
    assert result.exit_code == 0, result.output


def test_agent_validate_fails_closed_for_unresolved_harness() -> None:
    hermes_config = REPO_ROOT / "configs" / "harnesses" / "hermes_minimal.yaml"
    result = runner.invoke(app, ["agent", "validate", "--harness", str(hermes_config)])
    assert result.exit_code != 0


def test_agent_run_completes_and_writes_trajectories(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))

    result = runner.invoke(
        app,
        [
            "agent",
            "run",
            "--harness",
            str(HARNESS_CONFIG),
            "--benchmark",
            str(TASKS),
            "--experiment",
            str(SMOKE_EXPERIMENT),
            "--max-tasks",
            "2",
        ],
    )
    # The mock engine's dumb echo can't produce valid tool-loop JSON, so tasks
    # won't *pass* — but the run must still reach a clean terminal state and
    # produce real artifacts rather than crashing.
    run_dirs = list(run_root.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    status = orjson.loads((run_dir / "status.json").read_bytes())
    assert status["state"] == "COMPLETED"

    agent_results = [
        orjson.loads(line) for line in (run_dir / "agent_results.jsonl").read_bytes().splitlines()
    ]
    assert len(agent_results) == 2
    for r in agent_results:
        assert r["termination_reason"] in {"repeated_invalid_calls", "max_turns_exhausted"}
        trajectory_path = Path(r["trajectory_path"])
        assert trajectory_path.exists()
        trajectory = orjson.loads(trajectory_path.read_bytes())
        assert trajectory["steps"]

    summary = orjson.loads((run_dir / "summary.json").read_bytes())
    assert summary["tasks_requested"] == 2
    assert result.exit_code == 1  # tasks_passed == 0 with the plain mock engine


def test_agent_run_fails_closed_on_unreachable_engine(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """An agent run against a dead endpoint must fail, not complete with every
    task marked failed. Before this, `agent run` transitioned through
    STARTING_ENGINE without starting or health-checking anything: model calls
    returned empty, and the harness recorded termination_reason
    "repeated_invalid_calls" with passed=false. A dead engine was
    indistinguishable from a model that cannot use tools — across a
    quantization ladder that reads as every rung catastrophically failing.
    """
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(tmp_path))
    result = runner.invoke(
        app,
        [
            "agent",
            "run",
            "--harness",
            str(HARNESS_CONFIG),
            "--benchmark",
            str(TASKS),
            "--experiment",
            str(SMOKE_EXPERIMENT),
            "--set",
            "engine.engine_kind=llama_cpp",
            "--set",
            "engine.launch_managed=false",
            # Port chosen to be closed; the run must refuse rather than proceed.
            "--set",
            "engine.endpoint=http://127.0.0.1:9",
            "--max-tasks",
            "1",
        ],
    )
    assert result.exit_code != 0, result.output
    assert "health check" in result.output.lower() or "engine" in result.output.lower()


def _write_tasks(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text("\n".join(orjson.dumps(r).decode() for r in records) + "\n")


def _invoke_agent_run(tasks_file: Path, run_root: Path, monkeypatch) -> object:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    return runner.invoke(
        app,
        [
            "agent",
            "run",
            "--harness",
            str(HARNESS_CONFIG),
            "--benchmark",
            str(tasks_file),
            "--experiment",
            str(SMOKE_EXPERIMENT),
        ],
    )


def test_validator_outcome_is_recorded_and_overrides_the_harness(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """The harness observes; the validator decides. Scoring must also run while
    the sandbox still exists — the workspace the agent edited is the artifact."""
    from qeval.agents.validation import ValidatorOutcome

    run_root = tmp_path / "runs"
    run_root.mkdir()
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(
        tasks_file,
        [
            {
                "id": "scored-task",
                "prompt": "do a thing",
                "validator_command": ["python", "-m", "pytest", "-q"],
            }
        ],
    )

    seen: dict[str, object] = {}

    def fake_validator(task, sandbox_root, **kwargs):  # noqa: ANN001, ANN202
        seen["sandbox_existed"] = Path(sandbox_root).is_dir()
        return ValidatorOutcome(
            executed=True, exit_code=1, passed=False, validator_score=0.0, stdout="1 failed"
        )

    monkeypatch.setattr("qeval.agents.validation.run_task_validator", fake_validator)
    result = _invoke_agent_run(tasks_file, run_root, monkeypatch)

    run_dir = next(iter(run_root.iterdir()))
    rows = [
        orjson.loads(line) for line in (run_dir / "agent_results.jsonl").read_bytes().splitlines()
    ]
    assert seen["sandbox_existed"] is True
    assert rows[0]["passed"] is False
    assert rows[0]["validator_score"] == 0.0
    assert rows[0]["validator_exit_code"] == 1
    assert (run_dir / "validator_scored-task.log").exists()

    summary = orjson.loads((run_dir / "summary.json").read_bytes())
    assert summary["tasks_failed"] == 1
    assert summary["tasks_unscored"] == 0
    assert result.exit_code == 1


def test_unscored_tasks_do_not_fail_the_run(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A task with no validator produced a trajectory and no metric — honest,
    and not a failure. The old summary counted it as one and exited 1."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, [{"id": "unscored-task", "prompt": "do a thing"}])

    class UnscoredResult:
        pass

    # The reference loop scores via `expected`; with no expectations and no
    # validator_command it returns passed=True only if it produced an answer.
    # Force the unscored shape the mini-SWE adapter produces instead.
    from qeval.agents import reference_loop as loop_mod

    original = loop_mod.ReferenceToolLoopHarness.run

    def unscored_run(self, *args, **kwargs):  # noqa: ANN001, ANN202
        result, trajectory = original(self, *args, **kwargs)
        return result.model_copy(update={"passed": None, "validator_score": None}), trajectory

    monkeypatch.setattr(loop_mod.ReferenceToolLoopHarness, "run", unscored_run)
    result = _invoke_agent_run(tasks_file, run_root, monkeypatch)

    run_dir = next(iter(run_root.iterdir()))
    summary = orjson.loads((run_dir / "summary.json").read_bytes())
    assert summary["tasks_unscored"] == 1
    assert summary["tasks_failed"] == 0
    assert result.exit_code == 0, "an unscored run is not a failed run"


def test_missing_workspace_dir_fails_before_the_engine_starts(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """A task pointing at a missing tree would run against an empty sandbox and
    score zero — indistinguishable from a model that failed."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(
        tasks_file,
        [{"id": "t", "prompt": "p", "workspace_dir": "datasets/fixtures/does-not-exist"}],
    )
    result = _invoke_agent_run(tasks_file, run_root, monkeypatch)
    assert result.exit_code != 0
    assert "workspace_dir" in result.output

    run_dir = next(iter(run_root.iterdir()))
    status = orjson.loads((run_dir / "status.json").read_bytes())
    assert status["state"] == "VALIDATION_FAILED"


def test_workspace_is_seeded_into_the_sandbox(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    run_root = tmp_path / "runs"
    run_root.mkdir()
    workspace = REPO_ROOT / "datasets" / "fixtures" / "agent_repo_tasks" / "repos" / "calc-average"
    if not workspace.is_dir():  # pragma: no cover - fixture set not yet authored
        import pytest

        pytest.skip("agent_repo_tasks fixtures not present")

    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(
        tasks_file,
        [
            {
                "id": "seeded",
                "prompt": "p",
                "workspace_dir": str(workspace.relative_to(REPO_ROOT)),
            }
        ],
    )
    seen: dict[str, object] = {}
    from qeval.agents import reference_loop as loop_mod

    original = loop_mod.ReferenceToolLoopHarness.run

    def observing_run(self, task, endpoint, budget, sandbox=None, generation=None):  # noqa: ANN001, ANN202
        seen["files"] = sorted(p.name for p in Path(sandbox.root).rglob("*.py"))
        seen["generation_passed"] = generation is not None
        return original(self, task, endpoint, budget, sandbox, generation)

    monkeypatch.setattr(loop_mod.ReferenceToolLoopHarness, "run", observing_run)
    _invoke_agent_run(tasks_file, run_root, monkeypatch)
    assert seen["files"], "workspace files should be present in the sandbox"
    assert seen["generation_passed"] is True


def test_agent_run_flows_through_the_reporting_pipeline(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """An agent run used to score correctly and still be invisible to the
    reporting pipeline: no metrics.jsonl, a condition identity borrowed from the
    base experiment, no timestamps for cost. Building the agent ladder on that
    would have meant a bespoke script and selecting cells by name — the one rule
    this project has paid for four times. An agent run must be selectable,
    poolable and exportable exactly like a single-shot run.
    """
    from qeval.agents.validation import ValidatorOutcome
    from qeval.analysis.ladder import pool_metric, select_cells
    from qeval.exports.long_format import build_long_format_rows

    run_root = tmp_path / "runs"
    run_root.mkdir()
    tasks_file = tmp_path / "pipeline_probe_tasks.jsonl"
    _write_tasks(
        tasks_file,
        [
            {
                "id": "solved-task",
                "prompt": "do a thing",
                "validator_command": ["python", "-m", "pytest", "-q"],
            }
        ],
    )
    monkeypatch.setattr(
        "qeval.agents.validation.run_task_validator",
        lambda task, sandbox_root, **kwargs: ValidatorOutcome(  # noqa: ARG005
            executed=True, exit_code=0, passed=True, validator_score=1.0, stdout="1 passed"
        ),
    )
    result = _invoke_agent_run(tasks_file, run_root, monkeypatch)
    assert result.exit_code == 0, result.output
    run_dir = next(iter(run_root.iterdir()))

    # The recorded condition describes what actually ran — this task set through
    # this harness — not the base experiment's benchmark.
    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    assert resolved["benchmark"]["id"] == "pipeline_probe_tasks"
    assert resolved["benchmark"]["dataset_path"] == str(tasks_file)
    assert resolved["harness"] == "reference-tool-loop"
    # The harness limits are part of the condition: a step_limit=3 probe and a
    # real cell must never share an identity (the BF16 pilot nearly pooled with
    # one). The string mirrors reference_tool_loop.yaml's budget.
    assert resolved["harness_profile"] == "calls20-wall300s-tools30"

    rows = build_long_format_rows([run_dir])
    assert [(r["example_id"], r["metric"], r["value"]) for r in rows] == [
        ("solved-task", "task_passed", 1.0)
    ]
    assert rows[0]["benchmark"] == "pipeline_probe_tasks"
    assert rows[0]["harness"] == "reference-tool-loop"
    assert rows[0]["harness_profile"] == "calls20-wall300s-tools30"

    seed = resolved["generation"].get("seed")
    cells = select_cells(
        [run_dir], benchmark="pipeline_probe_tasks", seed=seed, harness="reference-tool-loop"
    )
    assert len(cells) == 1
    assert cells[0].gpu_hours is not None, "cost must be reportable per rung"
    assert cells[0].harness_profile == "calls20-wall300s-tools30"
    assert pool_metric(cells, "task_passed", binarize_at=1.0) == {"solved-task": 1.0}
    assert not select_cells(
        [run_dir],
        benchmark="pipeline_probe_tasks",
        seed=seed,
        harness_profile="calls3-wall300s-tools30",
    ), "a different limit profile is a different condition"


def test_unscored_agent_task_exports_a_null_row_not_a_zero(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """Unscored must stay distinct from failed all the way through the pipeline:
    the metric row carries value null, and pool_metric drops it rather than
    counting a phantom failure."""
    from qeval.agents import reference_loop as loop_mod
    from qeval.analysis.ladder import pool_metric, select_cells

    run_root = tmp_path / "runs"
    run_root.mkdir()
    tasks_file = tmp_path / "unscored_probe_tasks.jsonl"
    _write_tasks(tasks_file, [{"id": "unscored-task", "prompt": "do a thing"}])

    original = loop_mod.ReferenceToolLoopHarness.run

    def unscored_run(self, *args, **kwargs):  # noqa: ANN001, ANN202
        result, trajectory = original(self, *args, **kwargs)
        return result.model_copy(update={"passed": None, "validator_score": None}), trajectory

    monkeypatch.setattr(loop_mod.ReferenceToolLoopHarness, "run", unscored_run)
    _invoke_agent_run(tasks_file, run_root, monkeypatch)
    run_dir = next(iter(run_root.iterdir()))

    metrics = [orjson.loads(line) for line in (run_dir / "metrics.jsonl").read_bytes().splitlines()]
    assert len(metrics) == 1
    assert metrics[0]["value"] is None
    assert metrics[0]["metadata"]["termination_reason"]

    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    cells = select_cells(
        [run_dir], benchmark="unscored_probe_tasks", seed=resolved["generation"].get("seed")
    )
    assert len(cells) == 1
    assert pool_metric(cells, "task_passed", binarize_at=1.0) == {}


def test_reference_loop_reports_engine_error_not_invalid_calls() -> None:
    """A transport failure must terminate as engine_error, never be counted as
    an invalid model call."""
    from qeval.agents.base import AgentTask
    from qeval.agents.budgets import AgentBudget
    from qeval.agents.reference_loop import ReferenceToolLoopHarness
    from qeval.agents.sandbox import FilesystemSandbox
    from qeval.schemas import EngineSection, GenerationResponse, ResponseError

    class DeadEngine:
        def generate(self, requests):  # noqa: ANN001, ANN202
            return [
                GenerationResponse(
                    request_id=r.request_id,
                    engine_request_id=None,
                    text="",
                    finish_reason=None,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    started_at="2026-01-01T00:00:00.000Z",
                    completed_at="2026-01-01T00:00:00.100Z",
                    latency_seconds=0.1,
                    content_hash="h",
                    error=ResponseError(type="connection_error", message="connection refused"),
                )
                for r in requests
            ]

    import qeval.engines as engines_mod

    harness = ReferenceToolLoopHarness()
    task = AgentTask(id="t", prompt="do a thing", expected={"expected_answer": "x"})
    section = EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:9")
    budget = AgentBudget(
        kind="normalized",
        wall_time_seconds=60,
        max_model_calls=5,
        max_generated_tokens=1000,
        max_tool_calls=5,
        max_subagents=0,
        network_access=False,
    )
    original = engines_mod.build_engine_adapter
    engines_mod.build_engine_adapter = lambda *a, **k: DeadEngine()  # type: ignore[assignment]
    try:
        result, trajectory = harness.run(task, section, budget, FilesystemSandbox())
    finally:
        engines_mod.build_engine_adapter = original  # type: ignore[assignment]
    assert result.termination_reason == "engine_error"
    assert trajectory.termination_reason == "engine_error"
    assert result.model_calls == 0, "a failed transport is not a model call"


def _fixture_task_ids() -> list[str]:
    return [orjson.loads(line)["id"] for line in TASKS.read_bytes().splitlines() if line.strip()]


def test_subset_ids_file_selects_tasks_and_is_recorded_as_the_subset_condition(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """A 500-instance board runs as committed shards. The shard must filter the
    tasks AND land in the resolved config's benchmark.subset_ids_file, so the
    shards keep one benchmark id and pool via the `subset` dimension — exactly
    how the code benchmarks' thirds already work."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    ids = _fixture_task_ids()
    wanted = [ids[0], ids[-1]]
    subset = tmp_path / "shard_00.json"
    subset.write_text(orjson.dumps({"name": "shard_00", "ids": wanted}).decode())

    runner.invoke(
        app,
        [
            "agent",
            "run",
            "--harness",
            str(HARNESS_CONFIG),
            "--benchmark",
            str(TASKS),
            "--experiment",
            str(SMOKE_EXPERIMENT),
            "--subset-ids-file",
            str(subset),
        ],
    )
    (run_dir,) = list(run_root.iterdir())
    agent_results = [
        orjson.loads(line) for line in (run_dir / "agent_results.jsonl").read_bytes().splitlines()
    ]
    assert [r["task_id"] for r in agent_results] == wanted
    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    assert resolved["benchmark"]["subset_ids_file"] == str(subset)
    assert resolved["benchmark"]["max_samples"] is None


def test_stale_subset_ids_fail_before_anything_runs(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """An id-list that only partly matches would silently shrink the cell,
    and a shrunken shard pools into the board looking like every other."""
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    subset = tmp_path / "stale.json"
    subset.write_text(
        orjson.dumps({"ids": [_fixture_task_ids()[0], "no-such-task-anywhere"]}).decode()
    )
    result = runner.invoke(
        app,
        [
            "agent",
            "run",
            "--harness",
            str(HARNESS_CONFIG),
            "--benchmark",
            str(TASKS),
            "--experiment",
            str(SMOKE_EXPERIMENT),
            "--subset-ids-file",
            str(subset),
        ],
    )
    assert result.exit_code == 1
    assert "no-such-task-anywhere" in result.output
    assert list(run_root.iterdir()) == []
