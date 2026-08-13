"""End-to-end `qeval agent validate` / `qeval agent run` against the mock
engine and the reference tool loop harness."""

from __future__ import annotations

from pathlib import Path

import orjson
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
