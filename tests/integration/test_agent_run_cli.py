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
