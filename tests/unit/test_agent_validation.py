"""Tests for agent-task scoring (`qeval.agents.validation`).

The blocker this module exists to remove: mini-SWE runs produced trajectories
and no metric, and `summary.json` counted an unscored task as a failure. Both
failure directions are covered here — a task that cannot be scored must be
reported as unscored, and a broken fixture must not look like a failed model.
"""

from __future__ import annotations

import subprocess as sp
from pathlib import Path

import pytest

from qeval.agents.base import AgentTask
from qeval.agents.sandbox import FilesystemSandbox, restore_paths, seed_workspace
from qeval.agents.validation import (
    ValidatorOutcome,
    run_task_validator,
    summarize_agent_results,
    validator_launch_command,
)
from qeval.external.base import ExternalToolUnavailable


@pytest.fixture
def infra_dir(tmp_path: Path) -> Path:
    """A validator environment that looks synced."""
    infra = tmp_path / "infra_validator"
    (infra / ".venv").mkdir(parents=True)
    return infra


def _task(**kwargs: object) -> AgentTask:
    defaults: dict[str, object] = {
        "id": "t1",
        "prompt": "fix it",
        "validator_command": ["python", "-m", "pytest", "-q", "tests"],
    }
    return AgentTask.model_validate({**defaults, **kwargs})


def _fake_completed(returncode: int, stdout: str = "", stderr: str = ""):  # noqa: ANN202
    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        return sp.CompletedProcess(cmd, returncode, stdout, stderr)

    return fake_run


# --------------------------------------------------------------------------- #
# missing-value behaviour
# --------------------------------------------------------------------------- #
def test_no_validator_command_is_unscored_not_failed(tmp_path: Path, infra_dir: Path) -> None:
    outcome = run_task_validator(_task(validator_command=None), tmp_path, infra_dir=infra_dir)
    assert outcome.executed is False
    assert outcome.passed is None
    assert outcome.validator_score is None


def test_missing_validator_env_fails_closed(tmp_path: Path) -> None:
    """Scoring every task zero against a missing environment is the exact
    failure shape this project has hit four times: a silent misconfiguration
    that yields plausible zeros."""
    with pytest.raises(ExternalToolUnavailable):
        run_task_validator(_task(), tmp_path, infra_dir=tmp_path / "not-synced")


# --------------------------------------------------------------------------- #
# exit-code mapping
# --------------------------------------------------------------------------- #
def test_exit_zero_passes(tmp_path: Path, infra_dir: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr("qeval.agents.validation.subprocess.run", _fake_completed(0, "1 passed"))
    outcome = run_task_validator(_task(), tmp_path, infra_dir=infra_dir)
    assert outcome.passed is True
    assert outcome.validator_score == 1.0
    assert outcome.exit_code == 0
    assert outcome.detail == ""


def test_exit_one_fails(tmp_path: Path, infra_dir: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr("qeval.agents.validation.subprocess.run", _fake_completed(1, "1 failed"))
    outcome = run_task_validator(_task(), tmp_path, infra_dir=infra_dir)
    assert outcome.passed is False
    assert outcome.validator_score == 0.0
    assert outcome.detail == ""


@pytest.mark.parametrize("exit_code", [2, 3, 4, 5])
def test_pytest_anomalies_score_zero_but_are_flagged(
    tmp_path: Path,
    infra_dir: Path,
    monkeypatch,  # noqa: ANN001
    exit_code: int,
) -> None:
    """A task whose tests do not exist is a broken fixture, not a model that
    failed. Both score 0, so the distinction has to be carried in the detail."""
    monkeypatch.setattr(
        "qeval.agents.validation.subprocess.run", _fake_completed(exit_code, "", "boom")
    )
    outcome = run_task_validator(_task(), tmp_path, infra_dir=infra_dir)
    assert outcome.passed is False
    assert "anomaly" in outcome.detail


def test_timeout_is_recorded_as_a_failure_not_an_exception(
    tmp_path: Path,
    infra_dir: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        raise sp.TimeoutExpired(cmd, timeout=1, output="partial", stderr=b"")

    monkeypatch.setattr("qeval.agents.validation.subprocess.run", fake_run)
    outcome = run_task_validator(_task(), tmp_path, infra_dir=infra_dir)
    assert outcome.timed_out is True
    assert outcome.passed is False
    assert outcome.stdout == "partial"


def test_launch_command_runs_in_the_pinned_environment(tmp_path: Path) -> None:
    cmd = validator_launch_command(["python", "-m", "pytest"], tmp_path)
    assert cmd[:3] == ["uv", "run", "--project"]
    assert cmd[3] == str(tmp_path.resolve())
    # `--` separates uv's own flags from the command, so a validator argument
    # like -q is never parsed by uv.
    assert cmd[4] == "--"


# --------------------------------------------------------------------------- #
# anti-cheat: protected paths
# --------------------------------------------------------------------------- #
def test_protected_paths_are_restored_before_validation(
    tmp_path: Path,
    infra_dir: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """A task that says "fix the code, not the tests" is only scored that way if
    the tests are restored first."""
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "tests" / "test_x.py").write_text("def test_x():\n    assert compute() == 3\n")
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    seed_workspace(sandbox, workspace)
    # The agent "fixes" the test instead of the code.
    (sandbox.root / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")

    monkeypatch.setattr("qeval.agents.validation.subprocess.run", _fake_completed(0))
    outcome = run_task_validator(
        _task(workspace_dir="workspace", validator_protected_paths=["tests"]),
        sandbox.root,
        infra_dir=infra_dir,
        repo_root=tmp_path,
    )
    assert outcome.restored_paths == ["tests"]
    assert "compute() == 3" in (sandbox.root / "tests" / "test_x.py").read_text()


def test_protected_paths_without_a_workspace_is_an_error(tmp_path: Path, infra_dir: Path) -> None:
    with pytest.raises(ValueError, match="workspace_dir"):
        run_task_validator(
            _task(validator_protected_paths=["tests"]), tmp_path, infra_dir=infra_dir
        )


def test_restore_paths_rejects_a_path_absent_from_the_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "w"
    workspace.mkdir()
    with pytest.raises(FileNotFoundError):
        restore_paths(workspace, tmp_path / "s", ["tests"])


# --------------------------------------------------------------------------- #
# workspace seeding
# --------------------------------------------------------------------------- #
def test_seed_workspace_copies_the_tree_and_skips_caches(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "pkg" / "__pycache__").mkdir(parents=True)
    (workspace / "pkg" / "mod.py").write_text("x = 1\n")
    (workspace / "pkg" / "__pycache__" / "mod.pyc").write_text("junk")
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    seed_workspace(sandbox, workspace)
    assert (sandbox.root / "pkg" / "mod.py").read_text() == "x = 1\n"
    # A stray cache would make one machine's starting state differ from another's.
    assert not (sandbox.root / "pkg" / "__pycache__").exists()


def test_seed_workspace_fails_closed_on_a_missing_tree(tmp_path: Path) -> None:
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    with pytest.raises(FileNotFoundError):
        seed_workspace(sandbox, tmp_path / "nope")


# --------------------------------------------------------------------------- #
# summary accounting
# --------------------------------------------------------------------------- #
def test_unscored_tasks_are_not_counted_as_failures() -> None:
    """The old summary used truthiness, so a task the agent had actually solved
    but that carried no validator was reported as failed and exited 1."""
    counts = summarize_agent_results(
        [
            {"passed": True, "termination_reason": "success"},
            {"passed": False, "termination_reason": "success"},
            {"passed": None, "termination_reason": "success"},
        ]
    )
    assert counts["tasks_passed"] == 1
    assert counts["tasks_failed"] == 1
    assert counts["tasks_unscored"] == 1
    assert counts["tasks_requested"] == 3


def test_termination_counts_are_independent_of_outcome() -> None:
    """ "Failed because it ran out of budget" and "failed because it reasoned
    wrongly" are different findings, so the two axes are counted separately."""
    counts = summarize_agent_results(
        [
            {"passed": False, "termination_reason": "budget_exhausted"},
            {"passed": True, "termination_reason": "budget_exhausted"},
            {"passed": None, "termination_reason": "harness_error"},
        ]
    )
    assert counts["tasks_budget_exhausted"] == 2
    assert counts["tasks_harness_error"] == 1
    assert counts["tasks_failed"] == 1
    assert counts["tasks_passed"] == 1


def test_validator_outcome_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="extra"):
        ValidatorOutcome(executed=True, surprise=1)  # type: ignore[call-arg]


def test_agent_benchmark_id_uses_the_directory_for_generic_stems(tmp_path: Path) -> None:
    """`agent_repo_tasks/tasks.jsonl` is the agent_repo_tasks benchmark; "tasks"
    names the file's role, not the task set."""
    from qeval.agents.base import agent_benchmark_id

    task_dir = tmp_path / "agent_repo_tasks"
    task_dir.mkdir()
    assert agent_benchmark_id(task_dir / "tasks.jsonl") == "agent_repo_tasks"
    assert agent_benchmark_id(task_dir / "examples.jsonl") == "agent_repo_tasks"


def test_agent_benchmark_id_uses_a_distinctive_stem_directly(tmp_path: Path) -> None:
    from qeval.agents.base import agent_benchmark_id

    assert agent_benchmark_id(tmp_path / "swe_probe_tasks.jsonl") == "swe_probe_tasks"
