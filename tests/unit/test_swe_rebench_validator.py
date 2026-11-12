"""The `swe-rebench` validator kind: dispatch, fail-closed preconditions and
the standard SWE-bench report semantics through Nebius's harness fork."""

from __future__ import annotations

import json
import subprocess as sp
from pathlib import Path
from typing import Any

import pytest

from qeval.agents.base import ARTIFACTS_DIRNAME, AgentTask
from qeval.agents.swe_live_validators import (
    SWEREBENCH_INFRA_DIR,
    run_swerebench_validator,
    swerebench_eval_command,
)
from qeval.agents.validation import ValidatorOutcome, run_task_validator
from qeval.external.base import ExternalToolUnavailable

PINNED = "docker.io/swerebench/sweb.eval.x86_64.org_1776_repo-10@sha256:" + "cd" * 32


def _task(tmp_path: Path, **overrides: Any) -> AgentTask:
    instances = tmp_path / "instances.jsonl"
    if not instances.exists():
        instances.write_text(
            json.dumps(
                {
                    "instance_id": "t",
                    "image_name": "swerebench/sweb.eval.x86_64.org_1776_repo-10:latest",
                    "docker_image": "swerebench/sweb.eval.x86_64.org_1776_repo-10:latest",
                    "install_config": {"test_cmd": "pytest -rA", "log_parser": "parse_log_pytest"},
                }
            )
            + "\n"
        )
    metadata = {
        "validator": "swe-rebench",
        "instances_path": str(instances),
        "image": PINNED,
        "repo": "org/repo",
        "base_commit": "abc",
        "language": "python",
    }
    metadata.update(overrides)
    return AgentTask(id="t", prompt="fix it", metadata=metadata)


def _infra(tmp_path: Path) -> Path:
    infra = tmp_path / "infra"
    (infra / ".venv").mkdir(parents=True, exist_ok=True)
    return infra


def _write_patch(sandbox_root: Path) -> None:
    artifacts = sandbox_root / ARTIFACTS_DIRNAME
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "model_patch.diff").write_text("diff --git a/x b/x\n")


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def _fake_eval(report: dict[str, Any] | None, returncode: int = 0):  # noqa: ANN202
    seen: dict[str, Any] = {}

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        seen["cmd"] = cmd
        run_id = _arg(cmd, "--run_id")
        assert run_id.startswith("qeval-") and run_id != "qeval-"
        seen["dataset_rows"] = [
            json.loads(line) for line in Path(_arg(cmd, "--dataset_name")).read_text().splitlines()
        ]
        if report is not None:
            Path(kwargs["cwd"], f"qeval-agent.{run_id}.json").write_text(json.dumps(report))
        return sp.CompletedProcess(cmd, returncode, "eval out", "")

    fake_run.seen = seen  # type: ignore[attr-defined]
    return fake_run


def test_run_task_validator_routes_rebench_tasks(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    seen: dict[str, str] = {}

    def fake(task, sandbox_root, **kwargs):  # noqa: ANN001, ANN202
        seen["task"] = task.id
        return ValidatorOutcome(executed=False, detail="routed-rebench")

    monkeypatch.setattr("qeval.agents.swe_live_validators.run_swerebench_validator", fake)
    outcome = run_task_validator(_task(tmp_path), tmp_path)
    assert seen["task"] == "t" and outcome.detail == "routed-rebench"


def test_fails_closed_without_the_scoring_env(tmp_path: Path) -> None:
    with pytest.raises(ExternalToolUnavailable, match="uv sync"):
        run_swerebench_validator(_task(tmp_path), tmp_path, infra_dir=tmp_path / "absent")


def test_fails_closed_without_instance_data(tmp_path: Path) -> None:
    task = _task(tmp_path, instances_path=str(tmp_path / "missing.jsonl"))
    with pytest.raises(ExternalToolUnavailable, match="fetch"):
        run_swerebench_validator(task, tmp_path, infra_dir=_infra(tmp_path))


def test_no_patch_scores_zero_when_the_agent_really_ran(tmp_path: Path) -> None:
    outcome = run_swerebench_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), termination_reason="budget_exhausted"
    )
    assert outcome.executed and outcome.passed is False and outcome.validator_score == 0.0


def test_no_patch_after_a_harness_error_is_unscored(tmp_path: Path) -> None:
    outcome = run_swerebench_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), termination_reason="harness_error"
    )
    assert not outcome.executed and outcome.passed is None


@pytest.mark.parametrize(
    ("report_key", "expected_passed", "expected_score"),
    [("resolved_ids", True, 1.0), ("unresolved_ids", False, 0.0)],
)
def test_the_official_report_decides(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
    report_key: str,
    expected_passed: bool,
    expected_score: float,
) -> None:
    _write_patch(tmp_path)
    fake = _fake_eval({report_key: ["t"]})
    monkeypatch.setattr("qeval.agents.swe_live_validators.subprocess.run", fake)
    outcome = run_swerebench_validator(_task(tmp_path), tmp_path, infra_dir=_infra(tmp_path))
    assert outcome.executed
    assert outcome.passed is expected_passed
    assert outcome.validator_score == expected_score
    # The fork keys the eval container's image off `image_name`: it must be
    # the digest the agent worked in, with the sibling column kept in step.
    rows = fake.seen["dataset_rows"]
    assert len(rows) == 1
    assert rows[0]["image_name"] == PINNED and rows[0]["docker_image"] == PINNED
    assert rows[0]["install_config"]["test_cmd"] == "pytest -rA"


def test_a_harness_reported_error_is_unscored_not_failed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr(
        "qeval.agents.swe_live_validators.subprocess.run",
        _fake_eval({"error_ids": ["t"], "resolved_ids": []}),
    )
    outcome = run_swerebench_validator(_task(tmp_path), tmp_path, infra_dir=_infra(tmp_path))
    assert not outcome.executed and outcome.passed is None and "errored" in outcome.detail


def test_a_missing_report_is_unscored_with_the_output_kept(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr(
        "qeval.agents.swe_live_validators.subprocess.run", _fake_eval(None, returncode=1)
    )
    outcome = run_swerebench_validator(_task(tmp_path), tmp_path, infra_dir=_infra(tmp_path))
    assert not outcome.executed and outcome.stdout == "eval out"


def test_eval_command_targets_the_fork_env_and_namespace(tmp_path: Path) -> None:
    command = swerebench_eval_command(
        instance_path=tmp_path / "instance.jsonl",
        instance_id="t",
        predictions_filename="preds.jsonl",
        test_timeout_seconds=1800,
    )
    assert str(SWEREBENCH_INFRA_DIR.resolve()) in command
    assert "swebench.harness.run_evaluation" in command
    assert _arg(command, "--namespace") == "swerebench"
    assert _arg(command, "--cache_level") == "instance"
    assert _arg(command, "--max_workers") == "1"
    assert Path(_arg(command, "--dataset_name")).is_absolute()
