"""The `swe-bench-live` validator kind: dispatch, fail-closed preconditions,
and how the upstream script's results.json / report.json map onto
passed / unscored without ever manufacturing a plausible zero.

Subprocess and docker boundaries are faked; what is covered is the decision
logic (the same contract as tests/unit/test_swebench_integration.py).
"""

from __future__ import annotations

import json
import subprocess as sp
from pathlib import Path
from typing import Any

import pytest

from qeval.agents.base import ARTIFACTS_DIRNAME, AgentTask
from qeval.agents.swe_live_validators import (
    SWEBENCH_LIVE_INFRA_DIR,
    run_swebench_live_validator,
    swebench_live_checkout_problem,
    swebench_live_eval_command,
)
from qeval.agents.validation import ValidatorOutcome, run_task_validator
from qeval.external.base import ExternalToolUnavailable

PINNED = "docker.io/starryzhang/sweb.eval.x86_64.org_1776_repo-1@sha256:" + "ab" * 32


def _task(tmp_path: Path, **overrides: Any) -> AgentTask:
    instances = tmp_path / "instances.jsonl"
    if not instances.exists():
        instances.write_text(
            json.dumps(
                {
                    "instance_id": "t",
                    "docker_image": "starryzhang/sweb.eval.x86_64.org_1776_repo-1",
                    "test_cmds": ["cd /testbed ; cargo test"],
                    "log_parser": "def parser(log):\n    return {}\n",
                    "FAIL_TO_PASS": ["a"],
                    "PASS_TO_PASS": [],
                }
            )
            + "\n"
        )
    metadata = {
        "validator": "swe-bench-live",
        "instances_path": str(instances),
        "image": PINNED,
        "repo": "org/Repo",
        "base_commit": "abc",
        "language": "rust",
    }
    metadata.update(overrides)
    return AgentTask(id="t", prompt="fix it", metadata=metadata)


def _infra(tmp_path: Path) -> Path:
    infra = tmp_path / "infra"
    (infra / ".venv").mkdir(parents=True, exist_ok=True)
    return infra


def _vendor(tmp_path: Path, *, submodule: bool = True) -> Path:
    vendor = tmp_path / "vendor"
    (vendor / ".git").mkdir(parents=True, exist_ok=True)
    (vendor / "evaluation").mkdir(exist_ok=True)
    (vendor / "evaluation" / "evaluation.py").write_text("# upstream\n")
    if submodule:
        (vendor / "launch" / "launch" / "core").mkdir(parents=True, exist_ok=True)
        (vendor / "launch" / "launch" / "core" / "runtime.py").write_text("# RepoLaunch\n")
    return vendor


def _write_patch(sandbox_root: Path) -> None:
    artifacts = sandbox_root / ARTIFACTS_DIRNAME
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "model_patch.diff").write_text("diff --git a/x b/x\n")


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def _fake_eval(verdict: str | None, *, returncode: int = 0, report_resolved: bool | None = None):  # noqa: ANN202
    """`verdict` is which results.json bucket the instance lands in
    (success/failure/error/incomplete), None writes no results at all."""
    seen: dict[str, Any] = {}

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        seen["cmd"] = cmd
        seen["cwd"] = kwargs["cwd"]
        instance_id = _arg(cmd, "--instance_ids")
        seen["dataset_rows"] = [
            json.loads(line) for line in Path(_arg(cmd, "--dataset")).read_text().splitlines()
        ]
        seen["preds"] = json.loads(Path(_arg(cmd, "--patch_dir")).read_text())
        if verdict is not None:
            output_dir = Path(_arg(cmd, "--output_dir"))
            (output_dir / instance_id).mkdir(parents=True, exist_ok=True)
            results = {k: [] for k in ("success_ids", "failure_ids", "error_ids", "incomplete_ids")}
            results[f"{verdict}_ids"].append(instance_id)
            (output_dir / "results.json").write_text(json.dumps(results))
            resolved = verdict == "success" if report_resolved is None else report_resolved
            if verdict in ("success", "failure"):
                (output_dir / instance_id / "report.json").write_text(
                    json.dumps({"instance_id": instance_id, "resolved": resolved})
                )
        return sp.CompletedProcess(cmd, returncode, "eval out", "")

    fake_run.seen = seen  # type: ignore[attr-defined]
    return fake_run


# --------------------------------------------------------------------------- #
# dispatch + fail-closed preconditions
# --------------------------------------------------------------------------- #
def test_run_task_validator_routes_live_tasks(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    seen: dict[str, str] = {}

    def fake(task, sandbox_root, **kwargs):  # noqa: ANN001, ANN202
        seen["task"] = task.id
        return ValidatorOutcome(executed=False, detail="routed-live")

    monkeypatch.setattr("qeval.agents.swe_live_validators.run_swebench_live_validator", fake)
    outcome = run_task_validator(_task(tmp_path), tmp_path)
    assert seen["task"] == "t"
    assert outcome.detail == "routed-live"


def test_fails_closed_without_the_scoring_env(tmp_path: Path) -> None:
    with pytest.raises(ExternalToolUnavailable, match="uv sync"):
        run_swebench_live_validator(_task(tmp_path), tmp_path, infra_dir=tmp_path / "absent")


def test_fails_closed_without_the_vendored_checkout(tmp_path: Path) -> None:
    with pytest.raises(ExternalToolUnavailable, match="not vendored"):
        run_swebench_live_validator(
            _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=tmp_path / "nope"
        )


def test_fails_closed_without_the_repolaunch_submodule(tmp_path: Path) -> None:
    """A plain clone imports nothing: evaluation.py needs <cwd>/launch."""
    bare = _vendor(tmp_path / "bare", submodule=False)
    assert "submodule" in swebench_live_checkout_problem(bare)
    assert swebench_live_checkout_problem(_vendor(tmp_path / "full")) == ""
    with pytest.raises(ExternalToolUnavailable, match="submodule"):
        run_swebench_live_validator(
            _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=bare
        )


def test_fails_closed_without_instance_data(tmp_path: Path) -> None:
    task = _task(tmp_path, instances_path=str(tmp_path / "missing.jsonl"))
    with pytest.raises(ExternalToolUnavailable, match="fetch"):
        run_swebench_live_validator(
            task, tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
        )


def test_fails_closed_when_the_instance_is_not_in_the_data(tmp_path: Path) -> None:
    _task(tmp_path)  # writes instances.jsonl with instance "t"
    other = AgentTask(
        id="u",
        prompt="x",
        metadata={
            "validator": "swe-bench-live",
            "instances_path": str(tmp_path / "instances.jsonl"),
        },
    )
    with pytest.raises(ExternalToolUnavailable, match="not present"):
        run_swebench_live_validator(
            other, tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
        )


# --------------------------------------------------------------------------- #
# outcome semantics
# --------------------------------------------------------------------------- #
def test_no_patch_scores_zero_when_the_agent_really_ran(tmp_path: Path) -> None:
    outcome = run_swebench_live_validator(
        _task(tmp_path),
        tmp_path,
        infra_dir=_infra(tmp_path),
        vendor_dir=_vendor(tmp_path),
        termination_reason="budget_exhausted",
    )
    assert outcome.executed and outcome.passed is False and outcome.validator_score == 0.0


def test_no_patch_after_a_harness_error_is_unscored(tmp_path: Path) -> None:
    outcome = run_swebench_live_validator(
        _task(tmp_path),
        tmp_path,
        infra_dir=_infra(tmp_path),
        vendor_dir=_vendor(tmp_path),
        termination_reason="harness_error",
    )
    assert not outcome.executed and outcome.passed is None


@pytest.mark.parametrize(
    ("verdict", "expected_passed", "expected_score"),
    [("success", True, 1.0), ("failure", False, 0.0)],
)
def test_the_upstream_results_decide(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
    verdict: str,
    expected_passed: bool,
    expected_score: float,
) -> None:
    _write_patch(tmp_path)
    fake = _fake_eval(verdict)
    monkeypatch.setattr("qeval.agents.swe_live_validators.subprocess.run", fake)
    vendor = _vendor(tmp_path)
    outcome = run_swebench_live_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=vendor
    )
    assert outcome.executed
    assert outcome.passed is expected_passed
    assert outcome.validator_score == expected_score
    # The script must run from the vendored checkout (it imports <cwd>/launch).
    assert Path(fake.seen["cwd"]) == vendor.resolve()


def test_the_harness_scores_in_the_pinned_image(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The one-row dataset handed to the script carries the digest the agent
    worked in, not the floating tag the upstream row names."""
    _write_patch(tmp_path)
    fake = _fake_eval("success")
    monkeypatch.setattr("qeval.agents.swe_live_validators.subprocess.run", fake)
    run_swebench_live_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
    )
    rows = fake.seen["dataset_rows"]
    assert len(rows) == 1 and rows[0]["instance_id"] == "t"
    assert rows[0]["docker_image"] == PINNED
    assert rows[0]["test_cmds"] == ["cd /testbed ; cargo test"]  # upstream fields intact
    assert fake.seen["preds"]["t"]["model_patch"].startswith("diff --git")


@pytest.mark.parametrize("verdict", ["error", "incomplete"])
def test_errored_or_incomplete_is_unscored_not_failed(
    tmp_path: Path, monkeypatch, verdict: str
) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr("qeval.agents.swe_live_validators.subprocess.run", _fake_eval(verdict))
    outcome = run_swebench_live_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
    )
    assert not outcome.executed and outcome.passed is None
    assert "unscored" in outcome.detail


def test_missing_results_is_unscored_with_the_output_kept(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr(
        "qeval.agents.swe_live_validators.subprocess.run", _fake_eval(None, returncode=1)
    )
    outcome = run_swebench_live_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
    )
    assert not outcome.executed and outcome.passed is None
    assert outcome.stdout == "eval out"


def test_disagreeing_results_and_report_are_unscored(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr(
        "qeval.agents.swe_live_validators.subprocess.run",
        _fake_eval("success", report_resolved=False),
    )
    outcome = run_swebench_live_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
    )
    assert not outcome.executed and "disagree" in outcome.detail


def test_timeout_is_a_failure_not_an_exception(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)

    def slow(cmd, **kwargs):  # noqa: ANN001, ANN202
        raise sp.TimeoutExpired(cmd, kwargs["timeout"], output="partial", stderr="")

    monkeypatch.setattr("qeval.agents.swe_live_validators.subprocess.run", slow)
    outcome = run_swebench_live_validator(
        _task(tmp_path), tmp_path, infra_dir=_infra(tmp_path), vendor_dir=_vendor(tmp_path)
    )
    assert outcome.executed and outcome.timed_out and outcome.passed is False
    assert outcome.stdout == "partial"


# --------------------------------------------------------------------------- #
# the command
# --------------------------------------------------------------------------- #
def test_eval_command_targets_the_pinned_env_and_upstream_flags(tmp_path: Path) -> None:
    command = swebench_live_eval_command(
        instance_path=tmp_path / "instance.jsonl",
        predictions_path=tmp_path / "preds.json",
        instance_id="t",
        output_dir=tmp_path / "logs",
    )
    assert str(SWEBENCH_LIVE_INFRA_DIR.resolve()) in command
    assert command[command.index("--project") + 3 :][:3] == [
        "python",
        "-m",
        "evaluation.evaluation",
    ]
    assert _arg(command, "--platform") == "linux"
    assert _arg(command, "--workers") == "1"
    assert _arg(command, "--overwrite") == "1"
    assert _arg(command, "--instance_ids") == "t"
    # Absolute: the script runs with cwd set to the vendored checkout.
    for flag in ("--dataset", "--patch_dir", "--output_dir"):
        assert Path(_arg(command, flag)).is_absolute()
