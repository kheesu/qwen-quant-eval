"""Tests for the SWE-bench Lite integration: the adapter's per-task container
path and the official-harness validator.

No docker and no real SWE-bench harness run here — subprocess boundaries are
faked. What is covered is the decision logic on both sides: which base config
and environment a container task gets, how the submitted patch is extracted,
and how the validator maps the official report (or its absence) onto
passed/unscored without ever manufacturing a plausible zero.
"""

from __future__ import annotations

import json
import subprocess as sp
from pathlib import Path
from typing import Any

import pytest

from qeval.agents.base import ARTIFACTS_DIRNAME, AgentTask
from qeval.agents.budgets import AgentBudget
from qeval.agents.mini_swe import MiniSWEAgentHarness, _docker_image_problem
from qeval.agents.sandbox import FilesystemSandbox
from qeval.agents.validation import (
    SWEBENCH_INFRA_DIR,
    run_swebench_validator,
    run_task_validator,
    swebench_eval_command,
)
from qeval.external.base import ExternalToolUnavailable
from qeval.schemas import EngineSection

BUDGET = AgentBudget(
    kind="normalized",
    wall_time_seconds=600,
    max_model_calls=10,
    max_generated_tokens=1000,
    max_tool_calls=10,
    max_subagents=0,
    network_access=True,
)

IMAGE = "docker.io/swebench/sweb.eval.x86_64.repo_1776_x-1:latest"


def _patch_agent_process(monkeypatch, fake_run) -> None:  # noqa: ANN001
    """Route the adapter's process launch through a `subprocess.run`-shaped
    fake: a CompletedProcess is a normal exit, a raised TimeoutExpired is the
    backstop firing. The adapter itself launches via Popen in its own process
    group (so a backstop kills uv AND the mini child), which is why the seam is
    `_run_agent_process` rather than `subprocess.run`."""

    def shim(cmd, *, env, cwd, timeout):  # noqa: ANN001, ANN202
        try:
            proc = fake_run(cmd, env=env, cwd=cwd, timeout=timeout)
        except sp.TimeoutExpired as exc:
            return -1, str(exc.output or ""), str(exc.stderr or ""), True
        return proc.returncode, proc.stdout or "", proc.stderr or "", False

    monkeypatch.setattr("qeval.agents.mini_swe._run_agent_process", shim)


def _swebench_task(tmp_path: Path | None = None, **metadata_overrides: Any) -> AgentTask:
    metadata: dict[str, Any] = {
        "validator": "swe-bench",
        "instances_path": "datasets/prepared/swe-bench-lite/instances.jsonl",
        "image": IMAGE,
        "repo": "repo/x",
        "base_commit": "abc123",
    }
    if tmp_path is not None:
        instances = tmp_path / "instances.jsonl"
        if not instances.exists():
            instances.write_text(json.dumps({"instance_id": "t"}) + "\n")
        metadata["instances_path"] = str(instances)
    metadata.update(metadata_overrides)
    return AgentTask(id="t", prompt="fix it", metadata=metadata)


def _fixture_task() -> AgentTask:
    return AgentTask(id="t", prompt="fix it")


def _harness(tmp_path: Path) -> MiniSWEAgentHarness:
    vendor = tmp_path / "vendor"
    infra = tmp_path / "infra"
    (vendor / ".git").mkdir(parents=True, exist_ok=True)
    (infra / ".venv").mkdir(parents=True, exist_ok=True)
    return MiniSWEAgentHarness(vendor_dir=vendor, infra_dir=infra)


# --------------------------------------------------------------------------- #
# adapter: overrides and launch command
# --------------------------------------------------------------------------- #
def test_overrides_carry_the_task_image_and_container_lifetime(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    overrides = harness.build_overrides(BUDGET, None, _swebench_task())
    assert overrides["environment"]["image"] == IMAGE
    # The container must outlive the agent's own wall clock, or the environment
    # dies under a still-running agent.
    lifetime = int(overrides["environment"]["container_timeout"].removesuffix("s"))
    assert lifetime > BUDGET.wall_time_seconds
    # Everything else about the environment comes from mini's builtin
    # swebench.yaml — setting it here too would fork the source of truth.
    assert set(overrides["environment"]) == {"image", "container_timeout"}


def test_overrides_pin_the_local_model_name_for_container_tasks(tmp_path: Path) -> None:
    """mini's builtin swebench.yaml hardcodes an Anthropic model_name, and a
    config model_name outranks the MSWEA_MODEL_NAME env fallback — without the
    override every container task dies in an AuthenticationError against
    api.anthropic.com instead of talking to the local engine (first pilot,
    2026-08-17)."""
    harness = _harness(tmp_path)
    endpoint = EngineSection(
        manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1", api_model="qwen"
    )
    from qeval.schemas import GenerationSection

    generation = GenerationSection(
        seed=42, max_output_tokens=1024, context_length=8192, reasoning_budget_tokens=512
    )
    overrides = harness.build_overrides(BUDGET, generation, _swebench_task(), endpoint)
    assert overrides["model"]["model_name"] == "openai/qwen"
    # The reasoning budget must coexist with the model_name, not clobber it.
    assert overrides["model"]["model_kwargs"]["extra_body"]["reasoning_budget_tokens"] == 512
    # The local fixture path keeps using the env var: mini.yaml has no
    # model_name to fight with.
    assert "model_name" not in harness.build_overrides(BUDGET, generation, _fixture_task()).get(
        "model", {}
    )


def test_overrides_without_an_image_are_unchanged(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    assert harness.build_overrides(BUDGET, None, _fixture_task()) == harness.build_overrides(
        BUDGET, None
    )
    assert "environment" not in harness.build_overrides(BUDGET, None, _fixture_task())


def test_launch_command_uses_the_swebench_base_config_for_container_tasks(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path)
    overrides = tmp_path / "qeval_overrides.yaml"
    container = harness.launch_command(_swebench_task(), tmp_path, overrides)
    fixture = harness.launch_command(_fixture_task(), tmp_path, overrides)
    assert container[container.index("-c") + 1] == "swebench.yaml"
    assert fixture[fixture.index("-c") + 1] == "mini.yaml"


# --------------------------------------------------------------------------- #
# adapter: docker preflight fails closed
# --------------------------------------------------------------------------- #
def test_validate_fails_when_the_image_is_unavailable(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    harness = _harness(tmp_path)
    monkeypatch.setattr("qeval.agents.mini_swe._docker_image_problem", lambda image: f"no {image}")
    result = harness.validate(_swebench_task())
    assert not result.ok
    assert IMAGE in result.detail


def test_run_refuses_to_start_against_unusable_docker(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A docker-permission failure or missing image must fail the run, not
    produce per-task zeros that read as a model that cannot code."""
    harness = _harness(tmp_path)
    monkeypatch.setattr("qeval.agents.mini_swe._docker_image_problem", lambda image: "broken")
    with pytest.raises(ExternalToolUnavailable):
        harness.run(
            _swebench_task(),
            EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"),
            BUDGET,
            FilesystemSandbox(root=tmp_path / "sbx"),
        )


def test_docker_image_problem_reports_a_missing_binary(monkeypatch) -> None:  # noqa: ANN001
    def raising_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        raise OSError("No such file or directory: 'docker'")

    monkeypatch.setattr("qeval.agents.mini_swe.subprocess.run", raising_run)
    assert "docker is not usable" in _docker_image_problem(IMAGE)


# --------------------------------------------------------------------------- #
# adapter: patch extraction from the trajectory submission
# --------------------------------------------------------------------------- #
def _run_container_task(tmp_path: Path, monkeypatch, submission: str):  # noqa: ANN001, ANN202
    harness = _harness(tmp_path)
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    monkeypatch.setattr("qeval.agents.mini_swe._docker_image_problem", lambda image: "")
    native = {
        "info": {
            "exit_status": "Submitted",
            "submission": submission,
            "model_stats": {"api_calls": 1},
        },
        "messages": [{"role": "assistant", "content": "done", "extra": {}}],
    }

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        (Path(kwargs["cwd"]) / "mini_swe_trajectory.json").write_text(json.dumps(native))
        return sp.CompletedProcess(cmd, 0, "", "")

    _patch_agent_process(monkeypatch, fake_run)
    result, _ = harness.run(
        _swebench_task(),
        EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"),
        BUDGET,
        sandbox,
    )
    return result, sandbox


def test_submission_is_written_as_the_model_patch(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    diff = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
    result, sandbox = _run_container_task(tmp_path, monkeypatch, diff)
    patch_path = sandbox.root / ARTIFACTS_DIRNAME / "model_patch.diff"
    assert patch_path.read_text() == diff
    assert result.final_artifact_path == str(patch_path)


def test_empty_submission_is_recorded_not_fabricated(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    result, sandbox = _run_container_task(tmp_path, monkeypatch, "")
    assert not (sandbox.root / ARTIFACTS_DIRNAME / "model_patch.diff").exists()
    assert result.final_artifact_path is None
    assert any("no model patch" in note for note in result.observability_limitations)


# --------------------------------------------------------------------------- #
# validator: routing and fail-closed preconditions
# --------------------------------------------------------------------------- #
def test_run_task_validator_routes_swebench_tasks(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A swe-bench task must never fall through to the local pytest path —
    with validator_command=None that path would return 'unscored' and a whole
    rung would silently produce no metric."""
    seen: dict[str, Any] = {}

    def fake(task, sandbox_root, **kwargs):  # noqa: ANN001, ANN202
        seen["task"] = task.id
        from qeval.agents.validation import ValidatorOutcome

        return ValidatorOutcome(executed=False, detail="routed")

    monkeypatch.setattr("qeval.agents.validation.run_swebench_validator", fake)
    outcome = run_task_validator(_swebench_task(), tmp_path)
    assert seen["task"] == "t"
    assert outcome.detail == "routed"


def test_swebench_validator_fails_closed_without_its_environment(tmp_path: Path) -> None:
    with pytest.raises(ExternalToolUnavailable, match="uv sync"):
        run_swebench_validator(_swebench_task(), tmp_path, infra_dir=tmp_path / "absent")


def test_swebench_validator_fails_closed_without_instance_data(tmp_path: Path) -> None:
    infra = tmp_path / "infra"
    (infra / ".venv").mkdir(parents=True)
    task = _swebench_task(instances_path=str(tmp_path / "missing.jsonl"))
    with pytest.raises(ExternalToolUnavailable, match="fetch"):
        run_swebench_validator(task, tmp_path, infra_dir=infra)


# --------------------------------------------------------------------------- #
# validator: outcome semantics
# --------------------------------------------------------------------------- #
def _prepared_infra(tmp_path: Path) -> Path:
    infra = tmp_path / "infra"
    (infra / ".venv").mkdir(parents=True, exist_ok=True)
    return infra


def test_no_patch_scores_zero_when_the_agent_really_ran(tmp_path: Path) -> None:
    outcome = run_swebench_validator(
        _swebench_task(tmp_path),
        tmp_path,
        infra_dir=_prepared_infra(tmp_path),
        termination_reason="budget_exhausted",
    )
    assert outcome.executed
    assert outcome.passed is False
    assert outcome.validator_score == 0.0


def test_no_patch_after_a_harness_error_is_unscored(tmp_path: Path) -> None:
    outcome = run_swebench_validator(
        _swebench_task(tmp_path),
        tmp_path,
        infra_dir=_prepared_infra(tmp_path),
        termination_reason="harness_error",
    )
    assert not outcome.executed
    assert outcome.passed is None


def _write_patch(sandbox_root: Path) -> None:
    artifacts = sandbox_root / ARTIFACTS_DIRNAME
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "model_patch.diff").write_text("diff --git a/x b/x\n")


def _fake_eval(report: dict[str, Any] | None, returncode: int = 0):  # noqa: ANN202
    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        # The report filename embeds the per-invocation eval run id (unique so
        # concurrent rungs can't collide on the harness's container name).
        run_id = cmd[cmd.index("--run_id") + 1]
        assert run_id.startswith("qeval-") and run_id != "qeval-"
        if report is not None:
            Path(kwargs["cwd"], f"qeval-agent.{run_id}.json").write_text(json.dumps(report))
        return sp.CompletedProcess(cmd, returncode, "eval out", "")

    return fake_run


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
    monkeypatch.setattr("qeval.agents.validation.subprocess.run", _fake_eval({report_key: ["t"]}))
    outcome = run_swebench_validator(
        _swebench_task(tmp_path), tmp_path, infra_dir=_prepared_infra(tmp_path)
    )
    assert outcome.executed
    assert outcome.passed is expected_passed
    assert outcome.validator_score == expected_score


def test_a_harness_reported_error_is_unscored_not_failed(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr(
        "qeval.agents.validation.subprocess.run",
        _fake_eval({"error_ids": ["t"], "resolved_ids": []}),
    )
    outcome = run_swebench_validator(
        _swebench_task(tmp_path), tmp_path, infra_dir=_prepared_infra(tmp_path)
    )
    assert not outcome.executed
    assert outcome.passed is None
    assert "errored" in outcome.detail


def test_a_missing_report_is_unscored_with_the_output_kept(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    _write_patch(tmp_path)
    monkeypatch.setattr("qeval.agents.validation.subprocess.run", _fake_eval(None, returncode=1))
    outcome = run_swebench_validator(
        _swebench_task(tmp_path), tmp_path, infra_dir=_prepared_infra(tmp_path)
    )
    assert not outcome.executed
    assert outcome.stdout == "eval out"


def test_eval_command_targets_the_pinned_env_and_keeps_images(tmp_path: Path) -> None:
    instances = tmp_path / "instances.jsonl"
    command = swebench_eval_command(
        instances_path=instances,
        instance_id="t",
        predictions_filename="preds.jsonl",
        test_timeout_seconds=1800,
    )
    assert str(SWEBENCH_INFRA_DIR.resolve()) in command
    assert str(instances.resolve()) in command
    # --cache_level instance: the eval must not delete the digest-pinned task
    # images between ladder cells.
    assert command[command.index("--cache_level") + 1] == "instance"
    assert command[command.index("--namespace") + 1] == "swebench"
