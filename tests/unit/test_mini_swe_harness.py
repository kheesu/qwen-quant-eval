"""Tests for the mini-SWE-agent adapter and `qeval agent prepare`.

The live launch can't run without the tool installed; these cover the
prepared-state detection, launch-command construction, and the honest
fail-closed behavior when it is not prepared.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from qeval.agents.base import AgentTask
from qeval.agents.budgets import AgentBudget
from qeval.agents.mini_swe import MiniSWEAgentHarness
from qeval.agents.sandbox import FilesystemSandbox
from qeval.external.base import ExternalToolUnavailable
from qeval.schemas import EngineSection

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def _harness(tmp_path: Path, *, vendored: bool, installed: bool) -> MiniSWEAgentHarness:
    vendor = tmp_path / "vendor"
    infra = tmp_path / "infra"
    if vendored:
        (vendor / ".git").mkdir(parents=True)
    if installed:
        (infra / ".venv").mkdir(parents=True)
    return MiniSWEAgentHarness(vendor_dir=vendor, infra_dir=infra)


def _task() -> AgentTask:
    return AgentTask(id="t1", prompt="fix the bug")


def test_validate_not_ok_when_unvendored(tmp_path: Path) -> None:
    result = _harness(tmp_path, vendored=False, installed=False).validate(_task())
    assert result.ok is False
    assert "agent prepare" in result.detail


def test_validate_not_ok_when_vendored_but_not_installed(tmp_path: Path) -> None:
    result = _harness(tmp_path, vendored=True, installed=False).validate(_task())
    assert result.ok is False
    assert "uv sync" in result.detail


def test_validate_ok_when_prepared(tmp_path: Path) -> None:
    result = _harness(tmp_path, vendored=True, installed=True).validate(_task())
    assert result.ok is True


def test_run_raises_when_unprepared(tmp_path: Path) -> None:
    harness = _harness(tmp_path, vendored=False, installed=False)
    with pytest.raises(ExternalToolUnavailable):
        harness.run(
            _task(),
            EngineSection(manifest_id="m", engine_kind="vllm", endpoint="http://x/v1"),
            AgentBudget(),
            FilesystemSandbox(root=tmp_path),
        )


def test_launch_command_is_constructed(tmp_path: Path) -> None:
    harness = _harness(tmp_path, vendored=True, installed=True)
    cmd = harness.launch_command(_task(), tmp_path)
    assert cmd[0] == "uv"
    assert "mini" in cmd
    assert "fix the bug" in cmd


def test_inspect_reports_pinned_commit(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(REPO_ROOT)
    inspection = MiniSWEAgentHarness().inspect()
    assert inspection.harness_id == "mini-swe-agent"
    # The pinned commit comes from manifests/harness_sources.yaml.
    assert inspection.version_or_commit == "388da74aad620a384ab47669b17c52133e30e7c3"


def test_validate_fails_closed_when_unprepared(tmp_path: Path) -> None:
    # Points the adapter at directories that cannot exist, rather than relying on
    # mini-SWE being unvendored in the repo tree. The previous version asserted
    # on the latter and broke the moment `qeval agent prepare` was actually run —
    # preparing a harness must not fail a test, exactly as preparing a dataset
    # must not (see test_benchmark_verify_fails_closed_on_unprepared_external).
    harness = MiniSWEAgentHarness(
        vendor_dir=tmp_path / "no-vendor", infra_dir=tmp_path / "no-infra"
    )
    result = harness.validate(AgentTask(id="t", prompt="p"))
    assert not result.ok
    assert "prepare" in result.detail.lower() or "unavailable" in result.detail.lower()


def test_run_executes_in_the_sandbox_not_the_repo(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """mini-SWE-agent is launched with --yolo, so it runs shell commands without
    confirmation in its process's working directory. It does not use the Sandbox
    read/write API, so FilesystemSandbox's escape guards do not constrain it —
    cwd is the only thing that does. Without it the agent runs arbitrary bash in
    the repository checkout, beside the git tree and the model weights."""
    import subprocess as sp

    harness = _harness(tmp_path, vendored=True, installed=True)
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        seen.update(kwargs)
        (Path(kwargs["cwd"]) / "mini_swe_trajectory.json").write_text('{"messages": []}')
        return sp.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("qeval.agents.mini_swe.subprocess.run", fake_run)
    harness.run(
        AgentTask(id="t", prompt="p"),
        EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"),
        AgentBudget(
            kind="normalized",
            wall_time_seconds=60,
            max_model_calls=5,
            max_generated_tokens=100,
            max_tool_calls=5,
            max_subagents=0,
            network_access=False,
        ),
        sandbox,
    )
    assert Path(str(seen["cwd"])).resolve() == sandbox.root.resolve()
    assert Path(str(seen["cwd"])).resolve() != REPO_ROOT.resolve()
