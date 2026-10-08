"""Tests for the mini-SWE-agent adapter and `qeval agent prepare`.

The live launch can't run without the tool installed; these cover the
prepared-state detection, launch-command construction, and the honest
fail-closed behavior when it is not prepared.
"""

from __future__ import annotations

import json
import subprocess as sp
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from qeval.agents.base import AgentTask
from qeval.agents.budgets import AgentBudget
from qeval.agents.mini_swe import ARTIFACTS_DIRNAME, MiniSWEAgentHarness
from qeval.agents.sandbox import FilesystemSandbox
from qeval.external.base import ExternalToolUnavailable
from qeval.schemas import EngineSection, GenerationSection

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()

BUDGET = AgentBudget(
    kind="normalized",
    wall_time_seconds=60,
    max_model_calls=5,
    max_generated_tokens=100,
    max_tool_calls=5,
    max_subagents=0,
    network_access=False,
)


def _native_trajectory(
    exit_status: str = "Submitted",
    *,
    api_calls: int = 2,
    completion_tokens: tuple[int, ...] = (30,),
) -> dict[str, Any]:
    """A trajectory shaped like the real mini-SWE-agent-1.1 output — the schema
    was confirmed against runs/20260815T134905Z__*__mini-swe-agent__*."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for tokens in completion_tokens:
        messages.append(
            {
                "role": "assistant",
                "content": "doing it",
                "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}, "id": "c1"}],
                "extra": {"response": {"usage": {"completion_tokens": tokens}}},
            }
        )
        messages.append({"role": "tool", "content": "{}", "extra": {"returncode": 0}})
    return {
        "info": {"exit_status": exit_status, "model_stats": {"api_calls": api_calls}},
        "messages": messages,
        "trajectory_format": "mini-swe-agent-1.1",
    }


def _fake_run_writing(native: dict[str, Any] | None, returncode: int = 0):  # noqa: ANN202
    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        if native is not None:
            (Path(kwargs["cwd"]) / "mini_swe_trajectory.json").write_text(json.dumps(native))
        return sp.CompletedProcess(cmd, returncode, "out", "err")

    return fake_run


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
    harness = _harness(tmp_path, vendored=True, installed=True)
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        seen.update(kwargs)
        (Path(kwargs["cwd"]) / "mini_swe_trajectory.json").write_text('{"messages": []}')
        return sp.CompletedProcess(cmd, 0, "", "")

    _patch_agent_process(monkeypatch, fake_run)
    harness.run(
        AgentTask(id="t", prompt="p"),
        EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"),
        BUDGET,
        sandbox,
    )
    assert Path(str(seen["cwd"])).resolve() == sandbox.root.resolve()
    assert Path(str(seen["cwd"])).resolve() != REPO_ROOT.resolve()


# --------------------------------------------------------------------------- #
# result fidelity: counters and termination come from the native trajectory
# --------------------------------------------------------------------------- #
def _run_with(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
    native: dict[str, Any] | None,
    *,
    returncode: int = 0,
    generation: GenerationSection | None = None,
):  # noqa: ANN202
    harness = _harness(tmp_path, vendored=True, installed=True)
    sandbox = FilesystemSandbox(root=tmp_path / "sbx")
    _patch_agent_process(monkeypatch, _fake_run_writing(native, returncode))
    return harness.run(
        AgentTask(id="t", prompt="p"),
        EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"),
        BUDGET,
        sandbox,
        generation=generation,
    ), sandbox


def test_counters_come_from_the_trajectory_not_the_message_count(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    """model_calls used to be len(messages) — which counts system and tool
    messages as model calls — and tokens/tool calls were hardcoded to 0."""
    native = _native_trajectory(api_calls=7, completion_tokens=(30, 45))
    (result, _), _ = _run_with(tmp_path, monkeypatch, native)
    assert result.model_calls == 7  # not len(messages) == 6
    assert result.tool_calls == 2
    assert result.generated_tokens == 75
    assert result.termination_reason == "success"


@pytest.mark.parametrize(
    ("exit_status", "expected"),
    [
        ("Submitted", "success"),
        ("LimitsExceeded", "budget_exhausted"),
        ("TimeExceeded", "budget_exhausted"),
        ("RepeatedFormatError", "repeated_invalid_calls"),
    ],
)
def test_exit_status_maps_to_shared_vocabulary(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
    exit_status: str,
    expected: str,
) -> None:
    (result, trajectory), _ = _run_with(tmp_path, monkeypatch, _native_trajectory(exit_status))
    assert result.termination_reason == expected
    assert trajectory.termination_reason == expected


def test_unknown_exit_status_is_a_harness_error_not_a_guess(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    (result, _), _ = _run_with(tmp_path, monkeypatch, _native_trajectory("SomethingNew"))
    assert result.termination_reason == "harness_error"
    assert any("unrecognised" in limit for limit in result.observability_limitations)


def test_missing_trajectory_is_a_harness_error(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    (result, _), _ = _run_with(tmp_path, monkeypatch, None, returncode=1)
    assert result.termination_reason == "harness_error"
    assert result.model_calls == 0


def test_timeout_is_budget_exhausted_and_does_not_escape(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A wedged task is an outcome for that task. Letting TimeoutExpired
    propagate failed the whole run and discarded every other task's result."""

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        raise sp.TimeoutExpired(cmd, timeout=1, output="partial", stderr="")

    harness = _harness(tmp_path, vendored=True, installed=True)
    _patch_agent_process(monkeypatch, fake_run)
    result, _ = harness.run(
        AgentTask(id="t", prompt="p"),
        EngineSection(manifest_id="m", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"),
        BUDGET,
        FilesystemSandbox(root=tmp_path / "sbx"),
    )
    assert result.termination_reason == "budget_exhausted"
    assert any("backstop" in limit for limit in result.observability_limitations)


def test_logs_are_persisted_even_on_success(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Keeping output only on failure was too late: a successful run's output is
    what shows whether the budgets were actually honoured."""
    _, sandbox = _run_with(tmp_path, monkeypatch, _native_trajectory())
    artifacts = sandbox.root / ARTIFACTS_DIRNAME
    assert (artifacts / "mini_swe_stdout.log").read_text() == "out"
    assert (artifacts / "mini_swe_stderr.log").read_text() == "err"
    assert (artifacts / "mini_swe_trajectory.json").exists()
    assert (artifacts / "qeval_overrides.yaml").exists()


# --------------------------------------------------------------------------- #
# budget plumbing
# --------------------------------------------------------------------------- #
def test_overrides_carry_the_agent_budget(tmp_path: Path) -> None:
    harness = _harness(tmp_path, vendored=True, installed=True)
    overrides = harness.build_overrides(BUDGET, None)
    assert overrides["agent"]["step_limit"] == BUDGET.max_model_calls
    assert overrides["agent"]["wall_time_limit_seconds"] == int(BUDGET.wall_time_seconds)
    # A local GGUF is not in litellm's price registry, so a cost limit can only
    # produce spurious aborts over a cost that is always zero.
    assert overrides["agent"]["cost_limit"] == 0


def test_no_generation_means_no_model_block(tmp_path: Path) -> None:
    harness = _harness(tmp_path, vendored=True, installed=True)
    assert "model" not in harness.build_overrides(BUDGET, None)


def test_no_reasoning_budget_means_the_key_is_absent_not_null(tmp_path: Path) -> None:
    """Missing-value behaviour: an unset reasoning budget must leave the request
    unrestricted rather than sending a null the server would reject. Likewise
    every unset sampler knob (None = engine default) is omitted, not nulled."""
    harness = _harness(tmp_path, vendored=True, installed=True)
    generation = GenerationSection(seed=1, max_output_tokens=64, context_length=512)
    kwargs = harness.build_overrides(BUDGET, generation)["model"]["model_kwargs"]
    assert "extra_body" not in kwargs
    assert None not in kwargs.values()


def test_sampler_reaches_mini_as_litellm_kwargs(tmp_path: Path) -> None:
    """Until 2026-10-08 only the reasoning budget reached mini, so every agent
    cell ran at llama-server's defaults (temp 0.8) whatever resolved_config
    recorded. Standard OpenAI fields go top-level; llama.cpp extensions go in
    extra_body, because mini's swebench.yaml sets drop_params=True and a
    top-level `top_k` would be silently dropped, not rejected."""
    harness = _harness(tmp_path, vendored=True, installed=True)
    generation = GenerationSection(
        seed=42,
        max_output_tokens=126976,
        context_length=131072,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
    )
    endpoint = EngineSection(
        manifest_id="llama-cpp-cuda", engine_kind="llama_cpp", endpoint="http://127.0.0.1:1"
    )
    kwargs = harness.build_overrides(BUDGET, generation, None, endpoint)["model"]["model_kwargs"]
    assert kwargs["temperature"] == 0.6
    assert kwargs["top_p"] == 0.95
    assert kwargs["seed"] == 42
    assert kwargs["max_tokens"] == 126976
    assert kwargs["presence_penalty"] == 0.0
    # mini's own swebench.yaml defaults, restated because this block replaces
    # that file's model_kwargs wholesale.
    assert kwargs["drop_params"] is True
    assert kwargs["parallel_tool_calls"] is True
    assert kwargs["extra_body"] == {"top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}
    for key in ("top_k", "min_p", "repeat_penalty", "repetition_penalty"):
        assert key not in kwargs, f"{key} must never be a top-level litellm kwarg"


def test_repetition_penalty_spelling_follows_the_engine(tmp_path: Path) -> None:
    harness = _harness(tmp_path, vendored=True, installed=True)
    generation = GenerationSection(
        seed=1, max_output_tokens=64, context_length=512, repetition_penalty=1.1
    )
    vllm = EngineSection(manifest_id="vllm-dgx", engine_kind="vllm", endpoint="http://127.0.0.1:1")
    kwargs = harness.build_overrides(BUDGET, generation, None, vllm)["model"]["model_kwargs"]
    assert kwargs["extra_body"] == {"repetition_penalty": 1.1}


def test_final_config_reaches_mini_with_the_official_preset() -> None:
    """The 2026-10-08 final baseline: the resolved config's sampler must arrive
    at the agent exactly, or the recorded condition is a lie again (as it was
    for every agent cell before this date)."""
    from qeval.config import resolve_experiment_config

    resolved = resolve_experiment_config(
        REPO_ROOT / "configs" / "experiments" / "final_bf16_llama_cpp.yaml"
    )
    kwargs = MiniSWEAgentHarness().build_overrides(
        BUDGET, resolved.generation, None, resolved.engine
    )["model"]["model_kwargs"]
    assert kwargs["temperature"] == 0.6
    assert kwargs["top_p"] == 0.95
    assert kwargs["seed"] == 42
    assert kwargs["max_tokens"] == 126976
    assert kwargs["extra_body"] == {"top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}


def test_reasoning_budget_is_sent_as_extra_body(tmp_path: Path) -> None:
    """extra_body is forwarded verbatim by litellm into the request JSON, which
    is how the single-shot path sends this field. A bare top-level kwarg risks
    UnsupportedParamsError, which mini treats as fatal."""
    harness = _harness(tmp_path, vendored=True, installed=True)
    generation = GenerationSection(
        seed=1, max_output_tokens=64, context_length=512, reasoning_budget_tokens=8192
    )
    overrides = harness.build_overrides(BUDGET, generation)
    assert overrides["model"]["model_kwargs"]["extra_body"]["reasoning_budget_tokens"] == 8192


def test_launch_command_restores_the_default_config_before_overrides(tmp_path: Path) -> None:
    """Passing -c at all drops mini's default config, which carries every prompt
    template — so mini.yaml must be named explicitly first."""
    harness = _harness(tmp_path, vendored=True, installed=True)
    overrides_path = tmp_path / "qeval_overrides.yaml"
    cmd = harness.launch_command(_task(), tmp_path, overrides_path)
    assert cmd.index("-c") < cmd.index(str(overrides_path))
    assert cmd[cmd.index("-c") + 1] == "mini.yaml"
    assert str(overrides_path) in cmd


def test_overrides_file_is_written_into_the_sandbox(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    generation = GenerationSection(
        seed=1, max_output_tokens=64, context_length=512, reasoning_budget_tokens=4096
    )
    _, sandbox = _run_with(tmp_path, monkeypatch, _native_trajectory(), generation=generation)
    written = yaml.safe_load(
        (sandbox.root / ARTIFACTS_DIRNAME / "qeval_overrides.yaml").read_text()
    )
    assert written["model"]["model_kwargs"]["extra_body"]["reasoning_budget_tokens"] == 4096


def test_overspending_the_token_budget_is_recorded(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """mini has no native token budget, so this can only be observed after the
    fact — but it must not be silent."""
    native = _native_trajectory(completion_tokens=(BUDGET.max_generated_tokens + 1,))
    (result, _), _ = _run_with(tmp_path, monkeypatch, native)
    assert any("cannot enforce" in limit for limit in result.observability_limitations)


# --------------------------------------------------------------------------- #
# 2026-10-08: the two bugs that wedged seed-42 shard_00
# --------------------------------------------------------------------------- #
def test_engine_request_timeout_reaches_litellm(tmp_path: Path) -> None:
    """litellm's default is 600 s; at ~13 tok/s a >7.8k-token call can never
    finish inside it, and mini's retry re-sends the same prompt ten times. The
    single-shot path already uses engine.request_timeout_seconds — so must the
    agent path."""
    harness = _harness(tmp_path, vendored=True, installed=True)
    generation = GenerationSection(seed=1, max_output_tokens=64, context_length=512)
    endpoint = EngineSection(
        manifest_id="m",
        engine_kind="llama_cpp",
        endpoint="http://127.0.0.1:1",
        request_timeout_seconds=21600.0,
    )
    kwargs = harness.build_overrides(BUDGET, generation, None, endpoint)["model"]["model_kwargs"]
    assert kwargs["timeout"] == 21600.0


def test_final_config_timeout_covers_a_full_length_call() -> None:
    from qeval.config import resolve_experiment_config

    resolved = resolve_experiment_config(
        REPO_ROOT / "configs" / "experiments" / "final_bf16_llama_cpp.yaml"
    )
    kwargs = MiniSWEAgentHarness().build_overrides(
        BUDGET, resolved.generation, None, resolved.engine
    )["model"]["model_kwargs"]
    # 126,976 tokens at 13 tok/s is ~9,800 s; the engine budget must exceed it.
    assert kwargs["timeout"] >= resolved.generation.max_output_tokens / 13


def test_backstop_kills_the_whole_process_group(tmp_path: Path) -> None:
    """`uv run` spawns mini as a grandchild. Killing only the direct child on
    timeout left the python mini alive (reparented to init) still hammering
    the engine — the orphan starved every later task on 2026-10-08."""
    import os
    import time

    from qeval.agents.mini_swe import _run_agent_process

    pid_file = tmp_path / "grandchild.pid"
    # bash (child) starts sleep (grandchild) and waits on it, like uv -> mini.
    cmd = ["bash", "-c", f"sleep 300 & echo $! > {pid_file}; wait"]
    returncode, _, _, timed_out = _run_agent_process(
        cmd, env=dict(os.environ), cwd=str(tmp_path), timeout=1.0
    )
    assert timed_out and returncode == -1
    grandchild = int(pid_file.read_text().strip())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(grandchild, 9)
        raise AssertionError(f"grandchild {grandchild} survived the backstop")
