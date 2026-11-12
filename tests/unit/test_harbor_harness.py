"""Tests for the Harbor harness adapter (qeval.agents.harbor / harbor_results).

No model and no container are involved. What IS exercised for real, when the
pinned envs are synced (skipped otherwise):

- Harbor 0.24.0's own JobConfig / MiniSweAgentOptions models validate the job
  document the adapter writes (infra/harbor env, subprocess);
- Harbor's MiniSweAgent builds its in-container command with our config file
  as the LAST `-c` layer and our OPENAI_* env (infra/harbor env, fake
  environment object capturing exec calls);
- the vendored mini-swe-agent 2.4.5, launched with exactly that flag layout
  and env against a fake OpenAI-compatible HTTP server, puts the sampler in
  the request body: temperature / top_p / seed / max_tokens top-level,
  top_k / min_p / repeat_penalty via extra_body (infra/mini_swe_agent env).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from qeval.agents.base import ARTIFACTS_DIRNAME, AgentTask
from qeval.agents.budgets import AgentBudget
from qeval.agents.config import load_harness_config
from qeval.agents.harbor import (
    MINI_SWE_AGENT_VERSION,
    HarborHarness,
    compose_overlay,
    container_model_base_url,
    harbor_pinned_version,
)
from qeval.agents.harbor_results import (
    HARBOR_VERDICT_FILENAME,
    MINI_TRAJECTORY_FILENAME,
    HarborVerdict,
    decide_verdict,
    read_trial,
    read_verdict,
    write_verdict,
)
from qeval.agents.mini_swe import sampler_model_kwargs
from qeval.agents.validation import run_task_validator
from qeval.external.base import ExternalToolUnavailable
from qeval.schemas import EngineSection, GenerationSection

REPO_ROOT = Path(__file__).resolve().parents[2]
HARBOR_INFRA = REPO_ROOT / "infra" / "harbor"
MINI_INFRA = REPO_ROOT / "infra" / "mini_swe_agent"
ORACLE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "harbor_oracle_trial"

harbor_env = pytest.mark.skipif(
    not (HARBOR_INFRA / ".venv").exists(), reason="infra/harbor not synced"
)
mini_env = pytest.mark.skipif(
    not (MINI_INFRA / ".venv" / "bin" / "mini-swe-agent").exists(),
    reason="infra/mini_swe_agent not synced",
)

BUDGET = AgentBudget(
    kind="normalized",
    wall_time_seconds=3600,
    max_model_calls=75,
    max_generated_tokens=400_000,
    max_tool_calls=300,
    max_subagents=0,
    network_access=True,
)
ENGINE = EngineSection(
    manifest_id="m",
    engine_kind="llama_cpp",
    endpoint="http://0.0.0.0:8281",
    api_model="qeval-model",
    request_timeout_seconds=21600,
)
GENERATION = GenerationSection(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    seed=42,
    max_output_tokens=126976,
    context_length=131072,
)


def _task(tmp_path: Path, task_id: str = "demo__task-1", **metadata: Any) -> AgentTask:
    task_dir = tmp_path / "raw" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('[task]\nname = "x/demo"\n[verifier]\ntimeout_sec = 3000\n')
    md = {"validator": "harbor", "harbor_task_dir": str(task_dir), **metadata}
    return AgentTask(id=task_id, prompt="fix it", validator_timeout_seconds=3000.0, metadata=md)


def _mini_trajectory(exit_status: str, completion_tokens: tuple[int, ...] = (30, 40)) -> dict:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for tokens in completion_tokens:
        messages.append(
            {
                "role": "assistant",
                "content": "step",
                "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}, "id": "c"}],
                "extra": {"response": {"usage": {"completion_tokens": tokens}}},
            }
        )
        messages.append({"role": "tool", "content": "{}"})
    return {
        "info": {
            "exit_status": exit_status,
            "model_stats": {"api_calls": len(completion_tokens)},
        },
        "messages": messages,
        "trajectory_format": "mini-swe-agent-1.1",
    }


def _trial_dir(
    job_dir: Path,
    *,
    rewards: dict[str, float] | None,
    exception: str | None = None,
    mini: dict | None = None,
    write_result: bool = True,
) -> Path:
    trial = job_dir / "demo__task-1__abc123"
    (trial / "agent").mkdir(parents=True, exist_ok=True)
    result = {
        "task_name": "x/demo",
        "trial_name": trial.name,
        "verifier_result": {"rewards": rewards} if rewards is not None else None,
        "exception_info": (
            {
                "exception_type": exception,
                "exception_message": f"{exception} happened",
                "exception_traceback": "",
                "occurred_at": "2026-10-18T00:00:00Z",
            }
            if exception
            else None
        ),
        "agent_info": {"name": "mini-swe-agent", "version": "2.4.5"},
        "agent_result": {"n_input_tokens": 100, "n_output_tokens": 70},
        "agent_execution": {"started_at": "a", "finished_at": "b"},
        "verifier": {"started_at": "c", "finished_at": "d"},
    }
    if write_result:
        (trial / "result.json").write_text(json.dumps(result))
    if mini is not None:
        (trial / "agent" / MINI_TRAJECTORY_FILENAME).write_text(json.dumps(mini))
    return trial


# --------------------------------------------------------------------------- #
# pins and labels
# --------------------------------------------------------------------------- #
def test_mini_pin_matches_the_native_mini_env() -> None:
    """Harbor installs mini-swe-agent inside the container; it must be the
    same release the native mini harness runs, or the two cells differ in
    scaffold code."""
    pyproject = (MINI_INFRA / "pyproject.toml").read_text()
    assert f'"mini-swe-agent=={MINI_SWE_AGENT_VERSION}"' in pyproject


def test_harbor_version_is_pinned() -> None:
    assert harbor_pinned_version() == "0.24.0"
    assert HarborHarness().inspect().version_or_commit == "0.24.0"


def test_harness_profile_matches_the_verified_board() -> None:
    harbor_cfg = load_harness_config(REPO_ROOT / "configs/harnesses/harbor_mini_swe_agent.yaml")
    mini_cfg = load_harness_config(REPO_ROOT / "configs/harnesses/mini_swe_agent_swebench.yaml")
    assert harbor_cfg.adapter == "qeval.agents.harbor:HarborHarness"
    assert harbor_cfg.harness_id == "harbor-mini-swe-agent" != mini_cfg.harness_id
    assert harbor_cfg.validated is False
    label = (
        f"calls{harbor_cfg.budget.max_model_calls}"
        f"-wall{harbor_cfg.budget.wall_time_seconds:g}s"
        f"-tools{harbor_cfg.budget.max_tool_calls}"
    )
    assert label == "calls75-wall3600s-tools300"
    assert harbor_cfg.budget.model_dump() == mini_cfg.budget.model_dump()


# --------------------------------------------------------------------------- #
# budgets, sampler, routing
# --------------------------------------------------------------------------- #
def test_mini_overrides_carry_budgets_and_the_exact_sampler_block() -> None:
    overrides = HarborHarness().build_mini_overrides(BUDGET, GENERATION, ENGINE)
    assert overrides["agent"] == {
        "step_limit": 75,
        "wall_time_limit_seconds": 3600,
        "cost_limit": 0,
    }
    # Byte-for-byte the block the validated native mini adapter sends.
    assert overrides["model"]["model_kwargs"] == sampler_model_kwargs(GENERATION, ENGINE)
    kwargs = overrides["model"]["model_kwargs"]
    assert (kwargs["temperature"], kwargs["top_p"], kwargs["seed"]) == (0.6, 0.95, 42)
    assert kwargs["max_tokens"] == 126976
    assert kwargs["extra_body"] == {"top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}
    assert kwargs["timeout"] == 21600
    assert "environment" not in overrides and "model_name" not in overrides["model"]


def test_timeouts_layer_above_the_wall() -> None:
    h = HarborHarness()
    assert h.harbor_agent_timeout_seconds(BUDGET) == 3600 + 300
    task = AgentTask(id="t", prompt="p", validator_timeout_seconds=3000.0)
    outer = h.outer_timeout_seconds(task, BUDGET)
    assert outer > 3900 + 3000
    assert outer == 3900 + 3000 + 1800 + 120


def test_container_model_url_refuses_loopback_and_maps_wildcard() -> None:
    with pytest.raises(ExternalToolUnavailable, match="loopback"):
        container_model_base_url("http://127.0.0.1:8281")
    with pytest.raises(ExternalToolUnavailable):
        container_model_base_url("http://localhost:8281")
    assert container_model_base_url("http://0.0.0.0:8281") == "http://host.docker.internal:8281"
    assert container_model_base_url("http://172.17.0.1:8281") == "http://172.17.0.1:8281"
    assert container_model_base_url("http://0.0.0.0:8281", "172.17.0.1") == "http://172.17.0.1:8281"
    assert compose_overlay() == {
        "services": {"main": {"extra_hosts": ["host.docker.internal:host-gateway"]}}
    }


def test_job_config_document(tmp_path: Path) -> None:
    task = _task(tmp_path)
    doc = HarborHarness().build_job_config(
        task,
        BUDGET,
        ENGINE,
        jobs_dir=tmp_path / "jobs",
        job_name="qeval-demo",
        overrides_path=tmp_path / "ov.yaml",
        overlay_path=tmp_path / "overlay.yaml",
        model_host_override="172.17.0.1",
    )
    agent = doc["agents"][0]
    assert agent["name"] == "mini-swe-agent"
    assert agent["model_name"] == "openai/qeval-model"
    assert agent["kwargs"] == {
        "version": MINI_SWE_AGENT_VERSION,
        "config_file": str((tmp_path / "ov.yaml").resolve()),
    }
    assert agent["env"]["OPENAI_BASE_URL"] == "http://172.17.0.1:8281"
    assert agent["env"]["OPENAI_API_BASE"] == "http://172.17.0.1:8281"
    assert agent["env"]["OPENAI_API_KEY"]
    assert agent["override_timeout_sec"] == 3900.0
    assert agent["extra_allowed_hosts"] == ["172.17.0.1"]
    assert doc["verifier"] == {"override_timeout_sec": 3000.0}
    assert doc["tasks"] == [{"path": str(Path(task.metadata["harbor_task_dir"]).resolve())}]
    assert doc["environment"]["extra_docker_compose"] == [
        str((tmp_path / "overlay.yaml").resolve())
    ]
    assert doc["n_concurrent_trials"] == 1 and doc["retry"] == {"max_retries": 0}


@harbor_env
def test_job_config_validates_against_harbor_models(tmp_path: Path) -> None:
    """Harbor 0.24.0's own pydantic models accept the document: JobConfig, and
    the agent kwargs through MiniSweAgentOptions (extra='forbid', so an
    unknown kwarg such as a misspelt config_file would be rejected here)."""
    task = _task(tmp_path)
    (tmp_path / "ov.yaml").write_text("agent: {}\n")
    doc = HarborHarness().build_job_config(
        task,
        BUDGET,
        ENGINE,
        jobs_dir=tmp_path / "jobs",
        job_name="qeval-demo",
        overrides_path=tmp_path / "ov.yaml",
        overlay_path=tmp_path / "overlay.yaml",
    )
    doc_path = tmp_path / "job.yaml"
    doc_path.write_text(yaml.safe_dump(doc, sort_keys=False))
    probe = tmp_path / "probe_schema.py"
    probe.write_text(
        textwrap.dedent(
            """
            import json, sys, yaml
            from harbor.models.job.config import JobConfig
            from harbor.agents.installed.mini_swe_agent import MiniSweAgentOptions
            doc = yaml.safe_load(open(sys.argv[1]))
            job = JobConfig.model_validate(doc)
            opts = MiniSweAgentOptions.model_validate(job.agents[0].kwargs)
            print(json.dumps({
                "agent_name": job.agents[0].name,
                "model_name": job.agents[0].model_name,
                "override_timeout_sec": job.agents[0].override_timeout_sec,
                "extra_allowed_hosts": job.agents[0].extra_allowed_hosts,
                "env_keys": sorted(job.agents[0].env),
                "version": opts.version,
                "config_file": opts.config_file,
                "verifier_timeout": job.verifier.override_timeout_sec,
                "n_tasks": len(job.tasks),
            }))
            """
        )
    )
    proc = subprocess.run(
        [str(HARBOR_INFRA / ".venv" / "bin" / "python"), str(probe), str(doc_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["agent_name"] == "mini-swe-agent"
    assert out["model_name"] == "openai/qeval-model"
    assert out["override_timeout_sec"] == 3900.0
    assert out["extra_allowed_hosts"] == ["host.docker.internal"]
    assert out["env_keys"] == [
        "MSWEA_SILENT_STARTUP",
        "OPENAI_API_BASE",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
    ]
    assert out["version"] == MINI_SWE_AGENT_VERSION
    assert out["config_file"] == str((tmp_path / "ov.yaml").resolve())
    assert out["verifier_timeout"] == 3000.0 and out["n_tasks"] == 1


@harbor_env
def test_harbor_mini_swe_agent_layers_our_config_last_and_passes_env(tmp_path: Path) -> None:
    """Drive Harbor's MiniSweAgent.run() against a fake environment and read
    back the exact in-container command: our config file is the LAST `-c`
    layer (so recursive_merge lets every key we set win, the litellm timeout
    included), the model is `openai/<model>`, and OPENAI_BASE_URL / API key
    are in the exec env."""
    overrides = HarborHarness().build_mini_overrides(BUDGET, GENERATION, ENGINE)
    ov_path = tmp_path / "qeval_overrides.yaml"
    ov_path.write_text(yaml.safe_dump(overrides, sort_keys=True))
    probe = tmp_path / "probe_agent.py"
    probe.write_text(
        textwrap.dedent(
            """
            import asyncio, json, sys
            from pathlib import Path
            from harbor.agents.installed.mini_swe_agent import MiniSweAgent
            from harbor.models.agent.context import AgentContext

            class Result:
                return_code = 0
                stdout = ""
                stderr = ""

            class FakeEnv:
                default_user = None
                os = "linux"
                def __init__(self):
                    self.calls = []
                async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
                    self.calls.append({"command": command, "env": dict(env or {})})
                    return Result()
                async def upload_file(self, *a, **k):
                    pass

            logs_dir, config_file, base_url, version = sys.argv[1:5]
            agent = MiniSweAgent(
                logs_dir=Path(logs_dir),
                model_name="openai/qeval-model",
                version=version,
                config_file=config_file,
                extra_env={"OPENAI_BASE_URL": base_url, "OPENAI_API_KEY": "sk-qeval-local"},
            )
            env = FakeEnv()
            asyncio.run(agent.run("do the task", env, AgentContext()))
            print(json.dumps(env.calls))
            """
        )
    )
    proc = subprocess.run(
        [
            str(HARBOR_INFRA / ".venv" / "bin" / "python"),
            str(probe),
            str(tmp_path / "logs"),
            str(ov_path),
            "http://172.17.0.1:8281",
            MINI_SWE_AGENT_VERSION,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    calls = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(calls) == 2, calls
    write_cfg, run_mini = calls
    # 1) our YAML is written verbatim into the container
    assert "/tmp/mswea-config/custom.yaml" in write_cfg["command"]
    for needle in (
        "step_limit: 75",
        "wall_time_limit_seconds: 3600",
        "top_k: 20",
        "repeat_penalty: 1.0",
    ):
        assert needle in write_cfg["command"], needle
    # 2) the mini command: builtin first, Harbor's timeout, then OUR file last
    cmd = run_mini["command"]
    assert "mini-swe-agent --yolo --model=openai/qeval-model" in cmd
    assert "--cost-limit 0" in cmd
    layers = [
        cmd.index("-c mini "),
        cmd.index("-c model.model_kwargs.timeout=3600"),
        cmd.index("-c /tmp/mswea-config/custom.yaml"),
    ]
    assert layers == sorted(layers), cmd
    assert "--exit-immediately" in cmd
    # 3) connection env reaches the container
    env = run_mini["env"]
    assert env["OPENAI_BASE_URL"] == "http://172.17.0.1:8281"
    assert env["OPENAI_API_BASE"] == "http://172.17.0.1:8281"
    assert env["OPENAI_API_KEY"] == "sk-qeval-local"
    assert env["MSWEA_CONFIGURED"] == "true"
    assert env["MSWEA_COST_TRACKING"] == "ignore_errors"


class _FakeOpenAI(BaseHTTPRequestHandler):
    bodies: list[dict[str, Any]] = []
    paths: list[str] = []

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        type(self).paths.append(self.path)
        type(self).bodies.append(json.loads(raw or b"{}"))
        reply = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": "qeval-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Thinking about it."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:  # silence
        return


@mini_env
def test_sampler_reaches_the_endpoint_under_harbors_flag_layout(tmp_path: Path) -> None:
    """The load-bearing proof. mini-swe-agent 2.4.5 (the release Harbor
    installs in the container), launched with Harbor's exact command shape and
    env against a fake OpenAI-compatible server: the request body carries the
    sampler. step_limit is forced to 1 so one call is made and the agent stops
    with LimitsExceeded — which also shows the step limit is honoured."""
    _FakeOpenAI.bodies = []
    _FakeOpenAI.paths = []
    server = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        budget = BUDGET.model_copy(update={"max_model_calls": 1})
        overrides = HarborHarness().build_mini_overrides(budget, GENERATION, ENGINE)
        ov_path = tmp_path / "custom.yaml"
        ov_path.write_text(yaml.safe_dump(overrides, sort_keys=True))
        workdir = tmp_path / "work"
        workdir.mkdir()
        traj = tmp_path / "mini-swe-agent.trajectory.json"
        base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(MINI_INFRA / ".venv" / "bin" / "mini-swe-agent"),
            "--yolo",
            "--model=openai/qeval-model",
            "--task=say hello",
            f"--output={traj}",
            "--cost-limit",
            "0",
            "-c",
            "mini",
            "-c",
            "model.model_kwargs.timeout=3600",
            "-c",
            str(ov_path),
            "--exit-immediately",
        ]
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "OPENAI_BASE_URL": base_url,
            "OPENAI_API_BASE": base_url,
            "OPENAI_API_KEY": "sk-qeval-local",
            "MSWEA_CONFIGURED": "true",
            "MSWEA_COST_TRACKING": "ignore_errors",
            "MSWEA_SILENT_STARTUP": "true",
            "MSWEA_GLOBAL_CONFIG_DIR": str(tmp_path / "mswea"),
        }
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=240, cwd=str(workdir), env=env, check=False
        )
    finally:
        server.shutdown()
        server.server_close()
    assert _FakeOpenAI.bodies, f"no request reached the fake endpoint\n{proc.stdout}\n{proc.stderr}"
    body = _FakeOpenAI.bodies[0]
    assert body["model"] == "qeval-model"
    assert body["temperature"] == 0.6
    assert body["top_p"] == 0.95
    assert body["seed"] == 42
    assert body["max_tokens"] == 126976
    # extra_body is spliced into the JSON by litellm — these would have been
    # silently dropped by drop_params as top-level kwargs (journal 10-08).
    assert body["top_k"] == 20
    assert body["min_p"] == 0.0
    assert body["repeat_penalty"] == 1.0
    assert _FakeOpenAI.paths[0].endswith("/chat/completions")
    assert traj.exists(), proc.stderr[-2000:]
    native = json.loads(traj.read_text())
    assert native["info"]["exit_status"] == "LimitsExceeded"
    assert native["info"]["config"]["agent"]["step_limit"] == 1
    assert native["info"]["config"]["model"]["model_kwargs"]["timeout"] == 21600


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
def test_oracle_fixture_reward_flows_into_the_reader(tmp_path: Path) -> None:
    """The real trial Harbor 0.24.0 wrote for the oracle agent on
    swe-rebench-07-2026/nesquena__hermes-webui-3069 (2026-10-18)."""
    reading = read_trial(ORACLE_FIXTURE)
    assert reading.result_found
    assert reading.rewards == {"reward": 1.0} and reading.reward == 1.0
    assert reading.exception_type is None
    assert (ORACLE_FIXTURE / "verifier" / "reward.txt").read_text().strip() == "1"
    verdict = decide_verdict("nesquena__hermes-webui-3069", reading, termination_reason="success")
    assert verdict.scored and verdict.passed is True and verdict.validator_score == 1.0
    # Through the adapter: the oracle leaves no mini trajectory, and the
    # adapter refuses to call a trial without one a model result.
    job_dir = tmp_path / "job"
    shutil.copytree(ORACLE_FIXTURE, job_dir / ORACLE_FIXTURE.name)
    result, _, verdict, _ = HarborHarness().read_results(
        AgentTask(id="nesquena__hermes-webui-3069", prompt="p"),
        job_dir,
        timed_out=False,
        returncode=0,
        wall_time_seconds=78.0,
        limitations=[],
    )
    assert result.termination_reason == "harness_error"
    assert verdict.scored is False and verdict.reward == 1.0


@pytest.mark.parametrize(
    ("exit_status", "rewards", "exception", "termination", "limit", "scored", "passed"),
    [
        ("Submitted", {"reward": 1.0}, None, "success", None, True, True),
        ("Submitted", {"reward": 0.0}, None, "success", None, True, False),
        ("LimitsExceeded", {"reward": 0.0}, None, "budget_exhausted", "step", True, False),
        ("TimeExceeded", {"reward": 0.0}, None, "budget_exhausted", "wall", True, False),
        ("Submitted", {"reward": 0.5}, None, "success", None, True, False),
        # verifier never produced a reward -> unscored, whatever the agent did
        ("Submitted", None, "VerifierTimeoutError", "success", None, False, None),
        ("Submitted", None, None, "success", None, False, None),
        ("Submitted", {"reward": -1.0}, None, "success", None, False, None),
        ("Submitted", {"a": 1.0, "b": 0.0}, None, "success", None, False, None),
        ("RepeatedFormatError", {"reward": 0.0}, None, "repeated_invalid_calls", None, True, False),
    ],
)
def test_results_matrix_with_trajectory(
    tmp_path: Path,
    exit_status: str,
    rewards: dict[str, float] | None,
    exception: str | None,
    termination: str,
    limit: str | None,
    scored: bool,
    passed: bool | None,
) -> None:
    job_dir = tmp_path / "job"
    _trial_dir(job_dir, rewards=rewards, exception=exception, mini=_mini_trajectory(exit_status))
    task = AgentTask(id="demo__task-1", prompt="p")
    result, trajectory, verdict, _ = HarborHarness().read_results(
        task, job_dir, timed_out=False, returncode=0, wall_time_seconds=1.0, limitations=[]
    )
    assert result.termination_reason == termination
    assert verdict.budget_limit == limit
    assert verdict.scored is scored
    assert verdict.passed is passed
    assert result.passed is None and result.validator_score is None  # validator applies it
    assert (result.model_calls, result.tool_calls, result.generated_tokens) == (2, 2, 70)
    assert trajectory.native_trajectory["info"]["exit_status"] == exit_status
    if limit:
        assert any(f"budget_limit={limit}" in note for note in result.observability_limitations)


@pytest.mark.parametrize(
    ("exception", "rewards", "termination", "limit", "scored"),
    [
        # Harbor's wall clock fired mid-call; verifier still graded -> scored, wall
        ("AgentTimeoutError", {"reward": 0.0}, "budget_exhausted", "wall", True),
        ("AgentTimeoutError", {"reward": 1.0}, "budget_exhausted", "wall", True),
        # agent process died -> never ran -> unscored even with a 0 reward
        ("NonZeroAgentExitCodeError", {"reward": 0.0}, "harness_error", None, False),
        ("ApiConnectionClosedError", {"reward": 0.0}, "engine_error", None, False),
        ("AgentAuthenticationError", {"reward": 0.0}, "engine_error", None, False),
        ("EnvironmentStartTimeoutError", None, "harness_error", None, False),
    ],
)
def test_results_matrix_without_trajectory(
    tmp_path: Path,
    exception: str,
    rewards: dict[str, float] | None,
    termination: str,
    limit: str | None,
    scored: bool,
) -> None:
    job_dir = tmp_path / "job"
    _trial_dir(job_dir, rewards=rewards, exception=exception, mini=None)
    result, _, verdict, _ = HarborHarness().read_results(
        AgentTask(id="demo__task-1", prompt="p"),
        job_dir,
        timed_out=False,
        returncode=1,
        wall_time_seconds=1.0,
        limitations=[],
    )
    assert result.termination_reason == termination
    assert verdict.budget_limit == limit
    assert verdict.scored is scored
    if not scored:
        assert verdict.passed is None
    # token count falls back to Harbor's own agent_result when mini left nothing
    assert result.generated_tokens == 70


def test_no_result_json_and_backstop_are_unscored_harness_errors(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    result, _, verdict, _ = HarborHarness().read_results(
        AgentTask(id="demo__task-1", prompt="p"),
        job_dir,
        timed_out=True,
        returncode=-1,
        wall_time_seconds=9.0,
        limitations=["outer wall-clock backstop fired at 9s"],
    )
    assert result.termination_reason == "harness_error"
    assert verdict.scored is False and verdict.passed is None
    _trial_dir(job_dir, rewards=None, write_result=False, mini=_mini_trajectory("Submitted"))
    result, _, verdict, _ = HarborHarness().read_results(
        AgentTask(id="demo__task-1", prompt="p"),
        job_dir,
        timed_out=False,
        returncode=1,
        wall_time_seconds=9.0,
        limitations=[],
    )
    assert result.termination_reason == "harness_error" and verdict.scored is False


def test_validator_dispatch_applies_the_verdict(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    artifacts = sandbox / ARTIFACTS_DIRNAME
    artifacts.mkdir(parents=True)
    task = AgentTask(id="t", prompt="p", metadata={"validator": "harbor"})
    # no verdict file at all -> unscored, explained
    outcome = run_task_validator(task, sandbox, termination_reason="harness_error")
    assert outcome.executed is False and outcome.passed is None
    assert HARBOR_VERDICT_FILENAME in outcome.detail
    write_verdict(
        artifacts,
        HarborVerdict(
            task_id="t", scored=True, passed=True, validator_score=1.0, termination_reason="success"
        ),
    )
    assert read_verdict(artifacts) is not None
    outcome = run_task_validator(task, sandbox, termination_reason="success")
    assert outcome.executed and outcome.passed is True and outcome.validator_score == 1.0
    write_verdict(
        artifacts,
        HarborVerdict(task_id="t", scored=False, termination_reason="success", detail="no reward"),
    )
    outcome = run_task_validator(task, sandbox, termination_reason="success")
    assert outcome.executed is False and outcome.passed is None and outcome.detail == "no reward"


# --------------------------------------------------------------------------- #
# fail-closed preparation / launch guards
# --------------------------------------------------------------------------- #
def test_validate_fails_closed(tmp_path: Path) -> None:
    unsynced = HarborHarness(infra_dir=tmp_path / "nope")
    probe = AgentTask(id="validation-probe", prompt="probe")
    assert unsynced.validate(probe).ok is False
    assert "uv sync" in unsynced.validate(probe).detail
    synced_dir = tmp_path / "infra"
    (synced_dir / ".venv").mkdir(parents=True)
    synced = HarborHarness(infra_dir=synced_dir)
    assert synced.validate(probe).ok is True
    missing_dir = AgentTask(
        id="x",
        prompt="p",
        metadata={"validator": "harbor", "harbor_task_dir": str(tmp_path / "gone")},
    )
    assert synced.validate(missing_dir).ok is False
    assert synced.validate(AgentTask(id="y", prompt="p")).ok is False
    assert synced.validate(_task(tmp_path)).ok is True


def test_run_refuses_a_loopback_endpoint_before_launching(tmp_path: Path) -> None:
    synced_dir = tmp_path / "infra"
    (synced_dir / ".venv").mkdir(parents=True)
    harness = HarborHarness(infra_dir=synced_dir)
    loopback = ENGINE.model_copy(update={"endpoint": "http://127.0.0.1:8281"})

    class _Sandbox:
        root = str(tmp_path / "sb")

    with pytest.raises(ExternalToolUnavailable, match="loopback"):
        harness.run(_task(tmp_path), loopback, BUDGET, _Sandbox(), GENERATION)  # type: ignore[arg-type]
    assert not (tmp_path / "sb" / "harbor-jobs").exists()


def test_launch_command_uses_the_pinned_env(tmp_path: Path) -> None:
    cmd = HarborHarness().launch_command(tmp_path / "job.yaml")
    assert cmd[:4] == ["uv", "run", "--project", str((REPO_ROOT / "infra" / "harbor").resolve())]
    assert cmd[4:] == ["harbor", "run", "-c", str(tmp_path / "job.yaml"), "-y"]


# --------------------------------------------------------------------------- #
# prepare script
# --------------------------------------------------------------------------- #
def _load_prepare_module():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        "prepare_harbor_dataset", REPO_ROOT / "scripts" / "prepare_harbor_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["prepare_harbor_dataset"] = module
    spec.loader.exec_module(module)
    return module


def test_prepare_to_agent_task_dockerfile_and_prebuilt(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    prep = _load_prepare_module()
    monkeypatch.setattr(prep, "REPO_ROOT", tmp_path)
    # swe-rebench shape: language + created_at (epoch ms) in tests/config.json, Dockerfile FROM
    a = tmp_path / "datasets/raw/harbor/ds/org__repo-1"
    (a / "environment").mkdir(parents=True)
    (a / "tests").mkdir()
    (a / "task.toml").write_text(
        '[task]\nname = "o/org__repo-1"\n[verifier]\ntimeout_sec = 3000.0\n'
        '[agent]\ntimeout_sec = 3000.0\n[environment]\nnetwork_mode = "public"\n'
    )
    (a / "instruction.md").write_text("Fix the bug.\n")
    (a / "environment" / "Dockerfile").write_text(
        "FROM docker.io/swerebenchv2/org__repo-1:v0.1.0\nRUN true\n"
    )
    (a / "tests" / "config.json").write_text(
        json.dumps(
            {
                "language": "Rust",
                "created_at": 1779427616000,
                "repo": "org/repo",
                "base_commit": "abc",
            }
        )
    )
    row = prep.to_agent_task(a, "o/ds@1")
    assert row["id"] == "org__repo-1" and row["prompt"] == "Fix the bug.\n"
    assert row["validator_timeout_seconds"] == 3000.0
    md = row["metadata"]
    assert md["validator"] == "harbor"
    assert md["harbor_task_dir"] == "datasets/raw/harbor/ds/org__repo-1"
    assert md["language"] == "rust"
    assert md["created_at"] == "2026-05-22T05:26:56+00:00"
    assert (
        md["image"] == "docker.io/swerebenchv2/org__repo-1:v0.1.0"
        and md["image_kind"] == "dockerfile"
    )
    assert md["agent_network_mode"] == "public" and md["agent_timeout_sec"] == 3000.0
    # DeepSWE shape: language in task.toml metadata, prebuilt docker_image, no-network agent
    b = tmp_path / "datasets/raw/harbor/ds/deep-task"
    (b / "environment").mkdir(parents=True)
    (b / "task.toml").write_text(
        '[task]\nname = "d/deep-task"\n[metadata]\nlanguage = "go"\nbase_commit_hash = "fff"\n'
        'repository_url = "https://github.com/x/y"\n[verifier]\ntimeout_sec = 1800.0\n'
        'environment_mode = "separate"\n[agent]\nnetwork_mode = "no-network"\n'
        "timeout_sec = 5400.0\n"
        '[environment]\ndocker_image = "public.ecr.aws/x/y:tag"\n'
    )
    (b / "instruction.md").write_text("Do it.\n")
    (b / "environment" / "Dockerfile").write_text("FROM something:else\n")
    md = prep.to_agent_task(b, "d/ds")["metadata"]
    assert md["image"] == "public.ecr.aws/x/y:tag" and md["image_kind"] == "prebuilt"
    assert md["language"] == "go" and md["created_at"] is None
    assert (
        md["agent_network_mode"] == "no-network" and md["verifier_environment_mode"] == "separate"
    )
    assert md["base_commit"] == "fff"


def test_prepared_manifests_match_the_target_datasets() -> None:
    """The committed manifests describe what was downloaded on 2026-10-18."""
    rebench = json.loads(
        (
            REPO_ROOT / "datasets/prepared/harbor/swe-rebench-07-2026/prepare_manifest.json"
        ).read_text()
    )
    assert rebench["task_count"] == 111
    assert rebench["languages"] == {
        "go": 21,
        "java": 21,
        "python": 20,
        "rust": 25,
        "typescript": 24,
    }
    assert rebench["tasks_violating_released_after"] == [] and rebench["released_after_filter"]
    assert rebench["date_window"]["min"] > "2026-04-21"
    assert rebench["harbor_version"] == "0.24.0"
    deep = json.loads(
        (REPO_ROOT / "datasets/prepared/harbor/deep-swe-1-1/prepare_manifest.json").read_text()
    )
    assert deep["task_count"] == 113 and sum(deep["languages"].values()) == 113
    assert deep["tasks_without_date"] == 113
    assert deep["agent_network_mode"] == {"no-network": 113}
    for slug, n in (("swe-rebench-07-2026", 111), ("deep-swe-1-1", 113)):
        subset = json.loads(
            (REPO_ROOT / f"datasets/prepared/harbor/{slug}/subsets/all.json").read_text()
        )
        assert subset["benchmark_id"] == slug and subset["size"] == n == len(subset["ids"])
