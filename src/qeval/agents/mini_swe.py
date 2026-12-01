"""mini-SWE-agent harness adapter (project map 8.2).

Unlike the still-stubbed external harnesses, this is a real adapter: it detects
whether the tool has been prepared (`qeval agent prepare`), reports the pinned
commit, and constructs the concrete launch command against an OpenAI-compatible
endpoint. It conforms to AgentHarnessAdapter and maps mini-SWE-agent's own
trajectory output into the canonical AgentTrajectory.

Honesty (AGENTS.md): the live launch has NOT been validated against a real
mini-SWE-agent install — configs/harnesses/mini_swe_agent.yaml keeps
`validated: false`, and run() records an explicit observability limitation
saying so. Until the tool + its pinned uv env (infra/mini_swe_agent) are
prepared, run() raises ExternalToolUnavailable rather than fabricating a run.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from qeval.agents.base import (
    ARTIFACTS_DIRNAME,
    AgentRunResult,
    AgentTask,
    HarnessInspection,
    ValidationResult,
)
from qeval.agents.budgets import AgentBudget
from qeval.agents.config import PromptVariant
from qeval.agents.sandbox import Sandbox
from qeval.agents.trajectory import AgentTrajectory, TerminationReason, TrajectoryStep
from qeval.external.base import ExternalToolUnavailable, load_external_source_manifest
from qeval.run import utc_now_iso
from qeval.schemas import EngineSection, GenerationSection

CONTAINER_LIMITS_ENV = "QEVAL_AGENT_CONTAINER_LIMITS"


def _container_limits_from_env() -> tuple[str, ...]:
    """Extra `docker run` flags for task containers, from the environment.

    Deliberately not a config field: the right caps are a property of the HOST
    a campaign runs on, not of the condition, and reading them here keeps every
    harness config byte-identical to the one the board ran. The flags that were
    applied are still recorded, in each instance's archived qeval_overrides.yaml.
    """
    raw = os.environ.get(CONTAINER_LIMITS_ENV, "").strip()
    return tuple(shlex.split(raw)) if raw else ()


MANIFEST_SOURCE_ID = "mini-swe-agent"
VENDOR_DIR = Path(".vendor/mini-swe-agent")
INFRA_DIR = Path("infra/mini_swe_agent")
# Renders two newlines. See _variant_observation_template for why this is an
# expression and not a literal blank line.
_VARIANT_SEPARATOR = '{{ "\\n\\n" }}'

# Extra time the task's container is allowed to live beyond the agent's own
# wall-clock limit, so the environment never dies under a still-running agent.
_CONTAINER_LIFETIME_GRACE_SECONDS = 600

# mini-SWE-agent's own exit statuses, mapped onto the shared vocabulary. Both
# limit statuses collapse to budget_exhausted: from the ladder's point of view
# "hit the step limit" and "hit the wall clock" are the same finding, and it is
# a different finding from reasoning wrongly.
_EXIT_STATUS_TO_TERMINATION: dict[str, TerminationReason] = {
    "Submitted": "success",
    "LimitsExceeded": "budget_exhausted",
    "TimeExceeded": "budget_exhausted",
    "RepeatedFormatError": "repeated_invalid_calls",
}

# Grace above the agent's own wall-clock limit. mini enforces
# wall_time_limit_seconds itself and still writes a trajectory when it fires;
# this outer timeout is only a backstop for a wedged process, so it must not be
# the limit that normally bites.
_OUTER_TIMEOUT_GRACE_SECONDS = 60.0


def _docker_image(task: AgentTask | None) -> str | None:
    """The per-task container image, when the task runs in one.

    Container tasks (SWE-bench Lite) carry `metadata.image`; fixture tasks do
    not, and keep the validated local-execution path bit-for-bit unchanged.
    """
    if task is None:
        return None
    image = task.metadata.get("image")
    return str(image) if image else None


def sampler_model_kwargs(
    generation: GenerationSection, model_endpoint: EngineSection | None = None
) -> dict[str, Any]:
    """litellm kwargs that carry the experiment's generation settings into every
    model call mini-SWE-agent makes.

    Until 2026-10-08 nothing from ``generation`` except the reasoning budget
    reached mini, so every agent cell recorded before then — the fixture
    ladder, the SWE-bench pilots and the ladder60 board — ran at llama-server's
    own sampling defaults (temperature 0.8, top_k 40, top_p 0.95, min_p 0.05)
    with no per-call output cap, whatever its ``resolved_config.yaml`` says.
    The single-shot path never had this gap (engines/openai_http.py builds the
    request from ``generation`` directly); the agent path does now too.

    Two routing rules, both learned the hard way:

    - Standard OpenAI fields (temperature, top_p, seed, max_tokens, the two
      OpenAI penalties) go top-level; litellm forwards them for the ``openai/``
      provider.
    - Everything else goes in ``extra_body``, which litellm copies verbatim
      into the request JSON. mini's own swebench.yaml sets ``drop_params:
      true``, so an unrecognised top-level kwarg is silently DROPPED rather
      than rejected — a top-level ``top_k`` would vanish without a trace.

    ``drop_params``/``parallel_tool_calls`` are mini's swebench.yaml defaults,
    restated because this block replaces that file's ``model_kwargs``.
    """
    kwargs: dict[str, Any] = {
        "drop_params": True,
        "parallel_tool_calls": True,
        # litellm's own default is 600 s. A 27B model decoding at ~13 tok/s on
        # two 48 GB cards cannot finish a >7.8k-token call inside that, and
        # mini's retry wrapper then re-sends the same prompt (same seed, same
        # long answer) up to 10 times: 2026-10-08, seed-42 shard_00, task
        # django-15128 burned its whole hour this way, and every task after it
        # was starved by the orphan it left behind. Same budget as the
        # single-shot path (engine.request_timeout_seconds).
        "timeout": (
            model_endpoint.request_timeout_seconds if model_endpoint is not None else 300.0
        ),
        "temperature": generation.temperature,
        "top_p": generation.top_p,
        "seed": generation.seed,
        "max_tokens": generation.max_output_tokens,
    }
    for key in ("presence_penalty", "frequency_penalty"):
        value = getattr(generation, key)
        if value is not None:
            kwargs[key] = value
    # Same spelling split as OpenAIHTTPTransport: llama.cpp parses
    # `repeat_penalty`, vLLM/MLX parse `repetition_penalty`.
    engine_kind = model_endpoint.engine_kind if model_endpoint is not None else "llama_cpp"
    repetition_key = "repeat_penalty" if engine_kind == "llama_cpp" else "repetition_penalty"
    extra_body: dict[str, Any] = {}
    for key, value in (
        ("top_k", generation.top_k),
        ("min_p", generation.min_p),
        (repetition_key, generation.repetition_penalty),
        ("reasoning_budget_tokens", generation.reasoning_budget_tokens),
    ):
        # None means "omit so the engine default applies" (schemas.py); an
        # explicit 0 or 1.0 is a real value and is sent.
        if value is not None:
            extra_body[key] = value
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def _run_agent_process(
    cmd: list[str], *, env: dict[str, str], cwd: str, timeout: float
) -> tuple[int, str, str, bool]:
    """Run the agent command to completion or to ``timeout``, returning
    ``(returncode, stdout, stderr, timed_out)``.

    The command is ``uv run ... mini ...``: uv spawns mini as a *child* and
    waits. ``subprocess.run(timeout=...)`` only SIGKILLs the direct child, so
    on a backstop timeout the python mini process survived, reparented to
    init, and kept retrying its stuck model call against the engine — one
    orphan starved every later task in the run (2026-10-08, seed-42 shard_00).
    The agent therefore runs in its own session (= its own process group) and
    the timeout kills the whole group.
    """
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        return -1, stdout or "", stderr or "", True


class MiniSWEAgentHarness:
    harness_id = "mini-swe-agent"
    manifest_source_id = MANIFEST_SOURCE_ID

    def __init__(
        self,
        vendor_dir: Path = VENDOR_DIR,
        infra_dir: Path = INFRA_DIR,
        prompt_variant: PromptVariant | None = None,
    ) -> None:
        self._vendor_dir = vendor_dir
        self._infra_dir = infra_dir
        self._prompt_variant = prompt_variant

    # -- prompt variants ---------------------------------------------------- #
    def _base_observation_template(self, task: AgentTask | None) -> str:
        """mini's own observation template for the base config this task uses.

        Read from the vendored checkout rather than copied into our config: the
        commit is pinned in ``manifests/harness_sources.yaml``, and a config
        override REPLACES the template wholesale, so a stale copy here would
        silently change what the agent is shown after every command. The final
        template is archived per instance in ``qeval_overrides.yaml``.
        """
        name = "benchmarks/swebench.yaml" if _docker_image(task) else "mini.yaml"
        path = self._vendor_dir / "src/minisweagent/config" / name
        if not path.exists():
            raise ExternalToolUnavailable(
                f"prompt_variant needs mini's own template, but {path} is missing. "
                "Run `qeval agent prepare` first (the vendored checkout is pinned)."
            )
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        template = ((doc.get("model") or {}).get("observation_template")) or ""
        if not template:
            raise ExternalToolUnavailable(f"no model.observation_template in {path}")
        return str(template)

    def _variant_observation_template(self, task: AgentTask | None) -> str:
        """The base template with the variant's suffix appended.

        The separator is a Jinja expression, not literal whitespace: mini's
        template ends in ``{%- endif -%}``, whose trailing ``-`` strips the
        whitespace that follows it in the source, which would paste the suffix
        straight onto the last character of the command output.
        """
        base = self._base_observation_template(task)
        assert self._prompt_variant is not None
        return base.rstrip() + _VARIANT_SEPARATOR + self._prompt_variant.observation_suffix

    # -- preparation state -------------------------------------------------- #
    def _pinned_commit(self) -> str | None:
        try:
            manifest = load_external_source_manifest(
                Path("manifests/harness_sources.yaml"), self.manifest_source_id
            )
        except Exception:  # noqa: BLE001 - manifest absence is just "unknown version"
            return None
        return manifest.commit

    def _is_vendored(self) -> bool:
        return (self._vendor_dir / ".git").exists()

    def _is_installed(self) -> bool:
        return (self._infra_dir / ".venv").exists()

    def _is_prepared(self) -> bool:
        return self._is_vendored() and self._is_installed()

    # -- launch command ----------------------------------------------------- #
    def build_overrides(
        self,
        budget: AgentBudget,
        generation: GenerationSection | None,
        task: AgentTask | None = None,
        model_endpoint: EngineSection | None = None,
        container_limits: Sequence[str] = (),
    ) -> dict[str, Any]:
        """mini-SWE-agent config overrides carrying our budgets into its own
        limits, so budget exhaustion is enforced by the agent (which then writes
        a trajectory saying so) rather than by killing the process from outside.

        The reasoning budget is the load-bearing one for the ladder: the harness
        budget's 100k generated-token allowance is smaller than IQ2_M's median
        single response on hard problems (246k), so without a per-request cap the
        low rungs would not produce a trajectory at all.
        """
        overrides: dict[str, Any] = {
            "agent": {
                "step_limit": budget.max_model_calls,
                "wall_time_limit_seconds": int(budget.wall_time_seconds),
                # litellm prices calls from its own registry and a local GGUF is
                # not in it. Cost here is always zero; a limit on it can only
                # produce spurious aborts.
                "cost_limit": 0,
            }
        }
        image = _docker_image(task)
        if image is not None:
            # Only the image (and container lifetime) are set here; every other
            # environment field — environment_class: docker, cwd: /testbed, the
            # BASH_ENV that activates the testbed conda env — comes from mini's
            # builtin swebench.yaml, which launch_command layers underneath.
            # This mirrors how mini's own swebench batch runner injects the
            # per-instance image into that same config.
            overrides["environment"] = {
                "image": image,
                "container_timeout": (
                    f"{int(budget.wall_time_seconds) + _CONTAINER_LIFETIME_GRACE_SECONDS}s"
                ),
            }
            if container_limits:
                # Host protection, not a condition: IQ2_M campaigns wedged this
                # class of host twice (2026-10-18, 2026-11-05) and the admin
                # reported overload. A cap only changes what the agent sees if
                # it BINDS, which docker reports as OOMKilled -- so the claim
                # "this did not alter the run" is checkable rather than assumed.
                # mini's DockerEnvironment.run_args defaults to ["--rm"]; these
                # are appended, never replacing it.
                overrides["environment"]["run_args"] = ["--rm", *container_limits]
            if model_endpoint is not None:
                # mini's builtin swebench.yaml pins model_name to an Anthropic
                # model, and a config model_name outranks the MSWEA_MODEL_NAME
                # env fallback (models/get_model_name) — without this override
                # every container task dies in an AuthenticationError against
                # api.anthropic.com instead of talking to the local engine
                # (found by the first pilot, 2026-08-17). The local path keeps
                # using the env var: mini.yaml carries no model_name.
                overrides.setdefault("model", {})["model_name"] = (
                    f"openai/{model_endpoint.api_model}"
                )
        if generation is not None:
            overrides.setdefault("model", {})["model_kwargs"] = sampler_model_kwargs(
                generation, model_endpoint
            )
        if self._prompt_variant is not None:
            # The intervention arm's whole difference from its control. It is
            # recorded here, in the archived overrides, rather than applied by
            # editing the vendored config -- the control must stay runnable
            # from the same tree.
            overrides.setdefault("model", {})["observation_template"] = (
                self._variant_observation_template(task)
            )
        return overrides

    def write_overrides(
        self,
        config_dir: Path,
        budget: AgentBudget,
        generation: GenerationSection | None,
        task: AgentTask | None = None,
        model_endpoint: EngineSection | None = None,
        container_limits: Sequence[str] = (),
    ) -> Path:
        path = config_dir / "qeval_overrides.yaml"
        path.write_text(
            yaml.safe_dump(
                self.build_overrides(
                    budget, generation, task, model_endpoint, container_limits=container_limits
                ),
                sort_keys=True,
            )
        )
        return path

    def launch_command(
        self, task: AgentTask, sandbox_root: Path, overrides_path: Path | None = None
    ) -> list[str]:
        """The exact command that would run mini-SWE-agent non-interactively in
        the prepared uv env. Returned (and logged) before it is executed so a
        run is reproducible. Exact flags must be re-confirmed against the pinned
        commit on the first validated run (see infra/mini_swe_agent/README.md)."""
        config_flags: list[str] = []
        if overrides_path is not None:
            # The base config is named explicitly because passing -c at all
            # drops mini's default config — which carries every prompt
            # template. Bare names resolve against mini's builtin config
            # directory (including its benchmarks/ subdirectory), so this
            # restores a full default and then layers our budgets on top.
            # Container tasks use mini's own swebench.yaml: the docker
            # environment, the /testbed cwd, and the submit-your-work-as-a-
            # git-diff protocol that produces the patch scoring needs.
            base_config = "swebench.yaml" if _docker_image(task) else "mini.yaml"
            config_flags = ["-c", base_config, "-c", str(overrides_path)]
        return [
            "uv",
            "run",
            "--project",
            # Absolute: the subprocess runs with cwd set to the sandbox, so a
            # path relative to the repo root would not resolve there.
            str(self._infra_dir.resolve()),
            "mini",
            *config_flags,
            "--yolo",  # execute LM commands without confirmation
            # --yolo covers the per-command confirmations but NOT the final one:
            # when the agent decides it is finished, mini still prompts, which on
            # a non-tty prints "Input is not a terminal" and aborts — after the
            # agent has already completed the task. Both flags are needed for an
            # unattended run.
            "--exit-immediately",
            "--output",
            str(sandbox_root / "mini_swe_trajectory.json"),
            "--task",
            task.prompt,
        ]

    # -- AgentHarnessAdapter contract --------------------------------------- #
    def inspect(self) -> HarnessInspection:
        unavailable = []
        if not self._is_prepared():
            unavailable.append("launch_command")
        return HarnessInspection(
            harness_id=self.harness_id,
            version_or_commit=self._pinned_commit(),
            launch_command=None,
            unavailable_fields=unavailable,
        )

    def validate(self, task: AgentTask) -> ValidationResult:
        if not self._is_vendored():
            return ValidationResult(
                ok=False,
                detail=(
                    f"mini-SWE-agent not vendored at {self._vendor_dir}. Run "
                    "`qeval agent prepare --harness configs/harnesses/mini_swe_agent.yaml`."
                ),
            )
        if not self._is_installed():
            return ValidationResult(
                ok=False,
                detail=(
                    f"mini-SWE-agent env not synced at {self._infra_dir}/.venv. Run "
                    "`cd infra/mini_swe_agent && uv sync --locked`."
                ),
            )
        image = _docker_image(task)
        if image is not None:
            problem = _docker_image_problem(image)
            if problem:
                return ValidationResult(ok=False, detail=problem)
        return ValidationResult(ok=True, detail="prepared (live launch not yet hardware-validated)")

    def _model_env(self, model_endpoint: EngineSection, config_dir: Path) -> dict[str, str]:
        # mini-SWE-agent is LiteLLM-based; point it at the OpenAI-compatible
        # endpoint via the standard env vars.
        return {
            "OPENAI_API_BASE": model_endpoint.endpoint,
            "OPENAI_API_KEY": "sk-qeval-local",  # local endpoint, value unused
            "MSWEA_MODEL_NAME": f"openai/{model_endpoint.api_model}",
            # Without this, 2.4.5 launches an interactive first-run setup wizard
            # (run/utilities/config.py gates on MSWEA_CONFIGURED), which aborts
            # immediately on a non-tty and returns harness_error in ~0.05s.
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "true",
            # litellm prices a call by looking the model up in its own registry.
            # A locally served GGUF is not in it, so _calculate_cost raises and
            # mini aborts AFTER the model has already done the work — the run
            # dies during post-call bookkeeping over a cost that is always zero
            # here. This is mini's documented escape hatch for local models.
            "MSWEA_COST_TRACKING": "ignore_errors",
            # Isolate from the user's ~/.config/mini-swe-agent/.env. That file is
            # untracked, machine-local, and silently alters model and cost
            # settings — exactly the kind of hidden input that makes a run
            # irreproducible. Point it at a per-run directory instead.
            "MSWEA_GLOBAL_CONFIG_DIR": str(config_dir),
        }

    @staticmethod
    def _derive_counters(native: dict[str, Any]) -> tuple[int, int, int]:
        """(model_calls, tool_calls, generated_tokens) from a mini-SWE-agent-1.1
        trajectory.

        These were previously hardcoded to 0 (and model_calls was the message
        count, which counts system and tool messages as model calls). Everything
        needed is in the trajectory the adapter already reads.
        """
        info = native.get("info") or {}
        model_stats = info.get("model_stats") or {}
        messages = native.get("messages") or []
        assistants = [m for m in messages if m.get("role") == "assistant"]
        model_calls = int(model_stats.get("api_calls") or 0) or len(assistants)
        tool_calls = sum(len(m.get("tool_calls") or []) for m in assistants)
        generated_tokens = 0
        for message in assistants:
            usage = ((message.get("extra") or {}).get("response") or {}).get("usage") or {}
            generated_tokens += int(usage.get("completion_tokens") or 0)
        return model_calls, tool_calls, generated_tokens

    @staticmethod
    def _termination_from(native: dict[str, Any], returncode: int) -> tuple[TerminationReason, str]:
        """Map mini's own exit status onto the shared vocabulary.

        Returns the reason and a limitation string (empty when the mapping was
        unambiguous). An unknown status is reported as harness_error rather than
        guessed at: a mis-mapped termination would silently turn an infrastructure
        failure into a model result.
        """
        exit_status = str(((native.get("info") or {}).get("exit_status")) or "")
        mapped = _EXIT_STATUS_TO_TERMINATION.get(exit_status)
        if mapped is not None:
            return mapped, ""
        if not native:
            return "harness_error", "no trajectory written by mini-SWE-agent"
        if exit_status:
            return "harness_error", f"unrecognised mini-SWE-agent exit_status {exit_status!r}"
        if returncode == 0:
            return "success", ""
        return "harness_error", "no exit_status in trajectory"

    def _map_trajectory(
        self, task_id: str, native: dict[str, Any], reason: TerminationReason
    ) -> AgentTrajectory:
        steps: list[TrajectoryStep] = []
        for i, msg in enumerate(native.get("messages", [])):
            steps.append(
                TrajectoryStep(
                    turn=i,
                    timestamp=utc_now_iso(),
                    role="model"
                    if msg.get("role") == "assistant"
                    else str(msg.get("role", "system")),
                    content=str(msg.get("content", "")),
                )
            )
        return AgentTrajectory(
            task_id=task_id,
            harness_id=self.harness_id,
            steps=steps,
            termination_reason=reason,
            native_trajectory=native,
            unavailable_fields=["valid_call", "tool_name", "tool_arguments"],
        )

    def run(
        self,
        task: AgentTask,
        model_endpoint: EngineSection,
        budget: AgentBudget,
        sandbox: Sandbox,
        generation: GenerationSection | None = None,
    ) -> tuple[AgentRunResult, AgentTrajectory]:
        if not self._is_prepared():
            raise ExternalToolUnavailable(
                "mini-SWE-agent is not prepared. Run `qeval agent prepare --harness "
                "configs/harnesses/mini_swe_agent.yaml` and `cd infra/mini_swe_agent && "
                "uv sync --locked` first (spec section 2: never triggered implicitly)."
            )
        image = _docker_image(task)
        if image is not None:
            problem = _docker_image_problem(image)
            if problem:
                # Fail the whole run rather than let every container task score
                # zero against an unusable docker; see _docker_image_problem.
                raise ExternalToolUnavailable(problem)

        sandbox_root = Path(sandbox.root) if hasattr(sandbox, "root") else Path.cwd()
        sandbox_root.mkdir(parents=True, exist_ok=True)
        artifacts_dir = sandbox_root / ARTIFACTS_DIRNAME
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        config_dir = sandbox_root / "mswea-config"
        config_dir.mkdir(parents=True, exist_ok=True)
        overrides_path = self.write_overrides(
            config_dir,
            budget,
            generation,
            task,
            model_endpoint,
            container_limits=_container_limits_from_env(),
        )
        # Archive the overrides: they carry eval-affecting settings (step limit,
        # wall clock, reasoning budget, container image), so they belong in the
        # run directory rather than only in a temp dir that is about to be
        # deleted.
        shutil.copy2(overrides_path, artifacts_dir / overrides_path.name)
        cmd = self.launch_command(task, sandbox_root, overrides_path)
        # The base config now varies by task (mini.yaml vs swebench.yaml), so
        # the exact command is part of the record, not just a log line.
        (artifacts_dir / "launch_command.json").write_text(json.dumps(cmd, indent=2) + "\n")
        env = {**os.environ, **self._model_env(model_endpoint, config_dir)}
        limitations = [
            "live mini-SWE-agent launch is not yet validated on a real install; "
            "trajectory mapping and token/tool counts are best-effort",
        ]
        start = time.perf_counter()
        # cwd MUST be the sandbox root. mini-SWE-agent is launched with --yolo,
        # meaning it executes shell commands without confirmation, and it works in
        # its process's working directory — it does not use the Sandbox read/write
        # API, so FilesystemSandbox's escape guards do not constrain it at all.
        # Without this the agent runs arbitrary bash in the repository checkout,
        # next to the git tree, the model weights and every run artifact.
        returncode, stdout, stderr, timed_out = _run_agent_process(
            cmd,
            env=env,
            cwd=str(sandbox_root),
            timeout=budget.wall_time_seconds + _OUTER_TIMEOUT_GRACE_SECONDS,
        )
        if timed_out:
            # Previously this propagated and failed the entire run — one wedged
            # task would discard every other task's result. It is an outcome for
            # this task, not an error for the run.
            limitations.append(
                f"outer wall-clock backstop fired at "
                f"{budget.wall_time_seconds + _OUTER_TIMEOUT_GRACE_SECONDS:.0f}s "
                "(mini's own wall_time_limit_seconds did not stop it); "
                "trajectory may be absent or partial"
            )
        wall = time.perf_counter() - start

        traj_path = sandbox_root / "mini_swe_trajectory.json"
        native: dict[str, Any] = {}
        if traj_path.exists():
            with contextlib.suppress(json.JSONDecodeError):
                native = json.loads(traj_path.read_text())
            shutil.copy2(traj_path, artifacts_dir / traj_path.name)

        # Persist the subprocess output unconditionally. Without it a
        # harness_error is an opaque exit code: the first live launch failed in
        # 0.06s and the reason (an interactive setup wizard) was only recoverable
        # by re-running the command by hand outside the harness. Keeping it only
        # on failure was still too late — a successful run's output is what
        # tells us the budgets were honoured.
        (artifacts_dir / "mini_swe_stdout.log").write_text(stdout)
        (artifacts_dir / "mini_swe_stderr.log").write_text(stderr)

        if timed_out:
            termination: TerminationReason = "budget_exhausted"
        else:
            termination, mapping_note = self._termination_from(native, returncode)
            if mapping_note:
                limitations.append(mapping_note)
        if returncode != 0 and not timed_out:
            tail = (stderr or stdout).strip().splitlines()[-3:]
            limitations.append(
                f"mini-SWE-agent exited {returncode}: {' | '.join(tail) or 'no output'}"
            )

        # For container tasks the agent's submission IS the deliverable: the
        # swebench.yaml protocol has it end with `echo COMPLETE_TASK_AND_SUBMIT_
        # FINAL_OUTPUT && cat patch.txt`, so info.submission holds the git diff.
        # Written into the artifacts dir, where the SWE-bench validator (and the
        # run archive) pick it up. An empty submission is a real outcome — the
        # agent never concluded — recorded as a limitation, scored by the
        # validator as unresolved.
        final_artifact_path: str | None = None
        if image is not None:
            submission = str((native.get("info") or {}).get("submission") or "")
            if submission.strip():
                patch_path = artifacts_dir / "model_patch.diff"
                patch_path.write_text(submission)
                final_artifact_path = str(patch_path)
            else:
                limitations.append("no model patch submitted (empty submission in trajectory)")

        model_calls, tool_calls, generated_tokens = self._derive_counters(native)
        if generated_tokens > budget.max_generated_tokens:
            # mini has no native token budget, so this is observed after the
            # fact rather than enforced. Recorded, not rewritten into the
            # termination: the run did end the way the trajectory says it did.
            limitations.append(
                f"generated {generated_tokens} tokens against a budget of "
                f"{budget.max_generated_tokens}; the harness cannot enforce this limit"
            )
        trajectory = self._map_trajectory(task.id, native, termination)
        result = AgentRunResult(
            task_id=task.id,
            harness_id=self.harness_id,
            # Scoring is the validator's job (qeval.agents.validation); this
            # harness reports what happened, not whether it was correct.
            validator_score=None,
            passed=None,
            model_calls=model_calls,
            tool_calls=tool_calls,
            generated_tokens=generated_tokens,
            wall_time_seconds=wall,
            termination_reason=termination,
            final_artifact_path=final_artifact_path,
            trajectory_path=str(traj_path),
            observability_limitations=limitations,
        )
        return result, trajectory


def _docker_image_problem(image: str) -> str:
    """Empty string when the docker daemon is reachable and `image` is already
    present locally; otherwise a description of what is wrong.

    Checked before any container task launches, and failing closed on purpose:
    a docker-permission failure or missing image would otherwise surface as
    per-task harness errors that score zero across a whole rung — the exact
    plausible-zeros failure shape this project has hit four times. Requiring
    the image locally also keeps image acquisition an explicit step
    (`scripts/prepare_swe_bench_lite.py pull-images`, which pins the digest)
    instead of a multi-gigabyte silent download mid-run.
    """
    try:
        proc = subprocess.run(  # noqa: S603, S607
            ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"docker is not usable from this process: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return (
            f"container image not available locally: {image} "
            f"({detail[-1] if detail else 'no docker output'}). "
            "If this is a docker permission error, the process needs an active "
            "`docker` group membership; if the image is simply absent, pull and "
            "pin it with `scripts/prepare_swe_bench_lite.py pull-images`."
        )
    return ""


def _as_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode(errors="replace")
    return str(raw)
