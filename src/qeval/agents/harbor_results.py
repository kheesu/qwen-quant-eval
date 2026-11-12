"""Reading a Harbor trial back into qeval's scoring vocabulary.

Pure data module: no subprocess, no docker, nothing imported from the harness
adapter. ``qeval.agents.validation`` dispatches ``metadata.validator: harbor``
tasks here, and validation must not import harness modules — so the adapter
(``qeval.agents.harbor``) writes a verdict file into the artifacts directory
and this module is the only code that both sides share.

Harbor trial layout (harbor 0.24.0, ``harbor.models.trial.paths``)::

    <jobs_dir>/<job_name>/<trial_name>/
      result.json          TrialResult: verifier_result.rewards, exception_info,
                           agent_result (token counts), timings
      agent/
        mini-swe-agent.trajectory.json   mini's own trajectory (what we read)
        trajectory.json                  Harbor's ATIF conversion of it
        mini-swe-agent.txt               the agent's console output
      verifier/
        reward.txt | reward.json, test-stdout.txt, test-stderr.txt
      trial.log, exception.txt

Scoring rules, fail-closed (AGENTS.md: unscored is never zero):

- The verifier produced a reward AND the agent genuinely ran (a mini
  trajectory with a recognised exit status, or Harbor's own agent timeout
  with one) → scored: ``validator_score = reward``, ``passed = reward >= 1``.
- Harbor recorded an exception that is not an agent timeout, or no reward
  exists, or the reward is negative (DeepSWE's verifier writes ``-1`` when the
  grader itself crashed) → UNSCORED (``passed=None``) with the reason.
- The agent never really ran (harness_error / engine_error termination) →
  UNSCORED even if the verifier dutifully graded an untouched repo as 0:
  that zero would read as a model failure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

HARBOR_VERDICT_FILENAME = "harbor_verdict.json"
MINI_TRAJECTORY_FILENAME = "mini-swe-agent.trajectory.json"

# Harbor exception types (harbor.trial.trial / harbor.agents.installed.base)
# that mean "the agent ran out of Harbor's wall clock" — the agent ran, and the
# verifier still graded what it left behind (single_step.py records the
# exception and continues to verification).
AGENT_TIMEOUT_EXCEPTIONS = frozenset({"AgentTimeoutError"})

# Exception types that mean the model endpoint, not the harness, failed.
# Everything else that is not an agent timeout is a harness error.
ENGINE_ERROR_EXCEPTIONS = frozenset(
    {
        "ApiError",
        "ApiRateLimitError",
        "ApiUsageLimitError",
        "ApiInternalServerError",
        "ApiOverloadedError",
        "ApiConnectionClosedError",
        "ApiResponseStalledError",
        "OutputTokenExceededError",
        "ContextWindowExceededError",
        "UnknownApiError",
        "ApiProviderResourceNotFoundError",
        "AgentAuthenticationError",
        "ModelNotFoundError",
        "NetworkConnectionError",
    }
)

BudgetLimit = Literal["step", "wall"]


class HarborTrialReading(BaseModel):
    """What a Harbor trial directory says, before any qeval interpretation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_dir: str
    result_found: bool
    rewards: dict[str, float] | None = None
    reward: float | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    agent_version: str | None = None
    n_input_tokens: int | None = None
    n_output_tokens: int | None = None
    agent_started_at: str | None = None
    agent_finished_at: str | None = None
    verifier_started_at: str | None = None
    verifier_finished_at: str | None = None
    mini_trajectory: dict[str, Any] | None = None


class HarborVerdict(BaseModel):
    """The scoring decision for one task, persisted as ``harbor_verdict.json``.

    ``scored=False`` is UNSCORED, never failed. ``budget_limit`` says which
    limit ended a budget_exhausted run (mini's step limit vs a wall clock),
    which agent_results.jsonl cannot otherwise express.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    scored: bool
    passed: bool | None = None
    validator_score: float | None = None
    reward: float | None = None
    rewards: dict[str, float] | None = None
    termination_reason: str
    budget_limit: BudgetLimit | None = None
    exception_type: str | None = None
    detail: str = ""
    limitations: list[str] = Field(default_factory=list)
    trial_dir: str | None = None


def find_trial_dirs(job_dir: Path) -> list[Path]:
    """Trial directories under a Harbor job directory (those with a
    ``result.json`` of their own; the job writes its own ``result.json`` one
    level up, which is not a trial)."""
    if not job_dir.is_dir():
        return []
    return sorted(p.parent for p in job_dir.glob("*/result.json") if p.parent != job_dir)


def _reward_from(rewards: dict[str, Any] | None) -> float | None:
    """Harbor's VerifierResult.rewards is a dict. Convention across Harbor's
    own verifiers: the key is ``reward``; a single-key dict is taken as the
    reward whatever it is called. Several keys with no ``reward`` is ambiguous
    and left to the caller as unscored."""
    if not rewards:
        return None
    if "reward" in rewards:
        return float(rewards["reward"])
    if len(rewards) == 1:
        return float(next(iter(rewards.values())))
    return None


def read_trial(trial_dir: Path) -> HarborTrialReading:
    result_path = trial_dir / "result.json"
    if not result_path.exists():
        return HarborTrialReading(trial_dir=str(trial_dir), result_found=False)
    result = json.loads(result_path.read_text())
    verifier = result.get("verifier_result") or {}
    rewards_raw = verifier.get("rewards")
    rewards: dict[str, float] | None = None
    if isinstance(rewards_raw, dict):
        rewards = {str(k): float(v) for k, v in rewards_raw.items()}
    exception = result.get("exception_info") or {}
    agent_ctx = result.get("agent_result") or {}
    agent_info = result.get("agent_info") or {}
    agent_exec = result.get("agent_execution") or {}
    verifier_timing = result.get("verifier") or {}

    native: dict[str, Any] | None = None
    traj_path = trial_dir / "agent" / MINI_TRAJECTORY_FILENAME
    if traj_path.exists():
        try:
            loaded = json.loads(traj_path.read_text())
            native = loaded if isinstance(loaded, dict) else None
        except json.JSONDecodeError:
            native = None

    return HarborTrialReading(
        trial_dir=str(trial_dir),
        result_found=True,
        rewards=rewards,
        reward=_reward_from(rewards),
        exception_type=exception.get("exception_type") or None,
        exception_message=exception.get("exception_message") or None,
        agent_version=agent_info.get("version") or None,
        n_input_tokens=agent_ctx.get("n_input_tokens"),
        n_output_tokens=agent_ctx.get("n_output_tokens"),
        agent_started_at=agent_exec.get("started_at"),
        agent_finished_at=agent_exec.get("finished_at"),
        verifier_started_at=verifier_timing.get("started_at"),
        verifier_finished_at=verifier_timing.get("finished_at"),
        mini_trajectory=native,
    )


def decide_verdict(
    task_id: str,
    reading: HarborTrialReading,
    *,
    termination_reason: str,
    budget_limit: BudgetLimit | None = None,
    limitations: list[str] | None = None,
) -> HarborVerdict:
    """Turn a trial reading plus the adapter's termination mapping into the
    scoring decision. See the module docstring for the rules."""
    notes = list(limitations or [])
    base: dict[str, Any] = {
        "task_id": task_id,
        "reward": reading.reward,
        "rewards": reading.rewards,
        "termination_reason": termination_reason,
        "budget_limit": budget_limit,
        "exception_type": reading.exception_type,
        "trial_dir": reading.trial_dir if reading.result_found else None,
    }

    def unscored(detail: str) -> HarborVerdict:
        return HarborVerdict(scored=False, detail=detail, limitations=notes, **base)

    if not reading.result_found:
        return unscored("Harbor wrote no result.json for this trial — unscored, not failed")
    if termination_reason in ("harness_error", "engine_error"):
        return unscored(
            f"{termination_reason}: the agent never really ran "
            f"({reading.exception_type or 'no trajectory'}); a verifier reward of "
            f"{reading.reward!r} on an untouched workspace is not a model result — unscored"
        )
    if reading.exception_type and reading.exception_type not in AGENT_TIMEOUT_EXCEPTIONS:
        return unscored(
            f"Harbor recorded {reading.exception_type}: {reading.exception_message or ''}".strip()
            + " — evaluation infrastructure failure, unscored"
        )
    if reading.reward is None:
        if reading.rewards:
            return unscored(
                f"Harbor verifier returned several rewards with no 'reward' key: "
                f"{sorted(reading.rewards)} — ambiguous, unscored"
            )
        return unscored("Harbor verifier produced no reward (verifier error or missing file)")
    if reading.reward < 0:
        return unscored(
            f"Harbor verifier reported reward {reading.reward} (<0 is the verifier's own "
            "grader-crashed sentinel) — unscored"
        )
    if 0.0 < reading.reward < 1.0:
        notes.append(f"fractional Harbor reward {reading.reward}; passed requires >= 1.0")
    return HarborVerdict(
        scored=True,
        passed=reading.reward >= 1.0,
        validator_score=reading.reward,
        detail="scored by the task's Harbor verifier",
        limitations=notes,
        **base,
    )


def write_verdict(artifacts_dir: Path, verdict: HarborVerdict) -> Path:
    path = artifacts_dir / HARBOR_VERDICT_FILENAME
    path.write_text(json.dumps(verdict.model_dump(), indent=2) + "\n")
    return path


def read_verdict(artifacts_dir: Path) -> HarborVerdict | None:
    path = artifacts_dir / HARBOR_VERDICT_FILENAME
    if not path.exists():
        return None
    return HarborVerdict.model_validate(json.loads(path.read_text()))
