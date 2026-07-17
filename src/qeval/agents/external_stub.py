"""Base class for third-party agent-harness adapters that have not been
installed or run yet (mini-SWE-agent, OpenCode, Hermes, Claude Code
compatibility mode — spec sections 20.2-20.5).

These are honest placeholders, not fakes: ``inspect()`` reports the pinned
manifest entry and that the harness is unvalidated; ``run()`` raises
:class:`ExternalToolUnavailable` with a clear message rather than pretending
to produce a trajectory. See manifests/harness_sources.yaml.
"""

from __future__ import annotations

from typing import Any

from qeval.agents.base import AgentRunResult, HarnessInspection, ValidationResult
from qeval.agents.budgets import AgentBudget
from qeval.agents.sandbox import Sandbox
from qeval.agents.trajectory import AgentTrajectory
from qeval.external.base import ExternalToolUnavailable
from qeval.schemas import EngineSection


class UnvalidatedExternalHarness:
    harness_id: str = "unvalidated"
    manifest_source_id: str = ""

    def inspect(self) -> HarnessInspection:
        return HarnessInspection(
            harness_id=self.harness_id,
            version_or_commit=None,
            launch_command=None,
            unavailable_fields=["version_or_commit", "launch_command"],
        )

    def validate(self, task: Any) -> ValidationResult:
        return ValidationResult(
            ok=False,
            detail=(
                f"'{self.harness_id}' has not been installed/prepared "
                f"(see manifests/harness_sources.yaml id='{self.manifest_source_id}')"
            ),
        )

    def run(
        self,
        task: Any,
        model_endpoint: EngineSection,
        budget: AgentBudget,
        sandbox: Sandbox,
    ) -> tuple[AgentRunResult, AgentTrajectory]:
        raise ExternalToolUnavailable(
            f"harness '{self.harness_id}' is not installed. Prepare "
            f"manifests/harness_sources.yaml id='{self.manifest_source_id}' first "
            "(spec section 2: never triggered implicitly)."
        )


class MiniSWEAgentHarness(UnvalidatedExternalHarness):
    harness_id = "mini-swe-agent"
    manifest_source_id = "mini-swe-agent"


class OpenCodeHarness(UnvalidatedExternalHarness):
    harness_id = "opencode"
    manifest_source_id = "opencode"


class HermesHarness(UnvalidatedExternalHarness):
    harness_id = "hermes"
    manifest_source_id = "hermes"


class ClaudeCodeCompatHarness(UnvalidatedExternalHarness):
    harness_id = "claude-code-compat"
    manifest_source_id = "claude-code"
