"""Harness configuration loading (``configs/harnesses/*.yaml``)."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError

from qeval.agents.base import AgentHarnessAdapter
from qeval.agents.budgets import AgentBudget
from qeval.errors import ConfigError
from qeval.schemas import Strict


class PromptVariant(Strict):
    """A deliberate change to what the agent is told, as a named condition.

    An intervention arm differs from its control in the prompt, not the budget,
    so it would otherwise carry an identical ``harness_profile`` and pool with
    the control board -- the probe-contamination shape that string exists to
    prevent. ``id`` is appended to it, so a variant run can never be selected
    as a board cell.
    """

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    # Appended to the harness's observation template, i.e. to what the agent is
    # shown after every command. This is the same insertion point the
    # Experiment 1 state-swap probe used, so the probe and the end-to-end arm
    # test one text rather than two.
    observation_suffix: str
    notes: str = ""


class HarnessConfig(Strict):
    schema_version: Literal[1] = 1
    harness_id: str
    adapter: str  # "module.path:ClassName"
    budget: AgentBudget = AgentBudget()
    # Absent for every board and ladder cell: an unset variant leaves both the
    # overrides file and the harness_profile string byte-identical.
    prompt_variant: PromptVariant | None = None
    validated: bool = False
    notes: str = ""


def load_harness_config(path: Path) -> HarnessConfig:
    if not path.exists():
        raise ConfigError(f"harness config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    try:
        return HarnessConfig.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(f"harness config validation failed for {path}:\n{exc}") from exc


def build_harness_adapter(config: HarnessConfig) -> AgentHarnessAdapter:
    module_path, _, class_name = config.adapter.partition(":")
    if not module_path or not class_name:
        raise ConfigError(
            f"harness adapter must be 'module.path:ClassName', got '{config.adapter}'"
        )
    module = importlib.import_module(module_path)
    adapter_cls = getattr(module, class_name, None)
    if adapter_cls is None:
        raise ConfigError(f"harness adapter class '{class_name}' not found in '{module_path}'")
    if config.prompt_variant is None:
        return adapter_cls()  # type: ignore[no-any-return]
    # Fail loudly rather than let an adapter that cannot apply the variant run
    # the control condition under an intervention run's name.
    if "prompt_variant" not in inspect.signature(adapter_cls).parameters:
        raise ConfigError(
            f"harness adapter '{class_name}' does not support prompt_variant "
            f"(configured variant: {config.prompt_variant.id})"
        )
    return adapter_cls(prompt_variant=config.prompt_variant)  # type: ignore[no-any-return]
