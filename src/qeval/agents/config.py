"""Harness configuration loading (``configs/harnesses/*.yaml``)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import ValidationError

from qeval.agents.base import AgentHarnessAdapter
from qeval.agents.budgets import AgentBudget
from qeval.errors import ConfigError
from qeval.schemas import Strict


class HarnessConfig(Strict):
    schema_version: Literal[1] = 1
    harness_id: str
    adapter: str  # "module.path:ClassName"
    budget: AgentBudget = AgentBudget()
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
    return adapter_cls()  # type: ignore[no-any-return]
