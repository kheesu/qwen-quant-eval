"""The intervention arm's one difference from its control.

A prompt variant changes what the agent is shown after every command and
nothing else. Two things have to hold for the arm to be analysable against the
board's IQ2_M cell: a run WITHOUT a variant must be byte-identical to what the
board ran, and a run WITH one must be impossible to mistake for a board cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from qeval.agents.base import AgentTask
from qeval.agents.budgets import AgentBudget
from qeval.agents.config import PromptVariant, build_harness_adapter, load_harness_config
from qeval.agents.mini_swe import MiniSWEAgentHarness
from qeval.errors import ConfigError
from qeval.external.base import ExternalToolUnavailable

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESSES = REPO_ROOT / "configs/harnesses"
BOARD_HARNESS = HARNESSES / "mini_swe_agent_swebench.yaml"
ARM_HARNESS = HARNESSES / "mini_swe_agent_swebench_nudge.yaml"

BUDGET = AgentBudget(kind="normalized", wall_time_seconds=60, max_model_calls=5, max_tool_calls=5)
VARIANT = PromptVariant(id="test-nudge", observation_suffix="EDIT NOW.")

# The tail of mini's real swebench observation_template: a tag with whitespace
# control, which is exactly what makes naive concatenation wrong.
BASE_TEMPLATE = (
    "<returncode>{{output.returncode}}</returncode>\n"
    "{% if output.output -%}\n<output>\n{{ output.output -}}\n</output>\n{%- endif -%}"
)


def _task() -> AgentTask:
    return AgentTask(id="t", prompt="fix it", metadata={"image": "img:1"})


def _vendor(tmp_path: Path, template: str = BASE_TEMPLATE) -> Path:
    vendor = tmp_path / "vendor"
    config = vendor / "src/minisweagent/config/benchmarks"
    config.mkdir(parents=True, exist_ok=True)
    (config / "swebench.yaml").write_text(
        yaml.safe_dump({"model": {"observation_template": template}})
    )
    return vendor


def test_without_a_variant_the_overrides_are_unchanged(tmp_path: Path) -> None:
    """The control must stay runnable from the same tree, byte for byte."""
    plain = MiniSWEAgentHarness(vendor_dir=_vendor(tmp_path))
    overrides = plain.build_overrides(BUDGET, None, _task())
    assert "observation_template" not in overrides.get("model", {})


def test_a_variant_changes_only_the_observation_template(tmp_path: Path) -> None:
    vendor = _vendor(tmp_path)
    plain = MiniSWEAgentHarness(vendor_dir=vendor).build_overrides(BUDGET, None, _task())
    armed = MiniSWEAgentHarness(vendor_dir=vendor, prompt_variant=VARIANT).build_overrides(
        BUDGET, None, _task()
    )
    assert {k: v for k, v in armed.items() if k != "model"} == {
        k: v for k, v in plain.items() if k != "model"
    }
    assert set(armed["model"]) - set(plain.get("model", {})) == {"observation_template"}


def test_the_suffix_survives_jinja_whitespace_control(tmp_path: Path) -> None:
    """mini's template ends in ``{%- endif -%}``, whose trailing dash strips the
    whitespace after it in the SOURCE. A literal blank line between the base
    and the suffix is therefore eaten, pasting the nudge onto the last
    character of the command output; the separator has to be an expression."""
    jinja2 = pytest.importorskip("jinja2")
    harness = MiniSWEAgentHarness(vendor_dir=_vendor(tmp_path), prompt_variant=VARIANT)
    template = harness.build_overrides(BUDGET, None, _task())["model"]["observation_template"]

    class Out:
        exception_info = ""
        returncode = 0
        output = "hello"

    rendered = (
        jinja2.Environment(undefined=jinja2.StrictUndefined)
        .from_string(template)
        .render(output=Out())
    )
    assert rendered.endswith("\n\nEDIT NOW.")
    assert "</output>EDIT NOW." not in rendered


def test_the_base_template_is_read_from_the_pinned_checkout_not_copied(tmp_path: Path) -> None:
    """If the vendored template changes, the arm's prompt changes with it and
    the change is visible in the archived overrides -- a copy in our config
    could silently diverge from what mini actually renders."""
    vendor = _vendor(tmp_path, template="SOMETHING ELSE{% if true -%}\n{%- endif -%}")
    harness = MiniSWEAgentHarness(vendor_dir=vendor, prompt_variant=VARIANT)
    template = harness.build_overrides(BUDGET, None, _task())["model"]["observation_template"]
    assert template.startswith("SOMETHING ELSE")


def test_an_unprepared_checkout_fails_closed_rather_than_dropping_the_nudge(
    tmp_path: Path,
) -> None:
    harness = MiniSWEAgentHarness(vendor_dir=tmp_path / "missing", prompt_variant=VARIANT)
    with pytest.raises(ExternalToolUnavailable):
        harness.build_overrides(BUDGET, None, _task())


# --------------------------------------------------------------------------- #
# the condition identity
# --------------------------------------------------------------------------- #
def test_the_board_harness_declares_no_variant() -> None:
    assert load_harness_config(BOARD_HARNESS).prompt_variant is None


def test_the_arm_matches_the_board_in_every_budget() -> None:
    """The arm's whole claim is 'same budgets, one extra sentence'."""
    board = load_harness_config(BOARD_HARNESS)
    arm = load_harness_config(ARM_HARNESS)
    assert arm.budget == board.budget
    assert arm.harness_id == board.harness_id
    assert arm.adapter == board.adapter
    assert arm.prompt_variant is not None


def test_the_arm_runs_the_text_experiment_1_tested() -> None:
    """One text, two experiments: the single-step probe and the agent loop."""
    nudge = REPO_ROOT / "reports/exp1_state_swap/nudge_commit.txt"
    if not nudge.exists():  # reports/ is gitignored
        pytest.skip("probe nudge text not present in this checkout")
    arm = load_harness_config(ARM_HARNESS)
    assert arm.prompt_variant is not None
    assert arm.prompt_variant.observation_suffix.strip() == nudge.read_text().strip()


def test_the_arm_profile_cannot_be_selected_as_a_board_cell() -> None:
    from qeval.analysis.final_board import BOARD_PROFILE

    arm = load_harness_config(ARM_HARNESS)
    assert arm.prompt_variant is not None
    budget = arm.budget
    base = (
        f"calls{budget.max_model_calls}"
        f"-wall{budget.wall_time_seconds:g}s"
        f"-tools{budget.max_tool_calls}"
    )
    assert base == BOARD_PROFILE  # the budgets alone would pool it with the board
    assert f"{base}-prompt{arm.prompt_variant.id}" != BOARD_PROFILE


def test_an_adapter_that_cannot_apply_a_variant_is_refused() -> None:
    """Silently ignoring the variant would run the control under the arm's name."""
    config = load_harness_config(ARM_HARNESS).model_copy(
        update={"adapter": "qeval.agents.config:_AdapterWithoutVariantSupport"}
    )
    import qeval.agents.config as config_mod

    class _AdapterWithoutVariantSupport:
        def __init__(self) -> None: ...

    config_mod._AdapterWithoutVariantSupport = _AdapterWithoutVariantSupport  # type: ignore[attr-defined]
    try:
        with pytest.raises(ConfigError, match="does not support prompt_variant"):
            build_harness_adapter(config)
    finally:
        del config_mod._AdapterWithoutVariantSupport  # type: ignore[attr-defined]


def test_variant_ids_are_slugs() -> None:
    """The id goes into harness_profile, which is read by humans and matched by
    the board selector; a space or a slash there would be a mess."""
    for bad in ("Commit Nudge", "commit/nudge", "-leading", ""):
        with pytest.raises(ValidationError):
            PromptVariant(id=bad, observation_suffix="x")


def test_variant_is_rejected_on_an_unknown_key() -> None:
    bad: dict[str, Any] = {"id": "x", "observation_suffix": "y", "suffix": "typo"}
    with pytest.raises(ValidationError):
        PromptVariant.model_validate(bad)


# --------------------------------------------------------------------------- #
# host container limits
# --------------------------------------------------------------------------- #
def test_container_limits_are_appended_not_substituted(tmp_path: Path) -> None:
    """mini's DockerEnvironment.run_args defaults to ["--rm"]; dropping it
    would leave a container per task behind on the host."""
    harness = MiniSWEAgentHarness(vendor_dir=_vendor(tmp_path))
    overrides = harness.build_overrides(
        BUDGET, None, _task(), container_limits=["--memory=32g", "--pids-limit=4096"]
    )
    assert overrides["environment"]["run_args"] == ["--rm", "--memory=32g", "--pids-limit=4096"]


def test_no_limits_means_no_run_args_at_all(tmp_path: Path) -> None:
    """The board ran without them, so their absence must be byte-identical."""
    harness = MiniSWEAgentHarness(vendor_dir=_vendor(tmp_path))
    assert "run_args" not in harness.build_overrides(BUDGET, None, _task())["environment"]


def test_limits_are_read_from_the_environment_not_the_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The right caps belong to the host, not the experiment, so they must not
    live in a harness config -- every one of those has to stay identical to
    what the board ran."""
    from qeval.agents.mini_swe import CONTAINER_LIMITS_ENV, _container_limits_from_env

    monkeypatch.setenv(CONTAINER_LIMITS_ENV, "--memory=32g  --cpu-shares=50")
    assert _container_limits_from_env() == ("--memory=32g", "--cpu-shares=50")
    monkeypatch.setenv(CONTAINER_LIMITS_ENV, "   ")
    assert _container_limits_from_env() == ()
    monkeypatch.delenv(CONTAINER_LIMITS_ENV)
    assert _container_limits_from_env() == ()
    assert load_harness_config(ARM_HARNESS).model_dump().get("container_limits") is None


def test_a_fixture_task_gets_no_container_section(tmp_path: Path) -> None:
    """Limits are docker-only; a local fixture task has no container to cap."""
    harness = MiniSWEAgentHarness(vendor_dir=_vendor(tmp_path))
    overrides = harness.build_overrides(
        BUDGET, None, AgentTask(id="t", prompt="p"), container_limits=["--memory=32g"]
    )
    assert "environment" not in overrides
