"""Unit tests for the reference tool loop controller, using a scripted fake
engine (a test double, not qeval.engines.mock.MockEngineAdapter, since the
controller needs a different response per turn for the same example_id)."""

from __future__ import annotations

import orjson
import pytest

from qeval.agents.base import AgentTask
from qeval.agents.budgets import AgentBudget
from qeval.agents.reference_loop import ReferenceToolLoopHarness
from qeval.agents.sandbox import FilesystemSandbox
from qeval.engines.base import EngineInspection, HealthStatus
from qeval.engines.capabilities import EngineCapabilities
from qeval.run import utc_now_iso
from qeval.schemas import EngineSection, GenerationResponse


class ScriptedEngine:
    """Returns the next entry of a fixed script on every generate() call,
    regardless of example_id — enough to drive the controller deterministically."""

    def __init__(self, script: list[str]) -> None:
        self.script = list(script)
        self.calls = 0

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(chat_completion=True)

    def inspect(self) -> EngineInspection:
        return EngineInspection(engine_kind="scripted", version="1", endpoint="scripted://local")

    def healthcheck(self) -> HealthStatus:
        return HealthStatus(healthy=True, checked_at=utc_now_iso())

    def generate(self, requests: list) -> list[GenerationResponse]:  # noqa: ANN001
        text = self.script[self.calls] if self.calls < len(self.script) else self.script[-1]
        self.calls += 1
        return [
            GenerationResponse(
                request_id=requests[0].request_id,
                text=text,
                started_at=utc_now_iso(),
                completed_at=utc_now_iso(),
                latency_seconds=0.0,
                completion_tokens=len(text.split()),
            )
        ]

    def start(self) -> None:
        return

    def stop(self) -> None:
        return


@pytest.fixture(autouse=True)
def _patch_engine_factory(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Point the harness's `build_engine_adapter` import at a factory that
    returns a caller-supplied ScriptedEngine instead of a real adapter."""
    holder: dict[str, ScriptedEngine] = {}

    def _fake_build(engine_section):  # noqa: ANN001, ANN202
        return holder["engine"]

    import qeval.engines as engines_module

    monkeypatch.setattr(engines_module, "build_engine_adapter", _fake_build)
    yield holder


def _run(script: list[str], task: AgentTask, holder: dict, budget: AgentBudget | None = None):  # noqa: ANN001, ANN202
    holder["engine"] = ScriptedEngine(script)
    harness = ReferenceToolLoopHarness()
    sandbox = FilesystemSandbox()
    try:
        return harness.run(
            task,
            EngineSection(manifest_id="x", engine_kind="mock", endpoint="mock://x"),
            budget or AgentBudget(),
            sandbox,
        )
    finally:
        sandbox.cleanup()


def test_immediate_final_answer_terminates_successfully(_patch_engine_factory: dict) -> None:  # noqa: ANN001
    task = AgentTask(id="t1", prompt="say done", expected={"expected_answer": "done"})
    result, trajectory = _run(['{"final_answer": "done"}'], task, _patch_engine_factory)
    assert trajectory.termination_reason == "success"
    assert result.passed is True
    assert result.model_calls == 1
    assert result.tool_calls == 0


def test_calculator_tool_call_then_final_answer(_patch_engine_factory: dict) -> None:  # noqa: ANN001
    task = AgentTask(id="t2", prompt="compute", expected={"expected_answer": "84.0"})
    script = [
        orjson.dumps({"tool": "calculator", "arguments": {"expression": "12*7"}}).decode(),
        '{"final_answer": "84.0"}',
    ]
    result, trajectory = _run(script, task, _patch_engine_factory)
    assert result.tool_calls == 1
    assert result.passed is True
    tool_step = next(s for s in trajectory.steps if s.role == "tool")
    assert tool_step.tool_result == "84.0"


def test_memory_set_and_get_round_trip(_patch_engine_factory: dict) -> None:  # noqa: ANN001
    task = AgentTask(id="t3", prompt="remember", expected={"expected_memory": {"color": "blue"}})
    script = [
        orjson.dumps(
            {"tool": "memory_set", "arguments": {"key": "color", "value": "blue"}}
        ).decode(),
        orjson.dumps({"tool": "memory_get", "arguments": {"key": "color"}}).decode(),
        '{"final_answer": "blue"}',
    ]
    result, _ = _run(script, task, _patch_engine_factory)
    assert result.passed is True
    assert result.tool_calls == 2


def test_unknown_tool_produces_error_result_but_does_not_crash(_patch_engine_factory: dict) -> None:  # noqa: ANN001
    task = AgentTask(id="t4", prompt="x", expected={"expected_answer": "n/a"})
    script = [
        orjson.dumps({"tool": "not_a_real_tool", "arguments": {}}).decode(),
        '{"final_answer": "n/a"}',
    ]
    result, trajectory = _run(script, task, _patch_engine_factory)
    tool_step = next(s for s in trajectory.steps if s.role == "tool")
    assert tool_step.valid_call is False
    assert result.model_calls == 2


def test_repeated_invalid_calls_terminate_the_loop(_patch_engine_factory: dict) -> None:  # noqa: ANN001
    task = AgentTask(id="t5", prompt="x")
    result, trajectory = _run(["not json at all"], task, _patch_engine_factory)
    assert trajectory.termination_reason == "repeated_invalid_calls"
    assert result.passed is False


def test_budget_exhaustion_terminates_the_loop(_patch_engine_factory: dict) -> None:  # noqa: ANN001
    task = AgentTask(id="t6", prompt="x")
    budget = AgentBudget(max_model_calls=1)
    script = [
        orjson.dumps({"tool": "memory_get", "arguments": {"key": "nope"}}).decode(),
        orjson.dumps({"tool": "memory_get", "arguments": {"key": "nope"}}).decode(),
    ]
    result, trajectory = _run(script, task, _patch_engine_factory, budget=budget)
    assert trajectory.termination_reason == "budget_exhausted"
    assert result.model_calls == 1  # the one allowed call still completes and is recorded


def test_irrelevant_tool_avoidance_task_can_be_answered_directly(
    _patch_engine_factory: dict,
) -> None:  # noqa: ANN001
    task = AgentTask(id="t7", prompt="capital of france?", expected={"expected_answer": "Paris"})
    result, _ = _run(['{"final_answer": "Paris"}'], task, _patch_engine_factory)
    assert result.passed is True
    assert result.tool_calls == 0
