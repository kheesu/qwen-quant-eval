"""Reference tool loop (evaluation suite spec sections 10.2, 20.1).

A minimal, deterministic, fully repository-owned multi-turn tool-use
controller. Deliberately implemented first, ahead of any third-party
harness: it isolates model tool behavior from a large agent framework, works
against any :class:`~qeval.engines.base.EngineAdapter` (mock, llama.cpp,
vLLM) unchanged, and is small enough to audit in one sitting.

Protocol: the model must respond with exactly one JSON object per turn,
either ``{"tool": "<name>", "arguments": {...}}`` or
``{"final_answer": "<text>"}``. This works identically across engines because
it only depends on plain text generation — no engine-specific tool-call API.
"""

from __future__ import annotations

import ast
import operator
import time
from typing import Any

import orjson

from qeval.agents.base import AgentRunResult, HarnessInspection, ValidationResult
from qeval.agents.budgets import AgentBudget, BudgetExceeded, BudgetMonitor
from qeval.agents.sandbox import FilesystemSandbox, Sandbox, mock_api_lookup, search_corpus
from qeval.agents.trajectory import AgentTrajectory, TerminationReason, TrajectoryStep
from qeval.run import utc_now_iso
from qeval.schemas import ChatMessage, EngineSection, GenerationRequest, GenerationSection

MAX_TURNS = 50
MAX_CONSECUTIVE_INVALID = 3

_ARITHMETIC_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

TOOL_DEFINITIONS = {
    "calculator": "Evaluate an arithmetic expression. arguments: {expression: str}",
    "memory_set": "Store a value under a key. arguments: {key: str, value: str}",
    "memory_get": "Retrieve a value by key. arguments: {key: str}",
    "file_read": "Read a file from the sandbox. arguments: {path: str}",
    "file_write": "Write a file in the sandbox. arguments: {path: str, content: str}",
    "search": "Search the fixed local corpus. arguments: {query: str}",
    "api_lookup": "Look up a mock API value. arguments: {endpoint: str, key: str}",
}


def _safe_eval_arithmetic(expression: str) -> float:
    node = ast.parse(expression, mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _ARITHMETIC_OPS:
            return float(_ARITHMETIC_OPS[type(n.op)](_eval(n.left), _eval(n.right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ARITHMETIC_OPS:
            return float(_ARITHMETIC_OPS[type(n.op)](_eval(n.operand)))
        raise ValueError(f"unsupported expression node: {ast.dump(n)}")

    return _eval(node)


def _system_prompt() -> str:
    tool_lines = "\n".join(f"- {name}: {desc}" for name, desc in TOOL_DEFINITIONS.items())
    return (
        "You are controlled by a deterministic evaluation harness. Available tools:\n"
        f"{tool_lines}\n\n"
        "Respond with exactly one JSON object per turn and nothing else — no prose, no markdown "
        'fences. Either {"tool": "<name>", "arguments": {...}} to call a tool, or '
        '{"final_answer": "<text>"} to finish the task.'
    )


class ReferenceToolLoopHarness:
    harness_id = "reference-tool-loop"

    def inspect(self) -> HarnessInspection:
        return HarnessInspection(
            harness_id=self.harness_id,
            version_or_commit="in-tree",
            launch_command=None,
        )

    def validate(self, task: Any) -> ValidationResult:
        if not task.prompt:
            return ValidationResult(ok=False, detail="task has no prompt")
        return ValidationResult(ok=True)

    def _execute_tool(
        self, name: str, arguments: dict[str, Any], memory: dict[str, str], sandbox: Sandbox
    ) -> str:
        try:
            if name == "calculator":
                return str(_safe_eval_arithmetic(str(arguments["expression"])))
            if name == "memory_set":
                memory[str(arguments["key"])] = str(arguments["value"])
                return "ok"
            if name == "memory_get":
                return memory.get(str(arguments["key"]), "not found")
            if name == "file_read":
                return sandbox.read_file(str(arguments["path"]))
            if name == "file_write":
                sandbox.write_file(str(arguments["path"]), str(arguments["content"]))
                return "ok"
            if name == "search":
                results = search_corpus(str(arguments["query"]))
                return ", ".join(results) if results else "no results"
            if name == "api_lookup":
                result = mock_api_lookup(str(arguments["endpoint"]), str(arguments["key"]))
                return result if result is not None else "not found"
            return f"error: unknown tool '{name}'"
        except (KeyError, ValueError, FileNotFoundError) as exc:
            return f"error: {exc}"

    def run(
        self,
        task: Any,
        model_endpoint: EngineSection,
        budget: AgentBudget,
        sandbox: Sandbox | None = None,
        generation: GenerationSection | None = None,
    ) -> tuple[AgentRunResult, AgentTrajectory]:
        from qeval.engines import build_engine_adapter

        sandbox = sandbox or FilesystemSandbox()
        # Only the reasoning budget is taken from the experiment. The rest of
        # this loop's generation settings are fixed by the protocol (one small
        # JSON object per turn) and are not a quantization variable.
        reasoning_budget = generation.reasoning_budget_tokens if generation is not None else None
        engine = build_engine_adapter(model_endpoint)
        monitor = BudgetMonitor(budget)
        memory: dict[str, str] = {}
        steps: list[TrajectoryStep] = []
        messages = [
            ChatMessage(role="system", content=_system_prompt()),
            ChatMessage(role="user", content=task.prompt),
        ]
        termination_reason: TerminationReason = "max_turns_exhausted"
        consecutive_invalid = 0
        final_answer: str | None = None
        start = time.monotonic()

        for turn in range(MAX_TURNS):
            try:
                monitor.ensure_can_start_model_call()
            except BudgetExceeded as exc:
                termination_reason = "budget_exhausted"
                steps.append(
                    TrajectoryStep(
                        turn=turn, timestamp=utc_now_iso(), role="system", content=str(exc)
                    )
                )
                break

            turn_generation = GenerationSection(
                seed=0,
                max_output_tokens=256,
                context_length=8192,
                reasoning_budget_tokens=reasoning_budget,
            )
            request = GenerationRequest(
                run_id="agent",
                request_id=f"{task.id}-turn-{turn}",
                example_id=task.id,
                repetition_index=0,
                seed=0,
                messages=messages,
                generation=turn_generation,
                submitted_at=utc_now_iso(),
                content_hash="",
            )
            response = engine.generate([request])[0]
            if response.error is not None:
                # A transport/engine failure is NOT a model behaviour, and must
                # never be folded into the invalid-call counter. Doing so reports
                # an unreachable endpoint as "the model cannot use tools": the
                # run completes, every task fails, and nothing anywhere says the
                # engine was down. Across a quantization ladder that reads as a
                # catastrophic agentic failure at every rung.
                steps.append(
                    TrajectoryStep(
                        turn=turn,
                        timestamp=utc_now_iso(),
                        role="system",
                        content=f"engine error: {response.error.type}: {response.error.message}",
                        valid_call=None,
                    )
                )
                termination_reason = "engine_error"
                break
            monitor.record_model_call(response.completion_tokens or len(response.text.split()))
            steps.append(
                TrajectoryStep(
                    turn=turn, timestamp=utc_now_iso(), role="model", content=response.text
                )
            )
            messages.append(ChatMessage(role="assistant", content=response.text))

            try:
                parsed = orjson.loads(response.text)
            except orjson.JSONDecodeError:
                parsed = None

            if not isinstance(parsed, dict):
                consecutive_invalid += 1
                steps[-1] = steps[-1].model_copy(update={"valid_call": False})
                if consecutive_invalid >= MAX_CONSECUTIVE_INVALID:
                    termination_reason = "repeated_invalid_calls"
                    break
                messages.append(
                    ChatMessage(
                        role="user", content="Invalid response: reply with a single JSON object."
                    )
                )
                continue
            consecutive_invalid = 0

            if "final_answer" in parsed:
                final_answer = str(parsed["final_answer"])
                termination_reason = "success"
                break

            if "tool" in parsed:
                try:
                    monitor.ensure_can_start_tool_call()
                except BudgetExceeded as exc:
                    termination_reason = "budget_exhausted"
                    steps.append(
                        TrajectoryStep(
                            turn=turn, timestamp=utc_now_iso(), role="system", content=str(exc)
                        )
                    )
                    break
                tool_name = str(parsed["tool"])
                arguments = parsed.get("arguments", {})
                tool_result = self._execute_tool(tool_name, arguments, memory, sandbox)
                monitor.record_tool_call()
                steps.append(
                    TrajectoryStep(
                        turn=turn,
                        timestamp=utc_now_iso(),
                        role="tool",
                        content=tool_result,
                        tool_name=tool_name,
                        tool_arguments=arguments if isinstance(arguments, dict) else {},
                        tool_result=tool_result,
                        valid_call=not tool_result.startswith("error:"),
                    )
                )
                messages.append(
                    ChatMessage(role="user", content=f"[tool_result:{tool_name}] {tool_result}")
                )
                continue

            # A well-formed JSON object that is neither a tool call nor a final
            # answer — treat it as an invalid call rather than guessing intent.
            consecutive_invalid += 1
            if consecutive_invalid >= MAX_CONSECUTIVE_INVALID:
                termination_reason = "repeated_invalid_calls"
                break
            messages.append(
                ChatMessage(
                    role="user", content='Respond with {"tool": ...} or {"final_answer": ...}.'
                )
            )

        trajectory = AgentTrajectory(
            task_id=task.id,
            harness_id=self.harness_id,
            steps=steps,
            termination_reason=termination_reason,
        )
        validation = self._validate_outcome(task, final_answer, memory, sandbox)
        result = AgentRunResult(
            task_id=task.id,
            harness_id=self.harness_id,
            validator_score=1.0 if validation else 0.0,
            passed=validation,
            model_calls=monitor.model_calls,
            tool_calls=monitor.tool_calls,
            generated_tokens=monitor.generated_tokens,
            wall_time_seconds=time.monotonic() - start,
            termination_reason=termination_reason,
            trajectory_path="",
        )
        return result, trajectory

    def _validate_outcome(
        self, task: Any, final_answer: str | None, memory: dict[str, str], sandbox: Sandbox
    ) -> bool:
        expected = task.expected or {}
        if "expected_answer" in expected:
            if final_answer is None:
                return False
            return final_answer.strip().lower() == str(expected["expected_answer"]).strip().lower()
        if "expected_memory" in expected:
            return all(memory.get(k) == v for k, v in expected["expected_memory"].items())
        if "expected_file" in expected:
            spec = expected["expected_file"]
            try:
                return sandbox.read_file(spec["path"]).strip() == str(spec["content"]).strip()
            except FileNotFoundError:
                return False
        return final_answer is not None
