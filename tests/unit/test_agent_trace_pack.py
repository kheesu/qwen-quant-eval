"""Tests for the agent trajectory-pair pack and its judge machinery."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from qeval.analysis.agent_trace_pairs import (
    build_agent_pairs,
    pack_key,
    render_transcript,
)
from qeval.judges.agent_trace_pack import (
    AgentPairVerdict,
    binomial_two_sided,
    csv_columns,
    judge_pairs,
    reconcile,
)


def _native(commands: list[tuple[str, int]]) -> dict:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "issue"},
    ]
    for command, returncode in commands:
        messages.append(
            {
                "role": "assistant",
                "content": f"THOUGHT about {command}",
                "extra": {"actions": [{"command": command}]},
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": "obs",
                "extra": {"returncode": returncode, "raw_output": "x" * 1000},
            }
        )
    return {"messages": messages}


def _make_agent_run(
    root: Path,
    name: str,
    *,
    quantization: str,
    outcomes: dict[str, bool],
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    tasks_path = root / "tasks_fixture.jsonl"
    if not tasks_path.exists():
        tasks_path.write_text(
            "".join(
                json.dumps({"id": tid, "prompt": f"issue text for {tid}"}) + "\n"
                for tid in sorted(outcomes)
            )
        )
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"quantization": quantization, "revision": "rev"},
                "engine": {"manifest_id": "llama-cpp-cuda"},
                "generation": {
                    "reasoning_budget_tokens": None,
                    "context_length": 131072,
                    "seed": 42,
                },
                "benchmark": {"id": "swe_bench_lite_ladder60", "dataset_path": str(tasks_path)},
                "harness": "mini-swe-agent",
                "harness_profile": "calls75-wall3600s-tools300",
            }
        )
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "status": "COMPLETED",
                "started_at": "2026-08-18T00:00:00.000Z",
                "completed_at": "2026-08-18T04:00:00.000Z",
            }
        )
    )
    metric_rows = []
    result_rows = []
    for task_id, passed in outcomes.items():
        metric_rows.append(
            json.dumps(
                {
                    "run_id": name,
                    "request_id": task_id,
                    "example_id": task_id,
                    "metric": "task_passed",
                    "value": 1.0 if passed else 0.0,
                }
            )
        )
        result_rows.append(
            json.dumps(
                {
                    "task_id": task_id,
                    "model_calls": 5,
                    "generated_tokens": 100,
                    "termination_reason": "success",
                }
            )
        )
        (run_dir / f"trajectory_{task_id}.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "native_trajectory": _native([("ls", 0), ("pytest -q", 1)]),
                }
            )
        )
        artifacts = run_dir / f"harness_artifacts_{task_id}"
        artifacts.mkdir()
        (artifacts / "model_patch.diff").write_text(f"diff for {task_id}\n")
    (run_dir / "metrics.jsonl").write_text("\n".join(metric_rows))
    (run_dir / "agent_results.jsonl").write_text("\n".join(result_rows))
    return run_dir


OUTCOMES = {"task-1": True, "task-2": True, "task-3": False, "task-4": True}


def _pack(tmp_path: Path):  # noqa: ANN202
    _make_agent_run(tmp_path, "ref", quantization="BF16", outcomes=OUTCOMES)
    _make_agent_run(
        tmp_path,
        "cmp",
        quantization="IQ2_M",
        outcomes={**OUTCOMES, "task-2": False},  # one discordant (ref-only)
    )
    return build_agent_pairs(
        sorted(p for p in tmp_path.iterdir() if p.is_dir()),
        reference_rung="BF16",
        comparison_rung="IQ2_M",
        both_pass_count=None,
        both_fail_count=6,
        include_discordant=True,
    )


def test_transcript_renders_steps_commands_and_clipped_observations() -> None:
    text = render_transcript(_native([("grep -r foo .", 0), ("pytest -q", 2)]))
    assert "### Step 1" in text and "### Step 2" in text
    assert "$ grep -r foo ." in text
    assert "-> rc=2:" in text
    # observations are inline-clipped with an elision marker, never dumped whole
    assert "[…]" in text and "x" * 900 not in text


def test_pack_takes_all_both_pass_and_discordant_pairs(tmp_path: Path) -> None:
    pairs, counts = _pack(tmp_path)
    categories = sorted(p.category for p in pairs)
    assert categories == ["both_fail", "both_pass", "both_pass", "only_reference"]
    assert counts["both_pass"] == 2
    assert counts["only_reference"] == 1
    assert counts["missing_traces"] == 0
    by_category = {p.category: p for p in pairs}
    assert by_category["both_pass"].prompt.startswith("issue text for")
    assert by_category["only_reference"].reference.passed is True
    assert by_category["only_reference"].comparison.passed is False


def test_pack_key_carries_telemetry_but_pairs_hide_it(tmp_path: Path) -> None:
    pairs, _ = _pack(tmp_path)
    key = pack_key(pairs)
    entry = key[pairs[0].pack_id]
    assert {"rung", "passed", "model_calls", "commands", "failed_commands"} <= set(entry["A"])
    # The blinded surfaces never name the rung.
    assert "IQ2_M" not in pairs[0].reference.transcript + pairs[0].comparison.transcript


def test_reconcile_maps_forced_guess_across_swapped_orders() -> None:
    def verdict(guess: str) -> AgentPairVerdict:
        return AgentPairVerdict(
            more_efficient="tie",
            stronger_engineering="tie",
            lower_precision_guess=guess,  # type: ignore[arg-type]
            guess_basis="process",
        )

    # reference shown as A in normal order; consistent guess of the comparison
    # side means A-order says B and swapped order says A.
    outcome = reconcile(
        verdict("B"), verdict("A"), reference_is_a=True, field="lower_precision_guess"
    )
    assert outcome == "comparison"
    assert (
        reconcile(verdict("B"), verdict("B"), reference_is_a=True, field="lower_precision_guess")
        == "inconsistent"
    )
    assert (
        reconcile(verdict("B"), None, reference_is_a=True, field="lower_precision_guess")
        == "unjudged"
    )


def test_judge_pairs_assembles_rows_and_accounting(tmp_path: Path) -> None:
    pairs, _ = _pack(tmp_path)
    codes = json.dumps(
        {
            "plan_stated": "y",
            "localization_efficient": "y",
            "approach_correct": "y",
            "edit_minimal": "y",
            "verification_run": "y",
            "dithering": "n",
            "redundant_reads": "n",
            "recovery_loops": "n",
            "gave_up": "n",
        }
    )

    def complete(call_id: str, prompt: str) -> str:
        if call_id.startswith("trace:"):
            return codes
        # Always guess "B": consistent only when the same side is B both times
        # — which never happens, so every pair reconciles inconsistent.
        return json.dumps(
            {
                "more_efficient": "tie",
                "stronger_engineering": "A",
                "lower_precision_guess": "B",
                "guess_basis": "process",
            }
        )

    rows, judged = judge_pairs(
        pairs, complete, trace_chars=4000, pair_chars=4000, annotator="test", date="2026-08-19"
    )
    assert len(rows) == len(pairs) == len(judged)
    assert set(rows[0]) == set(csv_columns())
    assert all(j.lower_precision_guess == "inconsistent" for j in judged)
    # stronger_engineering "A" both orders is also inconsistent (flips side).
    assert all(j.stronger_engineering == "inconsistent" for j in judged)
    assert all(j.more_efficient == "tie" for j in judged)


def test_binomial_two_sided_extremes() -> None:
    assert binomial_two_sided(10, 10) < 0.01
    assert binomial_two_sided(5, 10) == 1.0
    assert binomial_two_sided(0, 0) == 1.0
