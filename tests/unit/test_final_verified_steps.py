# ruff: noqa: E501
"""Tests for the final-board step analysis: board spec, step parser, failure
funnel + runaway matcher, constraint checks, per-seed statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qeval.analysis.constraint_checks import CheckContext, run_checks
from qeval.analysis.failure_stage import (
    RUNAWAY_MIN_TOKENS,
    FailureStage,
    classify_failure_stage,
    expected_calls,
    match_runaways,
    parse_engine_requests,
)
from qeval.analysis.final_board import (
    BOARD_PROFILE,
    RAISED_WALL_PROFILE,
    BoardError,
    board_cell,
    board_cells,
    is_wall_cut,
    relax_wall,
    wallcut_subset_stem,
)
from qeval.analysis.step_pipeline import validation_log_dir
from qeval.analysis.step_stats import (
    WALL_CUT_STAGES,
    fisher_exact_2x2,
    paired_feature_deltas,
    per_seed_outcome_mcnemar,
    relax_board,
    rows_of_profile,
    stage_distribution,
)
from qeval.analysis.trajectory_features import Instance, extract_features, patch_files
from qeval.analysis.trajectory_steps import (
    ActionClass,
    classify_action,
    edit_targets,
    heredoc_tail,
    is_scratch_path,
    parse_steps,
)
from qeval.analysis.trajectory_steps import (
    test_outcome as outcome_of,
)

# --------------------------------------------------------------------------- #
# Action classifier: table-driven over real command shapes from the census
# --------------------------------------------------------------------------- #

CLASSIFIER_CASES = [
    ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt", ActionClass.SUBMIT),
    ("cd /testbed && sed -i 's/a/b/' django/db/models/query.py", ActionClass.EDIT),
    (
        "sed -i '101a\\    x = 1' /testbed/django/core/management/commands/runserver.py",
        ActionClass.EDIT,
    ),
    ("cat > /testbed/django/forms/fields.py << 'EOF'\nimport x\nEOF", ActionClass.EDIT),
    (
        "cat >> /testbed/tests/prefetch_related/test_uuid.py << 'EOF'\nclass T: pass\nEOF",
        ActionClass.EDIT,
    ),
    (
        "cd /testbed && python << 'EOF'\nwith open('sympy/core/mod.py', 'w') as f:\n    f.write('x')\nEOF",
        ActionClass.EDIT,
    ),
    ("cd /testbed && git apply /tmp/fix.patch", ActionClass.EDIT),
    (
        "cd /testbed && cp django/core/handlers/base.py.bak django/core/handlers/base.py",
        ActionClass.EDIT,
    ),
    # a fix-script written but not yet run is scaffolding, not an edit
    (
        "cd /testbed && cat > /tmp/fix.py << 'EOF'\nwith open('sympy/core/mod.py', 'w') as f:\n    f.write('x')\nEOF",
        ActionClass.SCAFFOLD,
    ),
    # written AND run in the same command: the edit happens in this step
    (
        "cd /testbed && cat > /tmp/fix.py << 'EOF'\nwith open('sympy/core/mod.py', 'w') as f:\n    f.write('x')\nEOF\npython /tmp/fix.py",
        ActionClass.EDIT,
    ),
    ("cat > /testbed/reproduce_issue.py << 'EOF'\nprint(1)\nEOF", ActionClass.SCAFFOLD),
    ("cd /testbed && cat > test_edge.py << 'EOF'\nprint(1)\nEOF", ActionClass.SCAFFOLD),
    ("cd /testbed/test_project && cat > conf.py << 'EOF'\nx=1\nEOF", ActionClass.SCAFFOLD),
    ("cd /testbed && cp django/urls/base.py django/urls/base.py.backup", ActionClass.SCAFFOLD),
    ("rm /testbed/test_repro.py /testbed/test_edge_cases.py", ActionClass.SCAFFOLD),
    ("cd /testbed && echo 'x' > test_terr.qdp && python -c 'print(1)'", ActionClass.SCAFFOLD),
    (
        "cd /testbed && python -m pytest tests/auth_tests/test_checks.py -v 2>&1 | head",
        ActionClass.TEST,
    ),
    (
        "cd /testbed && python tests/runtests.py validators forms_tests 2>&1 | tail",
        ActionClass.TEST,
    ),
    ("cd /testbed/tests && python runtests.py query.test_query -v 2", ActionClass.TEST),
    (
        "cd /testbed && python -m django test tests.admin_utils --settings=tests.settings",
        ActionClass.TEST,
    ),
    ("cd /testbed && git stash && python -m pytest tests/test_intl.py -x", ActionClass.TEST),
    ('cd /testbed/tests && grep -n "DATABASE" runtests.py | head -10', ActionClass.SEARCH),
    ("cd /testbed && ls runtests.py", ActionClass.NAVIGATE),
    ("cd /testbed && git checkout sympy/core/mod.py", ActionClass.REVERT),
    ("cd /testbed && git checkout -- sympy/core/mod.py", ActionClass.REVERT),
    ("cd /testbed && git checkout -b feature", ActionClass.NAVIGATE),
    ("cd /testbed && git stash pop", ActionClass.NAVIGATE),
    ('cd /testbed && python -c "from sympy import *\nprint(1)"', ActionClass.RUN),
    ("python /testbed/test_issue.py", ActionClass.RUN),
    ('grep -n "resolve_xref" /testbed/sphinx/domains/python.py | head -20', ActionClass.SEARCH),
    ('find /testbed -type f -name "*.py" | xargs grep -l "bulk_update" | head', ActionClass.SEARCH),
    ("git -C /testbed log --oneline -20", ActionClass.SEARCH),
    ("sed -n '510,530p' /testbed/django/db/models/expressions.py", ActionClass.READ),
    ("cat /testbed/setup.cfg", ActionClass.READ),
    ("ls -la /testbed/django/db/migrations/", ActionClass.NAVIGATE),
    ("cd /testbed && git diff django/core/validators.py > patch.txt", ActionClass.NAVIGATE),
    ("pkill -f runserver || true", ActionClass.MISC),
]


@pytest.mark.parametrize(("command", "expected"), CLASSIFIER_CASES)
def test_classify_action(command: str, expected: ActionClass) -> None:
    assert classify_action(command) == expected


def test_edit_targets_ignore_sed_expression_tokens() -> None:
    cmd = "sed -i 's/cright[-right.shape[0]:, 1/x/' /testbed/astropy/modeling/separable.py"
    assert edit_targets(cmd) == {"astropy/modeling/separable.py"}


def test_edit_targets_follow_cd_context() -> None:
    cmd = "cd /testbed/test_project && cat > index.rst << 'EOF'\nx\nEOF"
    targets = edit_targets(cmd)
    assert targets == {"test_project/index.rst"}
    assert all(is_scratch_path(t) for t in targets)


def test_heredoc_tail() -> None:
    assert heredoc_tail("cat > a.py << 'EOF'\nx\nEOF\npython a.py") == "\npython a.py"
    assert heredoc_tail("cat > a.py << 'EOF'\nx\nEOF") == ""
    assert heredoc_tail("ls") == ""


@pytest.mark.parametrize(
    ("path", "scratch"),
    [
        ("reproduce_issue.py", True),
        ("test_edge.py", True),
        ("test2.qdp", True),
        ("fix.py", True),
        ("patch.txt", True),
        ("/tmp/fix.py", True),
        ("django/core/handlers/base.py.bak", True),
        ("test_project/conf.py", True),
        ("django/core/handlers/base.py", False),
        ("tests/prefetch_related/test_uuid.py", False),
        ("sympy/core/tests/test_arit.py", False),
        ("setup.cfg", False),
    ],
)
def test_is_scratch_path(path: str, scratch: bool) -> None:
    assert is_scratch_path(path) is scratch


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("===== 3 passed in 0.1s =====", "pass"),
        ("===== 1 failed, 2 passed in 0.1s =====", "fail"),
        ("Ran 3 tests in 0.1s\n\nOK", "pass"),
        ("Ran 3 tests\n\nFAILED (failures=1)", "fail"),
        ("Traceback (most recent call last):\n  ...\nValueError", "error"),
        ("hello", "unknown"),
    ],
)
def test_test_outcome(output: str, expected: str) -> None:
    assert outcome_of(output) == expected


# --------------------------------------------------------------------------- #
# Native trajectory fixture
# --------------------------------------------------------------------------- #


def _assistant(command: str, *, tokens: int, reasoning: str = "think", ts: float) -> dict:
    return {
        "role": "assistant",
        "content": f"THOUGHT: {command[:20]}",
        "reasoning_content": reasoning,
        "extra": {
            "actions": [{"command": command}],
            "timestamp": ts,
            "response": {
                "usage": {"completion_tokens": tokens, "prompt_tokens": 1000},
                "timings": {"predicted_n": tokens, "predicted_ms": 10.0 * tokens},
            },
        },
    }


def _tool(output: str, *, rc: int = 0, ts: float, exception: str | None = None) -> dict:
    return {
        "role": "tool",
        "content": output,
        "extra": {
            "returncode": rc,
            "raw_output": output,
            "timestamp": ts,
            "exception_info": exception,
        },
    }


def _native(
    turns: list[tuple[str, int, str, int]],
    *,
    exit_status: str | None = "Submitted",
    submission: str = "",
) -> dict:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "issue"}]
    t = 1000.0
    for command, tokens, output, rc in turns:
        t += 10
        messages.append(_assistant(command, tokens=tokens, ts=t))
        t += 1
        exception = "action was not executed" if rc == -1 else None
        messages.append(_tool(output, rc=rc, ts=t, exception=exception))
    if exit_status is not None:
        messages.append(
            {
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": exit_status, "submission": submission},
            }
        )
    return {
        "trajectory_format": "mini-swe-agent-1.1",
        "info": {"exit_status": exit_status or "", "submission": submission},
        "messages": messages,
    }


TURNS = [
    ("find /testbed -name '*.py' | xargs grep -l sep", 100, "/testbed/pkg/mod.py\n", 0),
    ("grep -n 'def f' /testbed/pkg/mod.py", 90, "10:def f():\n", 0),
    ("sed -n '1,20p' /testbed/pkg/mod.py", 80, "def f():\n    return 1\n", 0),
    ("cd /testbed && sed -i 's/return 1/return 2/' pkg/mod.py", 70, "", 0),
    ("cd /testbed && python -m pytest tests/test_mod.py -q", 60, "1 passed", 0),
    ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt", 50, "", -1),
]


def test_parse_steps_indexes_assistant_turns_and_reads_tool_fields() -> None:
    steps = parse_steps(_native(TURNS))
    assert [s.index for s in steps] == [1, 2, 3, 4, 5, 6]
    assert [s.action for s in steps] == [
        ActionClass.SEARCH,
        ActionClass.SEARCH,
        ActionClass.READ,
        ActionClass.EDIT,
        ActionClass.TEST,
        ActionClass.SUBMIT,
    ]
    assert steps[0].paths_in_output == ("pkg/mod.py",)
    assert steps[1].paths_read == ("pkg/mod.py",)
    assert steps[3].paths_edited == ("pkg/mod.py",)
    assert steps[4].test_outcome == "pass"
    assert steps[5].not_executed is True
    assert steps[0].completion_tokens == 100
    assert steps[1].latency_s == pytest.approx(10.0)


def test_parse_steps_fix_script_run_later_inherits_edit() -> None:
    turns = [
        (
            "cat > /tmp/fix.py << 'EOF'\nwith open('/testbed/pkg/mod.py', 'r') as f:\n    c = f.read()\nwith open('/testbed/pkg/mod.py', 'w') as f:\n    f.write(c)\nEOF",
            10,
            "",
            0,
        ),
        ("cd /testbed && python /tmp/fix.py", 10, "ok", 0),
    ]
    steps = parse_steps(_native(turns))
    assert steps[0].action == ActionClass.SCAFFOLD
    assert steps[1].action == ActionClass.EDIT
    assert steps[1].edit_via_script is True
    assert steps[1].paths_edited == ("pkg/mod.py",)


def test_parse_steps_fix_script_with_variable_target() -> None:
    turns = [
        (
            "cat > /tmp/fix.py << 'EOF'\npath = '/testbed/pkg/mod.py'\nwith open(path) as f:\n    c = f.read()\nwith open(path, 'w') as f:\n    f.write(c)\nEOF\npython /tmp/fix.py",
            10,
            "",
            0,
        ),
    ]
    steps = parse_steps(_native(turns))
    assert steps[0].action == ActionClass.EDIT
    assert steps[0].paths_edited == ("pkg/mod.py",)


# --------------------------------------------------------------------------- #
# Features and gold grounding
# --------------------------------------------------------------------------- #

GOLD_PATCH = "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1 +1 @@\n-return 1\n+return 2\n"
INSTANCE = Instance(
    instance_id="t-1",
    repo="x/y",
    problem_statement="f returns 1",
    gold_patch=GOLD_PATCH,
    gold_files=patch_files(GOLD_PATCH),
    fail_to_pass=("tests/test_mod.py::test_f",),
    pass_to_pass=(),
    difficulty="<15 min fix",
)


def _features(steps, **overrides):  # noqa: ANN001, ANN003, ANN202
    kwargs = dict(
        rung="BF16",
        seed=42,
        run_id="run",
        profile=BOARD_PROFILE,
        exit_status="Submitted",
        result_row={
            "task_id": "t-1",
            "model_calls": 6,
            "termination_reason": "success",
            "wall_time_seconds": 100.0,
            "generated_tokens": 450,
        },
        instance=INSTANCE,
        patch_text=GOLD_PATCH,
        report={
            "resolved": True,
            "patch_successfully_applied": True,
            "tests_status": {
                "FAIL_TO_PASS": {"success": ["a"], "failure": []},
                "PASS_TO_PASS": {"success": [], "failure": []},
            },
        },
        failure_stage=FailureStage.RESOLVED,
        runaway_tokens=None,
        runaway_match=None,
    )
    kwargs.update(overrides)
    return extract_features(steps, **kwargs)


def test_features_gold_grounding() -> None:
    steps = parse_steps(_native(TURNS))
    f = _features(steps)
    assert f.gold_files == ["pkg/mod.py"]
    assert f.first_gold_mention_step == 1
    assert f.first_gold_view_step == 2
    assert f.first_gold_edit_step == 4
    assert f.patch_touches_gold is True
    assert f.patch_gold_recall == 1.0
    assert f.first_edit_step == 4 and f.first_test_step == 5
    assert f.edit_test_cycles == 1
    assert f.test_after_last_edit is True
    assert f.submit_attempts == 1
    assert f.n_commands == 5  # the accepted submit is not an executed command
    assert f.f2p_pass_fraction == 1.0


# --------------------------------------------------------------------------- #
# Failure funnel and runaway matching
# --------------------------------------------------------------------------- #

ENGINE_LOG = """
0.21 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
0.30 I slot print_timing: id  0 | task 0 | n_decoded =    100, tg =  13.14 t/s, tg_3s =  13.14 t/s
0.45 I slot print_timing: id  0 | task 0 | prompt eval time =    1216.82 ms /  1650 tokens (0.74 ms per token)
0.45 I slot print_timing: id  0 | task 0 |        eval time =   22961.03 ms /   100 tokens (76.54 ms per token)
0.45 I slot      release: id  0 | task 0 | stop processing: n_tokens = 1949, truncated = 0
0.50 I slot launch_slot_: id  0 | task 7 | processing task, is_child = 0
0.60 I slot print_timing: id  0 | task 7 |        eval time =   100.0 ms /   999 tokens (1 ms per token)
0.60 I slot      release: id  0 | task 7 | stop processing: n_tokens = 10, truncated = 0
0.70 I slot launch_slot_: id  0 | task 9 | processing task, is_child = 0
0.80 I slot print_timing: id  0 | task 9 |        eval time =   100.0 ms /    90 tokens (1 ms per token)
0.80 I slot      release: id  0 | task 9 | stop processing: n_tokens = 10, truncated = 0
0.90 I slot launch_slot_: id  0 | task 12 | processing task, is_child = 0
1.00 I slot print_timing: id  0 | task 12 | n_decoded =  29000, tg =  12.44 t/s, tg_3s =  12.21 t/s
1.01 I slot print_timing: id  0 | task 12 | n_decoded =  29158, tg =  12.44 t/s, tg_3s =  12.21 t/s
1.02 W srv          stop: cancel task, id_task = 12
"""


def test_parse_engine_requests_and_match_runaways() -> None:
    requests = parse_engine_requests(ENGINE_LOG)
    assert [r.engine_task_id for r in requests] == [0, 7, 9, 12]
    assert requests[0].predicted_n == 100 and requests[3].cancelled
    assert requests[3].last_n_decoded == 29158
    # task A: two calls (100, 90) with a discarded 999-token request between them;
    # task B: zero recorded calls then killed.
    calls = expected_calls(["A", "B"], {"A": [100, 90], "B": []}, {"B"})
    matches, acc = match_runaways(requests, calls, {"B"})
    assert matches["B"].n_decoded_last == 29158 and matches["B"].method == "sequence"
    assert acc.n_matched_calls == 3 and acc.n_skipped_requests == 1
    assert acc.n_cancelled_engine == acc.n_backstop_tasks == 1
    assert acc.unmatched_tasks == []


def test_match_runaways_reports_unmatched_when_alignment_is_lost() -> None:
    requests = parse_engine_requests(ENGINE_LOG)
    calls = expected_calls(["A"], {"A": [55555]}, set())
    matches, acc = match_runaways(requests, calls, set())
    assert acc.unmatched_tasks == ["A"] and matches == {}


REPORT_OK = {
    "resolved": True,
    "patch_successfully_applied": True,
    "tests_status": {
        "FAIL_TO_PASS": {"success": ["a"], "failure": []},
        "PASS_TO_PASS": {"success": [], "failure": []},
    },
}


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            dict(
                exit_status="Submitted",
                termination_reason="success",
                patch_text="d",
                report=REPORT_OK,
            ),
            FailureStage.RESOLVED,
        ),
        (
            dict(
                exit_status="LimitsExceeded",
                termination_reason="budget_exhausted",
                patch_text="",
                report=None,
            ),
            FailureStage.STEP_CUT,
        ),
        (
            dict(
                exit_status="TimeExceeded",
                termination_reason="budget_exhausted",
                patch_text="",
                report=None,
            ),
            FailureStage.WALL_CUT_PACE,
        ),
        (
            dict(
                exit_status="",
                termination_reason="budget_exhausted",
                patch_text="",
                report=None,
                runaway_tokens=29158,
            ),
            FailureStage.WALL_CUT_RUNAWAY,
        ),
        (
            dict(
                exit_status="",
                termination_reason="budget_exhausted",
                patch_text="",
                report=None,
                runaway_tokens=840,
            ),
            FailureStage.WALL_CUT_PACE,
        ),
        (
            dict(
                exit_status="",
                termination_reason="budget_exhausted",
                patch_text="",
                report=None,
                runaway_tokens=None,
            ),
            FailureStage.WALL_CUT_PACE,
        ),
        (
            dict(exit_status="Submitted", termination_reason="success", patch_text="", report=None),
            FailureStage.SUBMITTED_EMPTY,
        ),
        (
            dict(
                exit_status="Submitted", termination_reason="success", patch_text="d", report=None
            ),
            FailureStage.EVAL_MISSING,
        ),
        (
            dict(
                exit_status="Submitted",
                termination_reason="success",
                patch_text="d",
                report={**REPORT_OK, "resolved": False, "patch_successfully_applied": False},
            ),
            FailureStage.PATCH_APPLY_FAILED,
        ),
        (
            dict(
                exit_status="Submitted",
                termination_reason="success",
                patch_text="d",
                report={
                    **REPORT_OK,
                    "resolved": False,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": [], "failure": ["a"]},
                        "PASS_TO_PASS": {"success": [], "failure": []},
                    },
                },
            ),
            FailureStage.F2P_FAIL,
        ),
        (
            dict(
                exit_status="Submitted",
                termination_reason="success",
                patch_text="d",
                report={
                    **REPORT_OK,
                    "resolved": False,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": ["a"], "failure": []},
                        "PASS_TO_PASS": {"success": [], "failure": ["b"]},
                    },
                },
            ),
            FailureStage.P2P_REGRESSION,
        ),
    ],
)
def test_classify_failure_stage(kwargs: dict, expected: FailureStage) -> None:
    base = dict(model_calls=30, runaway_tokens=None, runaway_matched=True)
    base.update(kwargs)
    assert classify_failure_stage(**base) == expected


def test_runaway_threshold_is_between_early_kills_and_runaways() -> None:
    assert 2690 < RUNAWAY_MIN_TOKENS < 25000


# --------------------------------------------------------------------------- #
# Constraint checks
# --------------------------------------------------------------------------- #


def _ctx(**overrides):  # noqa: ANN003, ANN202
    base = dict(
        gold_files=("pkg/mod.py",),
        patch_files=("pkg/mod.py",),
        problem_statement="f returns 1",
        rung_completion_p99=5000.0,
        failure_stage=FailureStage.F2P_FAIL,
        exit_status="Submitted",
    )
    base.update(overrides)
    return CheckContext(**base)


def _ids(steps, ctx) -> set[str]:  # noqa: ANN001
    return {v.check_id for v in run_checks(steps, ctx)}


def test_clean_trajectory_has_no_violations() -> None:
    steps = parse_steps(_native(TURNS))
    assert _ids(steps, _ctx(failure_stage=FailureStage.RESOLVED)) == set()


def test_c01_hallucinated_path_requires_not_found_and_nonzero_rc() -> None:
    turns = [
        (
            "cat /testbed/pkg/ghost.py",
            10,
            "cat: /testbed/pkg/ghost.py: No such file or directory",
            1,
        )
    ]
    assert "C01_hallucinated_path" in _ids(parse_steps(_native(turns)), _ctx())
    turns = [("cat /testbed/pkg/ghost.py", 10, "content mentions not found somewhere", 0)]
    assert "C01_hallucinated_path" not in _ids(parse_steps(_native(turns)), _ctx())


def test_c02_repeated_and_c06_unrecovered() -> None:
    turns = [("ls /nowhere", 10, "No such file", 2)] * 4
    ids = _ids(parse_steps(_native(turns)), _ctx())
    assert {"C02_repeated_command", "C06_unrecovered_error_repeat"} <= ids


def test_c03_blind_edit_and_c12_patch_misses_gold() -> None:
    turns = [("cd /testbed && sed -i 's/a/b/' pkg/other.py", 10, "", 0)]
    ids = _ids(parse_steps(_native(turns)), _ctx(patch_files=("pkg/other.py",)))
    assert {"C03_blind_edit", "C12_patch_misses_gold"} <= ids


def test_c04_c05_verification_checks() -> None:
    turns = [
        ("sed -n '1,5p' /testbed/pkg/mod.py", 10, "x", 0),
        ("cd /testbed && sed -i 's/a/b/' pkg/mod.py", 10, "", 0),
        ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt", 10, "", -1),
    ]
    assert "C04_no_test_before_submit" in _ids(parse_steps(_native(turns)), _ctx())
    turns = [
        ("sed -n '1,5p' /testbed/pkg/mod.py", 10, "x", 0),
        ("cd /testbed && sed -i 's/a/b/' pkg/mod.py", 10, "", 0),
        ("cd /testbed && python -m pytest tests/test_mod.py", 10, "1 failed", 1),
        ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt", 10, "", -1),
    ]
    assert "C05_submit_after_failing_test" in _ids(parse_steps(_native(turns)), _ctx())


def test_c15_never_edited_and_c17_runaway() -> None:
    turns = [("ls /testbed", 10, "pkg", 0)]
    ids = _ids(
        parse_steps(_native(turns, exit_status=None)),
        _ctx(
            failure_stage=FailureStage.WALL_CUT_RUNAWAY,
            exit_status="",
            runaway_tokens=30000,
            patch_files=(),
        ),
    )
    assert {"C15_never_edited", "C17_runaway_generation"} <= ids
    runaway = [
        v
        for v in run_checks(
            parse_steps(_native(turns, exit_status=None)),
            _ctx(
                failure_stage=FailureStage.WALL_CUT_RUNAWAY,
                exit_status="",
                runaway_tokens=30000,
                patch_files=(),
            ),
        )
        if v.check_id == "C17_runaway_generation"
    ]
    assert runaway[0].step == 2  # the call after the last recorded step


# --------------------------------------------------------------------------- #
# Board spec and per-seed statistics
# --------------------------------------------------------------------------- #


def _make_run(
    root: Path, name: str, *, rung: str, seed: int, profile: str, subset_stem: str
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"quantization": rung},
                "generation": {
                    "reasoning_budget_tokens": None,
                    "context_length": 131072,
                    "seed": seed,
                },
                "benchmark": {
                    "id": "swe-bench-verified",
                    "subset_ids_file": f"x/{subset_stem}.json",
                },
                "harness": "mini-swe-agent",
                "harness_profile": profile,
            }
        )
    )
    (run_dir / "summary.json").write_text(json.dumps({"run_id": name, "status": "COMPLETED"}))
    return run_dir


def test_board_cell_selects_by_condition(tmp_path: Path) -> None:
    _make_run(tmp_path, "a", rung="BF16", seed=42, profile=BOARD_PROFILE, subset_stem="shard_00")
    _make_run(tmp_path, "b", rung="BF16", seed=43, profile=BOARD_PROFILE, subset_stem="shard_00")
    _make_run(
        tmp_path,
        "c",
        rung="BF16",
        seed=42,
        profile=RAISED_WALL_PROFILE,
        subset_stem=wallcut_subset_stem("BF16", 42),
    )
    runs = sorted(p for p in tmp_path.iterdir() if p.is_dir())
    assert board_cell(runs, rung="BF16", seed=42).run_id == "a"
    assert board_cell(runs, rung="BF16", seed=42, profile=RAISED_WALL_PROFILE).run_id == "c"
    assert board_cells(runs, rung="IQ2_M", seed=42) == []
    with pytest.raises(BoardError):
        board_cell(runs, rung="IQ2_M", seed=42)


def test_is_wall_cut_rule() -> None:
    assert is_wall_cut(
        {"termination_reason": "budget_exhausted", "model_calls": 30, "wall_time_seconds": 3601}
    )
    assert not is_wall_cut(
        {"termination_reason": "budget_exhausted", "model_calls": 75, "wall_time_seconds": 3595}
    )
    assert not is_wall_cut(
        {"termination_reason": "success", "model_calls": 30, "wall_time_seconds": 3601}
    )


def test_relax_wall_substitutes_and_reports_pending() -> None:
    board = {"a": {"passed": False}, "b": {"passed": False}, "c": {"passed": True}}
    cell = {"a": {"passed": True}}
    relaxed, pending = relax_wall(board, cell, ["a", "b"])
    assert relaxed["a"]["passed"] is True and relaxed["a"]["profile"] == RAISED_WALL_PROFILE
    assert relaxed["b"] == {"passed": False} and pending == ["b"]


def _row(rung: str, seed: int, iid: str, *, resolved: bool, n_steps: int = 10) -> object:
    steps = parse_steps(_native(TURNS))
    return _features(
        steps,
        rung=rung,
        seed=seed,
        result_row={
            "task_id": iid,
            "model_calls": n_steps,
            "termination_reason": "success" if resolved else "budget_exhausted",
            "wall_time_seconds": 1.0,
            "generated_tokens": 1,
        },
        failure_stage=FailureStage.RESOLVED if resolved else FailureStage.STEP_CUT,
        report=REPORT_OK if resolved else None,
        patch_text=GOLD_PATCH if resolved else "",
    )


def test_per_seed_stats_never_pool_seeds() -> None:
    rows = []
    for seed in (42, 43):
        for i in range(4):
            rows.append(_row("BF16", seed, f"i{i}", resolved=i < 3))
            rows.append(_row("IQ2_M", seed, f"i{i}", resolved=i < 1))
    mcnemar = per_seed_outcome_mcnemar(rows)
    assert set(mcnemar) == {42, 43}
    assert mcnemar[42][0].n_pairs == 4 and mcnemar[42][0].only_reference_correct == 2
    dist = stage_distribution(rows)
    assert dist["IQ2_M"][FailureStage.STEP_CUT].per_seed == {42: 3.0, 43: 3.0}
    deltas = paired_feature_deltas(rows, "n_steps")
    assert {(d.rung, d.seed) for d in deltas} == {("IQ2_M", 42), ("IQ2_M", 43)}


def test_fisher_exact_matches_known_value() -> None:
    # Classic tea-tasting table: p = 0.4857
    assert fisher_exact_2x2(3, 1, 1, 3) == pytest.approx(0.4857, abs=1e-3)


def _staged(row, stage, *, resolved=None, profile=BOARD_PROFILE, wall=1.0):  # noqa: ANN001, ANN202
    update = {"failure_stage": stage, "profile": profile, "wall_time_s": wall}
    if resolved is not None:
        update["resolved"] = resolved
    return row.model_copy(update=update)  # type: ignore[attr-defined]


def test_relax_board_substitutes_per_cell_and_reports_pending() -> None:
    from qeval.analysis.step_tables import wall_relaxed_table

    rows = []
    for rung in ("BF16", "IQ2_M"):
        rows.append(_row(rung, 42, "ok", resolved=True))
        rows.append(_row(rung, 42, "step", resolved=False))
        base = _row(rung, 42, "wall_a", resolved=False)
        rows.append(_staged(base, FailureStage.WALL_CUT_RUNAWAY))
        base = _row(rung, 42, "wall_b", resolved=False)
        rows.append(_staged(base, FailureStage.WALL_CUT_PACE))
    # BF16: both wall cuts re-run, one passes after > 1 h; IQ2_M: one re-run, one pending.
    rows.append(
        _staged(
            _row("BF16", 42, "wall_a", resolved=True),
            FailureStage.RESOLVED,
            profile=RAISED_WALL_PROFILE,
            wall=5000.0,
        )
    )
    rows.append(
        _staged(
            _row("BF16", 42, "wall_b", resolved=False),
            FailureStage.WALL_CUT_RUNAWAY,
            profile=RAISED_WALL_PROFILE,
            wall=21600.0,
        )
    )
    rows.append(
        _staged(
            _row("IQ2_M", 42, "wall_a", resolved=False),
            FailureStage.STEP_CUT,
            profile=RAISED_WALL_PROFILE,
        )
    )
    relaxed = relax_board(rows)
    cells = {(c.rung, c.seed): c for c in relaxed.cells}
    bf = cells[("BF16", 42)]
    assert (bf.wall_cut, bf.substituted, bf.pending) == (2, 2, [])
    assert (bf.board_resolved, bf.relaxed_resolved) == (1, 2)
    assert (bf.rerun_resolved_over_hour, bf.rerun_wall_cut_again) == (1, 1)
    iq = cells[("IQ2_M", 42)]
    assert (iq.substituted, iq.pending, iq.rerun_step_cut) == (1, ["wall_b"], 1)
    # One row per board instance; the board's own rows are untouched.
    assert len(relaxed.rows) == 8
    assert len(rows_of_profile(rows)) == 8
    assert sum(r.profile == RAISED_WALL_PROFILE for r in relaxed.rows) == 3
    table = wall_relaxed_table(rows)
    assert "| BF16 | 42 | 1 → 2 | 2/2 | 1 | 1 | 1 | 0 | 0 |" in table
    assert "| IQ2_M | 42 | 1 → 1 | 1/2 | 0 | 0 | 0 | 1 | 1 |" in table


def test_relax_board_rejects_reruns_of_tasks_that_were_not_wall_cut() -> None:
    rows = [
        _row("BF16", 42, "step", resolved=False),
        _staged(
            _row("BF16", 42, "step", resolved=True),
            FailureStage.RESOLVED,
            profile=RAISED_WALL_PROFILE,
        ),
    ]
    with pytest.raises(ValueError, match="non-wall-cut"):
        relax_board(rows)
    assert FailureStage.STEP_CUT not in WALL_CUT_STAGES


def test_validation_logs_of_other_profiles_never_share_the_board_root(tmp_path: Path) -> None:
    board = validation_log_dir(tmp_path, BOARD_PROFILE)
    cell = validation_log_dir(tmp_path, RAISED_WALL_PROFILE)
    assert board == tmp_path / "validation_logs"
    assert cell != board and board not in cell.parents


# --------------------------------------------------------------------------- #
# Second board: SWE-bench-Live MultiLang C
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cd /testbed/build && make check VERBOSE=1 2>&1 | tail -30", ActionClass.TEST),
        ("cd build && ctest --output-on-failure -R dns", ActionClass.TEST),
        ("npm test -- --run 2>&1 | tail -50", ActionClass.TEST),
        ("npx vitest run __tests__/x.test.ts", ActionClass.TEST),
        ('PATH="/testbed/build/src:$PATH" bash 73_local-warc.test 2>&1', ActionClass.TEST),
        ("make -f Makefile.cbm test 2>&1 | tail", ActionClass.TEST),
        # a grep for a runner is not a test run; a scratch binary is a run
        ('grep -rn "ctest" CMakeLists.txt', ActionClass.SEARCH),
        ("make test_entity", ActionClass.RUN),
        ("gcc -I. -Isrc test_entity.c -o /tmp/t", ActionClass.RUN),
        ("sudo -u postgres psql -d postgres -f /tmp/q.sql", ActionClass.RUN),
        ("./src/httrack --version", ActionClass.RUN),
    ],
)
def test_native_runners_are_classified(command: str, expected: ActionClass) -> None:
    assert classify_action(command) == expected


def test_native_test_outcomes() -> None:
    from qeval.analysis.trajectory_steps import native_test_outcome_from_rc, test_outcome

    assert test_outcome("# TOTAL: 5\n# PASS:  4\n# FAIL:  1\n") == "fail"
    assert test_outcome("# TOTAL: 5\n# PASS:  5\n# FAIL:  0\n") == "pass"
    assert test_outcome("90% tests passed, 1 tests failed out of 10") == "fail"
    assert test_outcome("100% tests passed, 0 tests failed out of 3") == "pass"
    assert test_outcome("src/a.c:12:3: error: expected ';'") == "error"
    assert test_outcome("No test files found, exiting with code 1") == "error"
    # unittest-style per-test lines stay with the Verified rules, not automake's
    assert test_outcome("FAIL: test_x (pkg.tests.T)\n") == "unknown"
    assert native_test_outcome_from_rc("bash 01_engine-entities.test", 0) == "pass"
    assert native_test_outcome_from_rc("bash 01_engine-entities.test", 1) == "fail"
    assert native_test_outcome_from_rc("make check | tail -5", 0) is None  # tail's rc
    assert native_test_outcome_from_rc("ctest", -1) is None  # harness timeout
    assert native_test_outcome_from_rc("pytest tests/x.py", 0) is None  # Verified rule


def test_live_report_is_normalised_to_the_swebench_shape(tmp_path: Path) -> None:
    from qeval.analysis.failure_stage import classify_failure_stage, load_report

    def write(task: str, results: dict, report: dict | None) -> None:  # type: ignore[type-arg]
        logs = tmp_path / f"harness_artifacts_{task}" / "swebench_live_eval" / "logs"
        logs.mkdir(parents=True)
        (logs / "results.json").write_text(json.dumps(results))
        if report is not None:
            (logs / task).mkdir()
            (logs / task / "report.json").write_text(json.dumps(report))

    split = {"success": ["a"], "failure": ["b"]}
    write(
        "r__x-1",
        {"success_ids": [], "failure_ids": ["r__x-1"], "error_ids": []},
        {"instance_id": "r__x-1", "resolved": False, "FAIL_TO_PASS": split, "PASS_TO_PASS": split},
    )
    write("r__x-2", {"success_ids": [], "failure_ids": [], "error_ids": ["r__x-2"]}, None)
    scored = load_report(tmp_path, "r__x-1")
    assert scored is not None and scored["patch_successfully_applied"] is True
    assert scored["tests_status"]["FAIL_TO_PASS"] == split
    errored = load_report(tmp_path, "r__x-2")
    assert errored is not None and errored["patch_successfully_applied"] is False
    assert load_report(tmp_path, "r__x-3") is None
    stage = classify_failure_stage(
        exit_status="Submitted",
        termination_reason="success",
        model_calls=10,
        patch_text="diff --git a/x b/x\n",
        report=errored,
        runaway_tokens=None,
        runaway_matched=False,
    )
    assert stage == FailureStage.PATCH_APPLY_FAILED


def test_load_instances_splits_on_newline_only(tmp_path: Path) -> None:
    from qeval.analysis.trajectory_features import load_instances

    path = tmp_path / "prepared" / "swe-bench-live-multilang" / "instances.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "instance_id": "a__b-1",
            "problem_statement": "line sep\u001cfs",
            "patch": "",
            "FAIL_TO_PASS": ["t1"],
            "PASS_TO_PASS": [],
        },
        {"instance_id": "a__b-2", "problem_statement": "ok", "patch": "", "FAIL_TO_PASS": "[]"},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    loaded = load_instances(tmp_path, "swe-bench-live-multilang")
    assert set(loaded) == {"a__b-1", "a__b-2"}
    assert loaded["a__b-1"].fail_to_pass == ("t1",)


def test_board_spec_selects_by_benchmark_and_subset(tmp_path: Path) -> None:
    from qeval.analysis.final_board import LIVE_C_BOARD, VERIFIED_BOARD

    assert LIVE_C_BOARD.benchmark != VERIFIED_BOARD.benchmark
    assert not LIVE_C_BOARD.has_raised_wall_cell
    # A board without a raised-wall cell never selects one.
    assert (
        board_cells([], rung="BF16", seed=42, profile=RAISED_WALL_PROFILE, board=LIVE_C_BOARD) == []
    )
