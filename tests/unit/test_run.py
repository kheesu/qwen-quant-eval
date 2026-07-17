from pathlib import Path

import pytest

from qeval.errors import RunDirectoryExistsError
from qeval.run import Run, RunState, make_run_id


def test_make_run_id_format() -> None:
    run_id = make_run_id("smoke-qwen36", "abcdef1234567890")
    parts = run_id.split("__")
    assert len(parts) == 3
    assert parts[1] == "smoke-qwen36"
    assert parts[2] == "abcdef12"
    assert parts[0].endswith("Z")


def test_create_directory_writes_manifest_and_status(tmp_path: Path) -> None:
    run = Run(tmp_path, "test-run-id", "exp")
    run.create_directory()
    assert (run.dir / "run_manifest.json").exists()
    assert (run.dir / "status.json").exists()
    assert (run.dir / "events.jsonl").exists()


def test_create_directory_refuses_nonempty_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    (run_dir / "existing_file.txt").write_text("do not touch")
    run = Run(tmp_path, "run-1", "exp")
    with pytest.raises(RunDirectoryExistsError):
        run.create_directory()


def test_valid_transition_updates_state(tmp_path: Path) -> None:
    run = Run(tmp_path, "run-1", "exp")
    run.create_directory()
    run.transition(RunState.VALIDATING)
    assert run.state == RunState.VALIDATING


def test_illegal_transition_raises(tmp_path: Path) -> None:
    run = Run(tmp_path, "run-1", "exp")
    run.create_directory()
    with pytest.raises(ValueError, match="illegal run-state transition"):
        run.transition(RunState.COMPLETED)


def test_interrupted_transition_always_allowed(tmp_path: Path) -> None:
    run = Run(tmp_path, "run-1", "exp")
    run.create_directory()
    run.transition(RunState.VALIDATING)
    run.transition(RunState.STARTING_ENGINE)
    run.transition(RunState.INTERRUPTED)
    assert run.state == RunState.INTERRUPTED


def test_events_are_appended_not_overwritten(tmp_path: Path) -> None:
    from qeval.io import read_jsonl

    run = Run(tmp_path, "run-1", "exp")
    run.create_directory()
    run.transition(RunState.VALIDATING)
    run.transition(RunState.STARTING_ENGINE)
    events = read_jsonl(run.dir / "events.jsonl")
    event_types = [e["event_type"] for e in events]
    assert event_types == ["run_created", "state_transition", "state_transition"]
