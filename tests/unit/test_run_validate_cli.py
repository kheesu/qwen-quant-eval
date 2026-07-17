"""`qeval run validate` must detect missing files and referential
inconsistencies, not just rubber-stamp anything with the right filenames
(spec section 20, acceptance criteria: "a run validator detects missing or
inconsistent records")."""

from pathlib import Path

from typer.testing import CliRunner

from qeval.cli import app
from qeval.run import RUN_DIR_FILES

runner = CliRunner()


def _make_minimal_valid_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    for name in RUN_DIR_FILES:
        (run_dir / name).touch()
    (run_dir / "requests.jsonl").write_text('{"request_id": "req-1"}\n')
    (run_dir / "responses.jsonl").write_text('{"request_id": "req-1"}\n')
    (run_dir / "metrics.jsonl").write_text('{"request_id": "req-1"}\n')
    import orjson

    (run_dir / "status.json").write_bytes(orjson.dumps({"state": "COMPLETED"}))


def test_validate_passes_on_consistent_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    _make_minimal_valid_run(run_dir)
    result = runner.invoke(app, ["run", "validate", "--run-dir", str(run_dir)])
    assert result.exit_code == 0


def test_validate_fails_on_missing_file(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-2"
    _make_minimal_valid_run(run_dir)
    (run_dir / "engine.json").unlink()
    result = runner.invoke(app, ["run", "validate", "--run-dir", str(run_dir)])
    assert result.exit_code != 0


def test_validate_fails_on_orphan_response(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-3"
    _make_minimal_valid_run(run_dir)
    with (run_dir / "responses.jsonl").open("a") as f:
        f.write('{"request_id": "no-such-request"}\n')
    result = runner.invoke(app, ["run", "validate", "--run-dir", str(run_dir)])
    assert result.exit_code != 0


def test_validate_fails_on_duplicate_response(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-4"
    _make_minimal_valid_run(run_dir)
    with (run_dir / "responses.jsonl").open("a") as f:
        f.write('{"request_id": "req-1"}\n')
    result = runner.invoke(app, ["run", "validate", "--run-dir", str(run_dir)])
    assert result.exit_code != 0


def test_validate_fails_on_metric_referencing_unknown_request(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-5"
    _make_minimal_valid_run(run_dir)
    with (run_dir / "metrics.jsonl").open("a") as f:
        f.write('{"request_id": "ghost"}\n')
    result = runner.invoke(app, ["run", "validate", "--run-dir", str(run_dir)])
    assert result.exit_code != 0
