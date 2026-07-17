"""`qeval run archive` against a real completed run (spec section 32)."""

from __future__ import annotations

import gzip
from pathlib import Path

import orjson
from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"
runner = CliRunner()


def _run_smoke(run_root: Path) -> Path:
    result = runner.invoke(app, ["run", "--config", str(SMOKE_EXPERIMENT)])
    assert result.exit_code == 0, result.output
    return next(iter(run_root.iterdir()))


def test_archive_compresses_logs_and_writes_manifest(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    run_dir = _run_smoke(run_root)

    original_telemetry = (run_dir / "telemetry.jsonl").read_bytes()

    result = runner.invoke(app, ["run", "archive", "--run-dir", str(run_dir)])
    assert result.exit_code == 0, result.output

    manifest = orjson.loads((run_dir / "archive_manifest.json").read_bytes())
    assert "content_hash" in manifest
    assert not (run_dir / "telemetry.jsonl").exists()
    assert (run_dir / "telemetry.jsonl.gz").exists()

    with gzip.open(run_dir / "telemetry.jsonl.gz", "rb") as fh:
        assert fh.read() == original_telemetry

    # Never touches the canonical raw records.
    assert (run_dir / "requests.jsonl").exists()
    assert (run_dir / "responses.jsonl").exists()
    assert (run_dir / "metrics.jsonl").exists()


def test_archive_refuses_invalid_run_directory(tmp_path: Path) -> None:
    broken_run = tmp_path / "broken"
    broken_run.mkdir()
    result = runner.invoke(app, ["run", "archive", "--run-dir", str(broken_run)])
    assert result.exit_code != 0
    assert not (broken_run / "archive_manifest.json").exists()
