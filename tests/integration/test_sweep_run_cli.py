"""End-to-end `qeval sweep run` / `resume` against the mock engine."""

from __future__ import annotations

from pathlib import Path

import orjson
from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_MATRIX = REPO_ROOT / "configs" / "sweeps" / "smoke_matrix.yaml"
runner = CliRunner()


def test_sweep_run_creates_a_run_per_condition(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    manifest_path = tmp_path / "sweep_manifest.json"

    result = runner.invoke(
        app,
        ["sweep", "run", "--config", str(SMOKE_MATRIX), "--sweep-manifest", str(manifest_path)],
    )
    assert result.exit_code == 0, result.output

    manifest = orjson.loads(manifest_path.read_bytes())
    conditions = manifest["conditions"]
    assert len(conditions) == 3  # three seeds
    assert all(c["state"] == "COMPLETED" for c in conditions.values())
    run_ids = {c["run_id"] for c in conditions.values()}
    assert len(run_ids) == 3  # three distinct run directories
    for run_id in run_ids:
        assert (run_root / run_id).exists()
        validate = runner.invoke(app, ["run", "validate", "--run-dir", str(run_root / run_id)])
        assert validate.exit_code == 0, validate.output


def test_sweep_resume_skips_completed_and_refuses_plan_mismatch(
    tmp_path: Path,
    monkeypatch,  # noqa: ANN001
) -> None:
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("QEVAL_RUN_ROOT", str(run_root))
    manifest_path = tmp_path / "sweep_manifest.json"

    runner.invoke(
        app,
        ["sweep", "run", "--config", str(SMOKE_MATRIX), "--sweep-manifest", str(manifest_path)],
    )
    existing = set(run_root.iterdir())

    # Full resume: everything already COMPLETED -> no new run directories.
    result = runner.invoke(
        app,
        ["sweep", "resume", "--sweep-manifest", str(manifest_path), "--config", str(SMOKE_MATRIX)],
    )
    assert result.exit_code == 0, result.output
    assert set(run_root.iterdir()) == existing

    # Tamper the recorded plan_hash -> resume must refuse.
    manifest = orjson.loads(manifest_path.read_bytes())
    manifest["plan_hash"] = "deadbeef"
    manifest_path.write_bytes(orjson.dumps(manifest))
    result = runner.invoke(
        app,
        ["sweep", "resume", "--sweep-manifest", str(manifest_path), "--config", str(SMOKE_MATRIX)],
    )
    assert result.exit_code != 0
    assert "plan_hash" in result.output
