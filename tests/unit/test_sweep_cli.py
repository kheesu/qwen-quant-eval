from pathlib import Path

from typer.testing import CliRunner

from qeval.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_sweep_plan_weight_quant_core() -> None:
    result = runner.invoke(
        app,
        [
            "sweep",
            "plan",
            "--config",
            str(REPO_ROOT / "configs" / "sweeps" / "weight_quant_core.yaml"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "sweep_id: weight-quant-core" in result.output


def test_sweep_plan_writes_output_file(tmp_path: Path) -> None:
    output = tmp_path / "plan.yaml"
    result = runner.invoke(
        app,
        [
            "sweep",
            "plan",
            "--config",
            str(REPO_ROOT / "configs" / "sweeps" / "kv_cache_core.yaml"),
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert "condition_id" in output.read_text()


def test_sweep_run_is_honestly_not_implemented() -> None:
    result = runner.invoke(
        app, ["sweep", "run", "--config", str(REPO_ROOT / "configs" / "sweeps" / "mtp_core.yaml")]
    )
    assert result.exit_code != 0
    assert "not implemented" in result.output
