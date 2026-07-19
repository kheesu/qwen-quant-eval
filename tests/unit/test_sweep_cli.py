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


def test_sweep_run_fails_closed_on_unbound_v1_sweep() -> None:
    # A schema_version-1 sweep has no dimension_bindings/base_experiment, so
    # `sweep run` must refuse it — per-dimension, naming what is missing.
    # harness_quant_core is deliberately plan-only (agent harnesses run via
    # `qeval agent run`, not `sweep run` — see its header).
    sweep = REPO_ROOT / "configs" / "sweeps" / "harness_quant_core.yaml"
    result = runner.invoke(app, ["sweep", "run", "--config", str(sweep)])
    assert result.exit_code != 0
    assert "dimension_bindings" in result.output or "base_experiment" in result.output


def test_sweep_run_dry_run_lists_conditions(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "sweep",
            "run",
            "--dry-run",
            "--config",
            str(REPO_ROOT / "configs" / "sweeps" / "smoke_matrix.yaml"),
        ],
    )
    assert result.exit_code == 0, result.output
    # Three seeds -> three conditions, no run directories created.
    assert result.output.count("benchmark=(base)") == 3
