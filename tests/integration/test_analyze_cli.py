"""End-to-end `qeval analyze` over a synthetic long-format JSONL table."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from qeval.cli import app

runner = CliRunner()


def _write_table(path: Path) -> None:
    rows = []
    for ex in range(6):
        rows.append(
            {
                "metric": "acc",
                "value": 1.0,
                "pairing_id": f"e{ex}",
                "weight_quant": "bf16",
                "sampling_seed": 1,
            }
        )
        # q4 misses the last two.
        rows.append(
            {
                "metric": "acc",
                "value": 0.0 if ex >= 4 else 1.0,
                "pairing_id": f"e{ex}",
                "weight_quant": "q4",
                "sampling_seed": 1,
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_analyze_compare_cli(tmp_path: Path) -> None:
    table = tmp_path / "long.jsonl"
    _write_table(table)
    out = tmp_path / "cmp.yaml"
    result = runner.invoke(
        app,
        [
            "analyze",
            "compare",
            "--input",
            str(table),
            "--metric",
            "acc",
            "--dimension",
            "weight_quant",
            "--reference",
            "bf16",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    report = yaml.safe_load(out.read_text())
    assert report["reference_value"] == "bf16"
    cmp = report["comparisons"][0]
    assert cmp["comparison_value"] == "q4"
    assert cmp["mean_delta"] == -2 / 6
    assert cmp["is_binary"] is True
    assert cmp["mcnemar_p_holm"] is not None


def test_analyze_compare_bad_reference_fails(tmp_path: Path) -> None:
    table = tmp_path / "long.jsonl"
    _write_table(table)
    result = runner.invoke(
        app,
        [
            "analyze",
            "compare",
            "--input",
            str(table),
            "--metric",
            "acc",
            "--dimension",
            "weight_quant",
            "--reference",
            "nonexistent",
        ],
    )
    assert result.exit_code != 0


def test_analyze_variance_cli(tmp_path: Path) -> None:
    table = tmp_path / "long.jsonl"
    rows = [
        {
            "metric": "acc",
            "value": 1.0,
            "pairing_id": "e0",
            "weight_quant": "bf16",
            "sampling_seed": 1,
        },
        {
            "metric": "acc",
            "value": 0.0,
            "pairing_id": "e1",
            "weight_quant": "bf16",
            "sampling_seed": 2,
        },
    ]
    table.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "var.yaml"
    result = runner.invoke(
        app, ["analyze", "variance", "--input", str(table), "--metric", "acc", "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    report = yaml.safe_load(out.read_text())
    assert report["n_seeds"] == 2
