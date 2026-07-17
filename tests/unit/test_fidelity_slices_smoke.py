"""The fidelity-slice smoke suite and hardware spec sheets must stay valid.

Metadata-only checks (no engine): the slice dataset parses as Example rows and
covers every intended slice; the smoke_fidelity experiment resolves; the
hardware spec sheets parse and use the ids referenced as sweep-dimension values.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from qeval.config import resolve_experiment_config
from qeval.io import read_jsonl
from qeval.schemas import Example

REPO_ROOT = Path(__file__).resolve().parents[2]
SLICES = REPO_ROOT / "datasets" / "fixtures" / "fidelity_slices.jsonl"
EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "smoke_fidelity.yaml"
HARDWARE_DIR = REPO_ROOT / "configs" / "hardware"

EXPECTED_SLICES = {"en_prose", "code", "math", "tool_json", "ko", "ja", "zh", "instruction"}


def test_slice_dataset_rows_are_valid_examples() -> None:
    rows = list(read_jsonl(SLICES))
    assert len(rows) >= 32
    for record in rows:
        Example.model_validate(record)


def test_dataset_covers_every_slice() -> None:
    rows = list(read_jsonl(SLICES))
    seen = {r["metadata"]["slice"] for r in rows}
    assert seen == EXPECTED_SLICES, f"slice coverage mismatch: {seen}"


def test_smoke_fidelity_experiment_resolves() -> None:
    resolved = resolve_experiment_config(EXPERIMENT)
    assert resolved.benchmark.id == "smoke-exact-match"
    assert resolved.benchmark.max_samples == 32


def test_hardware_spec_sheets_parse() -> None:
    dgx = yaml.safe_load((HARDWARE_DIR / "dgx_spark.yaml").read_text())
    mac = yaml.safe_load((HARDWARE_DIR / "mac_studio.yaml").read_text())
    # ids must match the `hardware` sweep-dimension values used elsewhere.
    assert dgx["id"] == "dgx-spark"
    assert mac["id"] == "mac-studio"
    for spec in (dgx, mac):
        assert "primary_runtimes" in spec
        assert "memory_gb" in spec
