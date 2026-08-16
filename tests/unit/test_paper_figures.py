"""Figure rendering: files exist and the data assembly matches the boards.

The figure *data* shares selection and pooling with the tables (same specs,
same `pool_metric`), so correctness of the numbers is covered by the ladder
tests; what these guard is the assembly (AST slice for BFCL, ratios indexed to
BF16) and that rendering produces real files.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qeval.analysis.paper_pack import BFCL_SPEC, CODE_SPECS

SPEC = CODE_SPECS[0]


def _make_run(
    root: Path,
    name: str,
    *,
    quantization: str,
    benchmark: str = SPEC.benchmark_id,
    reasoning_budget: int = SPEC.reasoning_budget,
    metric: str = SPEC.metric,
    values: dict[str, float] | None = None,
    completion_tokens: list[int] | None = None,
) -> None:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"quantization": quantization, "revision": "rev"},
                "engine": {"manifest_id": "llama-cpp-cuda"},
                "generation": {
                    "reasoning_budget_tokens": reasoning_budget,
                    "context_length": 131072,
                    "seed": 42,
                },
                "benchmark": {
                    "id": benchmark,
                    "subset_ids_file": f"datasets/prepared/{benchmark}/subsets/"
                    + ("ladder_third_0.json" if benchmark == "bfcl-v4" else "third_0.json"),
                },
            }
        )
    )
    (run_dir / "summary.json").write_text(json.dumps({"run_id": name, "status": "COMPLETED"}))
    with (run_dir / "metrics.jsonl").open("w") as fh:
        for example_id, value in (values or {"ex-1": 1.0, "ex-2": 0.5}).items():
            fh.write(
                json.dumps(
                    {
                        "run_id": name,
                        "request_id": example_id,
                        "example_id": example_id,
                        "metric": metric,
                        "value": value,
                        "unit": "proportion",
                        "evaluator": "t",
                    }
                )
                + "\n"
            )
    with (run_dir / "responses.jsonl").open("w") as fh:
        for tokens in completion_tokens or [1000, 2000]:
            fh.write(json.dumps({"completion_tokens": tokens, "text": "fine"}) + "\n")


def test_collect_board_data_binarizes_and_indexes(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _make_run(runs, "bf16", quantization="BF16", completion_tokens=[1000, 1000])
    _make_run(runs, "iq2m", quantization="IQ2_M", completion_tokens=[4000, 4000])

    from qeval.analysis.figures import collect_board_data

    boards = {b.spec.benchmark_id: b for b in collect_board_data(runs, tmp_path / "datasets")}
    board = boards[SPEC.benchmark_id]
    # ex-1 (1.0) passes strict, ex-2 (0.5) does not -> mean 0.5, and medians
    # carry the 4x inflation the ratio figure indexes to BF16.
    assert board.accuracy == {"BF16": 0.5, "IQ2_M": 0.5}
    assert board.median_tokens == {"BF16": 1000, "IQ2_M": 4000}


def test_bfcl_accuracy_is_the_ast_slice(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _make_run(
        runs,
        "bfcl-bf16",
        quantization="BF16",
        benchmark=BFCL_SPEC.benchmark_id,
        reasoning_budget=BFCL_SPEC.reasoning_budget,
        metric=BFCL_SPEC.metric,
        values={"ast-1": 1.0, "rel-1": 0.0},
    )
    prepared = tmp_path / "datasets" / "prepared" / BFCL_SPEC.benchmark_id
    prepared.mkdir(parents=True)
    prepared.joinpath("examples.jsonl").write_text(
        json.dumps({"id": "ast-1", "metadata": {"scoring": "possible_answer"}, "expected": {}})
        + "\n"
        + json.dumps({"id": "rel-1", "metadata": {"scoring": "relevance"}, "expected": {}})
        + "\n"
    )

    from qeval.analysis.figures import collect_board_data

    boards = {b.spec.benchmark_id: b for b in collect_board_data(runs, tmp_path / "datasets")}
    # The relevance item (0.0) must not drag the published AST slice down.
    assert boards[BFCL_SPEC.benchmark_id].accuracy == {"BF16": 1.0}


def test_figures_render_to_png_and_pdf(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    runs = tmp_path / "runs"
    for rung, tokens in (("BF16", 1000), ("Q4_K_M", 1100), ("IQ2_M", 4000)):
        _make_run(runs, f"cell-{rung}", quantization=rung, completion_tokens=[tokens])

    from qeval.analysis.figures import render_paper_figures

    outputs = render_paper_figures(runs, tmp_path / "datasets", tmp_path / "figs")
    assert [p.name for p in outputs] == [
        "accuracy_ladder.png",
        "reasoning_length_ratio.png",
        "at_budget_rate.png",
    ]
    for png in outputs:
        assert png.stat().st_size > 5_000, "an empty render is not a figure"
        assert png.with_suffix(".pdf").exists()
