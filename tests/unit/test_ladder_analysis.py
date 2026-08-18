"""Tests for ladder cell selection, pooling, and reasoning-length analysis.

The selection rule is the part worth guarding. Four times in this project a
silent misconfiguration produced plausible numbers, and one of them was exactly
this: an unbudgeted timing probe pooled with ladder cells because it matched the
same glob, dragging a rung down several points. Selection is by condition here,
and these tests are what keep it that way.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from qeval.analysis.ladder import (
    STRICT_PASS_THRESHOLD,
    at_budget_count,
    paired_mcnemar,
    pool_metric,
    select_cells,
    slice_means,
    with_holm,
)
from qeval.analysis.reasoning_length import (
    analyze_responses,
    ngram_duplication,
)


def _make_run(
    root: Path,
    name: str,
    *,
    benchmark: str = "livecodebench",
    quantization: str = "BF16",
    subset_ids_file: str | None = "datasets/prepared/livecodebench/subsets/third_0.json",
    reasoning_budget: int | None = 98304,
    context_length: int = 131072,
    status: str = "COMPLETED",
    metrics: dict[str, float] | None = None,
    completion_tokens: list[int] | None = None,
    answers: list[str] | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"quantization": quantization, "revision": "rev"},
                "engine": {"manifest_id": "llama-cpp-cuda"},
                "generation": {
                    "reasoning_budget_tokens": reasoning_budget,
                    "context_length": context_length,
                    "seed": 42,
                },
                "benchmark": {"id": benchmark, "subset_ids_file": subset_ids_file},
            }
        )
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "status": status,
                "started_at": "2026-08-11T00:00:00.000Z",
                "completed_at": "2026-08-11T02:00:00.000Z",
            }
        )
    )
    if metrics:
        (run_dir / "metrics.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "run_id": name,
                        "request_id": f"r{i}",
                        "example_id": example_id,
                        "metric": "tests_passed_ratio",
                        "value": value,
                    }
                )
                for i, (example_id, value) in enumerate(metrics.items())
            )
        )
    if completion_tokens or answers:
        tokens = completion_tokens or [0] * len(answers or [])
        texts = answers or [""] * len(tokens)
        (run_dir / "responses.jsonl").write_text(
            "\n".join(
                json.dumps({"completion_tokens": t, "text": a})
                for t, a in zip(tokens, texts, strict=True)
            )
        )
    return run_dir


# --------------------------------------------------------------------------- #
# selection by condition
# --------------------------------------------------------------------------- #
def test_unbudgeted_probe_is_not_selected_as_a_ladder_cell(tmp_path: Path) -> None:
    """The exact contamination that happened on 2026-08-11: a probe sharing the
    naming pattern but running with no thinking budget."""
    _make_run(tmp_path, "ladder", reasoning_budget=98304)
    _make_run(
        tmp_path,
        "probe",
        reasoning_budget=None,
        subset_ids_file="datasets/prepared/livecodebench/subsets/probe_ids.json",
    )
    cells = select_cells(
        tmp_path.iterdir(),
        benchmark="livecodebench",
        seed=42,
        reasoning_budget=98304,
        subset_contains="third_",
    )
    assert [c.run_dir.name for c in cells] == ["ladder"]


def test_a_different_budget_is_a_different_condition(tmp_path: Path) -> None:
    """The IQ2_M re-measurement at 245760 must never pool with the 98304 board —
    comparing them is the whole point of having run it."""
    _make_run(tmp_path, "small", reasoning_budget=98304, quantization="IQ2_M")
    _make_run(tmp_path, "big", reasoning_budget=245760, quantization="IQ2_M")
    cells = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=98304
    )
    assert [c.run_dir.name for c in cells] == ["small"]


def test_none_budget_matches_only_unbudgeted_runs(tmp_path: Path) -> None:
    """`None` means "ran with no budget", a real condition — not a wildcard."""
    _make_run(tmp_path, "budgeted", reasoning_budget=98304)
    _make_run(tmp_path, "unbudgeted", reasoning_budget=None)
    cells = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=None
    )
    assert [c.run_dir.name for c in cells] == ["unbudgeted"]


def test_incomplete_and_in_flight_cells_are_skipped(tmp_path: Path) -> None:
    _make_run(tmp_path, "done", status="COMPLETED")
    _make_run(tmp_path, "failed", status="RUN_FAILED")
    in_flight = tmp_path / "in-flight"
    in_flight.mkdir()
    (in_flight / "resolved_config.yaml").write_text(yaml.safe_dump({"benchmark": {"id": "x"}}))
    cells = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=98304
    )
    assert [c.run_dir.name for c in cells] == ["done"]


def test_benchmark_and_quantization_filters(tmp_path: Path) -> None:
    _make_run(tmp_path, "lcb-bf16", benchmark="livecodebench", quantization="BF16")
    _make_run(tmp_path, "lcb-iq2m", benchmark="livecodebench", quantization="IQ2_M")
    _make_run(tmp_path, "mbpp-bf16", benchmark="mbpp-plus", quantization="BF16")
    cells = select_cells(
        tmp_path.iterdir(),
        benchmark="livecodebench",
        seed=42,
        reasoning_budget=98304,
        quantization="BF16",
    )
    assert [c.run_dir.name for c in cells] == ["lcb-bf16"]


def test_gpu_hours_come_from_the_summary_timestamps(tmp_path: Path) -> None:
    _make_run(tmp_path, "cell")
    cells = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=98304
    )
    assert cells[0].gpu_hours == 2.0


# --------------------------------------------------------------------------- #
# pooling and binarization
# --------------------------------------------------------------------------- #
def test_pooling_unions_thirds_by_example_id(tmp_path: Path) -> None:
    _make_run(tmp_path, "t0", metrics={"a": 1.0, "b": 0.0})
    _make_run(
        tmp_path,
        "t1",
        subset_ids_file="datasets/prepared/livecodebench/subsets/third_1.json",
        metrics={"c": 1.0},
    )
    cells = select_cells(
        tmp_path.iterdir(),
        benchmark="livecodebench",
        seed=42,
        reasoning_budget=98304,
        subset_contains="third_",
    )
    pooled = pool_metric(cells, "tests_passed_ratio")
    assert pooled == {"a": 1.0, "b": 0.0, "c": 1.0}


def test_binarization_is_strict_pass_at_one(tmp_path: Path) -> None:
    """Without this, `compare_metric` sees fractional values, decides the metric
    is not binary, and silently reports no McNemar p-value at all on every code
    benchmark."""
    _make_run(tmp_path, "t0", metrics={"a": 1.0, "b": 0.75, "c": 0.0})
    cells = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=98304
    )
    pooled = pool_metric(cells, "tests_passed_ratio", binarize_at=STRICT_PASS_THRESHOLD)
    assert pooled == {"a": 1.0, "b": 0.0, "c": 0.0}
    assert set(pooled.values()) <= {0.0, 1.0}


def test_at_budget_counts_near_misses(tmp_path: Path) -> None:
    _make_run(tmp_path, "t0", completion_tokens=[98304, 96000, 1000])
    cells = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=98304
    )
    # 96000 is within 3% of the cap and counts; 1000 does not.
    assert at_budget_count(cells) == 2


# --------------------------------------------------------------------------- #
# paired tests
# --------------------------------------------------------------------------- #
def test_paired_mcnemar_uses_only_shared_examples() -> None:
    """Comparing pooled means over different item sets would compare item
    difficulty as much as model quality."""
    reference = {"a": 1.0, "b": 1.0, "c": 1.0, "only-ref": 1.0}
    comparison = {"a": 1.0, "b": 0.0, "c": 0.0, "only-cmp": 0.0}
    result = paired_mcnemar(reference, comparison, "cmp")
    assert result.n_pairs == 3
    assert result.only_reference_correct == 2
    assert result.only_comparison_correct == 0


def test_paired_mcnemar_matches_the_known_ladder_result() -> None:
    """20/3 discordant is the IQ2_M-vs-BF16 LiveCodeBench comparison; the journal
    reports p = 0.00049 for it."""
    reference = {f"r{i}": 1.0 for i in range(20)} | {f"c{i}": 0.0 for i in range(3)}
    comparison = {f"r{i}": 0.0 for i in range(20)} | {f"c{i}": 1.0 for i in range(3)}
    result = paired_mcnemar(reference, comparison, "IQ2_M")
    assert result.only_reference_correct == 20
    assert result.only_comparison_correct == 3
    assert round(result.p_value, 5) == 0.00049


def test_holm_correction_is_applied_across_a_family() -> None:
    reference = {f"x{i}": 1.0 for i in range(10)}
    close = dict(reference)
    far = {f"x{i}": 0.0 for i in range(10)}
    results = with_holm(
        [
            paired_mcnemar(reference, close, "same"),
            paired_mcnemar(reference, far, "different"),
        ]
    )
    assert all(r.p_value_holm is not None for r in results)
    assert all(r.p_value_holm >= r.p_value for r in results)  # type: ignore[operator]


def test_with_holm_on_no_results_is_empty() -> None:
    assert with_holm([]) == []


def test_slice_means_groups_by_metadata_key() -> None:
    pooled = {"a": 1.0, "b": 0.0, "c": 1.0}
    metadata = {
        "a": {"metadata": {"difficulty": "easy"}, "expected": {}},
        "b": {"metadata": {"difficulty": "hard"}, "expected": {}},
        "c": {"metadata": {"difficulty": "easy"}, "expected": {}},
    }
    assert slice_means(pooled, metadata, "difficulty") == {"easy": (1.0, 2), "hard": (0.0, 1)}


# --------------------------------------------------------------------------- #
# reasoning length
# --------------------------------------------------------------------------- #
def test_ngram_duplication_detects_a_loop() -> None:
    looping = ("the model repeats this exact phrase over and over again forever " * 40).split()
    assert ngram_duplication(" ".join(looping)) > 0.9


def test_ngram_duplication_is_low_for_ordinary_text() -> None:
    varied = " ".join(f"token{i} word{i} phrase{i}" for i in range(300))
    assert ngram_duplication(varied) < 0.05


def test_short_text_is_never_called_degenerate() -> None:
    assert ngram_duplication("too short to judge") == 0.0


def test_analyze_responses_separates_loops_from_merely_long(tmp_path: Path) -> None:
    """One real looper measured 0.05 duplication and was simply long, so a blunt
    length cap would have cost a legitimate answer."""
    long_but_varied = " ".join(f"unique{i} phrase{i} here{i}" for i in range(400))
    looping = "repeat this same clause again and again without stopping ever " * 60
    run_dir = _make_run(
        tmp_path,
        "cell",
        completion_tokens=[1000, 98304, 500],
        answers=[long_but_varied, looping, ""],
    )
    stats = analyze_responses([run_dir], reasoning_budget=98304)
    assert stats.n_responses == 3
    assert stats.answer_channel_loops == 1
    assert stats.empty_answers == 1
    assert stats.at_budget == 1


def test_analyze_responses_without_a_budget_reports_no_at_budget(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, "cell", completion_tokens=[10, 20, 30], answers=["a", "b", "c"])
    stats = analyze_responses([run_dir], reasoning_budget=None)
    assert stats.at_budget == 0
    assert stats.median_completion_tokens == 20


def test_a_seed_replication_is_not_selected_as_the_published_board(tmp_path: Path) -> None:
    """Seed became a condition dimension when replications started (08-19):
    without the filter, a seed-43 replication run pools into the seed-42 board
    it replicates, and pool_metric's per-example overwrite corrupts the
    regenerated table."""
    _make_run(tmp_path, "published")
    replication = _make_run(tmp_path, "replication")
    config = yaml.safe_load((replication / "resolved_config.yaml").read_text())
    config["generation"]["seed"] = 43
    (replication / "resolved_config.yaml").write_text(yaml.safe_dump(config))

    published = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=42, reasoning_budget=98304
    )
    replicated = select_cells(
        tmp_path.iterdir(), benchmark="livecodebench", seed=43, reasoning_budget=98304
    )
    assert [c.run_dir.name for c in published] == ["published"]
    assert [c.run_dir.name for c in replicated] == ["replication"]
