"""Tests for the blinded trace-pair extraction.

The properties worth guarding: discordant pairs are exactly the McNemar items
(sampling can never drop one), the blinded document leaks neither rung nor
outcome, A/B assignment and control sampling are deterministic under one salt,
and a scored example with a missing response row is counted, not invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from qeval.analysis.paper_pack import LadderSpec
from qeval.analysis.trace_pairs import (
    assignment,
    build_pairs,
    classify_pairs,
    clip,
    pack_key,
    render_pair_markdown,
)

SPEC = LadderSpec(
    benchmark_id="livecodebench",
    label="LiveCodeBench",
    metric="tests_passed_ratio",
    reasoning_budget=98304,
    subset_contains="third_",
    context_length=131072,
    binarize_at=1.0,
)


def _make_run(
    root: Path,
    name: str,
    *,
    quantization: str,
    metrics: dict[str, float],
    reasoning: dict[str, str] | None = None,
    drop_responses: set[str] | None = None,
) -> None:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"quantization": quantization},
                "generation": {
                    "reasoning_budget_tokens": SPEC.reasoning_budget,
                    "context_length": SPEC.context_length,
                    "seed": SPEC.seed,
                },
                "benchmark": {
                    "id": SPEC.benchmark_id,
                    "subset_ids_file": "datasets/prepared/livecodebench/subsets/third_0.json",
                },
            }
        )
    )
    (run_dir / "summary.json").write_text(json.dumps({"run_id": name, "status": "COMPLETED"}))
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "request_id": f"req-{example_id}",
                    "example_id": example_id,
                    "metric": SPEC.metric,
                    "value": value,
                }
            )
            for example_id, value in metrics.items()
        )
    )
    (run_dir / "requests.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "request_id": f"req-{example_id}",
                    "example_id": example_id,
                    "repetition_index": 0,
                    "messages": [{"role": "user", "content": f"task {example_id}"}],
                }
            )
            for example_id in metrics
        )
    )
    (run_dir / "responses.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "request_id": f"req-{example_id}",
                    "reasoning_text": (reasoning or {}).get(
                        example_id, f"thinking about {example_id}"
                    ),
                    "text": f"answer {example_id}",
                    "completion_tokens": 1000,
                    "finish_reason": "stop",
                    "latency_seconds": 10.0,
                }
            )
            for example_id in metrics
            if example_id not in (drop_responses or set())
        )
    )


def test_classify_pairs_covers_shared_examples_exactly_once() -> None:
    reference = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0, "ref_only": 1.0}
    comparison = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0, "cmp_only": 1.0}
    categories = classify_pairs(reference, comparison)
    assert categories == {
        "only_reference": ["b"],
        "only_comparison": ["c"],
        "both_pass": ["a"],
        "both_fail": ["d"],
    }


def test_assignment_is_deterministic_and_uses_both_orders() -> None:
    ids = [f"item-{i}" for i in range(64)]
    first = [assignment("salt", "lcb", "BF16", "IQ2_M", i) for i in ids]
    second = [assignment("salt", "lcb", "BF16", "IQ2_M", i) for i in ids]
    assert first == second
    assert {reference_is_a for _, reference_is_a in first} == {True, False}
    assert len({pack_id for pack_id, _ in first}) == len(ids)


def test_build_pairs_includes_every_discordant_pair(tmp_path: Path) -> None:
    scores_ref = {f"e{i}": 1.0 for i in range(12)}
    scores_cmp = dict(scores_ref)
    scores_cmp["e3"] = 0.0
    scores_cmp["e7"] = 0.0
    _make_run(tmp_path, "ref", quantization="BF16", metrics=scores_ref)
    _make_run(tmp_path, "cmp", quantization="IQ2_M", metrics=scores_cmp)

    pairs, counts = build_pairs(
        sorted(tmp_path.iterdir()),
        SPEC,
        reference_rung="BF16",
        comparison_rung="IQ2_M",
        controls_per_category=2,
    )
    discordant = {p.example_id for p in pairs if p.category == "only_reference"}
    assert discordant == {"e3", "e7"}
    assert counts["only_reference"] == 2 and counts["both_pass"] == 10
    # Controls are sampled down to the requested count.
    assert sum(1 for p in pairs if p.category == "both_pass") == 2


def test_control_sampling_is_stable_under_one_salt(tmp_path: Path) -> None:
    scores = {f"e{i}": 1.0 for i in range(20)}
    _make_run(tmp_path, "ref", quantization="BF16", metrics=scores)
    _make_run(tmp_path, "cmp", quantization="IQ2_M", metrics=scores)
    run_dirs = sorted(tmp_path.iterdir())

    def sampled_ids() -> set[str]:
        pairs, _ = build_pairs(run_dirs, SPEC, reference_rung="BF16", comparison_rung="IQ2_M")
        return {pair.example_id for pair in pairs}

    assert sampled_ids() == sampled_ids()


def test_blinded_markdown_leaks_no_identity(tmp_path: Path) -> None:
    _make_run(tmp_path, "ref", quantization="BF16", metrics={"e0": 1.0})
    _make_run(tmp_path, "cmp", quantization="IQ2_M", metrics={"e0": 0.0})
    pairs, _ = build_pairs(
        sorted(tmp_path.iterdir()), SPEC, reference_rung="BF16", comparison_rung="IQ2_M"
    )
    (pair,) = pairs
    document = render_pair_markdown(pair)
    for forbidden in ("BF16", "IQ2_M", "pass", "fail", "only_reference", "1000"):
        assert forbidden not in document
    assert "## Trace A" in document and "## Trace B" in document
    assert "task e0" in document


def test_key_maps_sides_consistently_with_the_document(tmp_path: Path) -> None:
    _make_run(tmp_path, "ref", quantization="BF16", metrics={"e0": 1.0})
    _make_run(tmp_path, "cmp", quantization="IQ2_M", metrics={"e0": 0.0})
    pairs, _ = build_pairs(
        sorted(tmp_path.iterdir()), SPEC, reference_rung="BF16", comparison_rung="IQ2_M"
    )
    (pair,) = pairs
    entry = pack_key(pairs)[pair.pack_id]
    a_side = entry["A"]
    assert a_side["rung"] == ("BF16" if pair.reference_is_a else "IQ2_M")
    assert entry["category"] == "only_reference"
    assert entry["A"]["passed"] != entry["B"]["passed"]


def test_missing_response_is_counted_not_invented(tmp_path: Path) -> None:
    _make_run(tmp_path, "ref", quantization="BF16", metrics={"e0": 1.0, "e1": 1.0})
    _make_run(
        tmp_path,
        "cmp",
        quantization="IQ2_M",
        metrics={"e0": 0.0, "e1": 0.0},
        drop_responses={"e1"},
    )
    pairs, counts = build_pairs(
        sorted(tmp_path.iterdir()), SPEC, reference_rung="BF16", comparison_rung="IQ2_M"
    )
    assert {p.example_id for p in pairs} == {"e0"}
    assert counts["missing_traces"] == 1
    assert counts["only_reference"] == 2  # the base rate still counts the scored item


def test_clip_marks_elision_and_keeps_head_and_tail() -> None:
    text = "H" * 900 + "M" * 900 + "T" * 900
    clipped = clip(text, 900)
    assert "characters elided" in clipped
    assert clipped.startswith("H") and clipped.endswith("T")
    assert clip("short", 900) == "short"


def test_at_budget_flag_uses_the_spec_budget(tmp_path: Path) -> None:
    _make_run(tmp_path, "ref", quantization="BF16", metrics={"e0": 1.0})
    _make_run(tmp_path, "cmp", quantization="IQ2_M", metrics={"e0": 0.0})
    run_dir = tmp_path / "cmp"
    rows = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines()]
    rows[0]["completion_tokens"] = SPEC.reasoning_budget
    (run_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    pairs, _ = build_pairs(
        sorted(tmp_path.iterdir()), SPEC, reference_rung="BF16", comparison_rung="IQ2_M"
    )
    (pair,) = pairs
    assert pair.comparison.at_budget and not pair.reference.at_budget
