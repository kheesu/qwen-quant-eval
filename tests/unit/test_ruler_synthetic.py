"""Offline tests for the repository-owned RULER-style synthetic generator.

No network: the generator is a pure function of its inputs. We check that it
covers every task shape, produces schema-valid Examples whose planted needle is
actually present in the context, is scored correctly by the retrieval
evaluator, is deterministic, and grows the haystack with the requested length.
"""

from __future__ import annotations

from qeval.benchmarks.ruler_synthetic import generate_ruler_examples
from qeval.evaluators import get_evaluator
from qeval.schemas import Example, GenerationResponse


def _response(text: str) -> GenerationResponse:
    return GenerationResponse(
        request_id="r",
        engine_request_id=None,
        text=text,
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        started_at="2026-01-01T00:00:00.000Z",
        completed_at="2026-01-01T00:00:00.100Z",
        latency_seconds=0.1,
        content_hash="h",
    )


def _examples(**kwargs):
    return list(generate_ruler_examples(**kwargs))


def test_covers_all_task_shapes_and_validates() -> None:
    examples = _examples(lengths=[512], samples_per_task=1, seed="t")
    tasks = {e["metadata"]["task"] for e in examples}
    assert tasks == {"niah_single", "niah_multikey", "niah_distractor", "multihop_vartrack"}
    for e in examples:
        Example.model_validate(e)  # schema-valid
        assert e["benchmark_id"] == "ruler"
        assert e["expected"]["retrieval_targets"]


def test_niah_single_sweeps_depth_and_plants_a_findable_needle() -> None:
    examples = _examples(lengths=[512], samples_per_task=1, seed="t")
    singles = [e for e in examples if e["metadata"]["task"] == "niah_single"]
    # depth sweep: 0/25/50/75/100 %
    assert sorted(e["metadata"]["depth"] for e in singles) == [0.0, 0.25, 0.5, 0.75, 1.0]
    for e in singles:
        target = e["expected"]["retrieval_targets"][0]
        context = e["messages"][0]["content"]
        assert target in context  # the needle is really in the haystack
        assert get_evaluator("retrieval").evaluate(
            Example.model_validate(e), _response(f"The number is {target}.")
        )[0].value == 1.0
        assert get_evaluator("retrieval").evaluate(
            Example.model_validate(e), _response("I could not find it.")
        )[0].value == 0.0


def test_distractor_target_is_scored_not_the_distractors() -> None:
    e = next(
        x
        for x in _examples(lengths=[512], samples_per_task=1, seed="t")
        if x["metadata"]["task"] == "niah_distractor"
    )
    target = e["expected"]["retrieval_targets"][0]
    distractor = e["metadata"]["distractors"][0]
    assert target != distractor
    # Answering with a distractor must NOT score as correct.
    assert get_evaluator("retrieval").evaluate(
        Example.model_validate(e), _response(f"The number is {distractor}.")
    )[0].value == 0.0
    assert get_evaluator("retrieval").evaluate(
        Example.model_validate(e), _response(f"The number is {target}.")
    )[0].value == 1.0


def test_deterministic_and_length_scales_context() -> None:
    a = _examples(lengths=[512], samples_per_task=2, seed="s")
    b = _examples(lengths=[512], samples_per_task=2, seed="s")
    assert [e["id"] for e in a] == [e["id"] for e in b]
    assert [e["messages"][0]["content"] for e in a] == [
        e["messages"][0]["content"] for e in b
    ]
    short = next(e for e in _examples(lengths=[256], samples_per_task=1, seed="s"))
    long = next(e for e in _examples(lengths=[4096], samples_per_task=1, seed="s"))
    assert len(long["messages"][0]["content"]) > len(short["messages"][0]["content"])
