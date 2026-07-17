from qeval.evaluators.checkpoints import PrefixCheckpointEvaluator
from qeval.evaluators.constraints import ConstraintsEvaluator
from qeval.evaluators.retrieval import RetrievalEvaluator
from qeval.schemas import Example, GenerationResponse


def _response(text: str) -> GenerationResponse:
    return GenerationResponse(
        request_id="r1",
        text=text,
        started_at="2026-01-01T00:00:00.000Z",
        completed_at="2026-01-01T00:00:00.100Z",
        latency_seconds=0.1,
    )


def test_prefix_checkpoint_full_match() -> None:
    example = Example(id="e1", expected={"answer": "1\n2\n3"})
    result = PrefixCheckpointEvaluator().evaluate(example, _response("1\n2\n3"))
    assert result[0].value == 1.0


def test_prefix_checkpoint_partial_match_reports_divergence_index() -> None:
    example = Example(id="e1", expected={"answer": "1\n2\n3\n4"})
    result = PrefixCheckpointEvaluator().evaluate(example, _response("1\n2\nX\n4"))
    assert 0 < result[0].value < 1
    assert result[0].metadata["first_divergent_token_index"] == 2


def test_prefix_checkpoint_no_expected_is_none() -> None:
    example = Example(id="e1")
    result = PrefixCheckpointEvaluator().evaluate(example, _response("anything"))
    assert result[0].value is None


def test_retrieval_evaluator_pass() -> None:
    example = Example(id="e1", expected={"retrieval_targets": ["QX-4471"]})
    result = RetrievalEvaluator().evaluate(example, _response("the passkey is QX-4471"))
    assert result[0].value == 1.0


def test_retrieval_evaluator_fail() -> None:
    example = Example(id="e1", expected={"retrieval_targets": ["QX-4471"]})
    result = RetrievalEvaluator().evaluate(example, _response("no idea"))
    assert result[0].value == 0.0
    assert result[0].metadata["missing"] == ["QX-4471"]


def test_constraints_evaluator_pass() -> None:
    example = Example(
        id="e1", expected={"constraints": [{"type": "required_script", "script": "han"}]}
    )
    result = ConstraintsEvaluator().evaluate(example, _response("你好世界"))
    assert result[0].value == 1.0


def test_constraints_evaluator_fail_reports_per_constraint() -> None:
    example = Example(
        id="e1", expected={"constraints": [{"type": "required_script", "script": "han"}]}
    )
    result = ConstraintsEvaluator().evaluate(example, _response("hello world"))
    assert result[0].value == 0.0
    assert result[0].metadata["per_constraint"][0]["passed"] is False
