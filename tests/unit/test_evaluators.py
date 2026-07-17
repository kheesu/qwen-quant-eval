from qeval.evaluators.exact_match import ExactMatchEvaluator, NormalizedExactMatchEvaluator
from qeval.evaluators.json_schema import JSONParseValidityEvaluator, JSONSchemaValidityEvaluator
from qeval.evaluators.latency import LatencyEvaluator, TokenCountConsistencyEvaluator
from qeval.schemas import Example, GenerationResponse, ResponseError


def _response(text: str, **overrides: object) -> GenerationResponse:
    defaults: dict[str, object] = {
        "request_id": "r1",
        "text": text,
        "started_at": "2026-01-01T00:00:00.000Z",
        "completed_at": "2026-01-01T00:00:00.100Z",
        "latency_seconds": 0.1,
    }
    defaults.update(overrides)
    return GenerationResponse.model_validate(defaults)


def test_exact_match_true() -> None:
    example = Example(id="e1", expected={"answer": "Paris"})
    result = ExactMatchEvaluator().evaluate(example, _response("Paris"))
    assert result[0].value == 1.0


def test_exact_match_false() -> None:
    example = Example(id="e1", expected={"answer": "Paris"})
    result = ExactMatchEvaluator().evaluate(example, _response("London"))
    assert result[0].value == 0.0


def test_exact_match_missing_expected_is_none_not_zero() -> None:
    example = Example(id="e1", expected={})
    result = ExactMatchEvaluator().evaluate(example, _response("anything"))
    assert result[0].value is None
    assert result[0].metadata["reason"] == "no_expected_answer"


def test_exact_match_response_error_is_none() -> None:
    example = Example(id="e1", expected={"answer": "Paris"})
    response = _response("", error=ResponseError(type="timeout", message="boom"))
    result = ExactMatchEvaluator().evaluate(example, response)
    assert result[0].value is None


def test_normalized_exact_match_ignores_case_and_whitespace() -> None:
    example = Example(id="e1", expected={"answer": "Paris"})
    result = NormalizedExactMatchEvaluator().evaluate(example, _response("  paris  "))
    assert result[0].value == 1.0


def test_json_parse_validity_true() -> None:
    example = Example(id="e1")
    result = JSONParseValidityEvaluator().evaluate(example, _response('{"ok": true}'))
    assert result[0].value == 1.0


def test_json_parse_validity_false() -> None:
    example = Example(id="e1")
    result = JSONParseValidityEvaluator().evaluate(example, _response("not json"))
    assert result[0].value == 0.0


def test_json_schema_validity_pass() -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    example = Example(id="e1", expected={"json_schema": schema})
    result = JSONSchemaValidityEvaluator().evaluate(example, _response('{"ok": true}'))
    assert result[0].value == 1.0


def test_json_schema_validity_fail_wrong_type() -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    example = Example(id="e1", expected={"json_schema": schema})
    result = JSONSchemaValidityEvaluator().evaluate(example, _response('{"ok": "not-a-bool"}'))
    assert result[0].value == 0.0
    assert "schema_errors" in result[0].metadata


def test_json_schema_validity_no_schema_is_none() -> None:
    example = Example(id="e1")
    result = JSONSchemaValidityEvaluator().evaluate(example, _response("{}"))
    assert result[0].value is None


def test_latency_evaluator_reports_seconds() -> None:
    example = Example(id="e1")
    result = LatencyEvaluator().evaluate(example, _response("x", latency_seconds=1.23))
    assert result[0].metric == "latency_seconds"
    assert result[0].value == 1.23


def test_token_count_consistency_missing_is_none() -> None:
    example = Example(id="e1")
    result = TokenCountConsistencyEvaluator().evaluate(example, _response("hello world"))
    assert result[0].value is None


def test_token_count_consistency_flags_gross_mismatch() -> None:
    example = Example(id="e1")
    response = _response("one two three four five six seven eight nine ten", completion_tokens=1)
    result = TokenCountConsistencyEvaluator().evaluate(example, response)
    assert result[0].value == 0.0
