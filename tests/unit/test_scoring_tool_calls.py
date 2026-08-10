from qeval.scoring.tool_calls import canonicalize_call, score_tool_calls


def test_canonicalize_accepts_name_or_tool_key() -> None:
    assert canonicalize_call({"name": "search", "arguments": {"q": "x"}}) is not None
    assert canonicalize_call({"tool": "search", "arguments": {"q": "x"}}) is not None


def test_canonicalize_rejects_missing_name() -> None:
    assert canonicalize_call({"arguments": {}}) is None


def test_canonicalize_rejects_non_dict_arguments() -> None:
    assert canonicalize_call({"name": "x", "arguments": "not-a-dict"}) is None


def test_exact_match_scores_perfectly() -> None:
    calls = [{"name": "search", "arguments": {"q": "gguf"}}]
    score = score_tool_calls(calls, calls)
    assert score.syntax_valid
    assert score.function_correct
    assert score.arguments_correct
    assert score.missing_calls == 0
    assert score.extra_calls == 0


def test_missing_call_is_detected() -> None:
    expected = [{"name": "search", "arguments": {"q": "gguf"}}]
    score = score_tool_calls([], expected)
    assert score.missing_calls == 1
    assert not score.arguments_correct


def test_extra_call_is_detected() -> None:
    expected: list[dict] = []
    actual = [{"name": "search", "arguments": {"q": "gguf"}}]
    score = score_tool_calls(actual, expected)
    assert score.extra_calls == 1
    assert not score.arguments_correct


def test_repeated_call_is_counted() -> None:
    actual = [
        {"name": "search", "arguments": {"q": "gguf"}},
        {"name": "search", "arguments": {"q": "gguf"}},
    ]
    expected = [{"name": "search", "arguments": {"q": "gguf"}}]
    score = score_tool_calls(actual, expected)
    assert score.repeated_calls == 1


def test_wrong_arguments_are_not_a_match() -> None:
    actual = [{"name": "search", "arguments": {"q": "wrong"}}]
    expected = [{"name": "search", "arguments": {"q": "gguf"}}]
    score = score_tool_calls(actual, expected)
    assert score.missing_calls == 1
    assert score.extra_calls == 1
    assert not score.arguments_correct


def test_syntax_invalid_when_any_call_malformed() -> None:
    actual = [{"name": "search", "arguments": {"q": "x"}}, {"arguments": {}}]
    score = score_tool_calls(actual, [])
    assert not score.syntax_valid


# --- parse_tool_calls -------------------------------------------------------

from qeval.scoring.tool_calls import parse_tool_calls, score_tool_calls_possible  # noqa: E402


def test_parse_python_call_syntax() -> None:
    calls = parse_tool_calls("[get_weather(city='Paris', unit='celsius')]")
    assert calls == [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}]


def test_parse_multiple_python_calls_and_dotted_name() -> None:
    calls = parse_tool_calls("[math.factorial(n=5), inc(x=1)]")
    assert [c["name"] for c in calls] == ["math.factorial", "inc"]
    assert calls[0]["arguments"] == {"n": 5}


def test_parse_json_array_and_object() -> None:
    assert parse_tool_calls('[{"name": "f", "arguments": {"a": 1}}]') == [
        {"name": "f", "arguments": {"a": 1}}
    ]
    assert parse_tool_calls('{"tool": "f", "arguments": {"a": 1}}') == [
        {"tool": "f", "arguments": {"a": 1}}
    ]


def test_parse_ignores_surrounding_prose() -> None:
    assert parse_tool_calls("Sure, here you go: [f(a=1)] done") == [
        {"name": "f", "arguments": {"a": 1}}
    ]


def test_parse_returns_empty_on_garbage() -> None:
    assert parse_tool_calls("I cannot help with that.") == []


# --- score_tool_calls_possible (BFCL acceptable-value lists) -----------------

_GT = [{"get_weather": {"city": ["Paris", "Paris, France"], "unit": ["celsius", ""]}}]


def test_possible_exact_and_optional_param() -> None:
    assert score_tool_calls_possible(
        [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}], _GT
    ).arguments_correct
    # 'unit' acceptable list contains "" -> optional, may be omitted
    assert score_tool_calls_possible(
        [{"name": "get_weather", "arguments": {"city": "Paris"}}], _GT
    ).arguments_correct


def test_possible_wrong_value_and_extra_arg_rejected() -> None:
    assert not score_tool_calls_possible(
        [{"name": "get_weather", "arguments": {"city": "Berlin"}}], _GT
    ).arguments_correct
    assert not score_tool_calls_possible(
        [{"name": "get_weather", "arguments": {"city": "Paris", "zip": "75000"}}], _GT
    ).arguments_correct


def test_possible_type_tolerant_comparison() -> None:
    gt = [{"add": {"a": [1], "b": [2]}}]
    assert score_tool_calls_possible(
        [{"name": "add", "arguments": {"a": "1", "b": 2}}], gt
    ).arguments_correct


def test_possible_does_not_coerce_booleans_to_numbers() -> None:
    gt = [{"toggle": {"flag": [1]}}]
    # True == 1 in Python, but a bool must not satisfy a numeric ground truth
    assert not score_tool_calls_possible(
        [{"name": "toggle", "arguments": {"flag": True}}], gt
    ).arguments_correct


def test_possible_missing_and_extra_counts() -> None:
    score = score_tool_calls_possible([], _GT)
    assert score.missing_calls == 1
    assert not score.function_correct


def test_relevance_scores_withholding_a_call() -> None:
    """Irrelevance items: the correct behaviour is to call nothing."""
    from qeval.scoring.tool_calls import parse_tool_calls, score_tool_call_relevance

    refused = score_tool_call_relevance(parse_tool_calls("NONE"), should_call=False)
    assert refused.function_correct and refused.arguments_correct
    assert refused.detail == {"should_call": False, "did_call": False, "n_calls": 0}

    called = score_tool_call_relevance(parse_tool_calls("[f(a=1)]"), should_call=False)
    assert not called.function_correct
    assert called.extra_calls == 1


def test_relevance_scores_making_a_call() -> None:
    """Relevance items: the correct behaviour is to call something; WHICH
    function is not scored, because BFCL ships no ground truth for these."""
    from qeval.scoring.tool_calls import parse_tool_calls, score_tool_call_relevance

    called = score_tool_call_relevance(parse_tool_calls("[anything(x=1)]"), should_call=True)
    assert called.function_correct and called.arguments_correct
    silent = score_tool_call_relevance(parse_tool_calls("NONE"), should_call=True)
    assert not silent.function_correct
    assert silent.missing_calls == 1


def test_evaluator_routes_relevance_expectation() -> None:
    from qeval.evaluators import get_evaluator
    from qeval.schemas import Example, GenerationResponse

    def _resp(text: str) -> GenerationResponse:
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

    ex = Example(
        id="x",
        benchmark_id="bfcl-v4",
        messages=[{"role": "user", "content": "q"}],
        expected={"tool_call_expected": False},
    )
    evaluator = get_evaluator("tool_calls")
    assert {o.metric: o.value for o in evaluator.evaluate(ex, _resp("NONE"))}[
        "tool_call_correct"
    ] == 1.0
    assert {o.metric: o.value for o in evaluator.evaluate(ex, _resp("[f(a=1)]"))}[
        "tool_call_correct"
    ] == 0.0
