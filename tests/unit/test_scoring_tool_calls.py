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
