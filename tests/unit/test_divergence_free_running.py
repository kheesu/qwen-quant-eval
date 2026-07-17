from qeval.divergence.free_running import (
    final_answer_agreement,
    first_sentence_divergence,
    first_token_mismatch,
    longest_common_prefix_chars,
    longest_common_prefix_tokens,
)


def test_longest_common_prefix_tokens_full_match() -> None:
    d = longest_common_prefix_tokens("1 2 3", "1 2 3")
    assert d.match_ratio == 1.0
    assert d.first_divergent_index is None


def test_longest_common_prefix_tokens_partial_match() -> None:
    d = longest_common_prefix_tokens("1 2 3 4", "1 2 9 4")
    assert d.common_prefix_len == 2
    assert d.first_divergent_index == 2
    assert 0 < d.match_ratio < 1


def test_longest_common_prefix_tokens_empty_vs_empty() -> None:
    d = longest_common_prefix_tokens("", "")
    assert d.match_ratio == 1.0


def test_longest_common_prefix_chars() -> None:
    d = longest_common_prefix_chars("hello world", "hello there")
    assert d.common_prefix_len == 6


def test_first_token_mismatch_true() -> None:
    assert first_token_mismatch("cat sat", "dog sat")


def test_first_token_mismatch_false() -> None:
    assert not first_token_mismatch("cat sat", "cat ran")


def test_first_sentence_divergence_finds_index() -> None:
    a = "One. Two. Three."
    b = "One. Deux. Three."
    assert first_sentence_divergence(a, b) == 1


def test_first_sentence_divergence_none_when_equal() -> None:
    assert first_sentence_divergence("One. Two.", "One. Two.") is None


def test_final_answer_agreement_case_insensitive() -> None:
    assert final_answer_agreement("  Paris  ", "paris")
    assert not final_answer_agreement("Paris", "London")
