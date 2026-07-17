from qeval.scoring.constraints import (
    check_all_constraints,
    check_char_length_band,
    check_forbidden_words,
    check_list_item_count,
    check_prefix_suffix,
    check_required_script,
)


def test_required_script_han_detects_chinese() -> None:
    assert check_required_script("你好世界", "han").passed


def test_required_script_han_rejects_latin_only() -> None:
    assert not check_required_script("hello world", "han").passed


def test_required_script_hangul_detects_korean() -> None:
    assert check_required_script("안녕하세요", "hangul").passed


def test_required_script_unknown_script_fails_closed() -> None:
    assert not check_required_script("text", "klingon").passed


def test_forbidden_words_detects_presence() -> None:
    assert not check_forbidden_words("it will rain today", ["rain"]).passed


def test_forbidden_words_passes_when_absent() -> None:
    assert check_forbidden_words("it is sunny today", ["rain"]).passed


def test_list_item_count_exact_match() -> None:
    text = "- apple\n- banana\n- cherry"
    assert check_list_item_count(text, 3).passed


def test_list_item_count_wrong_count() -> None:
    text = "- apple\n- banana"
    assert not check_list_item_count(text, 3).passed


def test_prefix_suffix_both_satisfied() -> None:
    assert check_prefix_suffix("Report: all good. Done.", "Report:", "Done.").passed


def test_prefix_suffix_missing_prefix() -> None:
    assert not check_prefix_suffix("all good.", "Report:", None).passed


def test_char_length_band_within_range() -> None:
    assert check_char_length_band("x" * 30, 20, 60).passed


def test_char_length_band_outside_range() -> None:
    assert not check_char_length_band("x" * 5, 20, 60).passed


def test_check_all_constraints_aggregates_multiple() -> None:
    results = check_all_constraints(
        "你好世界",
        [
            {"type": "required_script", "script": "han"},
            {"type": "char_length_band", "min_chars": 1, "max_chars": 10},
        ],
    )
    assert len(results) == 2
    assert all(r.passed for r in results)


def test_check_all_constraints_unknown_type_fails_closed() -> None:
    results = check_all_constraints("text", [{"type": "not_a_real_constraint"}])
    assert not results[0].passed
