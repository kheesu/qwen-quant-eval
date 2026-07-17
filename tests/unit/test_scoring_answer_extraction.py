from qeval.scoring.answer_extraction import (
    extract_boxed_answer,
    extract_final_answer_line,
    extract_integer_answer,
    extract_letter_answer,
    normalize_numeric_answer,
)


def test_extract_boxed_answer() -> None:
    assert extract_boxed_answer(r"work work \boxed{42} done") == "42"


def test_extract_boxed_answer_takes_last_occurrence() -> None:
    assert extract_boxed_answer(r"\boxed{1} then \boxed{2}") == "2"


def test_extract_boxed_answer_none_when_absent() -> None:
    assert extract_boxed_answer("no boxed answer here") is None


def test_extract_final_answer_line() -> None:
    assert extract_final_answer_line("reasoning...\nFinal answer: 84") == "84"


def test_extract_integer_answer_prefers_boxed() -> None:
    assert extract_integer_answer(r"blah 7 blah \boxed{42}") == 42


def test_extract_integer_answer_falls_back_to_last_integer() -> None:
    assert extract_integer_answer("the result is 17 after computing 5") == 5


def test_extract_integer_answer_none_when_no_digits() -> None:
    assert extract_integer_answer("no numbers here") is None


def test_extract_letter_answer_prefers_final_answer_line() -> None:
    assert extract_letter_answer("reasoning C is wrong.\nFinal answer: B", num_choices=4) == "B"


def test_extract_letter_answer_falls_back_to_last_valid_letter() -> None:
    assert extract_letter_answer("I think it's A, no wait, C", num_choices=4) == "C"


def test_extract_letter_answer_ignores_out_of_range_letters() -> None:
    # Only A-C are valid for a 3-choice question; "Z" must not be picked up.
    assert extract_letter_answer("Z is not valid but B is", num_choices=3) == "B"


def test_extract_letter_answer_none_when_no_letters() -> None:
    assert extract_letter_answer("no letters mentioned", num_choices=4) is None


def test_normalize_numeric_answer_strips_leading_plus() -> None:
    assert normalize_numeric_answer("+42") == "42"


def test_normalize_numeric_answer_preserves_negative() -> None:
    assert normalize_numeric_answer("-7") == "-7"
