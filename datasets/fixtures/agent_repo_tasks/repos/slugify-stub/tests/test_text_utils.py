from text_utils import slugify, truncate


def test_lowercases_and_hyphenates():
    assert slugify("Hello World") == "hello-world"


def test_collapses_runs_of_punctuation():
    assert slugify("a -- b") == "a-b"


def test_strips_leading_and_trailing_hyphens():
    assert slugify("  !Wow!  ") == "wow"


def test_digits_are_kept():
    assert slugify("Room 101") == "room-101"


def test_truncate_still_works():
    assert truncate("abcdef", 4) == "abc…"
