from textparser import token_count


def test_tokenize_splits_on_separators():
    # Imported inside the test on purpose: until the module is created this is
    # an ordinary test failure, not a collection error that stops the whole run.
    from textparser.tokens import tokenize

    assert tokenize("a b,c") == ["a", "b", "c"]


def test_tokenize_ignores_empty_runs():
    from textparser.tokens import tokenize

    assert tokenize("  a   b  ") == ["a", "b"]


def test_separators_are_exposed():
    from textparser.tokens import SEPARATORS

    assert "," in SEPARATORS


def test_package_level_helper_still_works():
    # The old entry point must keep working for existing callers.
    assert token_count("a b c") == 3
