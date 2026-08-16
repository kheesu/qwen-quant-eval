from frequency import most_common, word_counts


def test_counts_are_case_insensitive():
    assert word_counts("The the THE") == {"the": 3}


def test_punctuation_separates_words():
    assert word_counts("a,b a") == {"a": 2, "b": 1}


def test_digits_count_as_words():
    assert word_counts("room 101 room") == {"room": 2, "101": 1}


def test_empty_text():
    assert word_counts("") == {}


def test_most_common_breaks_ties_alphabetically():
    assert most_common("b a b a") == "a"
