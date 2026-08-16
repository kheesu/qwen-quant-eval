from text_format import titlecase


def test_first_word_is_always_capitalised():
    assert titlecase("the wind in the willows") == "The Wind in the Willows"


def test_ordinary_words():
    assert titlecase("hello world") == "Hello World"


def test_empty_string():
    assert titlecase("") == ""
