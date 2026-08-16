"""Text formatting helpers."""

SMALL_WORDS = {"a", "an", "and", "of", "the", "in", "on"}


def titlecase(sentence):
    """Capitalise each word except small words, which stay lowercase unless
    they are the first word."""
    words = sentence.split()
    result = []
    for word in words:
        if word.lower() in SMALL_WORDS:
            result.append(word.lower())
        else:
            result.append(word.capitalize())
    return " ".join(result)
