"""Word frequency counting."""


def word_counts(text):
    """Count words in `text`, case-insensitively.

    Words are runs of letters and digits; punctuation separates words.
    Returns a dict mapping word to count.
    """
    raise NotImplementedError("word_counts is not implemented yet")


def most_common(text):
    """The single most frequent word. Ties break alphabetically."""
    counts = word_counts(text)
    return min(sorted(counts), key=lambda word: -counts[word])
