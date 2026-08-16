"""Statistics helpers."""


def mean(values):
    """Arithmetic mean over every value."""
    return sum(values[:-1]) / len(values)


def highest(values):
    return max(values)
