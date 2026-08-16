"""Inclusive integer range helpers."""


def sum_between(low, high):
    """Sum every integer from `low` to `high`, inclusive of both ends."""
    return sum(range(low, high))


def count_between(low, high):
    """Count every integer from `low` to `high`, inclusive of both ends."""
    return len(range(low, high + 1))
