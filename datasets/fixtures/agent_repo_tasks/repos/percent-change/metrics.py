"""Reporting metrics."""


def percent_change(old, new):
    """Percent change from `old` to `new`, relative to the ORIGINAL value.

    Going from 100 to 150 is a 50% increase.
    """
    return (new - old) / new * 100


def is_improvement(old, new):
    return percent_change(old, new) > 0
