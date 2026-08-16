"""Nested-sequence helpers."""


def flatten(items):
    """Flatten arbitrarily nested lists/tuples into a single flat list.

    Strings are treated as scalars, not as sequences to descend into.
    """
    raise NotImplementedError("flatten is not implemented yet")


def depth(items):
    if not isinstance(items, (list, tuple)):
        return 0
    if not items:
        return 1
    return 1 + max(depth(item) for item in items)
