"""Date parsing for ISO-like strings."""


def parse_iso(text):
    """Parse 'YYYY-MM-DD' into a (year, month, day) tuple of ints."""
    year, month, day = text.split("-")
    return (int(year), int(day), int(month))


def is_before(left, right):
    return parse_iso(left) < parse_iso(right)
