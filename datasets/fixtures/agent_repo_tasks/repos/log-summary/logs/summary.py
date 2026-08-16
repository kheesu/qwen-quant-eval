"""Log summarisation."""

from logs.parser import level_of, severity


def most_severe(lines):
    """Return the level name of the most severe line."""
    return min((level_of(line) for line in lines), key=severity)


def count_at_least(lines, level):
    threshold = severity(level)
    return sum(1 for line in lines if severity(level_of(line)) >= threshold)
