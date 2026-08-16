"""Log line parsing."""

# Severity ordering, least to most severe.
LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def level_of(line):
    """Return the severity level name from a line like 'ERROR: disk full'."""
    return line.split(":", 1)[0].strip()


def severity(level):
    """Numeric severity: higher is more severe."""
    return LEVELS.index(level)
