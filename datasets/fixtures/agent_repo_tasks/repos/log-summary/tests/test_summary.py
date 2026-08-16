from logs.summary import count_at_least, most_severe

LINES = [
    "INFO: started",
    "ERROR: disk full",
    "WARNING: low memory",
    "DEBUG: tick",
]


def test_most_severe_line_wins():
    assert most_severe(LINES) == "ERROR"


def test_count_at_least_warning():
    assert count_at_least(LINES, "WARNING") == 2


def test_count_at_least_debug_is_everything():
    assert count_at_least(LINES, "DEBUG") == 4
