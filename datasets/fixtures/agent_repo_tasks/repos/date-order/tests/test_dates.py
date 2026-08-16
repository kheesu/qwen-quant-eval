from dates import is_before, parse_iso


def test_parse_returns_year_month_day():
    assert parse_iso("2026-08-15") == (2026, 8, 15)


def test_ordering_across_months():
    assert is_before("2026-03-31", "2026-04-01") is True


def test_ordering_same_month():
    assert is_before("2026-08-01", "2026-08-15") is True
