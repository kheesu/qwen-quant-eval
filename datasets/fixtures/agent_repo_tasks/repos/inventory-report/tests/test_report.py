from inventory.report import build_store, summary_line


def test_summary_reports_total_value():
    store = build_store([("bolt", 10, 0.50), ("nut", 4, 0.25)])
    assert summary_line(store) == "2 items worth 6.00"


def test_single_item():
    store = build_store([("washer", 3, 2.00)])
    assert summary_line(store) == "1 items worth 6.00"
