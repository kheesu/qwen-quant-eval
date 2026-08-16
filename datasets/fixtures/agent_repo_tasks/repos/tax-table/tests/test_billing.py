from billing import invoice_total, tax_for


def test_standard_band_is_ten_percent():
    # A 100.00 invoice at the standard band totals 110.00.
    assert invoice_total(100.00) == 110.00


def test_standard_tax_amount():
    assert tax_for(200.00) == 20.00


def test_reduced_band_unchanged():
    assert tax_for(100.00, "reduced") == 5.00


def test_zero_band():
    assert invoice_total(50.00, "zero") == 50.00
