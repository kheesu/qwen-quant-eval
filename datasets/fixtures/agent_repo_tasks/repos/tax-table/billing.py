"""Invoice totals driven by the rates table."""

import json
from pathlib import Path

RATES_PATH = Path(__file__).with_name("rates.json")


def load_rates():
    return json.loads(RATES_PATH.read_text())


def tax_for(amount, band="standard"):
    return round(amount * load_rates()[band], 2)


def invoice_total(amount, band="standard"):
    return round(amount + tax_for(amount, band), 2)
