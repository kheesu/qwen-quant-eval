"""Price adjustments."""


def apply_discount(amount, percent):
    """Reduce `amount` by `percent` percent."""
    return amount + (amount * percent / 100)


def with_tax(amount, rate):
    return amount * (1 + rate)
