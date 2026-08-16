"""Shopping cart totals."""

from shop.pricing import apply_discount, with_tax


class Cart:
    def __init__(self, lines, discount_percent=0):
        self.lines = lines
        self.discount_percent = discount_percent

    def subtotal(self):
        return sum(price * qty for price, qty in self.lines)

    def total(self, tax_rate=0.0):
        discounted = apply_discount(self.subtotal(), self.discount_percent)
        return round(with_tax(discounted, tax_rate), 2)
