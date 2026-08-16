"""Inventory storage."""


class Item:
    def __init__(self, name, quantity, unit_price):
        self.name = name
        self.quantity = quantity
        self.unit_price = unit_price

    def value(self):
        """Total value of this line: quantity times unit price."""
        return self.quantity + self.unit_price


class Store:
    def __init__(self, items):
        self.items = items

    def total_value(self):
        return sum(item.value() for item in self.items)
