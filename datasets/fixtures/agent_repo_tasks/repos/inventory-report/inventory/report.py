"""Human-readable inventory reporting."""

from inventory.store import Store


def summary_line(store):
    return f"{len(store.items)} items worth {store.total_value():.2f}"


def build_store(rows):
    from inventory.store import Item

    return Store([Item(*row) for row in rows])
