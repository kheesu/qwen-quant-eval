from shop.cart import Cart


def test_discount_reduces_the_total():
    cart = Cart([(100.0, 1)], discount_percent=10)
    assert cart.total() == 90.0


def test_no_discount():
    assert Cart([(50.0, 2)]).total() == 100.0


def test_discount_then_tax():
    cart = Cart([(200.0, 1)], discount_percent=50)
    assert cart.total(tax_rate=0.10) == 110.0
