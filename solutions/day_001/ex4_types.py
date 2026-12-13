def add_strings(a, b):
    return int(a) + int(b)


def total_price(price_text, quantity):
    return round(float(price_text) * quantity, 2)
    # Floats can't store 0.99 exactly; real money code uses decimal.Decimal.
