import pytest

from practice import load

ex1 = load("day_001", "ex1_greet")
ex2 = load("day_001", "ex2_arithmetic")
ex3 = load("day_001", "ex3_division")
ex4 = load("day_001", "ex4_types")


# ---------------------------------------------------------------- ex1
@pytest.mark.parametrize("name, expected", [("Minh", "Hello, Minh!"), ("Ada", "Hello, Ada!"), ("", "Hello, !")])
def test_ex1_greet(name, expected):
    assert ex1.greet(name) == expected


# ---------------------------------------------------------------- ex2
@pytest.mark.parametrize("w, h, expected", [(3, 4, 12), (2.5, 2, 5.0), (0, 10, 0)])
def test_ex2_rectangle_area(w, h, expected):
    assert ex2.rectangle_area(w, h) == expected


@pytest.mark.parametrize("c, f", [(0, 32), (100, 212), (-40, -40), (37, 98.6)])
def test_ex2_celsius_to_fahrenheit(c, f):
    assert ex2.celsius_to_fahrenheit(c) == pytest.approx(f)


# ---------------------------------------------------------------- ex3
@pytest.mark.parametrize("a, b, c, expected", [(1, 2, 3, 2.0), (4, 4, 5, 13 / 3), (-3, 0, 3, 0.0)])
def test_ex3_average_of_three(a, b, c, expected):
    assert ex3.average_of_three(a, b, c) == pytest.approx(expected)


@pytest.mark.parametrize("minutes, expected", [(135, (2, 15)), (60, (1, 0)), (45, (0, 45)), (0, (0, 0))])
def test_ex3_minutes_to_hours(minutes, expected):
    assert ex3.minutes_to_hours(minutes) == expected


# ---------------------------------------------------------------- ex4
@pytest.mark.parametrize("a, b, expected", [("2", "3", 5), ("10", "-4", 6), ("0", "0", 0)])
def test_ex4_add_strings(a, b, expected):
    result = ex4.add_strings(a, b)
    assert result == expected
    assert isinstance(result, int), "return a number, not text"


@pytest.mark.parametrize("price, qty, expected", [("2.50", 4, 10.0), ("0.99", 3, 2.97), ("19.99", 1, 19.99)])
def test_ex4_total_price(price, qty, expected):
    assert ex4.total_price(price, qty) == expected
