"""
Exercise 4: Text to numbers

Data often arrives as text (from a file or a form), so "3" is not yet the number 3.

a) `add_strings(a, b)` gets two whole numbers written as text and returns their sum as a number.
     add_strings("2", "3")    -> 5          (not "23"!)
     add_strings("10", "-4")  -> 6

b) `total_price(price_text, quantity)` gets a price as text and a quantity (a number),
   and returns the total rounded to 2 decimals.
     total_price("2.50", 4)   -> 10.0
     total_price("0.99", 3)   -> 2.97

Hints (one at a time)
  1. "2" + "3" gives "23" because + glues strings. Convert first.
  2. int("2") gives the whole number 2; float("2.50") gives the decimal 2.5.
  3. 0.99 * 3 is 2.9699999999999998 on a computer; round(x, 2) fixes that.

Why it matters: almost every dataset you load in ML starts as text that has to be converted.
"""


def add_strings(a, b):
    raise NotImplementedError


def total_price(price_text, quantity):
    raise NotImplementedError
