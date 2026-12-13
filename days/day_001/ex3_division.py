"""
Exercise 3: Averages and whole-number division

a) `average_of_three(a, b, c)` returns the mean of three numbers.
     average_of_three(1, 2, 3)  -> 2.0
     average_of_three(4, 4, 5)  -> 4.333...   (the test allows tiny rounding differences)

b) `minutes_to_hours(minutes)` returns TWO values: full hours and leftover minutes.
     minutes_to_hours(135)  -> (2, 15)
     minutes_to_hours(60)   -> (1, 0)
     minutes_to_hours(45)   -> (0, 45)

Hints (one at a time)
  1. Average = sum divided by how many. Watch the brackets: (a + b + c) / 3.
  2. 135 // 60 is 2 (how many whole 60s fit), 135 % 60 is 15 (what's left over).
  3. Return two values with a comma:  return hours, mins   (Python packs them into a tuple)
"""


def average_of_three(a, b, c):
    raise NotImplementedError


def minutes_to_hours(minutes):
    raise NotImplementedError
