# Day 001 (Mon): Variables, arithmetic and your first functions

## The one idea you need today: functions
A function takes inputs, does something, and **returns** a result:

```python
def add(a, b):
    total = a + b      # a variable holding a value
    return total       # hand the result back to whoever called the function

add(2, 3)              # -> 5
```

Every exercise gives you a function with `raise NotImplementedError` inside.
Replace that line with your code, and use `return`, not `print`: the tests check
what your function returns.

## Exercises
| # | File | What you build |
|---|------|----------------|
| 1 | `ex1_greet.py` | return a greeting string |
| 2 | `ex2_arithmetic.py` | area of a rectangle, Celsius to Fahrenheit |
| 3 | `ex3_division.py` | average, and minutes to hours with `//` and `%` |
| 4 | `ex4_types.py` | turn text into numbers with `int()` and `float()` |

## Run the tests
```bash
pytest days/day_001            # all of today
pytest days/day_001 -k ex1     # only exercise 1
```
A red `F` means a test failed: read the message, it shows what your function
returned and what was expected. Green dots mean you passed.

Cheat sheet: `+ - * /` arithmetic, `//` whole-number division, `%` remainder,
`**` power, `round(x, 2)` rounds to 2 decimals, `type(x)` tells you what x is.
