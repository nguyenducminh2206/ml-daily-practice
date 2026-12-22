# Day 009: Calibration

NumPy only in your code (tests compare to sklearn). `y` in {0,1}, `p` probabilities, `s` raw scores.

1. `ex1_reliability.py`: reliability curve, Brier score, expected calibration error
2. `ex2_platt.py`: Platt scaling (1-D logistic fit on scores) by Newton's method
3. `ex3_isotonic.py`: isotonic regression with pool-adjacent-violators (PAV)

`pytest days/day_009 [-k ex3]`
