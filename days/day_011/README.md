# Day 011: Is model B really better? Uncertainty in evaluation

NumPy only in your code (tests use scipy as reference). `y` labels, `pa`, `pb` predictions of two models.

1. `ex1_bootstrap.py`: vectorized bootstrap percentile CI for any metric
2. `ex2_permutation.py`: paired sign-flip permutation test for an accuracy difference
3. `ex3_mcnemar.py`: exact McNemar test from the 2x2 disagreement table

`pytest days/day_011 [-k ex2]`
