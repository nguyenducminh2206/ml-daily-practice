# Day 003: L1, robust losses and choosing alpha

NumPy only, vectorized. `X (n, d)`, `y (n,)`, `w (d,)`, `b` float.

1. `ex1_lasso.py`: lasso via coordinate descent (soft-thresholding)
2. `ex2_huber.py`: Huber loss + gradient, robust regression by GD
3. `ex3_cv_alpha.py`: k-fold splits + pick ridge alpha by CV

`pytest days/day_003 [-k ex2]`
