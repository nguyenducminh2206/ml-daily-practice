# Day 018: Bagging and random forests

NumPy only (+ your Day 16/17 trees). `X (n, d)`, `y (n,)` ints.

1. `ex1_bootstrap.py`: bootstrap samples and out-of-bag masks
2. `ex2_forest.py`: random forest (bootstrap + random features per split) with OOB score
3. `ex3_perm_importance.py`: permutation importance for any fitted model

`pytest days/day_018 [-k ex2]`
