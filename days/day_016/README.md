# Day 016: Decision tree splits

NumPy only in your code (tests compare to sklearn stumps). `X (n, d)`, `y (n,)`.

1. `ex1_impurity.py`: Gini and entropy from class counts (vectorized over many nodes)
2. `ex2_clf_split.py`: best classification split over all features, one sort per feature
3. `ex3_reg_split.py`: best regression split (MSE) with prefix sums

`pytest days/day_016 [-k ex2]`
