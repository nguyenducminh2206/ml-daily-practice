# Day 019: Gradient boosting from scratch

NumPy + your Day 17 `TreeRegressor` (tests compare to sklearn's GradientBoosting*).

1. `ex1_gbr.py`: gradient boosting regressor (squared loss)
2. `ex2_gbc.py`: binary boosting with log loss and Newton leaf values
3. `ex3_staged.py`: staged predictions + pick the best number of trees on validation

`pytest days/day_019 [-k ex2]`
