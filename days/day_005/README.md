# Day 005: Class weights, GLMs and training schedules

NumPy only, vectorized. `X (n, d)`, `y (n,)`.

1. `ex1_class_weight.py`: sklearn-style "balanced" weights + weighted BCE gradient
2. `ex2_poisson.py`: Poisson regression (log link) by GD
3. `ex3_schedule.py`: warmup + cosine LR schedule, early stopping

`pytest days/day_005 [-k ex2]`
