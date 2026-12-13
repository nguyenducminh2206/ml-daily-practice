# Day 001: Linear regression from scratch

NumPy only, vectorized. `X (n, d)`, `y (n,)`, `w (d,)`, `b` float.

1. `ex1_scaler.py`: StandardScaler (fit/transform, no leakage)
2. `ex2_mse_grad.py`: MSE gradients + numerical grad check
3. `ex3_gd.py`: full-batch and mini-batch GD
4. `ex4_ridge.py`: closed-form ridge, intercept not penalized

`pytest days/day_001 [-k ex2]`
