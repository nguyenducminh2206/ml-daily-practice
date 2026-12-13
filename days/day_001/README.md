# Day 001 (Mon, week 1): Linear regression from scratch

NumPy only, no scikit-learn. Everything is vectorized: no Python loops over samples.
Shapes: `X` is `(n, d)`, `y` is `(n,)`, `w` is `(d,)`, `b` is a float.

| # | File | What you build | Why it matters |
|---|------|----------------|----------------|
| 1 | `ex1_scaler.py` | a `StandardScaler` with fit/transform | the classic leakage bug is fitting it on all data |
| 2 | `ex2_mse_grad.py` | MSE loss and its gradients, plus a numerical gradient check | every training loop is "loss + gradient"; grad-checking is how you debug it |
| 3 | `ex3_gd.py` | batch and mini-batch gradient descent | the optimizer loop behind everything from here to transformers |
| 4 | `ex4_ridge.py` | closed-form ridge regression, intercept not penalized | interview favourite, and a reference to sanity-check GD against |

Run: `pytest days/day_001` (or `-k ex2` for one exercise). Target: about 45 to 60 minutes.
