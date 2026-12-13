"""
Exercise 4: Closed-form ridge regression

fit_ridge(X, y, alpha) -> (w, b)
  minimizes  mean((X @ w + b - y) ** 2) * n  +  alpha * ||w||^2
  i.e. sum of squared errors + alpha * ||w||^2, the same objective as sklearn's Ridge.
  The intercept b is NOT penalized.

Rules
  - Don't call np.linalg.inv: use np.linalg.solve (more stable, faster).
  - alpha=0 must match ordinary least squares (tests compare to np.linalg.lstsq).

Hints
  1. Not penalizing b is easiest by centering: Xc = X - X.mean(0), yc = y - y.mean().
  2. Then w = solve(Xc.T @ Xc + alpha * I, Xc.T @ yc).
  3. Recover b = y.mean() - X.mean(0) @ w.

Think about (not tested): why does adding alpha*I fix a singular X.T @ X, e.g. with
two identical columns? The test with duplicated columns shows it.
"""
import numpy as np


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float):
    raise NotImplementedError
