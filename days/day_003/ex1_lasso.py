"""a) soft_threshold(z, t) = sign(z) * max(|z| - t, 0), vectorized.
b) fit_lasso(X, y, alpha, n_iter=200) -> (w, b), minimizing 1/(2n)||y - Xw - b||^2 + alpha*||w||_1 (sklearn Lasso).
Coordinate descent from zeros; b not penalized (center X, y). Hint: w_j = S(X_j.r_j / n, alpha) / (X_j.X_j / n).
"""
import numpy as np


def soft_threshold(z, t):
    raise NotImplementedError


def fit_lasso(X: np.ndarray, y: np.ndarray, alpha: float, n_iter: int = 200):
    raise NotImplementedError
