"""fit_ridge(X, y, alpha) -> (w, b), minimizing SSE + alpha*||w||^2 (sklearn Ridge).
- Intercept not penalized. Use np.linalg.solve, not inv.
Hint: center X and y first.
"""
import numpy as np


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float):
    raise NotImplementedError
