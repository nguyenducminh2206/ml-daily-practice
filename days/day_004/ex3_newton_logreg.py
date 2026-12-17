"""fit_newton(X, y, lam=0.0, n_iter=20) -> (w, b) minimizing mean BCE + lam/2*||w||^2 (b not penalized).
Newton step on theta = [w, b]: theta -= H^-1 g, H = A.T @ diag(p(1-p)) @ A / n + lam*I (no lam on b).
Use np.linalg.solve.
"""
import numpy as np


def fit_newton(X: np.ndarray, y: np.ndarray, lam: float = 0.0, n_iter: int = 20):
    raise NotImplementedError
