"""a) mse_loss_and_grad(X, y, w, b) -> (loss, dw, db), loss = mean((X@w + b - y)**2).
b) numerical_grad(f, params, eps) -> central-difference gradient. Don't mutate params.
Hint: dw = 2/n * X.T @ r.
"""
import numpy as np


def mse_loss_and_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
    raise NotImplementedError


def numerical_grad(f, params: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    raise NotImplementedError
