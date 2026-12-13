"""
Exercise 2: MSE loss, analytic gradient, numerical gradient check

a) mse_loss_and_grad(X, y, w, b) -> (loss, dw, db)
     pred = X @ w + b
     loss = mean((pred - y) ** 2)
     dw   = d loss / d w   shape (d,)
     db   = d loss / d b   float
   Fully vectorized.

b) numerical_grad(f, params, eps=1e-6) -> array like params
     Central differences: (f(p + eps*e_i) - f(p - eps*e_i)) / (2*eps) for each coordinate i.
     f takes a 1-D array and returns a float. Don't mutate `params`.

The tests check (a) against (b): that's how you debug any hand-written gradient.

Hints
  1. Let r = pred - y. Then loss = mean(r**2).
  2. dw = (2/n) * X.T @ r,   db = (2/n) * sum(r).
  3. For (b): copy params, nudge one entry up, evaluate, nudge down, evaluate.
"""
import numpy as np


def mse_loss_and_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
    raise NotImplementedError


def numerical_grad(f, params: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    raise NotImplementedError
