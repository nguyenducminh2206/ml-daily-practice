"""
Exercise 1: StandardScaler without leakage

Implement a class with:
  fit(X)            -> self; store column means in self.mean_ and stds in self.scale_
  transform(X)      -> (X - mean_) / scale_       (raise RuntimeError if not fitted)
  fit_transform(X)  -> fit then transform
  inverse_transform(Z) -> back to original units

Rules
  - Use the population std (ddof=0), like sklearn.
  - A constant column has std 0: use scale 1.0 for it so you never divide by zero.
  - transform must not modify its input array.

The test also checks you fit on train only: a scaler fit on train and applied to
test must NOT give test a mean of exactly 0.

Hints
  1. X.mean(axis=0), X.std(axis=0).
  2. np.where(std == 0, 1.0, std).
  3. Track fitted state with `self.mean_ = None` in __init__.
"""
import numpy as np


class StandardScaler:
    def __init__(self):
        raise NotImplementedError

    def fit(self, X: np.ndarray) -> "StandardScaler":
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError
