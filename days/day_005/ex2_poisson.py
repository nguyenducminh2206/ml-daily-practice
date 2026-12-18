"""fit_poisson(X, y, lr=0.05, epochs=3000) -> (w, b); rate = exp(X@w + b).
Minimize mean(rate - y*log(rate)) by full-batch GD from w=0, b=log(mean(y)).
Hint: grad wrt the linear predictor is (rate - y) / n.
"""
import numpy as np


def fit_poisson(X: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 3000):
    raise NotImplementedError
