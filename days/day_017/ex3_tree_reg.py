"""TreeRegressor(max_depth=None, min_samples_split=2): same node arrays as ex1; value = leaf mean, impurity = MSE.
fit(X, y) -> self, predict(X).
"""
import numpy as np


class TreeRegressor:
    def __init__(self, max_depth=None, min_samples_split=2):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
