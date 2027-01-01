"""GBRegressor(n_estimators=100, lr=0.1, max_depth=3): init = mean(y); each round fit a TreeRegressor to residuals y - F.
fit(X, y) -> self (store init_ and trees_), predict(X).
"""
import numpy as np


class GBRegressor:
    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
