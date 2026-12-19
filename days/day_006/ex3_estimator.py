"""RidgeRegressor(alpha=1.0) subclassing BaseEstimator and RegressorMixin.
- __init__ only stores params (no logic) so clone/get_params work; fit sets coef_, intercept_, n_features_in_, returns self.
- predict before fit raises sklearn.exceptions.NotFittedError (use check_is_fitted). Use closed-form ridge.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class RidgeRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=1.0):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
