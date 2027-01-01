"""a) staged_predict(model, X) -> (n_estimators, n) predictions after 1..M trees of a fitted ex1 GBRegressor; O(M*n), no refits.
b) best_n_trees(model, X_val, y_val) -> (m, val_mse_curve): m = 1-based number of trees with lowest val MSE.
"""
import numpy as np


def staged_predict(model, X):
    raise NotImplementedError


def best_n_trees(model, X_val, y_val):
    raise NotImplementedError
