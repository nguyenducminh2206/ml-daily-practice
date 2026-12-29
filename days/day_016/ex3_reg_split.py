"""best_reg_split(X, y) -> (feature, threshold, gain), gain = MSE(parent) - weighted MSE(children).
Use prefix sums of y and y^2 so each feature is O(n log n). Same threshold rules as ex2.
"""
import numpy as np


def best_reg_split(X, y):
    raise NotImplementedError
