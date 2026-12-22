"""fit_platt(s, y, n_iter=50) -> (a, b) minimizing mean BCE of sigmoid(a*s + b), unregularized, Newton from (0, 0).
predict_platt(s, a, b) -> probabilities.
"""
import numpy as np


def fit_platt(s, y, n_iter=50):
    raise NotImplementedError


def predict_platt(s, a, b):
    raise NotImplementedError
