"""fit_weighted_ridge(X, y, alpha, sw) -> (w, b) minimizing sum(sw*(Xw + b - y)^2) + alpha*||w||^2 (sklearn Ridge sample_weight).
Hint: center with weighted means; b not penalized.
"""
import numpy as np


def fit_weighted_ridge(X, y, alpha, sw):
    raise NotImplementedError
