"""permutation_importance(predict, X, y, metric, n_repeats=5, seed=0) -> (mean, std) arrays of shape (d,).
Importance = metric(y, predict(X)) - metric(y, predict(X with column j shuffled)). Don't mutate X.
"""
import numpy as np


def permutation_importance(predict, X, y, metric, n_repeats=5, seed=0):
    raise NotImplementedError
