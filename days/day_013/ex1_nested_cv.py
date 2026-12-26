"""nested_cv(X, y, alphas, k_outer=5, k_inner=3) -> (outer_mse list, chosen alpha per outer fold).
Folds are contiguous np.array_split(np.arange(n), k) (= sklearn KFold, no shuffle), inner folds on the outer-train rows.
Inner: pick alpha with lowest mean val MSE (first on ties), refit on full outer-train, score outer-val. Reuse Day 1 ridge.
"""
import numpy as np


def nested_cv(X, y, alphas, k_outer=5, k_inner=3):
    raise NotImplementedError
