"""a) kfold_indices(n, k, seed=0) -> list of k (train_idx, val_idx); shuffled once, folds differ in size by <= 1.
b) select_alpha(X, y, alphas, k=5, seed=0) -> (best_alpha, mean_val_mse list aligned with alphas).
Use closed-form ridge (Day 1 ex4), fit on train folds only.
"""
import numpy as np


def kfold_indices(n: int, k: int, seed: int = 0):
    raise NotImplementedError


def select_alpha(X, y, alphas, k=5, seed=0):
    raise NotImplementedError
