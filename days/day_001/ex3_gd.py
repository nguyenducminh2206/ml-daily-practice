"""fit_gd(X, y, lr, epochs, batch_size=None, seed=0) -> (w, b, history)
- Init zeros. batch_size=None: full batch; else shuffle each epoch with one default_rng(seed).
- history: full-data MSE after each epoch.
"""
import numpy as np


def fit_gd(X, y, lr=0.1, epochs=200, batch_size=None, seed=0):
    raise NotImplementedError
