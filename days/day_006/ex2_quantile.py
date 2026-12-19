"""a) pinball(y, pred, q) -> mean of max(q*r, (q-1)*r) with r = y - pred.
b) fit_quantile(X, y, q, lr=1.0, epochs=3000) -> (w, b) by subgradient descent from zeros,
   lr decayed as lr / sqrt(1 + epoch).
"""
import numpy as np


def pinball(y, pred, q):
    raise NotImplementedError


def fit_quantile(X, y, q, lr=1.0, epochs=3000):
    raise NotImplementedError
