"""loo_errors(X, y, ks) -> list of leave-one-out error rates of uniform kNN for each k in ks.
Compute the (n, n) distance matrix once, exclude self (set diagonal to inf), sort neighbours once.
Ties in votes: smallest class label wins.
"""
import numpy as np


def loo_errors(X, y, ks):
    raise NotImplementedError
