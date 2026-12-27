"""a) nll(Z, y, T) -> mean cross-entropy of softmax(Z / T).
b) fit_temperature(Z, y) -> T > 0 minimizing nll. Optimize log T by Newton or a 1-D search; |dNLL/dT| < 1e-6 at the end.
"""
import numpy as np


def nll(Z, y, T):
    raise NotImplementedError


def fit_temperature(Z, y):
    raise NotImplementedError
