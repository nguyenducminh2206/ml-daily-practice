"""bootstrap(n, n_samples, seed) -> (idx (n_samples, n) ints, oob (n_samples, n) bool), using default_rng(seed).
oob[b, i] is True when row i is not in sample b.
"""
import numpy as np


def bootstrap(n, n_samples, seed=0):
    raise NotImplementedError
