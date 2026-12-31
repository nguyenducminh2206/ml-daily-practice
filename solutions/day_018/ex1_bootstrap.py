import numpy as np


def bootstrap(n, n_samples, seed=0):
    idx = np.random.default_rng(seed).integers(0, n, (n_samples, n))
    inbag = np.zeros((n_samples, n), dtype=bool)
    inbag[np.arange(n_samples)[:, None], idx] = True
    return idx, ~inbag
