import numpy as np


def paired_permutation_pvalue(y, pa, pb, n_perm=10000, seed=0):
    d = (pa == y).astype(float) - (pb == y)
    obs = abs(d.mean())
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs(signs @ d / len(d))
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))
