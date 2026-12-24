import numpy as np


def bootstrap_ci(metric, y, p, n_boot=2000, alpha=0.05, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y)))
    stats = np.array([metric(y[i], p[i]) for i in idx])  # resample (y, p) pairs together
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return metric(y, p), float(lo), float(hi)
