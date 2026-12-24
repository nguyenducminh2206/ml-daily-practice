"""bootstrap_ci(metric, y, p, n_boot=2000, alpha=0.05, seed=0) -> (point, lo, hi).
metric(y, p) -> float. Resample indices with default_rng(seed).integers(0, n, (n_boot, n)); percentile CI via np.quantile.
"""
import numpy as np


def bootstrap_ci(metric, y, p, n_boot=2000, alpha=0.05, seed=0):
    raise NotImplementedError
