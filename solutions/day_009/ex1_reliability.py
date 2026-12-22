import numpy as np


def _bins(p, n_bins):
    edges = np.linspace(0, 1, n_bins + 1)
    return np.searchsorted(edges[1:-1], p, side="right")


def reliability(y, p, n_bins=10):
    b = _bins(p, n_bins)
    cnt = np.bincount(b, minlength=n_bins)
    nz = cnt > 0
    return (np.bincount(b, y, n_bins)[nz] / cnt[nz], np.bincount(b, p, n_bins)[nz] / cnt[nz])


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, n_bins=10):
    b = _bins(p, n_bins)
    cnt = np.bincount(b, minlength=n_bins)
    gap = np.abs(np.bincount(b, y, n_bins) - np.bincount(b, p, n_bins))  # n_b * |mean y - mean p|
    return float(gap.sum() / len(y))
