import numpy as np


def _probs(counts):
    counts = np.asarray(counts, float)
    n = counts.sum(-1, keepdims=True)
    return np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)


def gini(counts):
    p = _probs(counts)
    return np.where(np.asarray(counts).sum(-1) > 0, 1 - (p ** 2).sum(-1), 0.0)


def entropy(counts):
    p = _probs(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0.0).sum(-1)
