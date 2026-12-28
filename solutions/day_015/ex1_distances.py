import numpy as np


def sq_euclidean(Q, X):
    D = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Q @ X.T
    return np.maximum(D, 0)  # rounding can make it slightly negative


def cosine_distance(Q, X):
    qn, xn = np.linalg.norm(Q, axis=1), np.linalg.norm(X, axis=1)
    denom = qn[:, None] * xn[None]
    sim = np.divide(Q @ X.T, denom, out=np.zeros((len(Q), len(X))), where=denom > 0)
    return 1 - sim
