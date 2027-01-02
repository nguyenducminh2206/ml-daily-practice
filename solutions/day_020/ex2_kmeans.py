import numpy as np


def _assign(X, C):
    D = (X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * X @ C.T
    return D.argmin(1)


def kmeans(X, init, max_iter=300, tol=1e-10):
    C = np.array(init, float)
    k = len(C)
    for it in range(1, max_iter + 1):
        labels = _assign(X, C)
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(C)
        np.add.at(sums, labels, X)
        new = np.where(counts[:, None] > 0, sums / np.maximum(counts, 1)[:, None], C)
        shift = ((new - C) ** 2).sum()
        C = new
        if shift <= tol:
            break
    labels = _assign(X, C)
    return C, labels, float(((X - C[labels]) ** 2).sum()), it
