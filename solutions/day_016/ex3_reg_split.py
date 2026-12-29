import numpy as np


def best_reg_split(X, y):
    n = len(y)
    parent = y.var()
    best = (None, None, 0.0)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="mergesort")
        xs, ys = X[order, j], y[order]
        s, s2 = np.cumsum(ys)[:-1], np.cumsum(ys ** 2)[:-1]
        nl = np.arange(1, n)
        nr = n - nl
        sr, s2r = ys.sum() - s, (ys ** 2).sum() - s2
        sse = (s2 - s ** 2 / nl) + (s2r - sr ** 2 / nr)  # within-child sum of squares
        gain = np.where(xs[1:] > xs[:-1], parent - sse / n, -np.inf)
        i = int(np.argmax(gain))
        if gain[i] > best[2] + 1e-12:
            best = (j, float((xs[i] + xs[i + 1]) / 2), float(gain[i]))
    return best
