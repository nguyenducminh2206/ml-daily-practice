import numpy as np


def balanced_weights(y):
    classes, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    return (len(y) / (len(classes) * counts))[inv]


def weighted_bce(X, y, w, b, sw):
    z = X @ w + b
    loss = np.sum(sw * (np.logaddexp(0, z) - y * z)) / sw.sum()
    p = 0.5 * (1 + np.tanh(z / 2))  # stable sigmoid
    g = sw * (p - y) / sw.sum()
    return float(loss), X.T @ g, float(g.sum())
