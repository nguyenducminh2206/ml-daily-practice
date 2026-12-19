import numpy as np


def pinball(y, pred, q):
    r = y - pred
    return float(np.mean(np.maximum(q * r, (q - 1) * r)))


def fit_quantile(X, y, q, lr=1.0, epochs=3000):
    n = len(y)
    w, b = np.zeros(X.shape[1]), 0.0
    for e in range(epochs):
        r = y - (X @ w + b)
        g = np.where(r > 0, -q, 1 - q) / n  # subgradient wrt prediction
        step = lr / np.sqrt(1 + e)
        w -= step * X.T @ g
        b -= step * g.sum()
    return w, b
