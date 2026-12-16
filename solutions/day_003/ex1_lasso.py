import numpy as np


def soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def fit_lasso(X, y, alpha, n_iter=200):
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    n, d = X.shape
    w = np.zeros(d)
    col_sq = (Xc ** 2).sum(0) / n
    r = yc.copy()  # residual, updated incrementally
    for _ in range(n_iter):
        for j in range(d):
            r += Xc[:, j] * w[j]  # remove j's contribution
            w[j] = soft_threshold(Xc[:, j] @ r / n, alpha) / col_sq[j]
            r -= Xc[:, j] * w[j]
    return w, float(y_mean - x_mean @ w)
