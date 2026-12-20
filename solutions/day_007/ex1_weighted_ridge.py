import numpy as np


def fit_weighted_ridge(X, y, alpha, sw):
    x_mean = np.average(X, axis=0, weights=sw)
    y_mean = np.average(y, weights=sw)
    Xc, yc = X - x_mean, y - y_mean
    A = Xc.T @ (sw[:, None] * Xc) + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xc.T @ (sw * yc))
    return w, float(y_mean - x_mean @ w)
