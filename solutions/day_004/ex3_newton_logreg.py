import numpy as np


def fit_newton(X, y, lam=0.0, n_iter=20):
    n, d = X.shape
    A = np.c_[X, np.ones(n)]
    reg = lam * np.eye(d + 1)
    reg[-1, -1] = 0.0  # don't penalize b
    theta = np.zeros(d + 1)
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-(A @ theta)))
        g = A.T @ (p - y) / n + reg @ theta
        H = (A * (p * (1 - p))[:, None]).T @ A / n + reg
        theta -= np.linalg.solve(H, g)
    return theta[:-1], float(theta[-1])
