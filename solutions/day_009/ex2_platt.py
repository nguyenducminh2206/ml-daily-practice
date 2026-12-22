import numpy as np


def fit_platt(s, y, n_iter=50):
    A = np.c_[s, np.ones_like(s)]
    theta = np.zeros(2)
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-(A @ theta)))
        g = A.T @ (p - y) / len(y)
        H = (A * (p * (1 - p))[:, None]).T @ A / len(y)
        theta -= np.linalg.solve(H, g)
    return float(theta[0]), float(theta[1])


def predict_platt(s, a, b):
    return 1 / (1 + np.exp(-(a * s + b)))
