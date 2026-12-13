import numpy as np


def mse_loss_and_grad(X, y, w, b):
    n = len(y)
    r = X @ w + b - y
    return float(np.mean(r ** 2)), (2.0 / n) * (X.T @ r), float((2.0 / n) * r.sum())


def numerical_grad(f, params, eps=1e-6):
    p = np.array(params, dtype=float)  # copy
    grad = np.zeros_like(p)
    for i in range(p.size):
        old = p[i]
        p[i] = old + eps
        up = f(p)
        p[i] = old - eps
        down = f(p)
        p[i] = old
        grad[i] = (up - down) / (2 * eps)
    return grad
