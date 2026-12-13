import numpy as np


def mse_loss_and_grad(X, y, w, b):
    n = len(y)
    r = X @ w + b - y
    loss = float(np.mean(r ** 2))
    dw = (2.0 / n) * (X.T @ r)
    db = float((2.0 / n) * r.sum())
    return loss, dw, db


def numerical_grad(f, params, eps=1e-6):
    p = np.array(params, dtype=float)   # copy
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

# Central differences have O(eps^2) error vs O(eps) for one-sided; float64 makes 1e-6 a good eps.
