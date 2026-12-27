import numpy as np


def nll(Z, y, T):
    A = Z / T
    A = A - A.max(1, keepdims=True)
    logp = A - np.log(np.exp(A).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(Z, y):
    # Newton on u = log T with numerical derivatives: 1-D, cheap, and keeps T > 0
    f = lambda u: nll(Z, y, np.exp(u))
    u, h = 0.0, 1e-4
    for _ in range(100):
        g = (f(u + h) - f(u - h)) / (2 * h)
        H = (f(u + h) - 2 * f(u) + f(u - h)) / h ** 2
        step = g / H if H > 0 else np.sign(g) * 0.5
        u -= np.clip(step, -1, 1)
        if abs(step) < 1e-10:
            break
    return float(np.exp(u))
