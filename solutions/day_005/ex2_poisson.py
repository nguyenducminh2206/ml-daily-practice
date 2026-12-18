import numpy as np


def fit_poisson(X, y, lr=0.05, epochs=3000):
    n = len(y)
    w, b = np.zeros(X.shape[1]), float(np.log(y.mean()))
    for _ in range(epochs):
        g = (np.exp(X @ w + b) - y) / n
        w -= lr * X.T @ g
        b -= lr * g.sum()
    return w, b
