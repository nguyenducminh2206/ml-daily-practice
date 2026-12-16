import numpy as np


def huber_loss_and_grad(X, y, w, b, delta=1.0):
    r = X @ w + b - y
    a = np.abs(r)
    loss = np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta)).mean()
    g = np.clip(r, -delta, delta) / len(y)  # dHuber/dr is the clipped residual
    return float(loss), X.T @ g, float(g.sum())


def fit_huber(X, y, delta=1.0, lr=0.1, epochs=2000):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        _, dw, db = huber_loss_and_grad(X, y, w, b, delta)
        w -= lr * dw
        b -= lr * db
    return w, b
