import numpy as np


def fit_enet(X, y, alpha, l1_ratio, n_iter=2000):
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    n, d = X.shape
    l1, l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)
    step = 1 / (np.linalg.eigvalsh(Xc.T @ Xc / n).max() + l2)
    w = z = np.zeros(d)
    t = 1.0
    for _ in range(n_iter):
        grad = Xc.T @ (Xc @ z - yc) / n + l2 * z  # smooth part only
        u = z - step * grad
        w_new = np.sign(u) * np.maximum(np.abs(u) - step * l1, 0)  # prox of L1
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)  # Nesterov momentum
        w, t = w_new, t_new
    return w, float(y_mean - x_mean @ w)
