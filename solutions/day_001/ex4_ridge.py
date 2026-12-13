import numpy as np


def fit_ridge(X, y, alpha):
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean          # centering removes b from the penalized problem
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xc.T @ yc)
    b = y_mean - x_mean @ w
    return w, float(b)

# alpha*I makes A positive definite (eigenvalues >= alpha), so it is always invertible.
# With duplicated columns, ridge splits the weight equally between them.
# Note: alpha=0 with singular X.T@X would make solve() fail; lstsq handles that case.
