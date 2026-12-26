import numpy as np

from practice import load

fit_ridge = load("day_001", "ex4_ridge").fit_ridge


def _mse(X, y, w, b):
    return float(np.mean((X @ w + b - y) ** 2))


def _cv_mse(X, y, alpha, k):
    scores = []
    for va in np.array_split(np.arange(len(y)), k):
        tr = np.setdiff1d(np.arange(len(y)), va)
        scores.append(_mse(X[va], y[va], *fit_ridge(X[tr], y[tr], alpha)))
    return np.mean(scores)


def nested_cv(X, y, alphas, k_outer=5, k_inner=3):
    outer, chosen = [], []
    for va in np.array_split(np.arange(len(y)), k_outer):
        tr = np.setdiff1d(np.arange(len(y)), va)
        inner = [_cv_mse(X[tr], y[tr], a, k_inner) for a in alphas]  # tuning sees outer-train only
        a = alphas[int(np.argmin(inner))]
        outer.append(_mse(X[va], y[va], *fit_ridge(X[tr], y[tr], a)))
        chosen.append(a)
    return outer, chosen
