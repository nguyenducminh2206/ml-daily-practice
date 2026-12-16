import numpy as np

from practice import load

fit_ridge = load("day_001", "ex4_ridge").fit_ridge


def kfold_indices(n, k, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, k)
    return [(np.concatenate(folds[:i] + folds[i + 1:]), folds[i]) for i in range(k)]


def select_alpha(X, y, alphas, k=5, seed=0):
    folds = kfold_indices(len(y), k, seed)
    scores = []
    for a in alphas:
        errs = []
        for tr, va in folds:
            w, b = fit_ridge(X[tr], y[tr], a)
            errs.append(np.mean((X[va] @ w + b - y[va]) ** 2))
        scores.append(float(np.mean(errs)))
    return alphas[int(np.argmin(scores))], scores
