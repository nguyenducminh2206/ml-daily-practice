import numpy as np


def permutation_importance(predict, X, y, metric, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    base = metric(y, predict(X))
    scores = np.zeros((X.shape[1], n_repeats))
    Xp = X.copy()
    for j in range(X.shape[1]):
        for r in range(n_repeats):
            Xp[:, j] = rng.permutation(X[:, j])  # breaks the link between x_j and y only
            scores[j, r] = base - metric(y, predict(Xp))
        Xp[:, j] = X[:, j]
    return scores.mean(1), scores.std(1)
