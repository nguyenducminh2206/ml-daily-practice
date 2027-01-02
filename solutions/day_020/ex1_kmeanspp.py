import numpy as np


def kmeans_pp(X, k, seed=0):
    rng = np.random.default_rng(seed)
    centers = [X[rng.integers(len(X))]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        c = X[rng.choice(len(X), p=d2 / d2.sum())]
        centers.append(c)
        d2 = np.minimum(d2, ((X - c) ** 2).sum(1))  # distance to nearest chosen center
    return np.array(centers)
