import numpy as np

from practice import load

imp = load("day_016", "ex1_impurity")


def best_split(X, y, criterion="gini"):
    f_imp = imp.gini if criterion == "gini" else imp.entropy
    n = len(y)
    onehot = np.eye(y.max() + 1)[y]
    parent = f_imp(onehot.sum(0))
    best = (None, None, 0.0)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="mergesort")
        xs = X[order, j]
        left = np.cumsum(onehot[order], 0)[:-1]   # counts left of each cut
        right = onehot.sum(0) - left
        valid = xs[1:] > xs[:-1]                  # only cut between distinct values
        if not valid.any():
            continue
        nl = np.arange(1, n)
        child = (nl * f_imp(left) + (n - nl) * f_imp(right)) / n
        gain = np.where(valid, parent - child, -np.inf)
        i = int(np.argmax(gain))
        if gain[i] > best[2] + 1e-12:
            best = (j, float((xs[i] + xs[i + 1]) / 2), float(gain[i]))
    return best
