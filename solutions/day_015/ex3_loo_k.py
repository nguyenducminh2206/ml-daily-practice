import numpy as np

from practice import load

sq_euclidean = load("day_015", "ex1_distances").sq_euclidean


def loo_errors(X, y, ks):
    D = sq_euclidean(X, X)
    np.fill_diagonal(D, np.inf)  # leave self out
    order = np.argsort(D, axis=1, kind="stable")[:, :max(ks)]
    n_cls = y.max() + 1
    labels = y[order]
    errs = []
    for k in ks:
        counts = np.zeros((len(y), n_cls))
        np.add.at(counts, (np.arange(len(y))[:, None], labels[:, :k]), 1)
        errs.append(float(np.mean(counts.argmax(1) != y)))
    return errs
