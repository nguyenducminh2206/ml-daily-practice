import numpy as np


def group_kfold(groups, k):
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    fold_size = np.zeros(k, dtype=int)
    group_fold = np.empty(len(uniq), dtype=int)
    for g in np.argsort(-counts, kind="mergesort"):
        f = int(np.argmin(fold_size))
        group_fold[g] = f
        fold_size[f] += counts[g]
    fold_of = group_fold[inv]
    idx = np.arange(len(groups))
    return [(idx[fold_of != f], idx[fold_of == f]) for f in range(k)]
