import numpy as np


def te_fit_transform(cat_train, y_train, cat_apply, m=10.0):
    prior = y_train.mean()
    cats, inv = np.unique(cat_train, return_inverse=True)
    enc = (np.bincount(inv, y_train) + m * prior) / (np.bincount(inv) + m)
    pos = np.searchsorted(cats, cat_apply)
    pos = np.clip(pos, 0, len(cats) - 1)
    seen = cats[pos] == cat_apply
    return np.where(seen, enc[pos], prior)


def te_oof(cat, y, folds, m=10.0):
    out = np.empty(len(y))
    for tr, va in folds:
        out[va] = te_fit_transform(cat[tr], y[tr], cat[va], m)  # a row never sees its own target
    return out
