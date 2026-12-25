import numpy as np


def ks_stat(y, s):
    t = np.unique(s)
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    cdf_pos = np.searchsorted(pos, t, side="right") / len(pos)
    cdf_neg = np.searchsorted(neg, t, side="right") / len(neg)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def gini(y, s):
    # 2*AUC - 1, AUC via Mann-Whitney with average ranks
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    ends = np.r_[starts[1:], len(ss)]
    ranks = np.empty(len(s))
    ranks[order] = np.repeat((starts + ends + 1) / 2, ends - starts)
    n1 = y.sum()
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    return float(2 * auc - 1)


def decile_lift(y, s):
    ys = y[np.argsort(-s, kind="mergesort")]
    return np.array([chunk.mean() for chunk in np.array_split(ys, 10)]) / y.mean()
