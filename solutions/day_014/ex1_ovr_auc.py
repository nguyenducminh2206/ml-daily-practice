import numpy as np


def _auc(pos, s):
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    ends = np.r_[starts[1:], len(ss)]
    ranks = np.empty(len(s))
    ranks[order] = np.repeat((starts + ends + 1) / 2, ends - starts)  # average ranks -> ties count 0.5
    n1 = pos.sum()
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(s) - n1))


def ovr_auc(y, P, average="macro"):
    k = P.shape[1]
    aucs = np.array([_auc(y == c, P[:, c]) for c in range(k)])
    if average == "macro":
        return float(aucs.mean())
    return float(np.average(aucs, weights=np.bincount(y, minlength=k)))
