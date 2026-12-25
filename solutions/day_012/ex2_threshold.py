import numpy as np


def best_threshold(y, p, cost_fp, cost_fn):
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]  # end of each tie group
    tp = np.r_[0, np.cumsum(ys)[last]]                      # predicted-positive counts per threshold
    fp = np.r_[0, last + 1] - tp
    fn = ys.sum() - tp
    cost = cost_fp * fp + cost_fn * fn
    thr = np.r_[np.inf, ps[last]]                           # descending, so first argmin = largest t
    i = int(np.argmin(cost))
    return float(thr[i]), float(cost[i])
