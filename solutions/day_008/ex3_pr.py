import numpy as np

from practice import load

_cum_counts = load("day_008", "ex2_roc")._cum_counts


def pr_points(y, s):
    tps, fps, _ = _cum_counts(y, s)
    return tps / (tps + fps), tps / tps[-1]


def average_precision(y, s):
    p, r = pr_points(y, s)
    return float(np.sum(np.diff(np.r_[0, r]) * p))
