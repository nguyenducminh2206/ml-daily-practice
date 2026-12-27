import numpy as np

from practice import load

_auc = load("day_014", "ex1_ovr_auc")._auc


def paired_auc_diff_ci(y, sa, sb, n_boot=1000, alpha=0.05, seed=0):
    y = y.astype(bool)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or not y[i].any():
            continue
        diffs.append(_auc(y[i], sb[i]) - _auc(y[i], sa[i]))  # same rows for both: correlation cancels
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(_auc(y, sb) - _auc(y, sa)), float(lo), float(hi)
