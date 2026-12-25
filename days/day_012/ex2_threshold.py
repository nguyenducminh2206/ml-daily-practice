"""best_threshold(y, p, cost_fp, cost_fn) -> (threshold, total_cost) over candidate thresholds = unique(p) plus inf.
Predict 1 when p >= t. Vectorized: sort once, use cumulative counts (no loop over thresholds).
Ties in cost: return the largest threshold.
"""
import numpy as np


def best_threshold(y, p, cost_fp, cost_fn):
    raise NotImplementedError
