"""isotonic_fit(x, y, w=None) -> fitted values (same order as input) of the best non-decreasing fit in x (weighted least squares).
Sort by x, run PAV with a stack of blocks (sum_wy, sum_w, count); O(n) after sorting.
Ties in x: pool them first (sklearn behaviour: equal x -> equal fitted value).
"""
import numpy as np


def isotonic_fit(x, y, w=None):
    raise NotImplementedError
