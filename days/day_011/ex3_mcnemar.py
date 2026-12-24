"""a) disagreement(y, pa, pb) -> (n01, n10): n01 = a wrong & b right, n10 = a right & b wrong.
b) mcnemar_exact(n01, n10) -> two-sided p = min(1, 2 * P(X <= min(n01, n10))), X ~ Binom(n01+n10, 0.5).
Use math.comb (no scipy).
"""
import math

import numpy as np


def disagreement(y, pa, pb):
    raise NotImplementedError


def mcnemar_exact(n01, n10):
    raise NotImplementedError
