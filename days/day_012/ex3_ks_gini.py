"""a) ks_stat(y, s) = max |CDF_pos(t) - CDF_neg(t)| over t (two-sample KS).  b) gini(y, s) = 2*AUC - 1.
c) decile_lift(y, s) -> (10,) event rate in each score decile (highest scores first) / overall rate.
   Deciles: sort descending, np.array_split into 10.
"""
import numpy as np


def ks_stat(y, s):
    raise NotImplementedError


def gini(y, s):
    raise NotImplementedError


def decile_lift(y, s):
    raise NotImplementedError
