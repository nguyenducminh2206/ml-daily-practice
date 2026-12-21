"""a) roc_curve(y, s) -> (fpr, tpr, thresholds) like sklearn with drop_intermediate=False:
   one point per distinct score (descending), plus a leading (0, 0) point with threshold inf.
b) auc_trapz(x, y) trapezoid area. c) auc_rank(y, s): Mann-Whitney with average ranks for ties, O(n log n).
"""
import numpy as np


def roc_curve(y, s):
    raise NotImplementedError


def auc_trapz(x, y):
    raise NotImplementedError


def auc_rank(y, s):
    raise NotImplementedError
