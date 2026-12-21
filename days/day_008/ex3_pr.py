"""a) pr_points(y, s) -> (precision, recall) at each distinct threshold, descending score.
b) average_precision(y, s) = sum((R_n - R_{n-1}) * P_n), same as sklearn (no interpolation).
Hint: reuse the cumulative TP/FP counts from ROC.
"""
import numpy as np


def pr_points(y, s):
    raise NotImplementedError


def average_precision(y, s):
    raise NotImplementedError
