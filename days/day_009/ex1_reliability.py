"""a) reliability(y, p, n_bins) -> (prob_true, prob_pred) like sklearn calibration_curve(strategy="uniform"): empty bins dropped.
b) brier(y, p). c) ece(y, p, n_bins) = sum_b (n_b/n) * |mean(y_b) - mean(p_b)|.
Bins: edges linspace(0,1,n_bins+1); use np.searchsorted(edges[1:-1], p, side="right").
"""
import numpy as np


def reliability(y, p, n_bins=10):
    raise NotImplementedError


def brier(y, p):
    raise NotImplementedError


def ece(y, p, n_bins=10):
    raise NotImplementedError
