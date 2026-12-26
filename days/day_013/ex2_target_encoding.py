"""a) te_fit_transform(cat_train, y_train, cat_apply, m) -> encoding of cat_apply from train stats:
   (sum_y + m*prior) / (count + m), prior = mean(y_train); unseen categories -> prior.
b) te_oof(cat, y, folds, m) -> out-of-fold encoding: each row encoded with stats from the other folds only.
"""
import numpy as np


def te_fit_transform(cat_train, y_train, cat_apply, m=10.0):
    raise NotImplementedError


def te_oof(cat, y, folds, m=10.0):
    raise NotImplementedError
