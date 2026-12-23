"""a) top_k_features(X, y, k) -> indices of the k columns with largest |corr(X_j, y)|.
b) cv_accuracy(X, y, folds, k_feat, leak) -> mean val accuracy of a nearest-centroid classifier on the selected features.
   leak=True selects features once on ALL data; leak=False selects inside each fold on train only.
"""
import numpy as np


def top_k_features(X, y, k):
    raise NotImplementedError


def cv_accuracy(X, y, folds, k_feat, leak):
    raise NotImplementedError
