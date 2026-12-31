"""RandomForest(n_trees=50, max_features="sqrt", max_depth=None, seed=0): fit, predict_proba (mean of tree probas), predict.
At every split consider a fresh random subset of max(1, int(sqrt(d))) features. Set self.oob_score_ = OOB accuracy
(average probas only over trees where the row was out-of-bag; skip rows never OOB).
"""
import numpy as np


class RandomForest:
    def __init__(self, n_trees=50, max_features="sqrt", max_depth=None, seed=0):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
