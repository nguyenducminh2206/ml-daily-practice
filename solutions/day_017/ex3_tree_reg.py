import numpy as np

from practice import load

_Tree = load("day_017", "ex1_tree_clf")._Tree
best_reg_split = load("day_016", "ex3_reg_split").best_reg_split


class TreeRegressor(_Tree):
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth, self.min_samples_split = max_depth, min_samples_split

    def fit(self, X, y):
        self._reset()
        self._grow(X, y, 0, lambda t: float(t.mean()), lambda t: float(t.var()), best_reg_split)
        return self

    def predict(self, X):
        return np.array(self.value)[self._leaf_ids(X)]
