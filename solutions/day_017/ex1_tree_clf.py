import numpy as np

from practice import load

best_split = load("day_016", "ex2_clf_split").best_split
imp = load("day_016", "ex1_impurity")


class _Tree:
    def _grow(self, X, y, depth, value_fn, impurity_fn, split_fn):
        node = len(self.feature)
        for arr, v in ((self.feature, -1), (self.threshold, 0.0), (self.left, -1), (self.right, -1)):
            arr.append(v)
        self.value.append(value_fn(y))
        self.n_samples.append(len(y))
        self.impurity.append(impurity_fn(y))
        can_split = len(y) >= self.min_samples_split and (self.max_depth is None or depth < self.max_depth)
        if can_split:
            f, t, gain = split_fn(X, y)
            if f is not None and gain > 0:
                mask = X[:, f] <= t
                self.feature[node], self.threshold[node] = f, t
                self.left[node] = self._grow(X[mask], y[mask], depth + 1, value_fn, impurity_fn, split_fn)
                self.right[node] = self._grow(X[~mask], y[~mask], depth + 1, value_fn, impurity_fn, split_fn)
        return node

    def _reset(self):
        self.feature, self.threshold, self.left, self.right = [], [], [], []
        self.value, self.n_samples, self.impurity = [], [], []

    def _leaf_ids(self, X):
        feat, thr = np.array(self.feature), np.array(self.threshold)
        left, right = np.array(self.left), np.array(self.right)
        node = np.zeros(len(X), dtype=int)
        active = left[node] != -1
        while active.any():  # all samples descend one level per iteration
            n = node[active]
            go_left = X[active, feat[n]] <= thr[n]
            node[active] = np.where(go_left, left[n], right[n])
            active = left[node] != -1
        return node


class TreeClassifier(_Tree):
    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        self.max_depth, self.min_samples_split, self.criterion = max_depth, min_samples_split, criterion

    def fit(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        f_imp = imp.gini if self.criterion == "gini" else imp.entropy
        self._reset()
        self._grow(X, yi, 0,
                   lambda t: np.bincount(t, minlength=k).astype(float),
                   lambda t: float(f_imp(np.bincount(t, minlength=k))),
                   lambda A, t: best_split(A, t, self.criterion))
        return self

    def predict_proba(self, X):
        V = np.array(self.value)[self._leaf_ids(X)]
        return V / V.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
