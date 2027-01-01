import numpy as np

from practice import load

TreeRegressor = load("day_017", "ex3_tree_reg").TreeRegressor


def _sigmoid(z):
    return 0.5 * (1 + np.tanh(z / 2))


class GBClassifier:
    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth

    def fit(self, X, y):
        p0 = y.mean()
        self.init_ = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            r = y - p
            t = TreeRegressor(max_depth=self.max_depth).fit(X, r)
            leaves = t._leaf_ids(X)
            for leaf in np.unique(leaves):  # Newton step per leaf: sum(g) / sum(h)
                rows = leaves == leaf
                h = np.sum(p[rows] * (1 - p[rows]))
                t.value[leaf] = float(r[rows].sum() / h) if h > 1e-150 else 0.0
            F += self.lr * t.predict(X)
            self.trees_.append(t)
        return self

    def decision_function(self, X):
        return self.init_ + self.lr * np.sum([t.predict(X) for t in self.trees_], axis=0)

    def predict_proba(self, X):
        p = _sigmoid(self.decision_function(X))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
