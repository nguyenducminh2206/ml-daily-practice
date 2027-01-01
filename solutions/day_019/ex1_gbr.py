import numpy as np

from practice import load

TreeRegressor = load("day_017", "ex3_tree_reg").TreeRegressor


class GBRegressor:
    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth

    def fit(self, X, y):
        self.init_ = float(y.mean())
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            t = TreeRegressor(max_depth=self.max_depth).fit(X, y - F)  # residual = -gradient of squared loss
            F += self.lr * t.predict(X)
            self.trees_.append(t)
        return self

    def predict(self, X):
        return self.init_ + self.lr * np.sum([t.predict(X) for t in self.trees_], axis=0)
