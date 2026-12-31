import numpy as np

from practice import load

TreeClassifier = load("day_017", "ex1_tree_clf").TreeClassifier
best_split = load("day_016", "ex2_clf_split").best_split
bootstrap = load("day_018", "ex1_bootstrap").bootstrap
gini = load("day_016", "ex1_impurity").gini


class RandomForest:
    def __init__(self, n_trees=50, max_features="sqrt", max_depth=None, seed=0):
        self.n_trees, self.max_features, self.max_depth, self.seed = n_trees, max_features, max_depth, seed

    def fit(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        k, (n, d) = len(self.classes_), X.shape
        m = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else self.max_features
        rng = np.random.default_rng(self.seed)
        idx, oob = bootstrap(n, self.n_trees, seed=self.seed)

        def split(A, t):  # random feature subset at every node
            cols = rng.choice(d, m, replace=False)
            f, thr, g = best_split(A[:, cols], t)
            return (None, None, 0.0) if f is None else (int(cols[f]), thr, g)

        self.trees_ = []
        oob_sum, oob_cnt = np.zeros((n, k)), np.zeros(n)
        for b in range(self.n_trees):
            tree = TreeClassifier(max_depth=self.max_depth)
            tree.classes_ = np.arange(k)
            tree._reset()
            tree._grow(X[idx[b]], yi[idx[b]], 0,
                       lambda t: np.bincount(t, minlength=k).astype(float),
                       lambda t: float(gini(np.bincount(t, minlength=k))), split)
            self.trees_.append(tree)
            rows = np.flatnonzero(oob[b])
            oob_sum[rows] += tree.predict_proba(X[rows])
            oob_cnt[rows] += 1
        seen = oob_cnt > 0
        self.oob_score_ = float(np.mean(oob_sum[seen].argmax(1) == yi[seen]))
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
