import numpy as np

from practice import load

sq_euclidean = load("day_015", "ex1_distances").sq_euclidean


class KNN:
    def __init__(self, k=5, weights="uniform"):
        self.k, self.weights = k, weights

    def fit(self, X, y):
        self.X_ = np.asarray(X, float)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, Q):
        D = sq_euclidean(np.asarray(Q, float), self.X_)
        nb = np.argpartition(D, self.k - 1, axis=1)[:, :self.k]  # O(n) per row, unordered top-k
        if self.weights == "uniform":
            W = np.ones(nb.shape)
        else:
            dist = np.sqrt(np.take_along_axis(D, nb, 1))
            exact = dist == 0
            with np.errstate(divide="ignore"):
                W = np.where(exact.any(1, keepdims=True), exact.astype(float), 1 / dist)
        P = np.zeros((len(Q), len(self.classes_)))
        np.add.at(P, (np.arange(len(Q))[:, None], self.y_[nb]), W)
        return P / P.sum(1, keepdims=True)

    def predict(self, Q):
        return self.classes_[self.predict_proba(Q).argmax(1)]
