"""KNN(k=5, weights="uniform"): fit(X, y) stores data; predict_proba(Q) -> (m, n_classes) over sorted classes; predict(Q).
weights="distance" uses 1/dist (an exact match gets all the weight). Use np.argpartition, not a full sort.
"""
import numpy as np


class KNN:
    def __init__(self, k=5, weights="uniform"):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, Q):
        raise NotImplementedError

    def predict(self, Q):
        raise NotImplementedError
