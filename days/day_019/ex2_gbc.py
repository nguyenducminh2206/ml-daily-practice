"""GBClassifier(n_estimators=100, lr=0.1, max_depth=3), y in {0,1}: init F = log-odds of mean(y).
Each round: tree structure from fitting residuals r = y - p; then replace each leaf value by sum(r) / sum(p(1-p)) over its rows.
predict_proba(X) -> (n, 2); predict(X).
"""
import numpy as np


class GBClassifier:
    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
