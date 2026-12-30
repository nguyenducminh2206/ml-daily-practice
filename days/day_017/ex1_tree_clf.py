"""TreeClassifier(max_depth=None, min_samples_split=2, criterion="gini"): fit(X, y), predict_proba(X), predict(X).
Store nodes in lists: feature, threshold, left, right (-1 for leaves), value (class counts), n_samples, impurity.
Split a node only if n >= min_samples_split, depth < max_depth and gain > 0. Predict without recursion per sample.
"""
import numpy as np


class TreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        raise NotImplementedError

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
