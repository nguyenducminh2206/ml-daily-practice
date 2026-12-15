"""fit_softmax(X, y, k, lr=0.5, epochs=500) -> (W (d, k), b (k,)), full-batch GD from zeros.
predict(X, W, b) -> class ids.
Reuse ex3 via: from practice import load; ce = load("day_002", "ex3_softmax").cross_entropy
"""
import numpy as np


def fit_softmax(X, y, k, lr=0.5, epochs=500):
    raise NotImplementedError


def predict(X, W, b):
    raise NotImplementedError
