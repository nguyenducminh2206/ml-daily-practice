"""a) confusion_matrix(y_true, y_pred, k) -> (k, k) ints, rows = true, cols = pred. No loops (np.add.at or bincount).
b) f1(y_true, y_pred, k, average) for average in {"macro", "micro", "weighted"}; 0/0 -> 0.
"""
import numpy as np


def confusion_matrix(y_true, y_pred, k):
    raise NotImplementedError


def f1(y_true, y_pred, k, average="macro"):
    raise NotImplementedError
