"""best_split(X, y, criterion="gini") -> (feature, threshold, gain); gain = parent impurity - weighted child impurity.
Threshold = midpoint between consecutive distinct sorted values; go left if x <= threshold.
Per feature: argsort once, cumulative one-hot counts give left/right counts for every cut. Return (None, None, 0.0) if no split.
"""
import numpy as np


def best_split(X, y, criterion="gini"):
    raise NotImplementedError
