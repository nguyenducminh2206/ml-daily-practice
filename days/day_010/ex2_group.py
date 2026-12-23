"""group_kfold(groups, k) -> k (train, val) pairs; every group lands entirely in one val fold.
Greedy: groups by size descending, each into the fold with fewest samples so far (like sklearn GroupKFold).
"""
import numpy as np


def group_kfold(groups, k):
    raise NotImplementedError
