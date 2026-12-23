"""stratified_kfold(y, k, seed=0) -> k (train, val) pairs partitioning range(n).
Each class's count in every val fold differs by at most 1 across folds. Shuffle within class with default_rng(seed).
Hint: deal each shuffled class round-robin, continuing where the previous class stopped.
"""
import numpy as np


def stratified_kfold(y, k, seed=0):
    raise NotImplementedError
