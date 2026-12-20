"""ts_splits(n, n_splits, test_size=None, gap=0) -> list of (train_idx, test_idx), same as sklearn TimeSeriesSplit.
Default test_size = n // (n_splits + 1); test folds are the last n_splits*test_size samples;
train = everything before the test fold minus `gap` samples. No shuffling.
"""
import numpy as np


def ts_splits(n, n_splits, test_size=None, gap=0):
    raise NotImplementedError
