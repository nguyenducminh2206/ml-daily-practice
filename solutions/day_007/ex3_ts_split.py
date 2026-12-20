import numpy as np


def ts_splits(n, n_splits, test_size=None, gap=0):
    test_size = test_size or n // (n_splits + 1)
    first_test = n - n_splits * test_size
    out = []
    for i in range(n_splits):
        start = first_test + i * test_size
        out.append((np.arange(0, start - gap), np.arange(start, start + test_size)))
    return out
