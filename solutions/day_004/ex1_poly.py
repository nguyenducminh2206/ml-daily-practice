from itertools import combinations_with_replacement

import numpy as np


def poly_features(X, degree, include_bias=True):
    n, d = X.shape
    cols = [np.ones(n)] if include_bias else []
    for deg in range(1, degree + 1):
        for idx in combinations_with_replacement(range(d), deg):
            cols.append(X[:, idx].prod(axis=1))
    return np.column_stack(cols)
