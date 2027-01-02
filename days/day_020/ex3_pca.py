"""PCA(n_components): fit(X) sets mean_, components_ (k, d), explained_variance_ (ddof=1), explained_variance_ratio_.
transform(X) -> (n, k); inverse_transform(Z) -> (n, d). Use np.linalg.svd(full_matrices=False) on centered X.
Sign convention: make the largest-|value| entry of each component positive.
"""
import numpy as np


class PCA:
    def __init__(self, n_components):
        raise NotImplementedError

    def fit(self, X):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def inverse_transform(self, Z):
        raise NotImplementedError
