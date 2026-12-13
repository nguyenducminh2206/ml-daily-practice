import numpy as np


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)                     # ddof=0, like sklearn
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def _check(self):
        if self.mean_ is None:
            raise RuntimeError("StandardScaler is not fitted yet")

    def transform(self, X):
        self._check()
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_   # new array, input untouched

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        self._check()
        return np.asarray(Z) * self.scale_ + self.mean_

# In a real pipeline: fit inside each CV fold (sklearn Pipeline does this for you).
