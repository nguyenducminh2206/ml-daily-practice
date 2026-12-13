"""StandardScaler: fit / transform / fit_transform / inverse_transform.
- Store self.mean_, self.scale_ (population std, ddof=0).
- Constant column -> scale 1.0. Don't mutate input.
- transform before fit -> RuntimeError.
"""
import numpy as np


class StandardScaler:
    def __init__(self):
        raise NotImplementedError

    def fit(self, X: np.ndarray) -> "StandardScaler":
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError
