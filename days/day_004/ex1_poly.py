"""poly_features(X, degree, include_bias=True) -> all monomials of total degree <= degree.
Column order like sklearn: bias, x0, x1, x0^2, x0*x1, x1^2, ...
Hint: itertools.combinations_with_replacement(range(d), deg).
"""
import numpy as np


def poly_features(X: np.ndarray, degree: int, include_bias: bool = True) -> np.ndarray:
    raise NotImplementedError
