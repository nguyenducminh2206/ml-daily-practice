"""a) sigmoid(z): no overflow warnings for |z| ~ 1000.
b) bce_with_logits(z, y) -> mean loss; must stay finite for huge |z| (don't compute log(sigmoid)).
Hint: log(1 + e^z) = np.logaddexp(0, z).
"""
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def bce_with_logits(z: np.ndarray, y: np.ndarray) -> float:
    raise NotImplementedError
