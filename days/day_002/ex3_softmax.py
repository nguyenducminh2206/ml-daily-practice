"""a) softmax(Z): row-wise over axis=1, stable for large logits.
b) cross_entropy(Z, y) -> (loss, dZ): mean CE over rows with integer labels y; dZ shape like Z.
Hint: dZ = (softmax(Z) - onehot(y)) / n.
"""
import numpy as np


def softmax(Z: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def cross_entropy(Z: np.ndarray, y: np.ndarray):
    raise NotImplementedError
