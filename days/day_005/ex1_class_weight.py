"""a) balanced_weights(y) -> per-sample weights, class c gets n / (n_classes * count_c) (sklearn "balanced").
b) weighted_bce(X, y, w, b, sw) -> (loss, dw, db): loss = sum(sw * bce_i) / sum(sw), from logits, stable.
"""
import numpy as np


def balanced_weights(y: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def weighted_bce(X, y, w, b, sw):
    raise NotImplementedError
