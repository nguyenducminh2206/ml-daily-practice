"""LogisticRegression(lam=0.0, lr=0.5, epochs=2000): fit(X, y) -> self, predict_proba(X), predict(X).
- Loss: mean BCE + lam/2 * ||w||^2 (b not penalized). Full-batch GD from zeros.
- Store self.w, self.b. Grad of mean BCE wrt logits is (p - y) / n.
"""
import numpy as np


class LogisticRegression:
    def __init__(self, lam: float = 0.0, lr: float = 0.5, epochs: int = 2000):
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
