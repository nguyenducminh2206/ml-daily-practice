"""Momentum(lr, beta=0.9) and Adam(lr, b1=0.9, b2=0.999, eps=1e-8), each with step(params, grad) -> new params.
- Keep state between calls; don't mutate inputs. Momentum: v = beta*v + grad; p -= lr*v.
- Adam uses bias correction (PyTorch defaults).
"""
import numpy as np


class Momentum:
    def __init__(self, lr: float, beta: float = 0.9):
        raise NotImplementedError

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Adam:
    def __init__(self, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        raise NotImplementedError

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        raise NotImplementedError
