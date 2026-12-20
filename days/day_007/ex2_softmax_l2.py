"""a) loss_grad(X, y, W, b, lam) -> (loss, dW, db): mean CE + lam/2*||W||^2 (b not penalized).
b) fit(X, y, k, lam, lr=0.05, steps=3000) -> (W, b): full-batch Adam from zeros.
You may reuse Day 2 softmax and Day 4 Adam via practice.load.
"""
import numpy as np


def loss_grad(X, y, W, b, lam):
    raise NotImplementedError


def fit(X, y, k, lam, lr=0.05, steps=3000):
    raise NotImplementedError
