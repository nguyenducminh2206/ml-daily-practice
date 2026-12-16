"""a) huber_loss_and_grad(X, y, w, b, delta=1.0) -> (loss, dw, db), loss = mean Huber(residual).
   Huber(r) = r^2/2 if |r| <= delta else delta*(|r| - delta/2).
b) fit_huber(X, y, delta=1.0, lr=0.1, epochs=2000) -> (w, b), full-batch GD from zeros.
"""
import numpy as np


def huber_loss_and_grad(X, y, w, b, delta=1.0):
    raise NotImplementedError


def fit_huber(X, y, delta=1.0, lr=0.1, epochs=2000):
    raise NotImplementedError
