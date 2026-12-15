import numpy as np


def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))  # shift-invariant
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(Z, y):
    n = len(y)
    logS = Z - Z.max(1, keepdims=True)
    logS -= np.log(np.exp(logS).sum(1, keepdims=True))  # log-softmax
    loss = float(-logS[np.arange(n), y].mean())
    dZ = np.exp(logS)
    dZ[np.arange(n), y] -= 1
    return loss, dZ / n
