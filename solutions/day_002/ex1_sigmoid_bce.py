import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])  # only exp of negatives: never overflows
    out[~pos] = ez / (1 + ez)
    return out


def bce_with_logits(z, y):
    # -[y log s + (1-y) log(1-s)] = log(1 + e^z) - y z
    return float(np.mean(np.logaddexp(0, z) - y * z))
