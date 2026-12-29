"""gini(counts), entropy(counts): counts shape (..., k) -> impurity shape (...). Entropy in bits; 0*log0 = 0; empty node -> 0.
"""
import numpy as np


def gini(counts):
    raise NotImplementedError


def entropy(counts):
    raise NotImplementedError
