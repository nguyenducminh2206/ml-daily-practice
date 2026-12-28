"""a) sq_euclidean(Q, X) -> (m, n) via ||q||^2 + ||x||^2 - 2 q.x, clipped at 0. Memory O(m*n), not O(m*n*d).
b) cosine_distance(Q, X) -> 1 - cos similarity (m, n); zero vectors -> distance 1.
"""
import numpy as np


def sq_euclidean(Q, X):
    raise NotImplementedError


def cosine_distance(Q, X):
    raise NotImplementedError
