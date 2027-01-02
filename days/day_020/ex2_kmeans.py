"""kmeans(X, init, max_iter=300, tol=1e-10) -> (centers, labels, inertia, n_iter).
Alternate assign/update until centers move less than tol (squared Frobenius). Empty cluster: keep its old center.
inertia = sum of squared distances to assigned centers.
"""
import numpy as np


def kmeans(X, init, max_iter=300, tol=1e-10):
    raise NotImplementedError
