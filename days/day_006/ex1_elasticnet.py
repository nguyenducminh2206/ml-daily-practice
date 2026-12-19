"""fit_enet(X, y, alpha, l1_ratio, n_iter=2000) -> (w, b), same objective as sklearn ElasticNet:
1/(2n)||y - Xw - b||^2 + alpha*l1_ratio*||w||_1 + alpha*(1-l1_ratio)/2*||w||^2.
FISTA on centered data, step 1/L with L = largest eigenvalue of Xc.T@Xc/n + alpha*(1-l1_ratio).
"""
import numpy as np


def fit_enet(X, y, alpha, l1_ratio, n_iter=2000):
    raise NotImplementedError
