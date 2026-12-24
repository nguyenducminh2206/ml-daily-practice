"""paired_permutation_pvalue(y, pa, pb, n_perm=10000, seed=0) -> two-sided p-value for H0: acc(a) == acc(b).
Per-sample diff d_i = correct_a - correct_b; null randomly flips signs. p = (1 + #{|mean(d*)| >= |mean(d)|}) / (1 + n_perm).
Vectorize: random sign matrix (n_perm, n).
"""
import numpy as np


def paired_permutation_pvalue(y, pa, pb, n_perm=10000, seed=0):
    raise NotImplementedError
