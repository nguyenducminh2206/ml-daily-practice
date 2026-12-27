"""paired_auc_diff_ci(y, sa, sb, n_boot=1000, alpha=0.05, seed=0) -> (diff, lo, hi) for AUC(sb) - AUC(sa).
Resample row indices once per replicate and use them for both models; skip replicates with a single class.
"""
import numpy as np


def paired_auc_diff_ci(y, sa, sb, n_boot=1000, alpha=0.05, seed=0):
    raise NotImplementedError
