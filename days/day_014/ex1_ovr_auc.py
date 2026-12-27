"""ovr_auc(y, P, average="macro") -> one-vs-rest ROC-AUC for integer labels y and probabilities P (n, k).
average in {"macro", "weighted"} (weights = class prevalence). Ties in scores must count 0.5.
"""
import numpy as np


def ovr_auc(y, P, average="macro"):
    raise NotImplementedError
