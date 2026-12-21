import numpy as np


def confusion_matrix(y_true, y_pred, k):
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def _div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def f1(y_true, y_pred, k, average="macro"):
    cm = confusion_matrix(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    if average == "micro":  # pooled counts: equals accuracy for single-label multiclass
        return float(tp.sum() / cm.sum())
    p, r = _div(tp, cm.sum(0)), _div(tp, cm.sum(1))
    f = _div(2 * p * r, p + r)
    if average == "macro":
        return float(f.mean())
    return float(np.average(f, weights=cm.sum(1)))
