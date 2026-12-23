import numpy as np


def top_k_features(X, y, k):
    Xc, yc = X - X.mean(0), y - y.mean()
    corr = Xc.T @ yc / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12)
    return np.argsort(-np.abs(corr))[:k]


def _centroid_acc(Xtr, ytr, Xva, yva):
    cents = np.stack([Xtr[ytr == c].mean(0) for c in (0, 1)])
    d = ((Xva[:, None, :] - cents[None]) ** 2).sum(-1)
    return np.mean(d.argmin(1) == yva)


def cv_accuracy(X, y, folds, k_feat, leak):
    global_feats = top_k_features(X, y, k_feat) if leak else None
    accs = []
    for tr, va in folds:
        f = global_feats if leak else top_k_features(X[tr], y[tr], k_feat)  # fit selection on train only
        accs.append(_centroid_acc(X[tr][:, f], y[tr], X[va][:, f], y[va]))
    return float(np.mean(accs))
