import numpy as np


def feature_importances(tree, n_features):
    out = np.zeros(n_features)
    n, I = np.array(tree.n_samples, float), np.array(tree.impurity)
    for node, f in enumerate(tree.feature):
        if f == -1:
            continue
        l, r = tree.left[node], tree.right[node]
        out[f] += n[node] * I[node] - n[l] * I[l] - n[r] * I[r]
    return out / out.sum() if out.sum() > 0 else out
