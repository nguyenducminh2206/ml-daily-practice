import numpy as np


def ndcg_at_k(rel, scores, k):
    disc = 1 / np.log2(np.arange(2, k + 2))
    top = np.argsort(-scores, axis=1)[:, :k]
    dcg = (np.take_along_axis(rel, top, 1) * disc).sum(1)
    ideal = (-np.sort(-rel, axis=1)[:, :k] * disc).sum(1)
    return float(np.mean(np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)))
