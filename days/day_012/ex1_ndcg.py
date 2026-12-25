"""ndcg_at_k(rel, scores, k) -> mean nDCG@k over rows (sklearn ndcg_score, no tie averaging needed: scores are distinct).
rel, scores: (n_queries, n_items). DCG = sum rel_i / log2(i + 2) over the top-k by score; rows with ideal DCG 0 score 0.
"""
import numpy as np


def ndcg_at_k(rel, scores, k):
    raise NotImplementedError
