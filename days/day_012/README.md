# Day 012: Metrics that match the business

NumPy only in your code (tests compare to sklearn/scipy). `y` in {0,1} unless stated, `s` scores.

1. `ex1_ndcg.py`: DCG / nDCG@k for graded relevance (recsys, search)
2. `ex2_threshold.py`: cost-optimal decision threshold
3. `ex3_ks_gini.py`: KS statistic and Gini (credit scoring) + decile lift table

`pytest days/day_012 [-k ex3]`
