# Day 015 (week 3): k-nearest neighbours from scratch

NumPy only in your code (tests compare to sklearn). `X (n, d)`, `Q (m, d)` queries.

1. `ex1_distances.py`: pairwise Euclidean and cosine distances without an (m, n, d) tensor
2. `ex2_knn_clf.py`: kNN classifier, uniform and distance weights, predict_proba
3. `ex3_loo_k.py`: choose k by leave-one-out with one distance matrix

`pytest days/day_015 [-k ex2]`
