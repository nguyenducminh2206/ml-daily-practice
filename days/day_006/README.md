# Day 006: Elastic net, quantile regression, sklearn-compatible estimators

NumPy (+ scikit-learn for ex3's API). `X (n, d)`, `y (n,)`.

1. `ex1_elasticnet.py`: elastic net by proximal gradient (FISTA)
2. `ex2_quantile.py`: pinball loss + quantile regression
3. `ex3_estimator.py`: your Day 1 ridge as a real sklearn estimator (clone, Pipeline, GridSearchCV)

`pip install -r requirements.txt` (adds scikit-learn), then `pytest days/day_006 [-k ex2]`
