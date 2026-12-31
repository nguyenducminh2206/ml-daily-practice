import numpy as np
import pytest

from practice import load

ex1 = load("day_018", "ex1_bootstrap")
ex2 = load("day_018", "ex2_forest")
ex3 = load("day_018", "ex3_perm_importance")


def noisy(seed, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    logit = 2 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2] * X[:, 3]
    y = (logit + rng.normal(scale=1.5, size=n) > 0).astype(int)
    return X, y


def test_ex1_bootstrap():
    idx, oob = ex1.bootstrap(1000, 20, seed=3)
    assert idx.shape == (20, 1000) and idx.min() >= 0 and idx.max() < 1000
    for b in range(20):
        assert np.array_equal(oob[b], ~np.isin(np.arange(1000), idx[b]))
    assert oob.mean() == pytest.approx(np.exp(-1), abs=0.01)  # ~36.8% out-of-bag
    assert np.array_equal(idx, ex1.bootstrap(1000, 20, seed=3)[0])


def test_ex2_beats_single_tree():
    X, y = noisy(0)
    Q, yq = noisy(1, 1000)
    tree = load("day_017", "ex1_tree_clf").TreeClassifier().fit(X, y)
    rf = ex2.RandomForest(n_trees=60, seed=0).fit(X, y)
    acc_tree, acc_rf = np.mean(tree.predict(Q) == yq), np.mean(rf.predict(Q) == yq)
    assert acc_rf > acc_tree + 0.03
    P = rf.predict_proba(Q)
    assert P.shape == (1000, 2) and np.allclose(P.sum(1), 1)


def test_ex2_oob_estimates_test_accuracy():
    X, y = noisy(2)
    Q, yq = noisy(3, 2000)
    rf = ex2.RandomForest(n_trees=60, seed=1).fit(X, y)
    assert rf.oob_score_ == pytest.approx(np.mean(rf.predict(Q) == yq), abs=0.05)


def test_ex2_seeded():
    X, y = noisy(4, 150)
    a = ex2.RandomForest(n_trees=10, seed=7).fit(X, y).predict_proba(X)
    b = ex2.RandomForest(n_trees=10, seed=7).fit(X, y).predict_proba(X)
    c = ex2.RandomForest(n_trees=10, seed=8).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_ex3_finds_signal_features():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(500, 5))
    y = 3 * X[:, 1] - X[:, 3] + rng.normal(scale=0.1, size=500)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = lambda t, p: 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
    X_copy = X.copy()
    mean, std = ex3.permutation_importance(lambda A: A @ w, X, y, r2, n_repeats=10, seed=0)
    assert np.array_equal(X, X_copy)
    assert mean.shape == std.shape == (5,)
    assert np.argmax(mean) == 1 and mean[3] > 0.1
    assert np.all(np.abs(mean[[0, 2, 4]]) < 0.01)
    # theory for a linear model: importance_j ~ 2 * w_j^2 * var(x_j) / var(y)
    assert mean[1] == pytest.approx(2 * w[1] ** 2 * X[:, 1].var() / y.var(), rel=0.15)
