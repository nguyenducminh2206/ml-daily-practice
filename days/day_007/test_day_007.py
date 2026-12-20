import numpy as np
import pytest

from practice import load

ex1 = load("day_007", "ex1_weighted_ridge")
ex2 = load("day_007", "ex2_softmax_l2")
ex3 = load("day_007", "ex3_ts_split")

sklearn = pytest.importorskip("sklearn")


def test_ex1_matches_sklearn():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    X, y, sw = rng.normal(size=(50, 4)), rng.normal(size=50), rng.uniform(0.1, 3, 50)
    w, b = ex1.fit_weighted_ridge(X, y, 2.0, sw)
    ref = Ridge(alpha=2.0).fit(X, y, sample_weight=sw)
    assert np.allclose(w, ref.coef_) and b == pytest.approx(ref.intercept_)


def test_ex1_integer_weights_equal_duplication():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(10, 2)), rng.normal(size=10)
    sw = np.array([1, 2, 1, 3, 1, 1, 2, 1, 1, 1])
    w1, b1 = ex1.fit_weighted_ridge(X, y, 1.0, sw)
    w2, b2 = ex1.fit_weighted_ridge(np.repeat(X, sw, 0), np.repeat(y, sw), 1.0, np.ones(sw.sum()))
    assert np.allclose(w1, w2) and b1 == pytest.approx(b2)


def test_ex2_grad_check():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(15, 3)), rng.integers(0, 4, 15)
    W, b = rng.normal(size=(3, 4)), rng.normal(size=4)
    loss, dW, db = ex2.loss_grad(X, y, W, b, lam=0.3)
    p, eps = np.concatenate([W.ravel(), b]), 1e-6
    f = lambda q: ex2.loss_grad(X, y, q[:12].reshape(3, 4), q[12:], 0.3)[0]
    num = np.array([(f(p + eps * e) - f(p - eps * e)) / (2 * eps) for e in np.eye(16)])
    assert np.allclose(num, np.concatenate([dW.ravel(), db]), atol=1e-6)


def test_ex2_matches_sklearn_multinomial():
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    X, y = load_iris(return_X_y=True)
    X = (X - X.mean(0)) / X.std(0)
    C, n = 1.0, len(y)
    ref = LogisticRegression(tol=1e-10, max_iter=10000).fit(X, y)  # default C=1: sum CE + ||W||^2 / 2
    W, b = ex2.fit(X, y, k=3, lam=1 / (C * n), lr=0.05, steps=5000)
    P = lambda Z: np.exp(Z - Z.max(1, keepdims=True)) / np.exp(Z - Z.max(1, keepdims=True)).sum(1, keepdims=True)
    assert np.allclose(P(X @ W + b), ref.predict_proba(X), atol=2e-3)


@pytest.mark.parametrize("n, k, ts, gap", [(20, 3, None, 0), (23, 4, 3, 0), (30, 3, 5, 2), (10, 2, None, 1)])
def test_ex3_matches_sklearn(n, k, ts, gap):
    from sklearn.model_selection import TimeSeriesSplit
    ref = list(TimeSeriesSplit(n_splits=k, test_size=ts, gap=gap).split(np.zeros(n)))
    got = ex3.ts_splits(n, k, test_size=ts, gap=gap)
    assert len(got) == len(ref)
    for (tr, te), (rtr, rte) in zip(got, ref):
        assert np.array_equal(tr, rtr) and np.array_equal(te, rte)
