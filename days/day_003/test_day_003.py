import numpy as np
import pytest

from practice import load

ex1 = load("day_003", "ex1_lasso")
ex2 = load("day_003", "ex2_huber")
ex3 = load("day_003", "ex3_cv_alpha")


@pytest.fixture
def sparse_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 10))
    w_true = np.zeros(10)
    w_true[[0, 3, 7]] = [3.0, -2.0, 1.5]
    y = X @ w_true + 1.0 + rng.normal(scale=0.5, size=200)
    return X, y, w_true


def test_ex1_soft_threshold():
    z = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    assert np.allclose(ex1.soft_threshold(z, 1.0), [-2.0, 0.0, 0.0, 0.0, 2.0])


def test_ex1_lasso_kkt(sparse_data):
    X, y, _ = sparse_data
    alpha = 0.1
    w, b = ex1.fit_lasso(X, y, alpha)
    r = y - X @ w - b
    g = X.T @ r / len(y)  # optimality: g_j = alpha*sign(w_j) if w_j != 0, else |g_j| <= alpha
    nz = np.abs(w) > 1e-8
    assert np.allclose(g[nz], alpha * np.sign(w[nz]), atol=1e-4)
    assert np.all(np.abs(g[~nz]) <= alpha + 1e-4)
    assert abs(r.mean()) < 1e-6


def test_ex1_lasso_is_sparse(sparse_data):
    X, y, w_true = sparse_data
    w, _ = ex1.fit_lasso(X, y, alpha=0.2)
    assert set(np.flatnonzero(np.abs(w) > 1e-8)) == set(np.flatnonzero(w_true))
    w_big, _ = ex1.fit_lasso(X, y, alpha=10.0)
    assert np.allclose(w_big, 0)


def test_ex2_huber_values_and_grad():
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([1.0, 2.0, 10.0])
    loss, dw, db = ex2.huber_loss_and_grad(X, y, np.array([1.0]), 0.0, delta=1.0)
    assert loss == pytest.approx((0 + 0 + (7 - 0.5)) / 3)  # residuals 0, 0, -7
    assert dw == pytest.approx([-1.0])                    # clipped residual -1, times x=3, / 3
    assert db == pytest.approx(-1 / 3)


def test_ex2_grad_numerical():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(30, 3)), rng.normal(scale=3, size=30)
    w, b = rng.normal(size=3), 0.3
    _, dw, db = ex2.huber_loss_and_grad(X, y, w, b, delta=0.7)
    eps, p = 1e-6, np.append(w, b)
    f = lambda q: ex2.huber_loss_and_grad(X, y, q[:3], q[3], 0.7)[0]
    num = np.array([(f(p + eps * e) - f(p - eps * e)) / (2 * eps) for e in np.eye(4)])
    assert np.allclose(num, np.append(dw, db), atol=1e-6)


def test_ex2_robust_to_outliers():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 1))
    y = 2.0 * X[:, 0] + 1.0 + rng.normal(scale=0.1, size=200)
    y[:10] += 50.0  # outliers
    w, b = ex2.fit_huber(X, y)
    ols = np.linalg.lstsq(np.c_[X, np.ones(200)], y, rcond=None)[0]
    assert abs(w[0] - 2.0) < 0.1 and abs(b - 1.0) < 0.2
    assert abs(ols[1] - 1.0) > 1.0, "sanity: OLS intercept is pulled by outliers"


def test_ex3_kfold_partition():
    folds = ex3.kfold_indices(23, 5, seed=3)
    assert len(folds) == 5
    vals = np.concatenate([v for _, v in folds])
    assert np.array_equal(np.sort(vals), np.arange(23))
    assert {len(v) for _, v in folds} <= {4, 5}
    for tr, va in folds:
        assert not set(tr) & set(va) and len(tr) + len(va) == 23
    assert not np.array_equal(vals, np.arange(23)), "indices should be shuffled"
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, ex3.kfold_indices(23, 5, seed=3)))


def test_ex3_select_alpha_prefers_regularization():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 30))
    y = X[:, 0] + rng.normal(scale=2.0, size=40)
    alphas = [0.0, 1.0, 10.0, 100.0]
    best, scores = ex3.select_alpha(X, y, alphas, k=5)
    assert len(scores) == 4 and best == alphas[int(np.argmin(scores))]
    assert best > 0 and scores[0] > min(scores)
