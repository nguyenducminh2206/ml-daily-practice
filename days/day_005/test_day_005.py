import numpy as np
import pytest

from practice import load

ex1 = load("day_005", "ex1_class_weight")
ex2 = load("day_005", "ex2_poisson")
ex3 = load("day_005", "ex3_schedule")

# sklearn PoissonRegressor(alpha=0) on the small dataset below
REF_W, REF_B = [0.9688221547971784, 0.2313379588061522], -0.2059314564495343


def test_ex1_balanced_weights():
    y = np.array([0, 0, 0, 1])
    assert np.allclose(ex1.balanced_weights(y), [4 / 6, 4 / 6, 4 / 6, 2.0])
    y3 = np.array([2, 0, 2, 1, 2, 2])
    sw = ex1.balanced_weights(y3)
    assert np.allclose([sw[y3 == c].sum() for c in range(3)], 2.0)  # each class sums to n / k


def test_ex1_weighted_bce_value_and_grad():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 3)), rng.integers(0, 2, 20)
    w, b, sw = rng.normal(size=3), 0.2, rng.uniform(0.5, 2, 20)
    loss, dw, db = ex1.weighted_bce(X, y, w, b, sw)
    z = X @ w + b
    bce = np.logaddexp(0, z) - y * z
    assert loss == pytest.approx(np.sum(sw * bce) / sw.sum())
    eps, p = 1e-6, np.append(w, b)
    f = lambda q: ex1.weighted_bce(X, y, q[:3], q[3], sw)[0]
    num = np.array([(f(p + eps * e) - f(p - eps * e)) / (2 * eps) for e in np.eye(4)])
    assert np.allclose(num, np.append(dw, db), atol=1e-6)


def test_ex1_stable_for_huge_logits():
    loss, _, _ = ex1.weighted_bce(np.array([[1.0]]), np.array([0]), np.array([1000.0]), 0.0, np.ones(1))
    assert loss == pytest.approx(1000.0)


def test_ex2_recovers_rate_model():
    rng = np.random.default_rng(1)
    X = rng.normal(scale=0.5, size=(3000, 2))
    y = rng.poisson(np.exp(X @ np.array([0.8, -0.5]) + 1.0))
    w, b = ex2.fit_poisson(X, y)
    assert np.allclose(w, [0.8, -0.5], atol=0.06) and b == pytest.approx(1.0, abs=0.05)


def test_ex2_matches_sklearn_reference():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0], [0.5, 2.0], [1.5, 0.5]])
    y = np.array([1, 2, 3, 7, 2, 4])
    w, b = ex2.fit_poisson(X, y, lr=0.05, epochs=20000)
    assert np.allclose(w, REF_W, atol=1e-4) and b == pytest.approx(REF_B, abs=1e-4)


def test_ex3_schedule_shape():
    f = lambda s: ex3.lr_at(s, 1.0, warmup=10, total=110, min_lr=0.1)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.55)  # halfway through cosine
    assert f(110) == pytest.approx(0.1) and f(500) == pytest.approx(0.1)
    lrs = [f(s) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_ex3_early_stopping():
    es = ex3.EarlyStopping(patience=2, min_delta=0.01)
    decisions = [es.update(v) for v in [1.0, 0.9, 0.895, 0.892, 0.95]]
    assert decisions == [False, False, False, True, True]
    assert es.best == pytest.approx(0.9) and es.best_step == 1
