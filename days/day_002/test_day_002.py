import warnings

import numpy as np
import pytest

from practice import load

ex1 = load("day_002", "ex1_sigmoid_bce")
ex2 = load("day_002", "ex2_logreg")
ex3 = load("day_002", "ex3_softmax")
ex4 = load("day_002", "ex4_softmax_reg")


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        up = f(x)
        x[i] = old - eps
        down = f(x)
        x[i] = old
        g[i] = (up - down) / (2 * eps)
    return g


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X @ np.array([2.0, -1.0]) + 0.5 + rng.normal(scale=0.8, size=300) > 0).astype(int)
    return X, y


@pytest.fixture
def multi_data():
    rng = np.random.default_rng(1)
    centers = np.array([[0, 3], [3, -2], [-3, -2]])
    y = rng.integers(0, 3, size=300)
    X = centers[y] + rng.normal(size=(300, 2))
    return X, y


def test_ex1_sigmoid_values_and_stability():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = ex1.sigmoid(np.array([-1000.0, 0.0, 1000.0, 2.0]))
    assert np.allclose(s, [0.0, 0.5, 1.0, 1 / (1 + np.exp(-2))])


def test_ex1_bce_matches_naive_and_stays_finite():
    z, y = np.array([-2.0, 0.5, 3.0]), np.array([0, 1, 1])
    p = 1 / (1 + np.exp(-z))
    naive = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert ex1.bce_with_logits(z, y) == pytest.approx(naive)
    big = ex1.bce_with_logits(np.array([1000.0, -1000.0]), np.array([0, 1]))
    assert big == pytest.approx(1000.0)


def test_ex2_first_order_optimality(binary_data):
    X, y = binary_data
    lam = 0.01
    m = ex2.LogisticRegression(lam=lam, lr=0.5, epochs=3000).fit(X, y)
    p = 1 / (1 + np.exp(-(X @ m.w + m.b)))
    gw = X.T @ (p - y) / len(y) + lam * m.w
    gb = np.mean(p - y)
    assert np.linalg.norm(gw) < 1e-4 and abs(gb) < 1e-4, "not at the optimum"


def test_ex2_predictions(binary_data):
    X, y = binary_data
    m = ex2.LogisticRegression().fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (300,) and np.all((proba > 0) & (proba < 1))
    assert np.array_equal(m.predict(X), (proba >= 0.5).astype(int))
    assert np.mean(m.predict(X) == y) > 0.85


def test_ex2_l2_shrinks(binary_data):
    X, y = binary_data
    norms = [np.linalg.norm(ex2.LogisticRegression(lam=lam).fit(X, y).w) for lam in (0.0, 0.1, 1.0)]
    assert norms[0] > norms[1] > norms[2]


def test_ex3_softmax_stable():
    Z = np.array([[1000.0, 1000.0, 0.0], [1.0, 2.0, 3.0]])
    S = ex3.softmax(Z)
    assert np.all(np.isfinite(S)) and np.allclose(S.sum(1), 1)
    assert np.allclose(S[0], [0.5, 0.5, 0.0])
    e = np.exp([1.0, 2.0, 3.0])
    assert np.allclose(S[1], e / e.sum())


def test_ex3_cross_entropy_and_grad():
    rng = np.random.default_rng(2)
    Z, y = rng.normal(size=(5, 4)), np.array([0, 3, 1, 1, 2])
    loss, dZ = ex3.cross_entropy(Z, y)
    S = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
    assert loss == pytest.approx(-np.mean(np.log(S[np.arange(5), y])))
    assert np.allclose(dZ, num_grad(lambda z: ex3.cross_entropy(z, y)[0], Z.copy()), atol=1e-6)


def test_ex4_fits_three_blobs(multi_data):
    X, y = multi_data
    W, b = ex4.fit_softmax(X, y, k=3)
    assert W.shape == (2, 3) and b.shape == (3,)
    assert np.mean(ex4.predict(X, W, b) == y) > 0.95


def test_ex4_loss_decreases_with_training(multi_data):
    X, y = multi_data
    ce = load("day_002", "ex3_softmax").cross_entropy
    losses = [ce(X @ W + b, y)[0] for W, b in (ex4.fit_softmax(X, y, 3, epochs=e) for e in (1, 10, 200))]
    assert losses[0] > losses[1] > losses[2]
