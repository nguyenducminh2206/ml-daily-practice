import numpy as np
import pytest

from practice import load

ex1 = load("day_004", "ex1_poly")
ex2 = load("day_004", "ex2_optimizers")
ex3 = load("day_004", "ex3_newton_logreg")

REF_ADAM = [0.8101424839029282, -1.8572151424292265]  # torch.optim.Adam, float64


def test_ex1_order_and_values():
    X = np.array([[2.0, 3.0]])
    assert np.allclose(ex1.poly_features(X, 2), [[1, 2, 3, 4, 6, 9]])
    assert np.allclose(ex1.poly_features(X, 2, include_bias=False), [[2, 3, 4, 6, 9]])


def test_ex1_shape_three_features():
    X = np.random.default_rng(0).normal(size=(5, 3))
    P = ex1.poly_features(X, 3)
    assert P.shape == (5, 20)  # C(3+3, 3)
    assert np.allclose(P[:, -1], X[:, 2] ** 3)


def test_ex1_poly_fit_recovers_curve():
    x = np.linspace(-2, 2, 50)[:, None]
    y = 1 - 2 * x[:, 0] + 0.5 * x[:, 0] ** 3
    coef = np.linalg.lstsq(ex1.poly_features(x, 3), y, rcond=None)[0]
    assert np.allclose(coef, [1, -2, 0, 0.5], atol=1e-8)


def test_ex2_momentum_matches_manual():
    opt = ex2.Momentum(lr=0.1, beta=0.9)
    p = np.array([1.0])
    p1 = opt.step(p, np.array([1.0]))
    p2 = opt.step(p1, np.array([1.0]))
    assert p == pytest.approx([1.0]), "input mutated"
    assert p1 == pytest.approx([0.9]) and p2 == pytest.approx([0.9 - 0.1 * 1.9])


def test_ex2_adam_first_step_is_lr_sized():
    opt = ex2.Adam(lr=0.01)
    p = opt.step(np.array([1.0, 1.0]), np.array([1e-3, 50.0]))
    assert np.allclose(p, [0.99, 0.99], atol=1e-5)  # bias correction: first step ~ lr * sign(grad)


def test_ex2_adam_matches_reference_two_steps():
    # reference values computed with torch.optim.Adam(lr=0.1) on params [1.0, -2.0]
    opt = ex2.Adam(lr=0.1)
    p = np.array([1.0, -2.0])
    p = opt.step(p, np.array([0.5, -1.0]))
    p = opt.step(p, np.array([0.2, 0.3]))
    assert np.allclose(p, REF_ADAM, atol=1e-6)


@pytest.mark.parametrize("make", [lambda: ex2.Momentum(0.05), lambda: ex2.Adam(0.1)])
def test_ex2_minimizes_ill_conditioned_quadratic(make):
    A = np.diag([1.0, 50.0])
    p, opt = np.array([5.0, 5.0]), make()
    for _ in range(500):
        p = opt.step(p, A @ p)
    assert np.linalg.norm(p) < 1e-2


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X @ np.array([1.5, -2.0, 0.5]) + 0.3 + rng.logistic(size=400) > 0).astype(int)
    return X, y


@pytest.mark.parametrize("lam", [0.0, 0.1])
def test_ex3_reaches_optimum(binary_data, lam):
    X, y = binary_data
    w, b = ex3.fit_newton(X, y, lam=lam, n_iter=15)
    p = 1 / (1 + np.exp(-(X @ w + b)))
    assert np.linalg.norm(X.T @ (p - y) / len(y) + lam * w) < 1e-10
    assert abs(np.mean(p - y)) < 1e-10


def test_ex3_converges_fast(binary_data):
    X, y = binary_data
    w5, b5 = ex3.fit_newton(X, y, n_iter=6)
    w20, b20 = ex3.fit_newton(X, y, n_iter=20)
    assert np.allclose(w5, w20, atol=1e-6) and b5 == pytest.approx(b20, abs=1e-6)
