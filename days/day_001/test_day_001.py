import numpy as np
import pytest

from practice import load

ex1 = load("day_001", "ex1_scaler")
ex2 = load("day_001", "ex2_mse_grad")
ex3 = load("day_001", "ex3_gd")
ex4 = load("day_001", "ex4_ridge")


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    w_true, b_true = np.array([2.0, -1.0, 0.5]), 3.0
    y = X @ w_true + b_true + rng.normal(scale=0.1, size=200)
    return X, y, w_true, b_true


# ---------------------------------------------------------------- ex1
def test_ex1_fit_transform_stats():
    X = np.random.default_rng(0).normal(5, 3, size=(100, 4))
    Z = ex1.StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)


def test_ex1_constant_column_and_no_mutation():
    X = np.array([[1.0, 7.0], [3.0, 7.0], [5.0, 7.0]])
    X_copy = X.copy()
    sc = ex1.StandardScaler().fit(X)
    Z = sc.transform(X)
    assert np.allclose(Z[:, 1], 0) and np.all(np.isfinite(Z))
    assert np.array_equal(X, X_copy)
    assert np.allclose(sc.inverse_transform(Z), X)


def test_ex1_fit_on_train_only():
    rng = np.random.default_rng(1)
    train, test = rng.normal(0, 1, (100, 2)), rng.normal(3, 1, (50, 2))
    sc = ex1.StandardScaler().fit(train)
    assert np.allclose(sc.mean_, train.mean(0))
    assert not np.allclose(sc.transform(test).mean(0), 0)


def test_ex1_transform_before_fit_raises():
    sc = ex1.StandardScaler()
    with pytest.raises(RuntimeError) as exc:
        sc.transform(np.ones((2, 2)))
    assert not isinstance(exc.value, NotImplementedError)


# ---------------------------------------------------------------- ex2
def test_ex2_loss_value():
    X = np.array([[1.0], [2.0]])
    loss, dw, db = ex2.mse_loss_and_grad(X, np.array([1.0, 1.0]), np.array([1.0]), 0.0)
    assert loss == pytest.approx(0.5)          # residuals 0 and 1
    assert dw == pytest.approx([2.0])          # (2/2) * (1*0 + 2*1)
    assert db == pytest.approx(1.0)


def test_ex2_grad_matches_numerical(reg_data):
    X, y, _, _ = reg_data
    rng = np.random.default_rng(3)
    w, b = rng.normal(size=3), 0.7
    _, dw, db = ex2.mse_loss_and_grad(X, y, w, b)

    def f(p):
        return ex2.mse_loss_and_grad(X, y, p[:3], p[3])[0]

    params = np.append(w, b)
    before = params.copy()
    num = ex2.numerical_grad(f, params)
    assert np.array_equal(params, before), "numerical_grad mutated params"
    assert np.allclose(num, np.append(dw, db), rtol=1e-4, atol=1e-6)


def test_ex2_numerical_grad_simple():
    g = ex2.numerical_grad(lambda p: float(np.sum(p ** 2)), np.array([1.0, -2.0, 3.0]))
    assert np.allclose(g, [2.0, -4.0, 6.0], atol=1e-5)


# ---------------------------------------------------------------- ex3
def test_ex3_full_batch_recovers_weights(reg_data):
    X, y, w_true, b_true = reg_data
    w, b, hist = ex3.fit_gd(X, y, lr=0.1, epochs=300)
    assert np.allclose(w, w_true, atol=0.05) and b == pytest.approx(b_true, abs=0.05)
    assert len(hist) == 300
    assert all(h2 <= h1 + 1e-12 for h1, h2 in zip(hist, hist[1:])), "full-batch loss went up"


def test_ex3_minibatch_converges_and_is_seeded(reg_data):
    X, y, w_true, b_true = reg_data
    w1, b1, hist = ex3.fit_gd(X, y, lr=0.05, epochs=50, batch_size=32, seed=7)
    w2, b2, _ = ex3.fit_gd(X, y, lr=0.05, epochs=50, batch_size=32, seed=7)
    assert np.allclose(w1, w_true, atol=0.05) and b1 == pytest.approx(b_true, abs=0.05)
    assert np.array_equal(w1, w2) and b1 == b2, "same seed must give same result"
    assert hist[-1] < hist[0]


# ---------------------------------------------------------------- ex4
def test_ex4_alpha_zero_is_ols(reg_data):
    X, y, _, _ = reg_data
    w, b = ex4.fit_ridge(X, y, alpha=0.0)
    coef, *_ = np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)
    assert np.allclose(w, coef[:3]) and b == pytest.approx(coef[3])


def test_ex4_matches_known_ridge_solution():
    X = np.array([[1.0, 2.0], [2.0, 0.0], [3.0, 1.0], [4.0, 3.0]])
    y = np.array([1.0, 2.0, 2.5, 4.0])
    w, b = ex4.fit_ridge(X, y, alpha=1.0)
    # reference from sklearn.linear_model.Ridge(alpha=1.0).fit(X, y)
    assert np.allclose(w, [0.75, 0.125], atol=1e-6)
    assert b == pytest.approx(0.3125, abs=1e-6)


def test_ex4_shrinks_and_handles_duplicate_columns(reg_data):
    X, y, _, _ = reg_data
    norms = [np.linalg.norm(ex4.fit_ridge(X, y, a)[0]) for a in (0.0, 10.0, 1000.0)]
    assert norms[0] > norms[1] > norms[2]
    Xdup = np.c_[X[:, :1], X[:, :1]]   # X.T @ X is singular here
    w, _ = ex4.fit_ridge(Xdup, y, alpha=1.0)
    assert np.all(np.isfinite(w)) and w[0] == pytest.approx(w[1])


def test_ex4_intercept_not_penalized():
    X = np.random.default_rng(5).normal(size=(50, 2))
    y = X @ np.array([1.0, 1.0]) + 100.0
    _, b = ex4.fit_ridge(X, y, alpha=1e6)
    assert b == pytest.approx(100.0, abs=1.0)
