import numpy as np
import pytest

from practice import load

ex1 = load("day_019", "ex1_gbr")
ex2 = load("day_019", "ex2_gbc")
ex3 = load("day_019", "ex3_staged")

pytest.importorskip("sklearn")


def reg(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 3))
    return X, np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(scale=0.2, size=n)


def clf(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return X, (X[:, 0] * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.5, size=n) > 0).astype(int)


def test_ex1_matches_sklearn():
    from sklearn.ensemble import GradientBoostingRegressor
    X, y = reg(0)
    Q, _ = reg(1, 100)
    m = ex1.GBRegressor(n_estimators=30, lr=0.1, max_depth=2).fit(X, y)
    ref = GradientBoostingRegressor(n_estimators=30, learning_rate=0.1, max_depth=2,
                                    random_state=0).fit(X, y)
    assert np.allclose(m.predict(Q), ref.predict(Q), atol=1e-8)


def test_ex1_train_loss_decreases():
    X, y = reg(2)
    losses = [np.mean((ex1.GBRegressor(n_estimators=k, max_depth=2).fit(X, y).predict(X) - y) ** 2) for k in (1, 10, 50)]
    assert losses[0] > losses[1] > losses[2]


def test_ex2_matches_sklearn():
    from sklearn.ensemble import GradientBoostingClassifier
    X, y = clf(3)
    Q, _ = clf(4, 100)
    m = ex2.GBClassifier(n_estimators=20, lr=0.2, max_depth=2).fit(X, y)
    ref = GradientBoostingClassifier(n_estimators=20, learning_rate=0.2, max_depth=2,
                                     random_state=0).fit(X, y)
    assert np.allclose(m.predict_proba(Q), ref.predict_proba(Q), atol=1e-8)
    assert np.array_equal(m.predict(Q), ref.predict(Q))


def test_ex3_staged_and_best():
    X, y = reg(5)
    Xv, yv = reg(6, 300)
    m = ex1.GBRegressor(n_estimators=150, lr=0.3, max_depth=3).fit(X, y)
    S = ex3.staged_predict(m, Xv)
    assert S.shape == (150, 300) and np.allclose(S[-1], m.predict(Xv))
    assert np.allclose(S[0], m.init_ + 0.3 * m.trees_[0].predict(Xv))
    best, curve = ex3.best_n_trees(m, Xv, yv)
    assert len(curve) == 150 and curve[best - 1] == pytest.approx(min(curve))
    assert best < 150  # lr=0.3 overfits eventually
