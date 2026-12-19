import numpy as np
import pytest

from practice import load

ex1 = load("day_006", "ex1_elasticnet")
ex2 = load("day_006", "ex2_quantile")
ex3 = load("day_006", "ex3_estimator")

# sklearn ElasticNet(alpha=0.1, l1_ratio=0.5, tol=1e-12, max_iter=100000) on the data from enet_data()
REF_ENET_W = [1.5064793785746773, 1.3901900009543822, 0.0, -0.0, -1.3633677649474603, 0.0]
REF_ENET_B = 0.5119646208069644


def enet_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 6))
    X[:, 1] = X[:, 0] + 0.1 * rng.normal(size=100)  # correlated pair
    y = X @ np.array([2.0, 1.0, 0.0, 0.0, -1.5, 0.0]) + 0.5 + rng.normal(scale=0.3, size=100)
    return X, y


def test_ex1_matches_sklearn():
    X, y = enet_data()
    w, b = ex1.fit_enet(X, y, alpha=0.1, l1_ratio=0.5)
    assert np.allclose(w, REF_ENET_W, atol=1e-5) and b == pytest.approx(REF_ENET_B, abs=1e-5)


def test_ex1_l1_ratio_one_is_lasso_sparse():
    X, y = enet_data()
    w, _ = ex1.fit_enet(X, y, alpha=0.3, l1_ratio=1.0)
    assert np.sum(np.abs(w) < 1e-8) >= 2
    w0, _ = ex1.fit_enet(X, y, alpha=100.0, l1_ratio=0.5)
    assert np.allclose(w0, 0)


def test_ex2_pinball_values():
    y, pred = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 1.0])
    assert ex2.pinball(y, pred, 0.5) == pytest.approx((0.5 + 0 + 1.0) / 3)
    assert ex2.pinball(y, pred, 0.9) == pytest.approx((0.1 + 0 + 1.8) / 3)


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9])
def test_ex2_quantile_coverage(q):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 2, size=(2000, 1))
    y = 1.0 + 2.0 * X[:, 0] + rng.normal(scale=0.5, size=2000)
    w, b = ex2.fit_quantile(X, y, q)
    coverage = np.mean(y <= X @ w + b)
    assert coverage == pytest.approx(q, abs=0.03)
    assert w[0] == pytest.approx(2.0, abs=0.2)


def test_ex3_matches_closed_form_and_score():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 3 + rng.normal(scale=0.1, size=80)
    m = ex3.RidgeRegressor(alpha=0.5).fit(X, y)
    Xc, yc = X - X.mean(0), y - y.mean()
    w = np.linalg.solve(Xc.T @ Xc + 0.5 * np.eye(3), Xc.T @ yc)
    assert np.allclose(m.coef_, w) and m.n_features_in_ == 3
    assert m.score(X, y) > 0.99


def test_ex3_sklearn_api():
    from sklearn.base import clone
    from sklearn.exceptions import NotFittedError
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = ex3.RidgeRegressor(alpha=3.0)
    assert m.get_params() == {"alpha": 3.0} and clone(m).alpha == 3.0
    with pytest.raises(NotFittedError):
        m.predict(np.ones((2, 3)))
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 20))
    y = X[:, 0] + rng.normal(scale=1.0, size=60)
    gs = GridSearchCV(make_pipeline(StandardScaler(), ex3.RidgeRegressor()),
                      {"ridgeregressor__alpha": [0.01, 10.0, 100.0]}, cv=5).fit(X, y)
    assert gs.best_params_["ridgeregressor__alpha"] > 0.01
