import numpy as np
import pytest

from practice import load

ex1 = load("day_017", "ex1_tree_clf")
ex2 = load("day_017", "ex2_importance")
ex3 = load("day_017", "ex3_tree_reg")

pytest.importorskip("sklearn")


def clf_data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = ((X[:, 0] > 0) & (X[:, 1] > -0.5)).astype(int) + (X[:, 2] > 1.0)
    flip = rng.random(n) < 0.1
    return X, np.where(flip, rng.integers(0, 3, n), y)


@pytest.mark.parametrize("depth, mss", [(1, 2), (3, 2), (4, 20)])
def test_ex1_matches_sklearn(depth, mss):
    from sklearn.tree import DecisionTreeClassifier
    X, y = clf_data()
    Q, _ = clf_data(1, 200)
    m = ex1.TreeClassifier(max_depth=depth, min_samples_split=mss).fit(X, y)
    ref = DecisionTreeClassifier(max_depth=depth, min_samples_split=mss, random_state=0).fit(X, y)
    assert np.allclose(m.predict_proba(Q), ref.predict_proba(Q))
    assert np.array_equal(m.predict(Q), ref.predict(Q))


def test_ex1_full_tree_fits_train():
    X, y = clf_data(2, 150)
    assert np.mean(ex1.TreeClassifier().fit(X, y).predict(X) == y) == 1.0


def test_ex2_matches_sklearn_importances():
    from sklearn.tree import DecisionTreeClassifier
    X, y = clf_data(3)
    m = ex1.TreeClassifier(max_depth=4).fit(X, y)
    ref = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    imp = ex2.feature_importances(m, 4)
    assert imp.sum() == pytest.approx(1.0) and np.allclose(imp, ref.feature_importances_)


@pytest.mark.parametrize("depth", [2, 5])
def test_ex3_matches_sklearn(depth):
    from sklearn.tree import DecisionTreeRegressor
    rng = np.random.default_rng(4)
    X = rng.uniform(-3, 3, size=(300, 3))
    y = np.sin(X[:, 0]) + 0.3 * X[:, 1] ** 2 + rng.normal(scale=0.1, size=300)
    Q = rng.uniform(-3, 3, size=(100, 3))
    m = ex3.TreeRegressor(max_depth=depth).fit(X, y)
    ref = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y)
    assert np.allclose(m.predict(Q), ref.predict(Q))
    if depth == 2:  # deeper nodes have tied splits that sklearn breaks with its feature shuffle
        assert np.allclose(ex2.feature_importances(m, 3), ref.feature_importances_)
