import numpy as np
import pytest

from practice import load

ex1 = load("day_016", "ex1_impurity")
ex2 = load("day_016", "ex2_clf_split")
ex3 = load("day_016", "ex3_reg_split")


def test_ex1_values():
    c = np.array([[5, 5], [10, 0], [0, 0], [2, 1]])
    assert np.allclose(ex1.gini(c), [0.5, 0.0, 0.0, 1 - (4 + 1) / 9])
    assert np.allclose(ex1.entropy(c), [1.0, 0.0, 0.0, -(2 / 3 * np.log2(2 / 3) + 1 / 3 * np.log2(1 / 3))])
    assert ex1.gini(np.ones((3, 4, 5))).shape == (3, 4)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_ex2_matches_sklearn_stump(criterion):
    pytest.importorskip("sklearn")
    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = ((X[:, 2] > 0.3) ^ (rng.random(300) < 0.15)).astype(int) + (X[:, 4] > 1.2)
    f, t, gain = ex2.best_split(X, y, criterion)
    tree = DecisionTreeClassifier(max_depth=1, criterion=criterion, random_state=0).fit(X, y).tree_
    assert f == tree.feature[0] and t == pytest.approx(tree.threshold[0])
    imp = tree.impurity
    w = tree.n_node_samples / tree.n_node_samples[0]
    assert gain == pytest.approx(imp[0] - w[1] * imp[1] - w[2] * imp[2])


def test_ex2_pure_or_constant_node():
    X = np.ones((5, 2))
    assert ex2.best_split(X, np.array([0, 1, 0, 1, 1])) == (None, None, 0.0)
    X2 = np.arange(10.0)[:, None]
    f, t, g = ex2.best_split(X2, (X2[:, 0] > 6).astype(int))
    assert (f, t) == (0, 6.5) and g == pytest.approx(0.42)


def test_ex3_matches_sklearn_stump():
    pytest.importorskip("sklearn")
    from sklearn.tree import DecisionTreeRegressor
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 4))
    y = np.where(X[:, 1] < -0.2, 3.0, -1.0) + 0.5 * X[:, 3] + rng.normal(scale=0.3, size=400)
    f, t, gain = ex3.best_reg_split(X, y)
    tree = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, y).tree_
    assert f == tree.feature[0] and t == pytest.approx(tree.threshold[0])
    w = tree.n_node_samples / tree.n_node_samples[0]
    assert gain == pytest.approx(tree.impurity[0] - w[1] * tree.impurity[1] - w[2] * tree.impurity[2])


def test_ex3_is_fast():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(200_000, 3)), rng.normal(size=200_000)
    ex3.best_reg_split(X, y)  # should take well under a second
