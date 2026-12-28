import numpy as np
import pytest

from practice import load

ex1 = load("day_015", "ex1_distances")
ex2 = load("day_015", "ex2_knn_clf")
ex3 = load("day_015", "ex3_loo_k")


def blobs(seed, n=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = np.array([[0, 0], [2.5, 0], [0, 2.5]])[y] + rng.normal(size=(n, 2))
    return X, y


def test_ex1_sq_euclidean():
    rng = np.random.default_rng(0)
    Q, X = rng.normal(size=(7, 4)), rng.normal(size=(9, 4))
    ref = ((Q[:, None] - X[None]) ** 2).sum(-1)
    D = ex1.sq_euclidean(Q, X)
    assert D.shape == (7, 9) and np.allclose(D, ref) and D.min() >= 0
    assert np.allclose(np.diag(ex1.sq_euclidean(X, X)), 0, atol=1e-12)


def test_ex1_cosine():
    spatial = pytest.importorskip("scipy.spatial.distance")
    rng = np.random.default_rng(1)
    Q, X = rng.normal(size=(5, 3)), rng.normal(size=(6, 3))
    assert np.allclose(ex1.cosine_distance(Q, X), spatial.cdist(Q, X, "cosine"))
    Z = ex1.cosine_distance(np.zeros((1, 3)), X)
    assert np.allclose(Z, 1.0)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 5, 15])
def test_ex2_matches_sklearn(weights, k):
    pytest.importorskip("sklearn")
    from sklearn.neighbors import KNeighborsClassifier
    X, y = blobs(2)
    Q, _ = blobs(3, n=100)
    m = ex2.KNN(k, weights).fit(X, y)
    ref = KNeighborsClassifier(k, weights=weights).fit(X, y)
    assert np.allclose(m.predict_proba(Q), ref.predict_proba(Q))
    assert np.array_equal(m.predict(Q), ref.predict(Q))


def test_ex2_exact_match_distance_weights():
    X, y = np.array([[0.0], [1.0], [2.0]]), np.array([0, 1, 1])
    P = ex2.KNN(3, "distance").fit(X, y).predict_proba(np.array([[0.0]]))
    assert np.allclose(P, [[1.0, 0.0]])


def test_ex3_matches_brute_force():
    X, y = blobs(4, n=120)
    ks = [1, 3, 7, 15]
    got = ex3.loo_errors(X, y, ks)
    for k, err in zip(ks, got):
        wrong = 0
        for i in range(len(y)):
            d = ((X - X[i]) ** 2).sum(1)
            d[i] = np.inf
            nb = np.argsort(d, kind="stable")[:k]
            wrong += np.bincount(y[nb], minlength=3).argmax() != y[i]
        assert err == pytest.approx(wrong / len(y))
