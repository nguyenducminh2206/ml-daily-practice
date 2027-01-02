import numpy as np
import pytest

from practice import load

ex1 = load("day_020", "ex1_kmeanspp")
ex2 = load("day_020", "ex2_kmeans")
ex3 = load("day_020", "ex3_pca")

pytest.importorskip("sklearn")


def blobs(seed=0, n=600):
    rng = np.random.default_rng(seed)
    C = np.array([[0, 0], [6, 0], [0, 6], [6, 6]], float)
    y = rng.integers(0, 4, n)
    return C[y] + rng.normal(size=(n, 2)), y


def test_ex1_spreads_centers():
    X, _ = blobs()
    C = ex1.kmeans_pp(X, 4, seed=1)
    assert C.shape == (4, 2)
    assert all(any(np.all(c == x) for x in X) for c in C), "centers must be data points"
    d = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))[np.triu_indices(4, 1)]
    assert d.min() > 3  # one center per blob, almost surely
    assert np.array_equal(C, ex1.kmeans_pp(X, 4, seed=1))


def test_ex1_distribution():
    X = np.array([[0.0], [1.0], [10.0]])
    rng_seeds = range(400)
    second = [ex1.kmeans_pp(X, 2, seed=s)[1, 0] for s in rng_seeds]
    firsts = [ex1.kmeans_pp(X, 2, seed=s)[0, 0] for s in rng_seeds]
    # when the first center is 0, P(second = 10) = 100 / 101
    picks = [s for f, s in zip(firsts, second) if f == 0.0]
    assert np.mean(np.array(picks) == 10.0) > 0.9


def test_ex2_matches_sklearn_with_same_init():
    from sklearn.cluster import KMeans
    X, _ = blobs(2)
    init = X[[0, 1, 2, 3]]
    C, labels, inertia, _ = ex2.kmeans(X, init.copy())
    ref = KMeans(4, init=init, n_init=1, tol=1e-10, algorithm="lloyd").fit(X)
    assert np.allclose(C, ref.cluster_centers_) and np.array_equal(labels, ref.labels_)
    assert inertia == pytest.approx(ref.inertia_)


def test_ex2_empty_cluster_keeps_center():
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    C, labels, _, _ = ex2.kmeans(X, np.array([[0.0], [5.0], [100.0]]))
    assert C[2, 0] == 100.0 and set(labels) == {0, 1}


@pytest.mark.parametrize("k", [1, 3])
def test_ex3_matches_sklearn(k):
    from sklearn.decomposition import PCA as SkPCA
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5)) + 3
    m = ex3.PCA(k).fit(X)
    ref = SkPCA(k, svd_solver="full").fit(X)
    assert np.allclose(m.explained_variance_, ref.explained_variance_)
    assert np.allclose(m.explained_variance_ratio_, ref.explained_variance_ratio_)
    assert np.allclose(np.abs(m.components_ @ ref.components_.T), np.eye(k), atol=1e-8)  # same axes up to sign
    Z = m.transform(X)
    assert np.allclose(np.abs(Z), np.abs(ref.transform(X)))
    assert np.allclose(m.inverse_transform(Z), ref.inverse_transform(ref.transform(X)))


def test_ex3_sign_convention_and_full_reconstruction():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 4))
    m = ex3.PCA(4).fit(X)
    top = m.components_[np.arange(4), np.abs(m.components_).argmax(1)]
    assert np.all(top > 0)
    assert np.allclose(m.inverse_transform(m.transform(X)), X)
