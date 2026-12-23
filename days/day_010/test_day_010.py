import numpy as np
import pytest

from practice import load

ex1 = load("day_010", "ex1_stratified")
ex2 = load("day_010", "ex2_group")
ex3 = load("day_010", "ex3_leakage")


def check_partition(folds, n, k):
    assert len(folds) == k
    vals = np.concatenate([v for _, v in folds])
    assert np.array_equal(np.sort(vals), np.arange(n))
    for tr, va in folds:
        assert np.array_equal(np.sort(np.r_[tr, va]), np.arange(n))


def test_ex1_stratified():
    rng = np.random.default_rng(0)
    y = rng.choice(3, 103, p=[0.7, 0.2, 0.1])
    folds = ex1.stratified_kfold(y, 5, seed=1)
    check_partition(folds, 103, 5)
    for c in range(3):
        counts = [np.sum(y[va] == c) for _, va in folds]
        assert max(counts) - min(counts) <= 1
    sizes = [len(va) for _, va in folds]
    assert max(sizes) - min(sizes) <= 1


def test_ex1_seeded_and_shuffled():
    y = np.repeat([0, 1], 50)
    a, b = ex1.stratified_kfold(y, 5, 3), ex1.stratified_kfold(y, 5, 3)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
    assert not np.array_equal(np.sort(a[0][1]), np.r_[0:10, 50:60])


def test_ex2_group_kfold():
    rng = np.random.default_rng(2)
    groups = rng.choice(30, 400, p=rng.dirichlet(np.ones(30)))
    folds = ex2.group_kfold(groups, 4)
    check_partition(folds, 400, 4)
    seen = [set(groups[va]) for _, va in folds]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not seen[i] & seen[j], "group leaked across folds"
    sizes = [len(va) for _, va in folds]
    assert max(sizes) - min(sizes) <= np.bincount(groups).max()


def test_ex2_matches_sklearn_sizes():
    pytest.importorskip("sklearn")
    from sklearn.model_selection import GroupKFold
    groups = np.repeat(np.arange(8), [10, 7, 7, 5, 4, 3, 2, 1])
    ref = sorted(len(va) for _, va in GroupKFold(3).split(groups, groups=groups))
    assert sorted(len(va) for _, va in ex2.group_kfold(groups, 3)) == ref


def test_ex3_top_k():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    X = rng.normal(size=(200, 6))
    X[:, 4] += 2 * y
    X[:, 1] -= 1 * y
    assert set(ex3.top_k_features(X, y, 2)) == {1, 4}


def test_ex3_leakage_inflates_score():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 2000))  # pure noise, labels random
    y = rng.integers(0, 2, 60)
    folds = [(np.setdiff1d(np.arange(60), va), va) for va in np.array_split(rng.permutation(60), 5)]
    leaky = ex3.cv_accuracy(X, y, folds, 20, leak=True)
    clean = ex3.cv_accuracy(X, y, folds, 20, leak=False)
    assert leaky > 0.75, "selection on all data should look great"
    assert abs(clean - 0.5) < 0.2, "honest CV on noise should be near chance"
