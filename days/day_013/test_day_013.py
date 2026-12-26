import numpy as np
import pytest

from practice import load

ex1 = load("day_013", "ex1_nested_cv")
ex2 = load("day_013", "ex2_target_encoding")
ex3 = load("day_013", "ex3_adversarial")


def reg_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(90, 25))
    return X, X[:, :3] @ np.array([1.0, -1.0, 0.5]) + rng.normal(scale=1.5, size=90)


def test_ex1_matches_sklearn_nested():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, KFold, cross_validate
    X, y = reg_data()
    alphas = [0.1, 1.0, 10.0, 100.0]
    mse, chosen = ex1.nested_cv(X, y, alphas)
    gs = GridSearchCV(Ridge(), {"alpha": alphas}, cv=KFold(3), scoring="neg_mean_squared_error")
    ref = cross_validate(gs, X, y, cv=KFold(5), scoring="neg_mean_squared_error", return_estimator=True)
    assert np.allclose(mse, -ref["test_score"])
    assert list(chosen) == [e.best_params_["alpha"] for e in ref["estimator"]]


def test_ex1_nested_is_not_optimistic():
    X, y = reg_data(1)
    alphas = [0.0, 0.1, 1.0, 10.0, 100.0]
    mse, _ = ex1.nested_cv(X, y, alphas)
    fit_ridge = load("day_001", "ex4_ridge").fit_ridge
    folds = np.array_split(np.arange(len(y)), 5)
    best_flat = min(np.mean([np.mean((X[v] @ w + b - y[v]) ** 2)
                             for v in folds
                             for w, b in [fit_ridge(np.delete(X, v, 0), np.delete(y, v), a)]]) for a in alphas)
    assert np.mean(mse) >= best_flat - 1e-9  # selecting on the test folds can only look better


def test_ex2_fit_transform_values():
    cat_tr = np.array(["a", "a", "b", "c", "c", "c"])
    y_tr = np.array([1, 0, 1, 1, 1, 0])
    out = ex2.te_fit_transform(cat_tr, y_tr, np.array(["a", "b", "z"]), m=2.0)
    prior = 4 / 6
    assert np.allclose(out, [(1 + 2 * prior) / 4, (1 + 2 * prior) / 3, prior])


def test_ex2_oof_matches_brute_force():
    rng = np.random.default_rng(2)
    cat, y = rng.integers(0, 8, 60), rng.integers(0, 2, 60)
    folds = [(np.setdiff1d(np.arange(60), v), v) for v in np.array_split(rng.permutation(60), 4)]
    got = ex2.te_oof(cat, y, folds, m=5.0)
    for tr, va in folds:
        for i in va:
            prior = y[tr].mean()
            mask = cat[tr] == cat[i]
            assert got[i] == pytest.approx((y[tr][mask].sum() + 5 * prior) / (mask.sum() + 5))


def test_ex2_in_sample_encoding_leaks():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    cat, y = rng.integers(0, 400, 1000), rng.integers(0, 2, 1000)  # high cardinality, no signal
    folds = [(np.setdiff1d(np.arange(1000), v), v) for v in np.array_split(rng.permutation(1000), 5)]
    leaky = ex2.te_fit_transform(cat, y, cat, m=1.0)
    honest = ex2.te_oof(cat, y, folds, m=1.0)
    assert skm.roc_auc_score(y, leaky) > 0.75
    assert abs(skm.roc_auc_score(y, honest) - 0.5) < 0.06


def test_ex3_detects_shift():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(4)
    A, B = rng.normal(size=(500, 5)), rng.normal(size=(500, 5))
    assert abs(ex3.adversarial_auc(A, B) - 0.5) < 0.07
    B[:, 2] += 1.0
    assert ex3.adversarial_auc(A, B) > 0.7
