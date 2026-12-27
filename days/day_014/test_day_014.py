import numpy as np
import pytest

from practice import load

ex1 = load("day_014", "ex1_ovr_auc")
ex2 = load("day_014", "ex2_paired_auc")
ex3 = load("day_014", "ex3_temperature")


def multiclass(seed, n=600, k=4, scale=1.0):
    rng = np.random.default_rng(seed)
    y = rng.choice(k, n, p=[0.5, 0.25, 0.15, 0.1][:k])
    Z = rng.normal(size=(n, k))
    Z[np.arange(n), y] += 1.5
    return y, Z * scale


@pytest.mark.parametrize("avg", ["macro", "weighted"])
def test_ex1_matches_sklearn(avg):
    skm = pytest.importorskip("sklearn.metrics")
    y, Z = multiclass(0)
    P = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
    P = np.round(P, 2)
    P = P / P.sum(1, keepdims=True)  # ties after rounding
    ref = skm.roc_auc_score(y, P, multi_class="ovr", average=avg)
    assert ex1.ovr_auc(y, P, avg) == pytest.approx(ref)


def two_scores(seed, n=800):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    common = rng.normal(size=n)
    return y, y * 0.8 + common + 0.6 * rng.normal(size=n), y * 1.1 + common + 0.6 * rng.normal(size=n)


def test_ex2_ci_contains_diff_and_seeded():
    skm = pytest.importorskip("sklearn.metrics")
    y, sa, sb = two_scores(1)
    diff, lo, hi = ex2.paired_auc_diff_ci(y, sa, sb, seed=2)
    assert diff == pytest.approx(skm.roc_auc_score(y, sb) - skm.roc_auc_score(y, sa))
    assert lo < diff < hi and lo > 0  # B is truly better
    assert ex2.paired_auc_diff_ci(y, sa, sb, seed=2) == (diff, lo, hi)


def test_ex2_pairing_tightens_interval():
    y, sa, sb = two_scores(3)
    _, lo, hi = ex2.paired_auc_diff_ci(y, sa, sb, seed=4)
    _, lo_s, hi_s = ex2.paired_auc_diff_ci(y, sa, sa + 1e-9 * np.arange(len(sa)), seed=4)
    assert abs(lo_s) < 1e-3 and abs(hi_s) < 1e-3  # same model -> zero-width
    assert hi - lo < 0.08


def test_ex3_nll_value():
    Z, y = np.array([[2.0, 0.0], [0.0, 1.0]]), np.array([0, 1])
    expected = np.mean([np.log1p(np.exp(-1.0)), np.log1p(np.exp(-0.5))])
    assert ex3.nll(Z, y, 2.0) == pytest.approx(expected)


@pytest.mark.parametrize("scale, direction", [(4.0, "up"), (0.3, "down")])
def test_ex3_fixes_over_and_under_confidence(scale, direction):
    y, Z = multiclass(5, n=3000, scale=scale)
    T = ex3.fit_temperature(Z, y)
    assert (T > 1) if direction == "up" else (T < 1)
    eps = 1e-5
    dT = (ex3.nll(Z, y, T + eps) - ex3.nll(Z, y, T - eps)) / (2 * eps)
    assert abs(dT) < 1e-5
    assert ex3.nll(Z, y, T) < ex3.nll(Z, y, 1.0)
    assert np.array_equal((Z / T).argmax(1), Z.argmax(1))  # accuracy unchanged
