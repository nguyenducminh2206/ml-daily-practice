import numpy as np
import pytest

from practice import load

ex1 = load("day_012", "ex1_ndcg")
ex2 = load("day_012", "ex2_threshold")
ex3 = load("day_012", "ex3_ks_gini")


def scored(seed, n=1000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    return y, y * 0.8 + rng.normal(size=n)


@pytest.mark.parametrize("k", [3, 5, None])
def test_ex1_matches_sklearn(k):
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    rel = rng.integers(0, 4, (20, 8)).astype(float)
    rel[3] = 0  # a query with no relevant items
    scores = rng.random((20, 8))
    kk = k or 8
    assert ex1.ndcg_at_k(rel, scores, kk) == pytest.approx(skm.ndcg_score(rel, scores, k=k))


def test_ex1_perfect_ranking_is_one():
    rel = np.array([[3.0, 2.0, 0.0, 1.0]])
    assert ex1.ndcg_at_k(rel, rel + 1e-3 * np.arange(4)[::-1], 4) == pytest.approx(1.0)


def brute_force(y, p, cfp, cfn):
    best = None
    for t in np.r_[np.unique(p), np.inf]:
        pred = p >= t
        c = cfp * np.sum(pred & (y == 0)) + cfn * np.sum(~pred & (y == 1))
        if best is None or c < best[1] or (c == best[1] and t > best[0]):
            best = (t, c)
    return best


@pytest.mark.parametrize("cfp, cfn", [(1, 1), (1, 10), (5, 1)])
def test_ex2_matches_brute_force(cfp, cfn):
    y, s = scored(1, n=500)
    p = np.round(1 / (1 + np.exp(-s)), 2)  # ties on purpose
    t, c = ex2.best_threshold(y, p, cfp, cfn)
    bt, bc = brute_force(y, p, cfp, cfn)
    assert c == pytest.approx(bc) and t == pytest.approx(bt)


def test_ex2_expensive_misses_lower_the_threshold():
    y, s = scored(2)
    p = 1 / (1 + np.exp(-s))
    assert ex2.best_threshold(y, p, 1, 20)[0] < ex2.best_threshold(y, p, 1, 1)[0]


def test_ex3_ks_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    y, s = scored(3)
    s = np.round(s, 1)
    assert ex3.ks_stat(y, s) == pytest.approx(stats.ks_2samp(s[y == 1], s[y == 0]).statistic)


def test_ex3_gini_matches_auc():
    skm = pytest.importorskip("sklearn.metrics")
    y, s = scored(4)
    assert ex3.gini(y, s) == pytest.approx(2 * skm.roc_auc_score(y, s) - 1)


def test_ex3_decile_lift():
    y, s = scored(5, n=2000)
    lift = ex3.decile_lift(y, s)
    assert lift.shape == (10,) and lift[0] > 2 and lift[-1] < 0.6
    sizes = np.array([len(a) for a in np.array_split(np.arange(2000), 10)])
    assert np.average(lift, weights=sizes) == pytest.approx(1.0)
