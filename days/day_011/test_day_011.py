import itertools

import numpy as np
import pytest

from practice import load

ex1 = load("day_011", "ex1_bootstrap")
ex2 = load("day_011", "ex2_permutation")
ex3 = load("day_011", "ex3_mcnemar")


def acc(y, p):
    return float(np.mean(y == p))


def two_models(seed, n=300, acc_a=0.80, acc_b=0.86):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    pa = np.where(rng.random(n) < acc_a, y, 1 - y)
    pb = np.where(rng.random(n) < acc_b, y, 1 - y)
    return y, pa, pb


def test_ex1_ci_basic():
    y, pa, _ = two_models(0)
    point, lo, hi = ex1.bootstrap_ci(acc, y, pa, seed=1)
    assert point == pytest.approx(acc(y, pa)) and lo < point < hi
    assert ex1.bootstrap_ci(acc, y, pa, seed=1) == (point, lo, hi)
    se = np.sqrt(point * (1 - point) / len(y))
    assert hi - lo == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_ex1_matches_scipy_percentile():
    stats = pytest.importorskip("scipy.stats")
    y, pa, _ = two_models(1, n=400)
    _, lo, hi = ex1.bootstrap_ci(acc, y, pa, n_boot=5000, seed=2)
    kw = dict(paired=True, vectorized=False, n_resamples=5000, method="percentile")
    try:
        res = stats.bootstrap((y, pa), acc, rng=np.random.default_rng(3), **kw)
    except TypeError:  # scipy < 1.15
        res = stats.bootstrap((y, pa), acc, random_state=np.random.default_rng(3), **kw)
    ref = res.confidence_interval
    assert lo == pytest.approx(ref.low, abs=0.01) and hi == pytest.approx(ref.high, abs=0.01)


def test_ex2_identical_models_p_is_one():
    y, pa, _ = two_models(2)
    assert ex2.paired_permutation_pvalue(y, pa, pa.copy()) == pytest.approx(1.0)


def test_ex2_matches_exact_enumeration_small():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    pa = np.array([1, 0, 0, 1, 1, 1, 0, 0, 1, 0])
    pb = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1])
    d = (pa == y).astype(int) - (pb == y)
    obs = abs(d.mean())
    exact = np.mean([abs((d * s).mean()) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=10)])
    assert ex2.paired_permutation_pvalue(y, pa, pb, n_perm=50000, seed=4) == pytest.approx(exact, abs=0.01)


def test_ex2_detects_real_difference():
    y, pa, pb = two_models(5, n=2000, acc_a=0.80, acc_b=0.85)
    assert ex2.paired_permutation_pvalue(y, pa, pb) < 0.01


def test_ex3_counts():
    y = np.array([1, 1, 0, 0, 1])
    pa = np.array([1, 0, 0, 1, 1])
    pb = np.array([0, 1, 0, 0, 1])
    assert ex3.disagreement(y, pa, pb) == (2, 1)


@pytest.mark.parametrize("n01, n10", [(5, 1), (10, 10), (0, 7), (25, 12), (3, 0)])
def test_ex3_matches_scipy_binomtest(n01, n10):
    stats = pytest.importorskip("scipy.stats")
    ref = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
    assert ex3.mcnemar_exact(n01, n10) == pytest.approx(ref)
