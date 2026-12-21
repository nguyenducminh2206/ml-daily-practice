import numpy as np
import pytest

from practice import load

ex1 = load("day_008", "ex1_confusion")
ex2 = load("day_008", "ex2_roc")
ex3 = load("day_008", "ex3_pr")

skm = pytest.importorskip("sklearn.metrics")


def scores(seed, n=200, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = y + rng.normal(scale=1.2, size=n)
    return y, (np.round(s, 1) if ties else s)


def test_ex1_confusion_matrix():
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 4, 100), rng.integers(0, 4, 100)
    cm = ex1.confusion_matrix(yt, yp, 4)
    assert np.array_equal(cm, skm.confusion_matrix(yt, yp, labels=range(4)))


@pytest.mark.parametrize("avg", ["macro", "micro", "weighted"])
def test_ex1_f1_averages(avg):
    rng = np.random.default_rng(1)
    yt = rng.choice(4, 150, p=[0.6, 0.2, 0.15, 0.05])
    yp = np.where(rng.random(150) < 0.6, yt, rng.integers(0, 4, 150))
    yp[yp == 3] = 0  # class 3 never predicted -> 0/0 precision
    ref = skm.f1_score(yt, yp, labels=range(4), average=avg, zero_division=0)
    assert ex1.f1(yt, yp, 4, avg) == pytest.approx(ref)


@pytest.mark.parametrize("ties", [False, True])
def test_ex2_roc_curve_matches(ties):
    y, s = scores(2, ties=ties)
    fpr, tpr, thr = ex2.roc_curve(y, s)
    rf, rt, rth = skm.roc_curve(y, s, drop_intermediate=False)
    assert np.allclose(fpr, rf) and np.allclose(tpr, rt) and np.allclose(thr[1:], rth[1:])
    assert np.isinf(thr[0])


@pytest.mark.parametrize("ties", [False, True])
def test_ex2_auc_two_ways(ties):
    y, s = scores(3, ties=ties)
    ref = skm.roc_auc_score(y, s)
    fpr, tpr, _ = ex2.roc_curve(y, s)
    assert ex2.auc_trapz(fpr, tpr) == pytest.approx(ref)
    assert ex2.auc_rank(y, s) == pytest.approx(ref)


def test_ex2_auc_rank_large_is_fast():
    y, s = scores(4, n=200_000, ties=True)
    assert ex2.auc_rank(y, s) == pytest.approx(skm.roc_auc_score(y, s))


@pytest.mark.parametrize("ties", [False, True])
def test_ex3_ap_matches(ties):
    y, s = scores(5, ties=ties)
    assert ex3.average_precision(y, s) == pytest.approx(skm.average_precision_score(y, s))


def test_ex3_pr_points():
    y, s = np.array([1, 0, 1, 1, 0]), np.array([0.9, 0.8, 0.8, 0.3, 0.1])
    p, r = ex3.pr_points(y, s)
    assert np.allclose(p, [1.0, 2 / 3, 3 / 4, 3 / 5]) and np.allclose(r, [1 / 3, 2 / 3, 1.0, 1.0])
