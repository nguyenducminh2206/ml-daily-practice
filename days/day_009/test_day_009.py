import numpy as np
import pytest

from practice import load

ex1 = load("day_009", "ex1_reliability")
ex2 = load("day_009", "ex2_platt")
ex3 = load("day_009", "ex3_isotonic")

pytest.importorskip("sklearn")


def overconfident(seed, n=2000):
    rng = np.random.default_rng(seed)
    s = rng.normal(scale=2.0, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-0.5 * s - 0.3))).astype(int)
    return s, y, 1 / (1 + np.exp(-s))  # p ignores the 0.5 slope -> overconfident


def test_ex1_reliability_matches_sklearn():
    from sklearn.calibration import calibration_curve
    s, y, p = overconfident(0)
    pt, pp = ex1.reliability(y, p, 10)
    rt, rp = calibration_curve(y, p, n_bins=10, strategy="uniform")
    assert np.allclose(pt, rt) and np.allclose(pp, rp)


def test_ex1_empty_bins_dropped():
    from sklearn.calibration import calibration_curve
    y, p = np.array([0, 1, 1, 0]), np.array([0.05, 0.92, 0.95, 0.07])
    pt, pp = ex1.reliability(y, p, 10)
    rt, rp = calibration_curve(y, p, n_bins=10, strategy="uniform")
    assert len(pt) == 2 and np.allclose(pt, rt) and np.allclose(pp, rp)


def test_ex1_brier_and_ece():
    from sklearn.metrics import brier_score_loss
    s, y, p = overconfident(1)
    assert ex1.brier(y, p) == pytest.approx(brier_score_loss(y, p))
    assert ex1.ece(np.array([1, 0, 1, 1]), np.array([0.8, 0.2, 0.6, 0.6]), 5) == pytest.approx(
        0.25 * 0.2 + 0.25 * 0.2 + 0.5 * 0.4)  # bins: [0.2]->0, [0.6,0.6]->1, [0.8]->1
    assert ex1.ece(y, p) > 0.05


def test_ex2_platt_is_mle():
    s, y, _ = overconfident(2)
    a, b = ex2.fit_platt(s, y)
    r = 1 / (1 + np.exp(-(a * s + b))) - y
    assert abs(np.mean(r * s)) < 1e-10 and abs(np.mean(r)) < 1e-10  # zero gradient
    assert a == pytest.approx(0.5, abs=0.1) and b == pytest.approx(0.3, abs=0.15)


def test_ex2_platt_improves_calibration():
    s, y, p = overconfident(3)
    a, b = ex2.fit_platt(s, y)
    q = ex2.predict_platt(s, a, b)
    assert np.mean((q - y) ** 2) < np.mean((p - y) ** 2)


@pytest.mark.parametrize("weighted", [False, True])
def test_ex3_matches_sklearn(weighted):
    from sklearn.isotonic import IsotonicRegression
    rng = np.random.default_rng(4)
    x = np.round(rng.uniform(0, 10, 300), 1)  # includes ties
    y = np.log1p(x) + rng.normal(scale=0.5, size=300)
    w = rng.uniform(0.5, 2, 300) if weighted else None
    got = ex3.isotonic_fit(x, y, w)
    ref = IsotonicRegression().fit_transform(x, y, sample_weight=w)
    assert np.allclose(got, ref)


def test_ex3_monotone_and_order_preserved():
    x = np.array([3.0, 1.0, 2.0, 4.0])
    y = np.array([1.0, 3.0, 2.0, 5.0])
    got = ex3.isotonic_fit(x, y)
    assert np.allclose(got, [2.0, 2.0, 2.0, 5.0])
