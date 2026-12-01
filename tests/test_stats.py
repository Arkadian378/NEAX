import math

import numpy as np

from neax import stats


def test_paired_summary_matches_scipy():
    from scipy import stats as sps
    a = np.array([26.1, 25.0, 27.3, 24.8, 26.9, 25.5, 27.0, 26.2, 25.9, 26.4])
    b = np.array([24.6, 24.9, 25.2, 24.1, 25.8, 25.0, 25.6, 24.9, 25.2, 25.0])
    s = stats.paired_summary(a, b)
    ref = sps.ttest_rel(a, b)
    assert abs(s["t"] - ref.statistic) < 1e-9 and abs(s["p_t"] - ref.pvalue) < 1e-9
    assert abs(s["mean"] - (a - b).mean()) < 1e-12
    assert abs(s["dz"] - (a - b).mean() / (a - b).std(ddof=1)) < 1e-12
    assert s["wins"] == float(((a - b) > 0).sum()) and s["n"] == 10
    assert s["ci_lo"] < s["mean"] < s["ci_hi"]


def test_sign_flip_exact_small_n():
    d = np.array([1.0, 2.0, 3.0])                      # all positive: only the 2 extreme sign patterns reach |mean| = 2
    assert abs(stats.sign_flip_pvalue(d) - 2 / 8) < 1e-12
    assert stats.sign_flip_pvalue(np.zeros(5)) == 1.0


def test_sign_flip_is_calibrated_under_null():
    rng = np.random.default_rng(0)
    ps = [stats.sign_flip_pvalue(rng.normal(size=8)) for _ in range(400)]
    assert 0.03 < np.mean(np.array(ps) < 0.05) < 0.08


def test_holm_matches_manual():
    p = [0.01, 0.04, 0.03]
    out = stats.holm(p)
    assert np.allclose(out, [0.03, 0.06, 0.06])
    assert stats.holm([0.5, float("nan")])[0] == 0.5 and math.isnan(stats.holm([0.5, float("nan")])[1])


def test_seeds_needed_monotone():
    assert stats.seeds_needed(1.0) < stats.seeds_needed(0.5) < stats.seeds_needed(0.2)
    assert stats.seeds_needed(0.0) == float("inf")
    # classic value: dz = 0.5 needs about 34 pairs for 80% power
    assert 30 <= stats.seeds_needed(0.5) <= 38


def test_degenerate_inputs():
    s = stats.paired_summary([1.0], [0.5])
    assert s["n"] == 1 and math.isnan(s["p_t"])
    s = stats.paired_summary([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert s["mean"] == 0.0 and s["p_t"] == 1.0
    try:
        stats.paired_summary([1.0, 2.0], [1.0])
    except ValueError:
        return
    raise AssertionError


def test_bootstrap_ci_contains_true_mean_most_of_the_time():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(200):
        d = rng.normal(0.5, 1.0, size=10)
        lo, hi = stats.bootstrap_ci(d, n_boot=500, seed=int(rng.integers(1e6)))
        hits += lo <= 0.5 <= hi
    assert 0.85 < hits / 200 < 0.99
