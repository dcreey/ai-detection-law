import numpy as np
import pytest
from fad.calibrate import clopper_pearson, mixture_share, prevalence, rate_diff_ci


def test_mixture_recovers_known_share():
    rng = np.random.default_rng(0)
    h, a = rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)
    x = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 300)])
    assert abs(mixture_share(x, h, a) - 0.30) < 0.05
    est, lo, hi = prevalence(x, h, a, n_boot=50)
    assert lo <= est <= hi


def test_mixture_boundary_all_human_and_all_ai():
    rng = np.random.default_rng(1)
    h, a = rng.normal(-2, 0.8, 500), rng.normal(3, 0.8, 500)
    all_h = rng.normal(-2, 0.8, 200)
    all_a = rng.normal(3, 0.8, 200)
    assert mixture_share(all_h, h, a) < 0.05
    assert mixture_share(all_a, h, a) > 0.95


def test_prevalence_matched_reference_resampling_and_validation():
    rng = np.random.default_rng(2)
    local_h = rng.normal(-1.0, 0.9, 150)
    ai_ref = rng.normal(3.0, 0.9, 300)
    post = np.concatenate([rng.normal(-1.0, 0.9, 140), rng.normal(3.0, 0.9, 60)])

    est, lo, hi = prevalence(post, local_h, ai_ref, n_boot=80, seed=4, level=0.95, resample_human=True)
    assert abs(est - 0.30) < 0.08
    assert 0.0 <= lo <= est <= hi <= 1.0

    # Null check: local human sample against independent local human sample -> near zero
    null_x = rng.normal(-1.0, 0.9, 120)
    null_est, null_lo, _ = prevalence(null_x, local_h, ai_ref, n_boot=40, seed=5, resample_human=True)
    assert null_est < 0.12
    assert null_lo >= 0.0

    with pytest.raises(ValueError):
        mixture_share([], local_h, ai_ref)
    with pytest.raises(ValueError):
        mixture_share([0.0], [1.0], ai_ref)
    with pytest.raises(ValueError):
        prevalence(post, local_h, ai_ref, level=1.0)


def test_clopper_pearson_exact_intervals_match_results_md():
    # Batch 5 SCOTUS pre-ChatGPT: 0 / 191 -> [0.0%, 1.9%]
    lo, hi = clopper_pearson(0, 191, level=0.95)
    assert lo == 0.0
    assert np.isclose(hi, 0.01913, atol=1e-4)

    # Batch 5 Pile of Law pro se: 1 / 343 -> [0.0%, 1.6%]
    lo, hi = clopper_pearson(1, 343, level=0.95)
    assert 0.0 < lo < 0.001
    assert np.isclose(hi, 0.01613, atol=1e-4)

    # Batch 5 SCOTUS post-ChatGPT: 39 / 188 -> [15.2%, 27.2%]
    lo, hi = clopper_pearson(39, 188, level=0.95)
    assert np.isclose(lo, 0.1519, atol=1e-3)
    assert np.isclose(hi, 0.2725, atol=1e-3)

    # All flagged: n / n -> hi == 1.0
    lo, hi = clopper_pearson(25, 25, level=0.95)
    assert 0.85 < lo < 1.0
    assert hi == 1.0

    with pytest.raises(ValueError):
        clopper_pearson(0, 0)
    with pytest.raises(ValueError):
        clopper_pearson(6, 5)
    with pytest.raises(ValueError):
        clopper_pearson(-1, 5)
    with pytest.raises(ValueError):
        clopper_pearson(1, 5, level=0.0)


def test_rate_diff_ci_captures_true_lift():
    pre = [0] * 100
    post = [1] * 25 + [0] * 75
    diff, lo, hi = rate_diff_ci(post, pre, n_boot=500, seed=0, level=0.95)
    assert np.isclose(diff, 0.25)
    assert 0.15 < lo < diff < hi < 0.36

    with pytest.raises(ValueError):
        rate_diff_ci([], pre)
