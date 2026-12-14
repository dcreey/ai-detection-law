import numpy as np
from fad.calibrate import mixture_share, prevalence


def test_mixture_recovers_known_share():
    rng = np.random.default_rng(0)
    h, a = rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)
    x = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 300)])
    assert abs(mixture_share(x, h, a) - 0.30) < 0.05
    est, lo, hi = prevalence(x, h, a, n_boot=50)
    assert lo <= est <= hi
