"""Group prevalence estimation (ScoreMix EM + bootstrap CI) and binomial/rate-difference intervals."""
import numpy as np
from scipy.stats import beta, gaussian_kde


def _check_level(level: float, n_boot: int = 1) -> None:
    if not (0.0 < level < 1.0):
        raise ValueError('level must be strictly between 0 and 1')
    if n_boot <= 0:
        raise ValueError('n_boot must be positive')


def _em_share(ph: np.ndarray, pa: np.ndarray, iters: int) -> float:
    pi = 0.2
    for _ in range(iters):
        pi = (pi * pa / (pi * pa + (1 - pi) * ph + 1e-300)).mean()
    return float(pi)


def _validate_mixture_inputs(x, human_ref, ai_ref):
    x, human_ref, ai_ref = (np.asarray(v, float) for v in (x, human_ref, ai_ref))
    if len(x) == 0 or len(human_ref) < 2 or len(ai_ref) < 2:
        raise ValueError('need >=1 target score and >=2 reference scores each')
    return x, human_ref, ai_ref


def mixture_share(x, human_ref, ai_ref, iters=400):
    x, human_ref, ai_ref = _validate_mixture_inputs(x, human_ref, ai_ref)
    kh, ka = gaussian_kde(human_ref), gaussian_kde(ai_ref)
    return _em_share(kh(x), ka(x), iters)


def prevalence(x, human_ref, ai_ref, n_boot=200, seed=0, level=0.95, resample_human=False):
    _check_level(level, n_boot)
    x, human_ref, ai_ref = _validate_mixture_inputs(x, human_ref, ai_ref)
    kh_full, ka = gaussian_kde(human_ref), gaussian_kde(ai_ref)
    est = _em_share(kh_full(x), ka(x), 400)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        xb = rng.choice(x, len(x))
        hb = rng.choice(human_ref, len(human_ref)) if resample_human else None
        kh = gaussian_kde(hb) if (hb is not None and not np.all(hb == hb[0])) else kh_full
        bs.append(_em_share(kh(xb), ka(xb), 200))
    q = (1 - level) / 2
    return est, float(np.quantile(bs, q)), float(np.quantile(bs, 1 - q))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n <= 0 or not (0 <= k <= n):
        raise ValueError('require n > 0 and 0 <= k <= n')
    _check_level(level)
    a = (1.0 - level) / 2.0
    return (
        0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k)),
    )


def rate_diff_ci(flags_a, flags_b, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    a, b = np.asarray(flags_a, float), np.asarray(flags_b, float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError('flags_a and flags_b must both be non-empty')
    _check_level(level, n_boot)
    rng = np.random.default_rng(seed)
    bs = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1) - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
    q = (1.0 - level) / 2.0
    return float(a.mean() - b.mean()), float(np.quantile(bs, q)), float(np.quantile(bs, 1.0 - q))
