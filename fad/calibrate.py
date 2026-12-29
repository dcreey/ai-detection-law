"""Prevalence estimation (what share of a *group* of filings resembles known AI filings).

ScoreMix-style: model the group's score distribution as a mixture of a human reference density and an
AI reference density (kernel density estimates) and fit the mixing weight by EM, with a bootstrap interval.
This is far more reliable than counting filings over a cutoff — but only if the human reference is the same
kind of writing as the group (same court, same filer type). A mismatched reference gives nonsense
(in our tests, judges' orders came out "81% AI" against a pro se reference).
"""
import numpy as np
from scipy.stats import beta, gaussian_kde


def mixture_share(x, human_ref, ai_ref, iters=400):
    x = np.asarray(x, float)
    human_ref = np.asarray(human_ref, float)
    ai_ref = np.asarray(ai_ref, float)
    if len(x) == 0:
        raise ValueError('x must contain at least one score')
    if len(human_ref) < 2 or len(ai_ref) < 2:
        raise ValueError('human_ref and ai_ref must each contain at least two scores')
    kh, ka = gaussian_kde(human_ref), gaussian_kde(ai_ref)
    ph, pa = kh(x), ka(x)
    pi = 0.2
    for _ in range(iters):
        r = pi * pa / (pi * pa + (1 - pi) * ph + 1e-300)
        pi = r.mean()
    return float(pi)


def prevalence(x, human_ref, ai_ref, n_boot=200, seed=0, level=0.95, resample_human=False):
    """Estimate group AI share with a percentile bootstrap CI.

    Set ``resample_human=True`` when ``human_ref`` is a finite local pre-ChatGPT sample
    (matched-reference calibration) so uncertainty in the local baseline is included.
    """
    x = np.asarray(x, float)
    human_ref = np.asarray(human_ref, float)
    ai_ref = np.asarray(ai_ref, float)
    if not (0.0 < level < 1.0):
        raise ValueError('level must be strictly between 0 and 1')
    rng = np.random.default_rng(seed)
    est = mixture_share(x, human_ref, ai_ref)
    bs = []
    for _ in range(n_boot):
        xb = rng.choice(x, len(x))
        hb = rng.choice(human_ref, len(human_ref)) if resample_human else human_ref
        if resample_human and np.all(hb == hb[0]):
            hb = human_ref
        bs.append(mixture_share(xb, hb, ai_ref, 200))
    a = (1 - level) / 2
    return est, float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval for binomial proportion k/n."""
    if n <= 0:
        raise ValueError('n must be positive')
    if k < 0 or k > n:
        raise ValueError('k must satisfy 0 <= k <= n')
    if not (0.0 < level < 1.0):
        raise ValueError('level must be strictly between 0 and 1')
    alpha = 1.0 - level
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def rate_diff_ci(flags_a, flags_b, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Bootstrap confidence interval for difference in flag rates: mean(flags_a) - mean(flags_b)."""
    a = np.asarray(flags_a, float)
    b = np.asarray(flags_b, float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError('flags_a and flags_b must both be non-empty')
    if not (0.0 < level < 1.0):
        raise ValueError('level must be strictly between 0 and 1')
    rng = np.random.default_rng(seed)
    diff = float(a.mean() - b.mean())
    idx_a = rng.integers(0, len(a), size=(n_boot, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_boot, len(b)))
    bs = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    q = (1.0 - level) / 2.0
    return diff, float(np.quantile(bs, q)), float(np.quantile(bs, 1.0 - q))
