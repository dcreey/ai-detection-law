"""Prevalence estimation (what share of a *group* of filings resembles known AI filings).

ScoreMix-style: model the group's score distribution as a mixture of a human reference density and an
AI reference density (kernel density estimates) and fit the mixing weight by EM, with a bootstrap interval.
This is far more reliable than counting filings over a cutoff — but only if the human reference is the same
kind of writing as the group (same court, same filer type). A mismatched reference gives nonsense
(in our tests, judges' orders came out "81% AI" against a pro se reference).
"""
import numpy as np
from scipy.stats import gaussian_kde


def mixture_share(x, human_ref, ai_ref, iters=400):
    kh, ka = gaussian_kde(human_ref), gaussian_kde(ai_ref)
    ph, pa = kh(x), ka(x)
    pi = 0.2
    for _ in range(iters):
        r = pi * pa / (pi * pa + (1 - pi) * ph + 1e-300)
        pi = r.mean()
    return float(pi)


def prevalence(x, human_ref, ai_ref, n_boot=200, seed=0, level=0.95):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    est = mixture_share(x, human_ref, ai_ref)
    bs = [mixture_share(rng.choice(x, len(x)), human_ref, ai_ref, 200) for _ in range(n_boot)]
    a = (1 - level) / 2
    return est, float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))
