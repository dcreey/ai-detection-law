import numpy as np
from fad.model import Detector


def synthetic(n=240, seed=0):
    """AI filings shift a few grammar features and EditLens scores upward."""
    rng = np.random.default_rng(seed); docs = []
    for i in range(n):
        y = int(i % 2 == 0)
        g = rng.normal(0, 1, (6, 68)); g[:, :5] += 0.8 * y
        e = list(rng.normal(-2 + 1.5 * y, 0.8, 3))
        docs.append({'grammar': g, 'editlens': e, 'label': y, 'group': f'case{i // 4}', 'source': 'SYN'})
    return docs


def test_fit_separates_and_round_trips(tmp_path):
    tr, te = synthetic(seed=0), synthetic(seed=1)
    m = Detector().fit(tr)
    s = np.array([m.score(d) for d in te]); y = np.array([d['label'] for d in te])
    assert s[y == 1].mean() > s[y == 0].mean() + 1
    p = tmp_path / 'm.json'; m.save(p); m2 = Detector.load(p)
    assert np.allclose([m.score(d) for d in te[:20]], [m2.score(d) for d in te[:20]])
    assert [m.flag(d) for d in te[:20]] == [m2.flag(d) for d in te[:20]]


def test_flag_requires_both_halves():
    m = Detector().fit(synthetic())
    ai = next(d for d in synthetic(seed=2) if d['label'] == 1 and m.flag(d, 'catch_50'))
    muted = dict(ai, editlens=[-6.0, -6.0, -6.0])          # EditLens sees nothing: must not flag on grammar alone
    assert not m.flag(muted, 'catch_50')


def test_cutoffs_are_ordered():
    c = Detector().fit(synthetic()).cutoffs
    assert c['catch_50'] > c['catch_80'] > c['catch_90'] > c['catch_95']
