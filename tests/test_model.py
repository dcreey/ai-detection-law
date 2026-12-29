import os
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
    for d in te[:10]:
        assert np.allclose(m.gm.passage_scores(d['grammar']), m2.gm.passage_scores(d['grammar']))


def test_flag_requires_both_halves():
    m = Detector().fit(synthetic())
    ai = next(d for d in synthetic(seed=2) if d['label'] == 1 and m.flag(d, 'catch_50'))
    muted = dict(ai, editlens=[-6.0, -6.0, -6.0])          # EditLens sees nothing: must not flag on grammar alone
    assert not m.flag(muted, 'catch_50')


def test_cutoffs_are_ordered():
    c = Detector().fit(synthetic()).cutoffs
    assert c['catch_50'] > c['catch_80'] > c['catch_90'] > c['catch_95']


def test_diagnose_matches_default_flag_and_spots_localized_peak():
    m = Detector().fit(synthetic(seed=0))
    rng = np.random.default_rng(7)
    # Mostly human filing with two strongly AI-shifted passages and two high EditLens peak windows,
    # keeping both document means below their half cutoffs so default flag() stays False.
    g = rng.normal(0, 0.4, (12, 68))
    g[:, :5] -= 1.2
    g[0, :5] += 4.0
    g[1, :5] += 4.0
    e_mean = m.half_cutoffs['editlens'] - 1.5
    e_peak = m.half_cutoffs['editlens'] + 2.5
    doc = {
        'grammar': g,
        'editlens': [e_mean, e_peak, e_peak + 0.5],
        'editlens_windows': [0.05] * 8 + [0.92, 0.96],
    }

    diag = m.diagnose(doc, cutoff='catch_80')
    assert diag['score'] == m.score(doc)
    assert diag['flagged'] is m.flag(doc, 'catch_80')
    assert not diag['flagged']
    assert diag['grammar_spike'] > 0.5
    assert diag['editlens_spike'] > 1.0
    assert diag['localized_peak_only'] is True
    assert diag['n_windows'] == 10
    assert 0.0 < diag['editlens_share_above_half'] < 1.0


def test_released_detector_loads_and_preserves_flag_contract():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'detector.json')
    m = Detector.load(model_path)
    assert m.cutoffs['catch_50'] > m.cutoffs['catch_80'] > m.cutoffs['catch_90'] > m.cutoffs['catch_95']
    rng = np.random.default_rng(99)
    doc = {'grammar': rng.normal(0.5, 0.2, (5, 68)), 'editlens': [-2.5, -1.5, -1.0]}
    diag = m.diagnose(doc, cutoff='catch_80')
    assert np.isclose(diag['score'], m.score(doc))
    assert diag['flagged'] is m.flag(doc, 'catch_80')
