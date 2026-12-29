import csv
import io
import json
import numpy as np
from fad.model import Detector
import scripts.score as score_mod


def _trained_detector(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    docs = []
    for i in range(200):
        y = int(i % 2 == 0)
        g = rng.normal(0, 1, (6, 68))
        g[:, :5] += 0.9 * y
        e = list(rng.normal(-2.0 + 1.8 * y, 0.7, 3))
        docs.append({'grammar': g, 'editlens': e, 'label': y, 'group': f'case{i // 4}', 'source': 'SYN'})
    det = Detector().fit(docs)
    model_path = tmp_path / 'detector.json'
    det.save(model_path)
    return Detector.load(model_path), model_path


def _featurized_records(n_human=10, n_ai=5, seed=10):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n_human):
        g = rng.normal(0, 0.8, (6, 68))
        e = list(rng.normal(-2.2, 0.5, 3))
        recs.append({'id': f'syn_human_{i}', 'grammar': g.tolist(), 'editlens': e})
    for i in range(n_ai):
        g = rng.normal(0, 0.8, (6, 68))
        g[:, :5] += 1.2
        e = list(rng.normal(0.5, 0.5, 3))
        recs.append({'id': f'syn_ai_{i}', 'grammar': g.tolist(), 'editlens': e})
    return recs


def test_score_pre_featurized_jsonl_csv_and_group_prevalence(tmp_path):
    det, model_path = _trained_detector(tmp_path)
    recs = _featurized_records(n_human=12, n_ai=6, seed=11)
    # Add one too-short pre-featurized filing (< 3 passages) to verify skipping
    recs.append({'id': 'syn_short', 'grammar': np.zeros((2, 68)).tolist(), 'editlens': [-2.0, -1.5, -1.0]})

    inp = tmp_path / 'feats.jsonl'
    inp.write_text('\n'.join(json.dumps(r) for r in recs) + '\n')
    out_csv = tmp_path / 'out.csv'

    res = score_mod.main([str(model_path), str(inp), '--csv', str(out_csv), '--cutoff', 'catch_80'])
    assert len(res['rows']) == 18
    assert res['skipped'] == [('syn_short', 'too_short')]
    assert res['group_estimate'] is not None
    est, lo, hi = res['group_estimate']
    assert 0.0 <= lo <= est <= hi <= 1.0
    assert 0.10 < est < 0.70  # true synthetic share is 6/18 = 33%

    with open(out_csv) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ['id', 'score', 'human_percentile', 'flagged_catch_80']
    assert len(rows) == 19
    for row in rows[1:]:
        rid, s_str, pct_str, flag_str = row
        assert rid != 'syn_short'
        assert 0.0 <= float(pct_str) <= 1.0
        assert flag_str in ('True', 'False')

    # Verify CSV values match direct Detector calls
    first_rec = recs[0]
    expected_score = round(det.score({'grammar': np.array(first_rec['grammar']), 'editlens': first_rec['editlens']}), 3)
    assert float(rows[1][1]) == expected_score


def test_score_cutoff_selection_is_monotonic(tmp_path):
    det, _ = _trained_detector(tmp_path)
    recs = _featurized_records(n_human=15, n_ai=15, seed=12)
    flagged_counts = {}
    for cutoff in ('catch_50', 'catch_80', 'catch_90', 'catch_95'):
        res = score_mod.score_items(det, recs, cutoff=cutoff, stream=io.StringIO())
        assert res['csv_header'][-1] == f'flagged_{cutoff}'
        flagged_counts[cutoff] = sum(bool(r[3]) for r in res['rows'])
    assert flagged_counts['catch_50'] <= flagged_counts['catch_80'] <= flagged_counts['catch_90'] <= flagged_counts['catch_95']


def test_score_raw_folder_readability_and_short_filing_gates(tmp_path):
    det, _ = _trained_detector(tmp_path)
    folder = tmp_path / 'filings'
    folder.mkdir()

    good_prose = ' '.join(['The plaintiff respectfully asks the court to deny the motion on the factual record.'] * 40)
    garbled = ' '.join(['^Lb# c^ ^t^at; /3$ 73 ^5"D aJ^ ~~ (^A^£>aJ'] * 40)
    short_prose = 'The plaintiff asks for an extension of time to reply.'

    (folder / '01_good.txt').write_text(good_prose)
    (folder / '02_garbled.txt').write_text(garbled)
    (folder / '03_short.txt').write_text(short_prose)
    (folder / '04_empty.txt').write_text('   \n  ')
    (folder / '05_ignore.md').write_text('not a filing')

    items = score_mod.load_items(str(folder))
    assert [it['id'] for it in items] == ['01_good.txt', '02_garbled.txt', '03_short.txt', '04_empty.txt']

    class FakeEditLens:
        def __init__(self):
            self.calls = 0

        def score_windows(self, windows):
            self.calls += 1
            return [0.25] * len(windows)

    def fake_passages(passages):
        if not passages:
            return np.zeros((0, 68)), []
        return np.zeros((len(passages), 68)), list(range(len(passages)))

    el = FakeEditLens()
    buf = io.StringIO()
    res = score_mod.score_items(det, items, editlens=el, passage_fn=fake_passages, stream=buf)
    assert [r[0] for r in res['rows']] == ['01_good.txt']
    assert ('02_garbled.txt', 'unreadable') in res['skipped']
    assert ('03_short.txt', 'too_short') in res['skipped']
    assert ('04_empty.txt', 'unreadable') in res['skipped']
    assert el.calls == 1
    assert res['group_estimate'] is None  # fewer than 10 scored filings
    assert 'not scored - text is mostly unreadable' in buf.getvalue()
    assert 'not scored - too little prose' in buf.getvalue()


def test_score_diagnostics_flag_adds_columns_without_changing_flags(tmp_path):
    det, model_path = _trained_detector(tmp_path)
    recs = _featurized_records(n_human=6, n_ai=4, seed=14)
    inp = tmp_path / 'feats.jsonl'
    inp.write_text('\n'.join(json.dumps(r) for r in recs) + '\n')

    csv_default = tmp_path / 'default.csv'
    csv_diag = tmp_path / 'diag.csv'
    r_def = score_mod.main([str(model_path), str(inp), '--csv', str(csv_default)])
    r_diag = score_mod.main([str(model_path), str(inp), '--csv', str(csv_diag), '--diagnostics'])

    assert [r[:4] for r in r_def['rows']] == [r[:4] for r in r_diag['rows']]
    with open(csv_diag) as f:
        header = next(csv.reader(f))
    assert header == [
        'id', 'score', 'human_percentile', 'flagged_catch_80',
        'grammar_mean', 'grammar_second', 'grammar_spike',
        'editlens_mean', 'editlens_second', 'editlens_spike', 'localized_peak_only',
    ]


def test_score_matched_reference_option(tmp_path):
    _, model_path = _trained_detector(tmp_path)
    ref_recs = _featurized_records(n_human=15, n_ai=0, seed=21)
    test_recs = _featurized_records(n_human=10, n_ai=10, seed=22)

    ref_path = tmp_path / 'ref.jsonl'
    test_path = tmp_path / 'test.jsonl'
    ref_path.write_text('\n'.join(json.dumps(r) for r in ref_recs) + '\n')
    test_path.write_text('\n'.join(json.dumps(r) for r in test_recs) + '\n')

    res = score_mod.main([str(model_path), str(test_path), '--reference', str(ref_path)])
    assert res['group_estimate'] is not None
    est, lo, hi = res['group_estimate']
    assert 0.25 < est < 0.75
    assert lo <= est <= hi
