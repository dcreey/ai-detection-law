import io
import json
import urllib.error
import numpy as np
import pytest

from fad.eval_utils import (
    deduplicate_corpus,
    evaluate_before_after,
    evaluate_false_flags,
    evaluate_partial_ai,
    find_training_overlap,
    shingle_similarity,
    splice_features,
    splice_texts,
    word_shingles,
)
from fad.model import Detector
import scripts.calibrate_court as cal_mod
import scripts.get_courtlistener as cl_mod


def _fit_synth_detector(seed=0):
    rng = np.random.default_rng(seed)
    docs = []
    for i in range(200):
        y = int(i % 2 == 0)
        g = rng.normal(0, 1.0, (8, 68))
        g[:, :5] += 0.9 * y
        e = list(rng.normal(-2.0 + 1.8 * y, 0.7, 3))
        docs.append({'grammar': g, 'editlens': e, 'label': y, 'group': f'c{i // 4}', 'source': 'SYN'})
    return Detector().fit(docs)


def _synth_doc(rng, label, n_passages=8):
    g = rng.normal(0, 0.8, (n_passages, 68))
    if label == 1:
        g[:, :5] += 1.2
        w = np.clip(rng.normal(0.82, 0.08, n_passages), 0.05, 0.99).tolist()
    else:
        w = np.clip(rng.normal(0.10, 0.05, n_passages), 0.01, 0.50).tolist()
    from fad.editlens import summarise
    return {'grammar': g, 'editlens': summarise(w), 'editlens_windows': w}


def test_word_shingles_and_similarity_metrics():
    s1 = word_shingles('one two three four five six seven eight nine ten', k=8)
    s2 = word_shingles('one two three four five six seven eight nine ten eleven twelve', k=8)
    assert len(s1) == 3
    assert len(s2) == 5
    assert np.isclose(shingle_similarity(s1, s2, 'overlap'), 1.0)
    assert np.isclose(shingle_similarity(s1, s2, 'jaccard'), 3.0 / 5.0)
    assert shingle_similarity(set(), s1, 'overlap') == 0.0
    with pytest.raises(ValueError):
        shingle_similarity(s1, s2, 'cosine')


def test_deduplicate_corpus_exact_and_transitive_union_find():
    base = ' '.join(f'clause{i}' for i in range(40))
    # Exact duplicate (differing only in ECF header/whitespace)
    exact_dup = 'Case 1:20-cv-00001-AAA Document 1 Filed 01/01/20 Page 1 of 2\n' + base
    # Near-duplicate A overlaps > 0.5 with base
    near_a = ' '.join(f'clause{i}' for i in range(10, 50))
    # Near-duplicate B overlaps > 0.5 with near_a (transitive cluster with base via union-find!)
    near_b = ' '.join(f'clause{i}' for i in range(20, 60))
    # Unrelated filing
    distinct = ' '.join(f'unrelated{i}' for i in range(40))

    records = [
        {'id': 'd0', 'text': base},
        {'id': 'd1_exact', 'text': exact_dup},
        {'id': 'd2_near_a', 'text': near_a},
        {'id': 'd3_near_b', 'text': near_b},
        {'id': 'd4_distinct', 'text': distinct},
    ]
    kept, summary = deduplicate_corpus(records, k=8, threshold=0.5, metric='overlap')
    assert [r['id'] for r in kept] == ['d0', 'd4_distinct']
    assert summary['n_exact_dropped'] == 1
    assert summary['n_near_dropped'] == 2
    assert summary['n_kept'] == 2
    assert summary['exact_dropped_ids'] == ['d1_exact']
    assert set(summary['near_dropped_ids']) == {'d2_near_a', 'd3_near_b'}

    # Also test Jaccard mode
    kept_j, summary_j = deduplicate_corpus(records, k=8, threshold=0.5, metric='jaccard')
    assert 'd0' in [r['id'] for r in kept_j]
    assert 'd4_distinct' in [r['id'] for r in kept_j]
    assert summary_j['n_exact_dropped'] == 1


def test_find_training_overlap_catches_exact_and_near_matches():
    train = [
        {'id': 'train_0', 'text': ' '.join(f'alpha{i}' for i in range(30))},
        {'id': 'train_1', 'text': ' '.join(f'beta{i}' for i in range(30))},
    ]
    candidates = [
        {'id': 'cand_exact', 'text': ' '.join(f'alpha{i}' for i in range(30))},
        {'id': 'cand_near', 'text': ' '.join(f'beta{i}' for i in range(25)) + ' extra1 extra2 extra3'},
        {'id': 'cand_fresh', 'text': ' '.join(f'gamma{i}' for i in range(30))},
    ]
    clean_recs, overlaps = find_training_overlap(candidates, train, k=8, threshold=0.5, metric='overlap')
    assert [r['id'] for r in clean_recs] == ['cand_fresh']
    by_id = {o['id']: o for o in overlaps}
    assert by_id['cand_exact']['match_type'] == 'exact'
    assert by_id['cand_near']['match_type'] == 'shingle'
    assert by_id['cand_near']['train_id'] == 'train_1'
    assert by_id['cand_near']['similarity'] > 0.5


def test_evaluate_false_flags_and_before_after_calibration():
    det = _fit_synth_detector(seed=3)
    rng = np.random.default_rng(4)
    pre = [_synth_doc(rng, label=0) for _ in range(40)]
    post = [_synth_doc(rng, label=0) for _ in range(28)] + [_synth_doc(rng, label=1) for _ in range(12)]

    ff = evaluate_false_flags(det, pre)
    assert ff['n'] == 40
    for c in ('catch_80', 'catch_90', 'catch_95'):
        entry = ff['cutoffs'][c]
        assert 0.0 <= entry['ci_low'] <= entry['rate'] <= entry['ci_high'] <= 1.0
    assert ff['cutoffs']['catch_80']['rate'] <= ff['cutoffs']['catch_90']['rate'] <= ff['cutoffs']['catch_95']['rate']

    ba = evaluate_before_after(det, pre, post, n_boot=80, seed=0, null_splits=10)
    assert ba['flag_rate_diff']['catch_80']['diff'] > 0.10
    assert ba['matched_ref_prevalence'] is not None
    m_est = ba['matched_ref_prevalence']['estimate']
    assert 0.12 < m_est < 0.55
    assert ba['pre_null_check_median'] is not None
    assert ba['pre_null_check_median'] < 0.20


def test_calibrate_court_cli_with_dedup_and_train_overlap(tmp_path):
    det = _fit_synth_detector(seed=5)
    model_path = tmp_path / 'model.json'
    det.save(model_path)

    rng = np.random.default_rng(6)
    pre_feats = []
    raw_texts = []
    for i in range(15):
        d = _synth_doc(rng, label=0)
        rid = f'pre_{i}'
        pre_feats.append({'id': rid, 'grammar': d['grammar'].tolist(), 'editlens': d['editlens']})
        raw_texts.append({'id': rid, 'text': ' '.join(f'unique{i}word{j}' for j in range(30))})
    # Add an exact duplicate of pre_0 and a training-set overlap
    pre_feats.append({'id': 'pre_dup', 'grammar': pre_feats[0]['grammar'], 'editlens': pre_feats[0]['editlens']})
    raw_texts.append({'id': 'pre_dup', 'text': raw_texts[0]['text']})

    train_texts = [{'id': 'tr_0', 'text': raw_texts[1]['text']}]

    post_feats = []
    for i in range(15):
        d = _synth_doc(rng, label=1 if i < 6 else 0)
        post_feats.append({'id': f'post_{i}', 'grammar': d['grammar'].tolist(), 'editlens': d['editlens']})

    pre_p = tmp_path / 'pre.jsonl'
    post_p = tmp_path / 'post.jsonl'
    raw_p = tmp_path / 'raw.jsonl'
    tr_p = tmp_path / 'train.jsonl'
    out_p = tmp_path / 'report.json'

    pre_p.write_text('\n'.join(json.dumps(r) for r in pre_feats) + '\n')
    post_p.write_text('\n'.join(json.dumps(r) for r in post_feats) + '\n')
    raw_p.write_text('\n'.join(json.dumps(r) for r in raw_texts) + '\n')
    tr_p.write_text('\n'.join(json.dumps(r) for r in train_texts) + '\n')

    report = cal_mod.main([
        str(model_path), str(pre_p),
        '--post', str(post_p),
        '--raw-texts', str(raw_p),
        '--train-texts', str(tr_p),
        '--court', 'Synthetic District',
        '--n-boot', '40',
        '--json-out', str(out_p),
    ])
    assert report['hygiene']['pre']['n_exact_dropped'] == 1
    assert report['hygiene']['pre']['n_train_overlap_dropped'] == 1
    assert report['pre']['n'] == 14
    assert report['post']['n'] == 15
    saved = json.loads(out_p.read_text())
    assert saved['court'] == 'Synthetic District'
    # Ensure report contains no raw filing text
    assert 'unique0word0' not in out_p.read_text()


def test_partial_ai_splicing_and_diagnostics():
    human_t = ' '.join(f'humanword{i}' for i in range(100))
    ai_t = ' '.join(f'aiword{i}' for i in range(100))
    spliced_0 = splice_texts(human_t, ai_t, 0.0, target_words=100)
    spliced_25 = splice_texts(human_t, ai_t, 0.25, target_words=100, seed=1)
    assert 'aiword' not in spliced_0
    assert sum(w.startswith('aiword') for w in spliced_25.split()) == 25
    assert len(spliced_25.split()) == 100

    det = _fit_synth_detector(seed=8)
    rng = np.random.default_rng(9)
    hosts = [_synth_doc(rng, label=0, n_passages=10) for _ in range(30)]
    donors = [_synth_doc(rng, label=1, n_passages=10) for _ in range(30)]

    mix_half = splice_features(hosts[0], donors[0], 0.5, seed=0)
    assert mix_half['grammar'].shape == (10, 68)
    assert len(mix_half['editlens']) == 3

    rows = evaluate_partial_ai(det, hosts, donors, shares=(0.0, 0.25, 0.5), seed=0)
    assert [r['ai_share'] for r in rows] == [0.0, 0.25, 0.5]
    assert rows[0]['auroc_vs_human'] is None
    assert rows[2]['auroc_vs_human'] >= rows[1]['auroc_vs_human'] > 0.6
    assert rows[2]['mean_score'] > rows[1]['mean_score'] > rows[0]['mean_score']
    # Localized spike should rise at partial mixtures (25%) vs pure human (0%)
    assert rows[1]['mean_editlens_spike'] > rows[0]['mean_editlens_spike']


def test_courtlistener_helper_offline_robots_rate_limit_and_filtering():
    url = cl_mod.build_search_url(court='cacd', before='2022-11-01', after='2019-01-01', query='motion')
    assert 'court=cacd' in url
    assert 'filed_before=2022-11-01' in url
    assert 'filed_after=2019-01-01' in url
    assert 'type=r' in url

    # robots.txt check
    assert cl_mod.check_robots_allowed(url, robots_text='User-agent: *\nAllow: /api/\n') is True
    assert cl_mod.check_robots_allowed(url, robots_text='User-agent: *\nDisallow: /api/\n') is False

    # Pre-ChatGPT date, length, readability, and dedup filtering
    prose_a = ' '.join(['The plaintiff filed a timely motion to compel discovery in this civil action.'] * 40)
    prose_b = ' '.join(['The defendant responded to the amended complaint with affirmative defenses under federal rules.'] * 40)
    garbled = ' '.join(['^Lb# c^ /3$ 73 ^5"D aJ^'] * 80)

    pages = {
        url: {
            'results': [
                {'document_id': '1', 'docket_id': 'dk1', 'dateFiled': '2021-05-10', 'plain_text': prose_a},
                {'document_id': '2', 'docket_id': 'dk2', 'dateFiled': '2023-03-01', 'plain_text': prose_b},  # post-ChatGPT: drop
                {'document_id': '3', 'docket_id': 'dk3', 'dateFiled': '2020-07-15', 'plain_text': garbled},  # unreadable: drop
                {'document_id': '4', 'docket_id': 'dk4', 'dateFiled': '2020-08-01', 'plain_text': prose_a},  # duplicate: drop
            ],
            'next': 'https://www.courtlistener.com/api/rest/v4/search/?page=2',
        },
        'https://www.courtlistener.com/api/rest/v4/search/?page=2': {
            'results': [
                {'document_id': '5', 'docket_id': 'dk5', 'dateFiled': '2020-09-12', 'plain_text': prose_b},
            ],
            'next': None,
        },
    }
    sleeps = []

    def fake_fetch(u, token=None):
        return pages[u]

    kept, meta = cl_mod.collect_court_filings(
        court='cacd',
        before='2022-11-01',
        after='2019-01-01',
        query='motion',
        delay=1.5,
        check_robots=False,
        fetch_fn=fake_fetch,
        sleep_fn=sleeps.append,
    )
    assert [r['id'] for r in kept] == ['cl:cacd:1', 'cl:cacd:5']
    assert all(r['label'] == 0 for r in kept)
    assert all(r['date_filed'] < '2022-11-01' for r in kept)
    assert meta['pages_fetched'] == 2
    assert sleeps == [1.5]
    assert meta['dedup']['n_exact_dropped'] == 1

    # 429 Retry-After handling in fetch_json
    attempts = {'n': 0}
    retry_sleeps = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"results": [], "next": null}'

    def flaky_urlopen(req, timeout=30.0):
        attempts['n'] += 1
        if attempts['n'] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, 'Too Many Requests', {'Retry-After': '2'}, io.BytesIO())
        return FakeResp()

    data = cl_mod.fetch_json(url, sleep_fn=retry_sleeps.append, urlopen_fn=flaky_urlopen)
    assert data == {'results': [], 'next': None}
    assert retry_sleeps == [2.0]


def test_courtlistener_without_a_token_explains_how_to_get_one(tmp_path, monkeypatch, capsys):
    """No token: stop before any request, say how to get one free, and leave no file behind."""
    def no_network(*a, **k):
        raise AssertionError('made a request without a token')

    monkeypatch.setattr(cl_mod.urllib.request, 'urlopen', no_network)
    out = tmp_path / 'new' / 'cacd.jsonl'
    for value in (None, '  '):
        if value is None:
            monkeypatch.delenv('COURTLISTENER_TOKEN', raising=False)
        else:
            monkeypatch.setenv('COURTLISTENER_TOKEN', value)
        with pytest.raises(SystemExit) as stop:
            cl_mod.main(['--court', 'cacd', '--out', str(out)])
        assert 'free account' in str(stop.value)
        assert 'https://www.courtlistener.com/profile/api-token/' in str(stop.value)
    assert not out.parent.exists()

    with pytest.raises(SystemExit):
        cl_mod.main(['--help'])
    shown = capsys.readouterr().out
    assert 'Needs a free login token' in ' '.join(shown.split()) and 'profile/api-token/' in shown


@pytest.mark.parametrize('code', [401, 403])
def test_courtlistener_refusal_midway_saves_nothing(tmp_path, monkeypatch, code):
    """A refusal on page 2 gives a plain message (never the token) and keeps an earlier download as it was."""
    def refuse(req, timeout=30.0):
        raise urllib.error.HTTPError(req.full_url, code, 'Refused', {}, io.BytesIO())

    # Without a token, either refusal is explained the same way
    with pytest.raises(cl_mod.TokenError, match='needs a free login token'):
        cl_mod.fetch_json(cl_mod.BASE_URL, urlopen_fn=refuse)

    real_fetch, calls = cl_mod.fetch_json, []

    def fetch(url, token=None):
        calls.append(url)
        if len(calls) == 1:
            return {'results': [], 'next': cl_mod.BASE_URL + '?cursor=2'}
        return real_fetch(url, token=token, urlopen_fn=refuse)

    real_collect = cl_mod.collect_court_filings
    monkeypatch.setattr(cl_mod, 'collect_court_filings', lambda **k: real_collect(
        **k, check_robots=False, fetch_fn=fetch, sleep_fn=lambda s: None))
    monkeypatch.setenv('COURTLISTENER_TOKEN', 'made-up-value')
    out = tmp_path / 'cacd.jsonl'
    out.write_text('earlier download\n')
    with pytest.raises(SystemExit) as stop:
        cl_mod.main(['--court', 'cacd', '--out', str(out)])
    assert len(calls) == 2
    assert 'Nothing was saved' in str(stop.value) and 'made-up-value' not in str(stop.value)
    assert out.read_text() == 'earlier download\n'
