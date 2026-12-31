"""Edge-case and regression tests (CPU-only, synthetic data only; no spaCy/torch/pyarrow needed)."""
import io
import json
import numpy as np
import pytest

from fad.calibrate import prevalence, rate_diff_ci
from fad.editlens import summarise
from fad.eval_utils import find_training_overlap
from fad.model import Detector, GrammarModel
import scripts.calibrate_court as cal_mod
import scripts.featurize as feat_mod
import scripts.get_courtlistener as cl_mod
import scripts.score as score_mod
import scripts.train as train_mod


def _synth_docs(n=100, seed=0, constant_editlens=False):
    rng = np.random.default_rng(seed)
    docs = []
    for i in range(n):
        y = int(i % 2 == 0)
        g = rng.normal(0, 1.0, (6, 68))
        g[:, :5] += 0.9 * y
        e = [0.0, 0.0, 0.0] if constant_editlens else list(rng.normal(-2.0 + 1.8 * y, 0.7, 3))
        docs.append({'id': f'd{i}', 'grammar': g, 'editlens': e, 'label': y, 'group': f'c{i // 4}', 'source': 'A' if i < n // 2 else 'B'})
    return docs


def test_loaded_detector_and_grammar_model_can_resave(tmp_path):
    docs = _synth_docs(seed=1)
    det = Detector().fit(docs)
    p1, p2 = tmp_path / 'm1.json', tmp_path / 'm2.json'
    det.save(p1)

    loaded = Detector.load(p1)
    gm_dict = loaded.gm.to_dict()
    assert GrammarModel.from_dict(gm_dict).to_dict() == gm_dict

    loaded.save(p2)
    reloaded = Detector.load(p2)
    for d in docs[:10]:
        assert np.isclose(loaded.score(d), reloaded.score(d))
        assert loaded.flag(d) is reloaded.flag(d)


def test_detector_handles_zero_variance_stacker_feature():
    docs = _synth_docs(seed=2, constant_editlens=True)
    det = Detector().fit(docs)
    assert np.isfinite(det.sd).all() and (det.sd > 0).all()
    assert np.isfinite(det.score(docs[0]))


def test_empty_inputs_and_invalid_params_raise_value_error():
    with pytest.raises(ValueError):
        summarise([])
    gm = GrammarModel().fit(_synth_docs(n=40, seed=3))
    with pytest.raises(ValueError):
        gm.doc_features(np.zeros((0, 68)))

    rng = np.random.default_rng(4)
    h, a = rng.normal(-1, 1, 30), rng.normal(2, 1, 30)
    with pytest.raises(ValueError):
        prevalence(h, h, a, n_boot=0)
    with pytest.raises(ValueError):
        rate_diff_ci([0, 1], [0, 0], n_boot=0)
    with pytest.raises(ValueError):
        find_training_overlap([{'id': '1', 'text': 'hello'}], [{'id': '2', 'text': 'world'}], threshold=1.5)


def test_score_handles_null_feature_fields_and_creates_csv_parent_dir(tmp_path):
    det = Detector().fit(_synth_docs(seed=5))
    items = [{'id': 'null_feats', 'grammar': None, 'editlens': None, 'text': ''}]
    res = score_mod.score_items(det, items, stream=io.StringIO())
    assert res['rows'] == []
    assert res['skipped'] == [('null_feats', 'unreadable')]

    nested_csv = tmp_path / 'nested' / 'dir' / 'out.csv'
    score_mod.write_csv(str(nested_csv), ['id'], [('x',)])
    assert nested_csv.exists()


def test_calibrate_filter_skips_null_features_and_formats_custom_k():
    filtered = cal_mod._filter_featurized([{'id': 'x', 'grammar': None, 'editlens': None}])
    assert filtered == []

    det = Detector().fit(_synth_docs(seed=6))
    pre_feats = [{'id': f'p{i}', 'grammar': d['grammar'].tolist(), 'editlens': d['editlens'],
                  'text': ' '.join(f'tok{i}w{j}' for j in range(25))}
                 for i, d in enumerate(_synth_docs(n=20, seed=7))]
    report = cal_mod.run_calibration(det, pre_feats, k=5, court='Test Court')
    assert report['hygiene']['pre']['k'] == 5
    assert '5-word shingles' in cal_mod.format_report(report)


def test_courtlistener_rejects_non_iso_dates_and_empty_ids():
    prose = ' '.join(['The plaintiff filed a timely motion to compel discovery in this civil action.'] * 40)
    results = [
        {'document_id': 'bad_date', 'docket_id': 'dk1', 'dateFiled': '01/02/2025', 'plain_text': prose},
        {'document_id': 'unknown_date', 'docket_id': 'dk2', 'dateFiled': 'unknown-date-str', 'plain_text': prose},
        {'document_id': '', 'id': '', 'cluster_id': None, 'docket_id': '', 'dateFiled': '2020-05-01', 'plain_text': prose},
        {'document_id': 'ok1', 'docket_id': 'dk4', 'dateFiled': '2020-05-01T12:00:00Z', 'plain_text': prose},
    ]
    kept = cl_mod.extract_pre_chatgpt_records(results, court='cacd', before='2022-11-01')
    assert [r['id'] for r in kept] == ['cl:cacd:ok1']
    assert kept[0]['date_filed'] == '2020-05-01'


def test_train_cli_validates_holdout_and_handles_single_class_ai_holdout(tmp_path, capsys):
    docs = _synth_docs(n=80, seed=8)
    # Make source 'B' AI-only and add a boolean-labeled + null-feature row to ensure filtering
    records = []
    for d in docs:
        rec = dict(d, grammar=d['grammar'].tolist())
        if rec['source'] == 'B':
            rec['label'] = 1
        records.append(rec)
    records.append({'id': 'bool_lbl', 'grammar': docs[0]['grammar'].tolist(), 'editlens': docs[0]['editlens'], 'label': True, 'group': 'g', 'source': 'A'})
    records.append({'id': 'null_el', 'grammar': docs[0]['grammar'].tolist(), 'editlens': None, 'label': 0, 'group': 'g', 'source': 'A'})

    feats_path = tmp_path / 'feats.jsonl'
    feats_path.write_text('\n'.join(json.dumps(r) for r in records) + '\n\n')

    with pytest.raises(ValueError):
        train_mod.main([str(feats_path), '--holdout', 'MISSING'])

    train_mod.main([str(feats_path), '--holdout', 'B'])
    out = capsys.readouterr().out
    assert 'nan%' not in out.lower()
    assert 'catches' in out
    assert 'human filings' not in out


def test_featurize_resume_skips_editlens_load_when_all_done(tmp_path, monkeypatch):
    inp = tmp_path / 'in.jsonl'
    out = tmp_path / 'out.jsonl'
    inp.write_text(json.dumps({'id': 'already_done', 'text': 'hello world'}) + '\n\n')
    out.write_text(json.dumps({'id': 'already_done', 'grammar': []}) + '\n\n')

    import fad.editlens as el_mod

    def fail_init(*a, **k):
        raise AssertionError('EditLens should not be initialized when no filings remain')

    monkeypatch.setattr(el_mod, 'EditLens', fail_init)
    assert feat_mod.main([str(inp), str(out)]) == 0
