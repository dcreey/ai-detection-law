"""End-to-end tests: real spaCy en_core_web_sm + pybiber + released detector.json + CLI scripts on synthetic filings.

Run via: pytest -q e2e
Never uses real litigants' data; requires `en_core_web_sm` installed (see .github/workflows/e2e.yml).
"""
import csv
import json
import os
import subprocess
import sys
import numpy as np

from fad.editlens import summarise
from fad.grammar import FEATURES, passage_features
from fad.model import Detector
from fad.text import MIN_READABILITY, clean, editlens_windows, grammar_passages, readability

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import scripts.calibrate_court as cal_mod  # noqa: E402
import scripts.score as score_mod  # noqa: E402

MODEL_PATH = os.path.join(REPO_ROOT, 'models', 'detector.json')


def _synthetic_human_filing(variant: int) -> str:
    sentences = [
        f'On March {10 + (variant % 15)}, 2021, I went to the clerk office to file my response in civil matter {variant}.',
        'I am representing myself because I could not afford to hire a lawyer after the dispute started last spring.',
        'The landlord kept my security deposit even though I cleaned the apartment and left the keys on the kitchen counter.',
        'I attached my bank receipts, my lease copy, and the text messages I sent to the property manager in February.',
        'When I asked why the deposit was not returned within thirty days, the manager did not reply to my letters.',
        'I checked the state housing handbook at the public library and followed the notice steps listed on page four.',
        'The other side now claims that the carpet had stains, but my move-out photos show the room was clean.',
        'I ask the court to look at the dated photos and order the return of the money I paid when I moved in.',
        'If the court needs another copy of the receipts, I can bring the paper folder to the next hearing date.',
        'My neighbor also helped me carry boxes out of the building and saw the condition of the walls before I locked up.',
    ]
    return ' '.join(sentences * 4)


def _synthetic_ai_filing(variant: int) -> str:
    sentences = [
        f'Plaintiff respectfully submits this memorandum in civil action {variant} to underscore the fundamental procedural defects.',
        'It is evident that the opposing submission fundamentally undermines the integrity of the evidentiary framework.',
        'Well-established precedent consistently demonstrates that meaningful relief is warranted when critical obligations are breached.',
        'Accordingly, this Court must squarely address the pivotal statutory requirements ensuring accountability and legitimacy.',
        'Not only do the undisputed facts highlight a clear pattern of noncompliance, but also they precisely establish causation.',
        'In light of these crucial considerations, the requested equitable remedy is essential to effectively preserve judicial integrity.',
        'Whether considered individually or collectively, the documented omissions thereby demonstrate a significant departure from governing standards.',
        'Consequently, granting the requested dispositive relief is paramount to upholding consistent adjudication across similar disputes.',
    ]
    return ' '.join(sentences * 5)


def test_e2e_real_spacy_grammar_extraction_and_score_cli(tmp_path):
    """Workflow: user scores a folder of synthetic filings (human, AI-like, garbled, short) and gets CSV + group estimate."""
    human_text = clean(_synthetic_human_filing(1))
    ai_text = clean(_synthetic_ai_filing(1))
    garbled_text = ' '.join(['^Lb# c^ ^t^at; /3$ 73 ^5"D aJ^ ~~ (^A^£>aJ'] * 40)
    short_text = 'Plaintiff asks the court for ten extra days to respond.'

    assert readability(human_text) >= MIN_READABILITY
    assert readability(ai_text) >= MIN_READABILITY
    assert readability(garbled_text) < MIN_READABILITY

    # Real spaCy + pybiber feature extraction
    h_passages = grammar_passages(human_text)
    a_passages = grammar_passages(ai_text)
    assert len(h_passages) >= 3
    assert len(a_passages) >= 3

    Xh, keep_h = passage_features(h_passages)
    Xa, keep_a = passage_features(a_passages)
    assert Xh.shape == (len(keep_h), len(FEATURES))
    assert Xa.shape == (len(keep_a), len(FEATURES))
    assert np.isfinite(Xh).all() and np.isfinite(Xa).all()
    assert (Xh >= 0).all() and (Xa >= 0).all()

    # Released detector loads and grammar half ranks formal AI-style synthetic prose above plain human-style prose
    det = Detector.load(MODEL_PATH)
    gh_second, gh_mean = det.gm.doc_features(Xh)
    ga_second, ga_mean = det.gm.doc_features(Xa)
    assert ga_mean > gh_mean

    # Drive scripts/featurize.py --no-editlens via subprocess (real CLI, real spaCy)
    raw_jsonl = tmp_path / 'synthetic_filings.jsonl'
    raw_records = (
        [{'id': f'syn_human_{i}', 'text': _synthetic_human_filing(i)} for i in range(8)]
        + [{'id': f'syn_ai_{i}', 'text': _synthetic_ai_filing(i)} for i in range(4)]
        + [{'id': 'syn_garbled', 'text': garbled_text}, {'id': 'syn_short', 'text': short_text}]
    )
    raw_jsonl.write_text('\n'.join(json.dumps(r) for r in raw_records) + '\n')

    feats_no_el = tmp_path / 'feats_grammar.jsonl'
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, 'scripts', 'featurize.py'), str(raw_jsonl), str(feats_no_el), '--no-editlens'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'done 12' in proc.stdout

    # Attach synthetic EditLens window scores (avoiding gated HF_TOKEN in CI) and run scripts/score.py CLI
    feats_full = tmp_path / 'feats_full.jsonl'
    enriched = []
    for line in feats_no_el.read_text().splitlines():
        rec = json.loads(line)
        n_win = len(editlens_windows(_synthetic_human_filing(0)))
        win_probs = [0.85] * n_win if rec['id'].startswith('syn_ai_') else [0.06] * n_win
        rec['editlens'] = summarise(win_probs)
        rec['editlens_windows'] = win_probs
        enriched.append(rec)
    feats_full.write_text('\n'.join(json.dumps(r) for r in enriched) + '\n')

    out_csv = tmp_path / 'scores.csv'
    score_proc = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, 'scripts', 'score.py'), MODEL_PATH, str(feats_full), '--csv', str(out_csv), '--diagnostics'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'Group estimate:' in score_proc.stdout
    with open(out_csv) as f:
        rows = list(csv.reader(f))
    assert rows[0][:4] == ['id', 'score', 'human_percentile', 'flagged_catch_80']
    assert 'grammar_spike' in rows[0]
    assert 'localized_peak_only' in rows[0]
    assert len(rows) == 13  # header + 12 scorable filings (garbled + short skipped)

    human_scores = [float(r[1]) for r in rows[1:] if r[0].startswith('syn_human_')]
    ai_scores = [float(r[1]) for r in rows[1:] if r[0].startswith('syn_ai_')]
    assert np.mean(ai_scores) > np.mean(human_scores) + 1.0

    # Also exercise score_items directly on a folder of .txt files using real spaCy + deterministic EditLens stub
    folder = tmp_path / 'txt_folder'
    folder.mkdir()
    (folder / 'human.txt').write_text(_synthetic_human_filing(9))
    (folder / 'ai.txt').write_text(_synthetic_ai_filing(9))
    (folder / 'garbled.txt').write_text(garbled_text)

    class StubEditLens:
        def score_windows(self, windows):
            return [0.85 if 'underscore' in w.lower() else 0.06 for w in windows]

    items = score_mod.load_items(str(folder))
    res = score_mod.score_items(det, items, editlens=StubEditLens())
    by_id = {r[0]: r for r in res['rows']}
    assert set(by_id) == {'ai.txt', 'human.txt'}
    assert ('garbled.txt', 'unreadable') in res['skipped']
    assert by_id['ai.txt'][1] > by_id['human.txt'][1]

    # Exercise scripts/calibrate_court.py end-to-end on the real-spaCy-featurized synthetic corpus
    pre_jsonl = tmp_path / 'pre.jsonl'
    post_jsonl = tmp_path / 'post.jsonl'
    pre_jsonl.write_text('\n'.join(json.dumps(r) for r in enriched if r['id'].startswith('syn_human_')) + '\n')
    post_jsonl.write_text('\n'.join(json.dumps(r) for r in enriched) + '\n')
    report_json = tmp_path / 'cal_report.json'
    cal_report = cal_mod.main([
        MODEL_PATH, str(pre_jsonl), '--post', str(post_jsonl),
        '--court', 'Synthetic E2E Court', '--n-boot', '40', '--json-out', str(report_json),
    ])
    assert cal_report['pre']['n'] == 8
    assert cal_report['post']['n'] == 12
    assert report_json.exists()
