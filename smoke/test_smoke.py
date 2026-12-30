"""Smoke tests (lab rule 26): the main things a person does with this tool, run through the real commands.

Run via: pytest -q smoke    (needs the editlens extra and en_core_web_sm; CPU only, no model downloads, no real filings)

expected.json holds the numbers the pinned packages gave when it was written. A package update that changes them has
changed how filings are scored, so the published accuracy (docs/RESULTS.md) may no longer hold. Don't refresh the file to
make a failing update pass: find out why first, and re-run the evaluation if the change is real. To refresh it after a
deliberate change to the features: UPDATE_EXPECTED=1 pytest -q smoke
"""
import csv
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

from fad.grammar import FEATURES, passage_features
from fad.model import Detector
from fad.text import clean, grammar_passages

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
MODEL = ROOT / 'models' / 'detector.json'
EXPECTED = HERE / 'expected.json'
TEXTS = {f.stem: f.read_text() for f in sorted((HERE / 'filings').glob('*.txt'))}
TEXTS['mixed'] = TEXTS['plain'] + '\n' + TEXTS['formal']          # more than 10 passages, so their order is tested too


def run(script, *args, env=None, cwd=ROOT):
    """Run one of the repo's scripts as a person would, and return what it printed."""
    cmd = [sys.executable, str(ROOT / 'scripts' / script)]
    if sys.platform == 'darwin':       # a Mac would use its GPU, which rounds differently from the CPU used on GitHub
        cmd = [sys.executable, '-c', 'import functools, runpy, sys, torch; torch.backends.mps.is_available = functools.cache(lambda: False); '
                                     'sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")', cmd[1]]
    p = subprocess.run(cmd + [str(a) for a in args], capture_output=True, text=True, env=env, cwd=cwd)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def matches_expected(name, got, tolerance):
    if os.environ.get('UPDATE_EXPECTED'):
        saved = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
        saved[name] = got
        EXPECTED.write_text(json.dumps(saved, indent=1) + '\n')
    want = json.loads(EXPECTED.read_text())[name]
    assert got.keys() == want.keys()
    off = {k: (want[k], got[k]) for k in want if got[k] != pytest.approx(want[k], abs=tolerance)}
    assert not off, f'{name}: these changed (expected, got): {off}'


def test_the_writing_measurements_have_not_changed():
    """The 68 grammar measurements, and the released detector's verdict on each passage, are the ones it was trained with."""
    det = Detector.load(MODEL)
    features, passages = {}, {}
    for name in ('plain', 'formal', 'mixed'):
        ps = grammar_passages(clean(TEXTS[name]))
        X, keep = passage_features(ps)
        assert keep == list(range(len(ps)))                       # every passage measured, in reading order
        for k, column in zip(FEATURES, X.T):
            features[f'{name} {k}'] = round(float(column.mean()), 6)
        passages[name] = [round(float(s), 5) for s in det.gm.passage_scores(X)]
    assert len(passages['mixed']) > 10
    assert np.mean(passages['formal']) > np.mean(passages['plain']) + 1        # formal, abstract prose reads more like AI
    matches_expected('features', features, 1e-4)
    matches_expected('passages', passages, 1e-3)


def test_score_a_folder_of_filings_and_open_the_results_in_a_spreadsheet(tiny_hub, tmp_path):
    """README's main command: a folder of filings in, a line per filing and a CSV out. Downloads EditLens on the way."""
    env, seen = tiny_hub
    folder = tmp_path / 'filings'
    folder.mkdir()
    for name, text in TEXTS.items():
        (folder / f'{name}.txt').write_text(text)
    out = run('score.py', MODEL, folder, '--csv', tmp_path / 'results.csv', '--diagnostics', env=env)

    assert 'garbled.txt: not scored - text is mostly unreadable' in out
    assert 'short.txt: not scored - too little prose' in out
    assert re.search(r'formal\.txt: score [+-]\d+\.\d\d \| higher than \d+% of human reference filings \| ', out)
    with open(tmp_path / 'results.csv') as f:
        rows = {r['id']: r for r in csv.DictReader(f)}
    assert set(rows) == {'formal.txt', 'mixed.txt', 'plain.txt'}
    assert all(0 <= float(r['human_percentile']) <= 1 for r in rows.values())
    # the weights really came through the download code, for both the base model and the adapter
    assert any('GET meta-llama/Llama-3.2-3B/resolve/' in s and s.endswith('model.safetensors') for s in seen)
    assert any('GET pangram/editlens_Llama-3.2-3B/resolve/' in s and s.endswith('adapter_model.safetensors') for s in seen)
    matches_expected('scores', {f'{i} {k}': float(v) if k != 'flagged_catch_80' and k != 'localized_peak_only' else v == 'True'
                                for i, r in rows.items() for k, v in r.items() if k != 'id'}, 0.005)


def test_train_a_detector_on_labelled_filings_and_use_it(tiny_hub, tmp_path):
    """README's "train it yourself": measure labelled filings, test on a held-out source, save a detector, score with it."""
    env, _ = tiny_hub
    lines = []
    for i in range(8):                                            # the same paragraphs starting from a different place each time
        for label, name in enumerate(('plain', 'formal')):
            ps = [p for p in TEXTS[name].split('\n\n') if len(p.split()) > 10]
            lines.append(json.dumps({'id': f'{name}{i}', 'text': '\n\n'.join(ps[i:] + ps[:i]), 'label': label,
                                     'group': f'case{i}', 'source': 'A' if i < 5 else 'B'}))
    (tmp_path / 'filings.jsonl').write_text('\n'.join(lines))
    feats = tmp_path / 'feats.jsonl'
    assert 'done 16' in run('featurize.py', tmp_path / 'filings.jsonl', feats, env=env)
    assert 'done 0' in run('featurize.py', tmp_path / 'filings.jsonl', feats, '--no-editlens')          # resumes, doesn't repeat

    held_out = run('train.py', feats, '--holdout', 'B')
    assert 'trained on 10 filings, tested on 6 from B' in held_out
    assert 'AUROC 1.000' in held_out                              # two very different styles: any working model separates them
    run('train.py', feats, '--out', tmp_path / 'mine.json')
    out = run('score.py', tmp_path / 'mine.json', feats, '--csv', tmp_path / 'mine.csv')
    share = int(re.search(r'Group estimate: (\d+)% of these 16 filings', out).group(1))
    assert 35 <= share <= 65                                      # half of them are the AI-like style
    with open(tmp_path / 'mine.csv') as f:
        scores = {r['id']: float(r['score']) for r in csv.DictReader(f)}
    assert min(s for i, s in scores.items() if i.startswith('formal')) > max(s for i, s in scores.items() if i.startswith('plain'))


def test_spacy_commands_work(tiny_hub, tmp_path):
    """spaCy's command line (typer, srsly) reports the language model, and fetches a file (weasel, smart-open)."""
    env, _ = tiny_hub

    def spacy(*args):
        p = subprocess.run([sys.executable, '-m', 'spacy', *args], capture_output=True, text=True, env=env, cwd=tmp_path)
        assert p.returncode == 0, p.stdout + p.stderr
        return p.stdout
    assert re.search(r'version\s+3\.8\.0', spacy('info', 'en_core_web_sm'))
    url = env['HF_ENDPOINT'] + '/meta-llama/Llama-3.2-3B/resolve/main/config.json'
    (tmp_path / 'project.yml').write_text(f'title: smoke\nassets:\n  - dest: assets/config.json\n    url: {url}\n')
    spacy('project', 'assets', '.')
    data = (tmp_path / 'assets' / 'config.json').read_bytes()
    assert json.loads(data)['model_type'] == 'llama'
