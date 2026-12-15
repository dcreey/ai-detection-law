"""Score filings with a trained detector.
  python scripts/score.py models/detector.json filings/        # folder of .txt or .pdf files
  python scripts/score.py models/detector.json filings.jsonl   # {"id","text"} per line
Prints per-filing scores and, for the whole group, an estimated share of filings resembling known AI filings.

READ docs/MODEL_CARD.md FIRST. A score is evidence about writing style, not proof that a person used AI.
Do not use a single score to accuse or sanction anyone.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.text import clean, editlens_windows, grammar_passages, readability, MIN_READABILITY
from fad.grammar import passage_features
from fad.editlens import EditLens, summarise
from fad.model import Detector
from fad.calibrate import prevalence

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('inp'); ap.add_argument('--windows', type=int, default=20); ap.add_argument('--csv')
ap.add_argument('--cutoff', default='catch_80', choices=['catch_50', 'catch_80', 'catch_90', 'catch_95'],
                help='recall level for flagging; higher catches more AI but flags more honest filings (see MODEL_CARD.md)')
a = ap.parse_args()
m = Detector.load(a.model)
if os.path.isdir(a.inp):
    items = []
    for p in sorted(glob.glob(os.path.join(a.inp, '*'))):
        if p.lower().endswith('.pdf'): t = subprocess.run(['pdftotext', '-layout', p, '-'], capture_output=True).stdout.decode('utf8', 'ignore')
        elif p.lower().endswith('.txt'): t = open(p, errors='ignore').read()
        else: continue
        items.append((os.path.basename(p), t))
else:
    items = [(d['id'], d['text']) for d in map(json.loads, open(a.inp))]
el = EditLens(); rows = []
for i, t in items:
    t = clean(t)
    if readability(t) < MIN_READABILITY: print(f'{i}: not scored - text is mostly unreadable (OCR noise, tables or form fields)'); continue
    X, _ = passage_features(grammar_passages(t))
    if len(X) < 3: print(f'{i}: not scored - too little prose'); continue
    d = {'grammar': X, 'editlens': summarise(el.score_windows(editlens_windows(t, cap=a.windows)))}
    s = m.score(d); pct = float(np.mean(m.human_ref < s))
    flag = m.flag(d, a.cutoff)
    rows.append((i, round(s, 3), round(pct, 3), flag))
    print(f'{i}: score {s:+.2f} | higher than {pct:.0%} of human reference filings | {"FLAGGED at " + a.cutoff if flag else "not flagged"}')
if len(rows) >= 10:
    est, lo, hi = prevalence([r[1] for r in rows], m.human_ref, m.ai_ref)
    print(f'\nGroup estimate: {est:.0%} of these {len(rows)} filings resemble known AI filings (95% CI {lo:.0%}-{hi:.0%}).')
    print('Valid only if the reference human filings are the same kind of writing (see MODEL_CARD.md).')
if a.csv:
    import csv
    with open(a.csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'score', 'human_percentile', f'flagged_{a.cutoff}'])
        w.writerows(rows)
