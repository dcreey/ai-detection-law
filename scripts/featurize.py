"""Compute detector features for a jsonl of filings ({"id", "text", optional "label", "group", "source"}).
Writes one line per filing with 'grammar' (passage feature matrix) and 'editlens' (3 window-score features).
  python scripts/featurize.py data/phantomdocket.jsonl feats/phantomdocket.jsonl [--windows 20] [--no-editlens]
Resumable. EditLens needs a GPU/Apple-silicon Mac for reasonable speed (~0.5 s per window on an M-series Mac).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.text import clean, editlens_windows, grammar_passages, readability, MIN_READABILITY
from fad.grammar import passage_features
from fad.editlens import summarise

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--windows', type=int, default=20); ap.add_argument('--no-editlens', action='store_true')
a = ap.parse_args()
done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
el = None if a.no_editlens else __import__('fad.editlens', fromlist=['EditLens']).EditLens()
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
fo = open(a.out, 'a'); t0 = time.time(); k = 0
for line in open(a.inp):
    d = json.loads(line)
    if d['id'] in done: continue
    t = clean(d['text'])
    if readability(t) < MIN_READABILITY: continue            # mostly OCR noise / forms: not scorable
    X, keep = passage_features(grammar_passages(t))
    if len(X) < 3: continue                                   # too little prose to judge
    rec = {k_: d.get(k_) for k_ in ('id', 'label', 'group', 'source', 'subset')}
    rec['grammar'] = X.round(5).tolist()
    if el:
        p = el.score_windows(editlens_windows(t, cap=a.windows)); rec['editlens'] = summarise(p); rec['editlens_windows'] = p
    fo.write(json.dumps(rec) + '\n'); fo.flush(); k += 1
    if k % 10 == 0: print(f'{k} filings, {(time.time() - t0) / 60:.1f} min', flush=True)
print('done', k)
