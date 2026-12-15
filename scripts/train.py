"""Train the combined detector on featurized filings, and/or evaluate it with whole sources held out.
  python scripts/train.py feats/*.jsonl --out models/detector.json
  python scripts/train.py feats/*.jsonl --holdout PD        # train on everything except source PD, test on PD
Only filings with label 0/1 are used. 'group' (case) keeps a case's filings in one fold.
"""
import argparse, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.model import Detector

ap = argparse.ArgumentParser()
ap.add_argument('feats', nargs='+'); ap.add_argument('--out'); ap.add_argument('--holdout')
a = ap.parse_args()
docs = []
for f in a.feats:
    for l in open(f):
        d = json.loads(l)
        if d.get('label') in (0, 1) and 'editlens' in d:
            d['grammar'] = np.array(d['grammar']); docs.append(d)


def auroc_ci(y, s, n=1000):
    rng = np.random.default_rng(0); r = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): r.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.quantile(r, .025), np.quantile(r, .975)


if a.holdout:
    tr = [d for d in docs if d['source'] != a.holdout]; te = [d for d in docs if d['source'] == a.holdout]
    m = Detector().fit(tr); s = np.array([m.score(d) for d in te]); y = np.array([d['label'] for d in te])
    print(f'trained on {len(tr)} filings, tested on {len(te)} from {a.holdout}')
    if y.min() != y.max(): print('AUROC %.3f (95%% CI %.3f-%.3f)' % auroc_ci(y, s))
    for k in m.cutoffs:
        f = np.array([m.flag(d, k) for d in te])
        line = f'{k} (both halves must agree): flags {np.mean(f[y == 0]):.1%} of held-out human filings'
        if y.max() == 1: line += f', catches {np.mean(f[y == 1]):.1%} of held-out AI filings'
        print(line)
if a.out:
    m = Detector().fit(docs); os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); m.save(a.out)
    print('saved', a.out, 'trained on', len(docs), 'filings; cutoffs', {k: round(v, 3) for k, v in m.cutoffs.items()})
