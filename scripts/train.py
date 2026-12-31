"""Train the combined detector on featurized filings and/or run leave-one-source-out evaluation."""
import argparse, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.model import Detector


def load_training_docs(paths: list[str]) -> list[dict]:
    docs = []
    for path in paths:
        with open(path, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                lbl = d.get('label')
                if lbl in (0, 1) and not isinstance(lbl, bool) and d.get('editlens') is not None and d.get('grammar'):
                    d['grammar'] = np.array(d['grammar'], float)
                    docs.append(d)
    return docs


def auroc_ci(y, s, n=1000):
    rng = np.random.default_rng(0)
    r = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if y[i].min() != y[i].max()]
    auc = roc_auc_score(y, s)
    return (auc, float(np.quantile(r, .025)), float(np.quantile(r, .975))) if r else (auc, float('nan'), float('nan'))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('feats', nargs='+')
    ap.add_argument('--out')
    ap.add_argument('--holdout')
    a = ap.parse_args(argv)

    docs = load_training_docs(a.feats)
    if a.holdout:
        tr = [d for d in docs if d.get('source') != a.holdout]
        te = [d for d in docs if d.get('source') == a.holdout]
        if not tr or not te:
            raise ValueError(f'Holdout {a.holdout!r} left {len(tr)} train and {len(te)} test filings')
        m = Detector().fit(tr)
        s, y = np.array([m.score(d) for d in te]), np.array([d['label'] for d in te])
        print(f'trained on {len(tr)} filings, tested on {len(te)} from {a.holdout}')
        if y.min() != y.max():
            print('AUROC %.3f (95%% CI %.3f-%.3f)' % auroc_ci(y, s))
        for k in m.cutoffs:
            f = np.array([m.flag(d, k) for d in te])
            parts = ([f'flags {np.mean(f[y == 0]):.1%} of held-out human filings'] if (y == 0).any() else []) + (
                [f'catches {np.mean(f[y == 1]):.1%} of held-out AI filings'] if (y == 1).any() else []
            )
            print(f'{k} (both halves must agree): {", ".join(parts)}')
    if a.out:
        m = Detector().fit(docs)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        m.save(a.out)
        print('saved', a.out, 'trained on', len(docs), 'filings; cutoffs', {k: round(v, 3) for k, v in m.cutoffs.items()})


if __name__ == '__main__':
    main()
