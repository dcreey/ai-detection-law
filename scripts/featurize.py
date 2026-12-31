"""Compute grammar + EditLens features for a JSONL of filings (resumable)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.editlens import summarise
from fad.grammar import passage_features
from fad.text import MIN_READABILITY, clean, editlens_windows, grammar_passages, readability


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--windows', type=int, default=20)
    ap.add_argument('--no-editlens', action='store_true')
    a = ap.parse_args(argv)

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            done = {json.loads(line)['id'] for line in f if line.strip()}
    el, t0, k = None, time.time(), 0
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.inp, encoding='utf-8') as fi, open(a.out, 'a', encoding='utf-8') as fo:
        for line in fi:
            if not line.strip():
                continue
            d = json.loads(line)
            if d['id'] in done or not (t := clean(d.get('text', ''))) or readability(t) < MIN_READABILITY:
                continue
            X, _ = passage_features(grammar_passages(t))
            if len(X) < 3:
                continue
            rec = {k_: d.get(k_) for k_ in ('id', 'label', 'group', 'source', 'subset')}
            rec['grammar'] = X.round(5).tolist()
            if not a.no_editlens:
                if el is None:
                    from fad.editlens import EditLens
                    el = EditLens()
                p = el.score_windows(editlens_windows(t, cap=a.windows))
                rec['editlens'], rec['editlens_windows'] = summarise(p), p
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
            k += 1
            if k % 10 == 0:
                print(f'{k} filings, {(time.time() - t0) / 60:.1f} min', flush=True)
    print('done', k)
    return k


if __name__ == '__main__':
    main()
