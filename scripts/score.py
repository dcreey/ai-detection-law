"""Score filings (.txt/.pdf folder or JSONL) with a trained detector.
READ docs/MODEL_CARD.md FIRST: a score is stylistic evidence, not proof of AI use.
"""
import argparse, csv, glob, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.calibrate import prevalence
from fad.editlens import summarise
from fad.grammar import passage_features
from fad.model import Detector
from fad.text import MIN_READABILITY, clean, editlens_windows, grammar_passages, readability

CUTOFFS = ('catch_50', 'catch_80', 'catch_90', 'catch_95')
DIAG_COLS = ('grammar_mean', 'grammar_second', 'grammar_spike', 'editlens_mean', 'editlens_second', 'editlens_spike', 'localized_peak_only')


def load_items(inp: str) -> list[dict]:
    if not os.path.isdir(inp):
        with open(inp, encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    items = []
    for p in sorted(glob.glob(os.path.join(inp, '*'))):
        lo = p.lower()
        if lo.endswith('.pdf'):
            t = subprocess.run(['pdftotext', '-layout', p, '-'], capture_output=True).stdout.decode('utf8', 'ignore')
        elif lo.endswith('.txt'):
            with open(p, encoding='utf-8', errors='ignore') as f:
                t = f.read()
        else:
            continue
        items.append({'id': os.path.basename(p), 'text': t})
    return items


def _is_featurized(item: dict) -> bool:
    return item.get('grammar') is not None and item.get('editlens') is not None


def score_items(
    model: Detector, items: list[dict], *, cutoff: str = 'catch_80', windows: int = 20,
    editlens=None, passage_fn=None, diagnostics: bool = False, reference_scores=None, stream=None,
) -> dict:
    out = sys.stdout if stream is None else stream
    extract_grammar = passage_features if passage_fn is None else passage_fn
    el, rows, skipped = editlens, [], []

    for item in items:
        item_id = item['id']
        if _is_featurized(item):
            X = np.asarray(item['grammar'], float)
            if len(X) < 3:
                print(f'{item_id}: not scored - too little prose', file=out)
                skipped.append((item_id, 'too_short'))
                continue
            d = {'grammar': X, 'editlens': list(item['editlens'])}
            if 'editlens_windows' in item:
                d['editlens_windows'] = item['editlens_windows']
        else:
            t = clean(item.get('text', ''))
            if not t or readability(t) < MIN_READABILITY:
                print(f'{item_id}: not scored - text is mostly unreadable (OCR noise, tables or form fields)', file=out)
                skipped.append((item_id, 'unreadable'))
                continue
            X, _ = extract_grammar(grammar_passages(t))
            if len(X) < 3:
                print(f'{item_id}: not scored - too little prose', file=out)
                skipped.append((item_id, 'too_short'))
                continue
            if el is None:
                from fad.editlens import EditLens
                el = EditLens()
            p_win = el.score_windows(editlens_windows(t, cap=windows))
            d = {'grammar': X, 'editlens': summarise(p_win), 'editlens_windows': p_win}

        if diagnostics:
            diag = model.diagnose(d, cutoff=cutoff)
            s, pct, flag = diag['score'], diag['human_percentile'], diag['flagged']
            row = (item_id, round(s, 3), round(pct, 3), flag,
                   *(diag[c] if c == 'localized_peak_only' else round(diag[c], 3) for c in DIAG_COLS))
            extra = ' | localized peak (both halves)' if diag['localized_peak_only'] else ''
        else:
            s = model.score(d)
            pct, flag = float(np.mean(np.asarray(model.human_ref) < s)), model.flag(d, cutoff)
            row, extra = (item_id, round(s, 3), round(pct, 3), flag), ''
        print(f'{item_id}: score {s:+.2f} | higher than {pct:.0%} of human reference filings | '
              f'{"FLAGGED at " + cutoff if flag else "not flagged"}{extra}', file=out)
        rows.append(row)

    group_estimate = None
    if len(rows) >= 10:
        matched_ref = reference_scores is not None
        est, lo, hi = prevalence([r[1] for r in rows], reference_scores if matched_ref else model.human_ref,
                                 model.ai_ref, resample_human=matched_ref)
        ref_note = ' (using supplied matched human reference)' if matched_ref else ''
        group_estimate = (est, lo, hi)
        print(f'\nGroup estimate{ref_note}: {est:.0%} of these {len(rows)} filings resemble known AI filings (95% CI {lo:.0%}-{hi:.0%}).', file=out)
        print('Valid only if the reference human filings are the same kind of writing (see MODEL_CARD.md).', file=out)

    csv_header = ['id', 'score', 'human_percentile', f'flagged_{cutoff}'] + (list(DIAG_COLS) if diagnostics else [])
    return {'rows': rows, 'skipped': skipped, 'group_estimate': group_estimate, 'csv_header': csv_header}


def write_csv(path: str, header: list[str], rows: list[tuple]) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _load_reference_scores(model: Detector, ref_path: str) -> np.ndarray:
    scores = [model.score({'grammar': np.asarray(it['grammar'], float), 'editlens': list(it['editlens'])})
              for it in load_items(ref_path) if _is_featurized(it) and len(it['grammar']) >= 3]
    if len(scores) < 2:
        raise ValueError(f'Reference file {ref_path} must contain at least 2 featurized filings with >= 3 passages')
    return np.asarray(scores, float)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('inp')
    ap.add_argument('--windows', type=int, default=20)
    ap.add_argument('--csv')
    ap.add_argument('--cutoff', default='catch_80', choices=CUTOFFS)
    ap.add_argument('--diagnostics', action='store_true')
    ap.add_argument('--reference', help='Featurized JSONL of local pre-ChatGPT human filings for matched prevalence')
    a = ap.parse_args(argv)
    m = Detector.load(a.model)
    ref = _load_reference_scores(m, a.reference) if a.reference else None
    result = score_items(m, load_items(a.inp), cutoff=a.cutoff, windows=a.windows, diagnostics=a.diagnostics, reference_scores=ref)
    if a.csv:
        write_csv(a.csv, result['csv_header'], result['rows'])
    return result


if __name__ == '__main__':
    main()
