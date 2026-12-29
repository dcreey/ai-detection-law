"""Score filings with a trained detector.
  python scripts/score.py models/detector.json filings/        # folder of .txt or .pdf files
  python scripts/score.py models/detector.json filings.jsonl   # {"id","text"} or pre-featurized {"id","grammar","editlens"} per line
Prints per-filing scores and, for the whole group, an estimated share of filings resembling known AI filings.

READ docs/MODEL_CARD.md FIRST. A score is evidence about writing style, not proof that a person used AI.
Do not use a single score to accuse or sanction anyone.
"""
import argparse, csv, glob, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.text import clean, editlens_windows, grammar_passages, readability, MIN_READABILITY
from fad.grammar import passage_features
from fad.editlens import summarise
from fad.model import Detector
from fad.calibrate import prevalence

CUTOFFS = ('catch_50', 'catch_80', 'catch_90', 'catch_95')


def load_items(inp: str) -> list[dict]:
    """Load raw filings from a directory (.txt/.pdf) or a JSONL file (raw text or pre-featurized)."""
    if os.path.isdir(inp):
        items = []
        for p in sorted(glob.glob(os.path.join(inp, '*'))):
            if p.lower().endswith('.pdf'):
                t = subprocess.run(['pdftotext', '-layout', p, '-'], capture_output=True).stdout.decode('utf8', 'ignore')
            elif p.lower().endswith('.txt'):
                with open(p, errors='ignore') as f:
                    t = f.read()
            else:
                continue
            items.append({'id': os.path.basename(p), 'text': t})
        return items
    items = []
    with open(inp) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _is_featurized(item: dict) -> bool:
    return 'grammar' in item and 'editlens' in item


def score_items(
    model: Detector,
    items: list[dict],
    *,
    cutoff: str = 'catch_80',
    windows: int = 20,
    editlens=None,
    passage_fn=None,
    diagnostics: bool = False,
    reference_scores=None,
    stream=None,
) -> dict:
    """Score a sequence of raw or pre-featurized filing dicts.

    Returns ``{'rows': [...], 'skipped': [...], 'group_estimate': (est, lo, hi) | None, 'csv_header': [...]}``.
    """
    out = sys.stdout if stream is None else stream
    extract_grammar = passage_features if passage_fn is None else passage_fn
    el = editlens
    rows = []
    skipped = []

    for item in items:
        item_id = item['id']
        if _is_featurized(item):
            X = np.asarray(item['grammar'], dtype=float)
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

        s = model.score(d)
        pct = float(np.mean(np.asarray(model.human_ref) < s))
        flag = model.flag(d, cutoff)
        if diagnostics:
            diag = model.diagnose(d, cutoff=cutoff)
            row = (
                item_id,
                round(s, 3),
                round(pct, 3),
                flag,
                round(diag['grammar_mean'], 3),
                round(diag['grammar_second'], 3),
                round(diag['grammar_spike'], 3),
                round(diag['editlens_mean'], 3),
                round(diag['editlens_second'], 3),
                round(diag['editlens_spike'], 3),
                diag['localized_peak_only'],
            )
            extra = ' | localized peak (both halves)' if diag['localized_peak_only'] else ''
            print(
                f'{item_id}: score {s:+.2f} | higher than {pct:.0%} of human reference filings | '
                f'{"FLAGGED at " + cutoff if flag else "not flagged"}{extra}',
                file=out,
            )
        else:
            row = (item_id, round(s, 3), round(pct, 3), flag)
            print(
                f'{item_id}: score {s:+.2f} | higher than {pct:.0%} of human reference filings | '
                f'{"FLAGGED at " + cutoff if flag else "not flagged"}',
                file=out,
            )
        rows.append(row)

    group_estimate = None
    if len(rows) >= 10:
        if reference_scores is not None:
            est, lo, hi = prevalence([r[1] for r in rows], reference_scores, model.ai_ref, resample_human=True)
            ref_note = ' (using supplied matched human reference)'
        else:
            est, lo, hi = prevalence([r[1] for r in rows], model.human_ref, model.ai_ref)
            ref_note = ''
        group_estimate = (est, lo, hi)
        print(f'\nGroup estimate{ref_note}: {est:.0%} of these {len(rows)} filings resemble known AI filings (95% CI {lo:.0%}-{hi:.0%}).', file=out)
        print('Valid only if the reference human filings are the same kind of writing (see MODEL_CARD.md).', file=out)

    csv_header = ['id', 'score', 'human_percentile', f'flagged_{cutoff}']
    if diagnostics:
        csv_header += [
            'grammar_mean', 'grammar_second', 'grammar_spike',
            'editlens_mean', 'editlens_second', 'editlens_spike', 'localized_peak_only',
        ]
    return {'rows': rows, 'skipped': skipped, 'group_estimate': group_estimate, 'csv_header': csv_header}


def write_csv(path: str, header: list[str], rows: list[tuple]) -> None:
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _load_reference_scores(model: Detector, ref_path: str) -> np.ndarray:
    items = load_items(ref_path)
    scores = [model.score({'grammar': np.asarray(it['grammar'], float), 'editlens': list(it['editlens'])})
              for it in items if _is_featurized(it) and len(it['grammar']) >= 3]
    if len(scores) < 2:
        raise ValueError(f'Reference file {ref_path} must contain at least 2 featurized filings with >= 3 passages')
    return np.asarray(scores, dtype=float)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('inp')
    ap.add_argument('--windows', type=int, default=20)
    ap.add_argument('--csv')
    ap.add_argument('--cutoff', default='catch_80', choices=CUTOFFS,
                    help='recall level for flagging; higher catches more AI but flags more honest filings (see MODEL_CARD.md)')
    ap.add_argument('--diagnostics', action='store_true',
                    help='report non-default localized-spike diagnostics alongside default score and flag (does not change flagging)')
    ap.add_argument('--reference',
                    help='optional featurized JSONL of local pre-ChatGPT human filings to use as matched human reference for group prevalence')
    a = ap.parse_args(argv)
    m = Detector.load(a.model)
    items = load_items(a.inp)
    ref_scores = _load_reference_scores(m, a.reference) if a.reference else None
    result = score_items(m, items, cutoff=a.cutoff, windows=a.windows, diagnostics=a.diagnostics, reference_scores=ref_scores)
    if a.csv:
        write_csv(a.csv, result['csv_header'], result['rows'])
    return result


if __name__ == '__main__':
    main()
