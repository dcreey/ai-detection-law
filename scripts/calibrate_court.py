"""Calibrate and audit the detector on a court's pre-ChatGPT (and optional post-ChatGPT) filings.
Outputs aggregate statistics ONLY — never raw filing text or personal litigant details.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.eval_utils import deduplicate_corpus, evaluate_before_after, evaluate_false_flags, find_training_overlap
from fad.model import Detector

DEFAULT_CUTOFFS = ('catch_80', 'catch_90', 'catch_95')


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _filter_featurized(records: list[dict], allowed_ids: set[str] | None = None) -> list[dict]:
    return [
        {'id': r.get('id'), 'grammar': np.asarray(r['grammar'], float), 'editlens': list(r['editlens'])}
        for r in records
        if (allowed_ids is None or str(r.get('id')) in allowed_ids)
        and r.get('grammar') is not None and r.get('editlens') is not None and len(r['grammar']) >= 3
    ]


def _run_hygiene(
    feats: list[dict], raw_texts: list[dict] | None, train_texts: list[dict] | None,
    *, k: int, threshold: float, metric: str,
) -> tuple[set[str] | None, dict | None]:
    text_source = raw_texts if raw_texts is not None else ([r for r in feats if 'text' in r] or None)
    if text_source is None:
        return None, None
    kept, dedup = deduplicate_corpus(text_source, k=k, threshold=threshold, metric=metric)
    n_train_overlap = 0
    if train_texts:
        kept, overlaps = find_training_overlap(kept, train_texts, k=k, threshold=threshold, metric=metric)
        n_train_overlap = len(overlaps)
    allowed = {str(r['id']) for r in kept if 'id' in r}
    return allowed, {
        'k': k, 'n_input': dedup['n_input'], 'n_exact_dropped': dedup['n_exact_dropped'],
        'n_near_dropped': dedup['n_near_dropped'], 'n_train_overlap_dropped': n_train_overlap, 'n_clean': len(kept),
    }


def run_calibration(
    detector: Detector, pre_feats: list[dict], *,
    post_feats: list[dict] | None = None, raw_texts: list[dict] | None = None,
    post_raw_texts: list[dict] | None = None, train_texts: list[dict] | None = None,
    court: str = 'unnamed-court', metric: str = 'overlap', threshold: float = 0.5,
    k: int = 8, level: float = 0.95, n_boot: int = 500, seed: int = 0,
) -> dict:
    hygiene: dict = {'pre': None, 'post': None}

    def prep(split: str, feats: list[dict], raw: list[dict] | None) -> list[dict]:
        allowed, hygiene[split] = _run_hygiene(feats, raw, train_texts, k=k, threshold=threshold, metric=metric)
        docs = _filter_featurized(feats, allowed)
        if not docs:
            raise ValueError(f'No scorable {split}-ChatGPT filings remained after filtering')
        return docs

    pre_docs = prep('pre', pre_feats, raw_texts)
    if post_feats is None:
        return {'court': court, 'mode': 'pre_only', 'hygiene': hygiene,
                'pre': evaluate_false_flags(detector, pre_docs, cutoffs=DEFAULT_CUTOFFS, level=level)}
    post_docs = prep('post', post_feats, post_raw_texts)
    return {'court': court, 'mode': 'before_after', 'hygiene': hygiene,
            **evaluate_before_after(detector, pre_docs, post_docs, cutoffs=DEFAULT_CUTOFFS, level=level, n_boot=n_boot, seed=seed)}


def _fmt_row(label: str, split: dict) -> str:
    cells = ' | '.join(
        f"{e['flagged']}/{e['n']} = {e['rate']:.1%} [{e['ci_low']:.1%}-{e['ci_high']:.1%}]"
        for e in (split['cutoffs'][c] for c in DEFAULT_CUTOFFS)
    )
    return f"| {label} | {split['n']} | {cells} |"


def format_report(report: dict) -> str:
    lines = [f"## Court calibration: {report['court']}"]
    for split in ('pre', 'post'):
        h = report.get('hygiene', {}).get(split)
        if h:
            lines.append(
                f"- {split} hygiene: {h['n_input']} input -> -{h['n_exact_dropped']} exact, "
                f"-{h['n_near_dropped']} near-dup ({h.get('k', 8)}-word shingles), "
                f"-{h['n_train_overlap_dropped']} train overlap -> {h['n_clean']} clean"
            )

    pre = report['pre']
    lines += ['', '| Set | n | `catch_80` | `catch_90` | `catch_95` |', '|---|---|---|---|---|', _fmt_row('Pre-ChatGPT', pre)]
    if report['mode'] == 'before_after':
        lines += [_fmt_row('Post-ChatGPT', report['post']), '']
        for c in DEFAULT_CUTOFFS:
            d = report['flag_rate_diff'][c]
            lines.append(f"- Post - pre at `{c}`: {d['diff']:+.1%} [{d['ci_low']:+.1%}, {d['ci_high']:+.1%}]")
        mr = report['model_ref_prevalence']['post']
        lines.append(f"- Model-reference prevalence (post): {mr['estimate']:.1%} [{mr['ci_low']:.1%}-{mr['ci_high']:.1%}]")
        if matched := report.get('matched_ref_prevalence'):
            lines.append(f"- Matched-reference prevalence (post vs local pre): {matched['estimate']:.1%} [{matched['ci_low']:.1%}-{matched['ci_high']:.1%}]")
        if report.get('pre_null_check_median') is not None:
            lines.append(f"- Pre-vs-pre null check (median across random splits): {report['pre_null_check_median']:.1%}")

    lines.append(
        f"\nPre-ChatGPT median human percentile vs model reference: {pre['median_human_percentile']:.0%} "
        f"(score median {pre['score_median']:+.2f}, IQR [{pre['score_q25']:+.2f}, {pre['score_q75']:+.2f}])."
    )
    if pre['register_shift_warning']:
        lines.append("WARNING: Pre-ChatGPT filings sit far from the 50th percentile of the model's human reference; "
                     "use matched local pre-ChatGPT filings as the human reference for group prevalence.")
    return '\n'.join(lines)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Calibrate detector false-flag rates and matched-reference prevalence for a court.')
    ap.add_argument('model', help='Path to detector JSON')
    ap.add_argument('pre_feats', help='Featurized JSONL of pre-ChatGPT human filings')
    ap.add_argument('--post', help='Featurized JSONL of post-ChatGPT filings from the same court')
    ap.add_argument('--raw-texts', help='Raw-text JSONL matching pre_feats IDs (for dedup & train-overlap checks)')
    ap.add_argument('--post-raw-texts', help='Raw-text JSONL matching --post IDs')
    ap.add_argument('--train-texts', help='Training-set raw-text JSONL to exclude overlapping filings')
    ap.add_argument('--court', default='unnamed-court')
    ap.add_argument('--metric', default='overlap', choices=('overlap', 'jaccard'))
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--level', type=float, default=0.95)
    ap.add_argument('--n-boot', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json-out', help='Optional path to write aggregate JSON report')
    a = ap.parse_args(argv)

    def opt(p):
        return load_jsonl(p) if p else None
    report = run_calibration(
        Detector.load(a.model), load_jsonl(a.pre_feats),
        post_feats=opt(a.post), raw_texts=opt(a.raw_texts), post_raw_texts=opt(a.post_raw_texts),
        train_texts=opt(a.train_texts), court=a.court, metric=a.metric,
        threshold=a.threshold, level=a.level, n_boot=a.n_boot, seed=a.seed,
    )
    print(format_report(report))
    if a.json_out:
        os.makedirs(os.path.dirname(a.json_out) or '.', exist_ok=True)
        with open(a.json_out, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
    return report


if __name__ == '__main__':
    main()
