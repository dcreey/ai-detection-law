"""Calibrate and audit the detector on a court's pre-ChatGPT human filings (and optional post-ChatGPT filings).

Implements the evaluation discipline in AGENTS.md / docs/RESULTS.md:
  1. Optional exact + 8-word shingle deduplication (> 0.5 overlap/Jaccard, union-find) when texts are supplied.
  2. Optional training-set overlap exclusion before scoring.
  3. Per-court false-flag rates at catch_80 / catch_90 / catch_95 with exact 95% Clopper-Pearson CIs.
  4. Register-shift diagnostic (median human percentile against the model's human_ref).
  5. Optional post-ChatGPT comparison: bootstrap 95% CI flag-rate differences + matched-reference prevalence.

Outputs aggregate statistics ONLY — never raw filing text or personal litigant details.

Examples:
  python scripts/calibrate_court.py models/detector.json feats/court_pre.jsonl --court "Example District"
  python scripts/calibrate_court.py models/detector.json feats/court_pre.jsonl --post feats/court_post.jsonl \
      --raw-texts data/court_pre.jsonl --train-texts data/federal_pre_chatgpt_pro_se.jsonl --json-out report.json
"""
import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.eval_utils import (
    deduplicate_corpus,
    evaluate_before_after,
    evaluate_false_flags,
    find_training_overlap,
)
from fad.model import Detector

DEFAULT_CUTOFFS = ('catch_80', 'catch_90', 'catch_95')


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _filter_featurized(records: list[dict], allowed_ids: set[str] | None = None) -> list[dict]:
    out = []
    for r in records:
        if allowed_ids is not None and str(r.get('id')) not in allowed_ids:
            continue
        if 'grammar' in r and 'editlens' in r and len(r['grammar']) >= 3:
            out.append({
                'id': r.get('id'),
                'grammar': np.asarray(r['grammar'], dtype=float),
                'editlens': list(r['editlens']),
            })
    return out


def run_calibration(
    detector: Detector,
    pre_feats: list[dict],
    *,
    post_feats: list[dict] | None = None,
    raw_texts: list[dict] | None = None,
    post_raw_texts: list[dict] | None = None,
    train_texts: list[dict] | None = None,
    court: str = 'unnamed-court',
    metric: str = 'overlap',
    threshold: float = 0.5,
    k: int = 8,
    level: float = 0.95,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Run deduplication, training-overlap exclusion, false-flag calibration, and optional before/after comparison."""
    hygiene: dict = {'pre': None, 'post': None}

    pre_allowed: set[str] | None = None
    pre_text_source = raw_texts if raw_texts is not None else ([r for r in pre_feats if 'text' in r] or None)
    if pre_text_source is not None:
        kept_pre, dedup_pre = deduplicate_corpus(pre_text_source, k=k, threshold=threshold, metric=metric)
        n_train_overlap = 0
        if train_texts:
            kept_pre, overlaps = find_training_overlap(kept_pre, train_texts, k=k, threshold=threshold, metric=metric)
            n_train_overlap = len(overlaps)
        pre_allowed = {str(r['id']) for r in kept_pre if 'id' in r}
        hygiene['pre'] = {
            'n_input': dedup_pre['n_input'],
            'n_exact_dropped': dedup_pre['n_exact_dropped'],
            'n_near_dropped': dedup_pre['n_near_dropped'],
            'n_train_overlap_dropped': n_train_overlap,
            'n_clean': len(kept_pre),
        }

    pre_docs = _filter_featurized(pre_feats, pre_allowed)
    if not pre_docs:
        raise ValueError('No scorable pre-ChatGPT filings remained after filtering')

    if post_feats is None:
        evaluation = evaluate_false_flags(detector, pre_docs, cutoffs=DEFAULT_CUTOFFS, level=level)
        return {
            'court': court,
            'mode': 'pre_only',
            'hygiene': hygiene,
            'pre': evaluation,
        }

    post_allowed: set[str] | None = None
    post_text_source = post_raw_texts if post_raw_texts is not None else ([r for r in post_feats if 'text' in r] or None)
    if post_text_source is not None:
        kept_post, dedup_post = deduplicate_corpus(post_text_source, k=k, threshold=threshold, metric=metric)
        n_train_overlap_post = 0
        if train_texts:
            kept_post, overlaps_post = find_training_overlap(kept_post, train_texts, k=k, threshold=threshold, metric=metric)
            n_train_overlap_post = len(overlaps_post)
        post_allowed = {str(r['id']) for r in kept_post if 'id' in r}
        hygiene['post'] = {
            'n_input': dedup_post['n_input'],
            'n_exact_dropped': dedup_post['n_exact_dropped'],
            'n_near_dropped': dedup_post['n_near_dropped'],
            'n_train_overlap_dropped': n_train_overlap_post,
            'n_clean': len(kept_post),
        }

    post_docs = _filter_featurized(post_feats, post_allowed)
    if not post_docs:
        raise ValueError('No scorable post-ChatGPT filings remained after filtering')

    comparison = evaluate_before_after(
        detector, pre_docs, post_docs, cutoffs=DEFAULT_CUTOFFS, level=level, n_boot=n_boot, seed=seed
    )
    return {
        'court': court,
        'mode': 'before_after',
        'hygiene': hygiene,
        **comparison,
    }


def _fmt_rate(entry: dict) -> str:
    return f"{entry['flagged']}/{entry['n']} = {entry['rate']:.1%} [{entry['ci_low']:.1%}-{entry['ci_high']:.1%}]"


def format_report(report: dict) -> str:
    """Format an aggregate calibration report as Markdown (no individual filing details)."""
    lines = [f"## Court calibration: {report['court']}"]
    for split in ('pre', 'post'):
        h = report.get('hygiene', {}).get(split)
        if h:
            lines.append(
                f"- {split} hygiene: {h['n_input']} input -> -{h['n_exact_dropped']} exact, "
                f"-{h['n_near_dropped']} near-dup (8-word shingles), -{h['n_train_overlap_dropped']} train overlap -> {h['n_clean']} clean"
            )

    pre = report['pre']
    lines.append('')
    lines.append('| Set | n | `catch_80` | `catch_90` | `catch_95` |')
    lines.append('|---|---|---|---|---|')
    lines.append(
        f"| Pre-ChatGPT | {pre['n']} | {_fmt_rate(pre['cutoffs']['catch_80'])} | "
        f"{_fmt_rate(pre['cutoffs']['catch_90'])} | {_fmt_rate(pre['cutoffs']['catch_95'])} |"
    )
    if report['mode'] == 'before_after':
        post = report['post']
        lines.append(
            f"| Post-ChatGPT | {post['n']} | {_fmt_rate(post['cutoffs']['catch_80'])} | "
            f"{_fmt_rate(post['cutoffs']['catch_90'])} | {_fmt_rate(post['cutoffs']['catch_95'])} |"
        )
        lines.append('')
        for c in DEFAULT_CUTOFFS:
            d = report['flag_rate_diff'][c]
            lines.append(f"- Post - pre at `{c}`: {d['diff']:+.1%} [{d['ci_low']:+.1%}, {d['ci_high']:+.1%}]")
        mr = report['model_ref_prevalence']['post']
        lines.append(f"- Model-reference prevalence (post): {mr['estimate']:.1%} [{mr['ci_low']:.1%}-{mr['ci_high']:.1%}]")
        matched = report.get('matched_ref_prevalence')
        if matched:
            lines.append(f"- Matched-reference prevalence (post vs local pre): {matched['estimate']:.1%} [{matched['ci_low']:.1%}-{matched['ci_high']:.1%}]")
        if report.get('pre_null_check_median') is not None:
            lines.append(f"- Pre-vs-pre null check (median across random splits): {report['pre_null_check_median']:.1%}")

    lines.append(
        f"\nPre-ChatGPT median human percentile vs model reference: {pre['median_human_percentile']:.0%} "
        f"(score median {pre['score_median']:+.2f}, IQR [{pre['score_q25']:+.2f}, {pre['score_q75']:+.2f}])."
    )
    if pre['register_shift_warning']:
        lines.append(
            "WARNING: Pre-ChatGPT filings sit far from the 50th percentile of the model's human reference; "
            "use matched local pre-ChatGPT filings as the human reference for group prevalence."
        )
    return '\n'.join(lines)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Calibrate detector false-flag rates and matched-reference prevalence for a court.')
    ap.add_argument('model', help='Path to detector JSON (e.g. models/detector.json)')
    ap.add_argument('pre_feats', help='Featurized JSONL of pre-ChatGPT human filings from the court')
    ap.add_argument('--post', help='Optional featurized JSONL of post-ChatGPT filings from the same court')
    ap.add_argument('--raw-texts', help='Optional raw-text JSONL matching pre_feats IDs (for dedup & train-overlap checks)')
    ap.add_argument('--post-raw-texts', help='Optional raw-text JSONL matching --post IDs')
    ap.add_argument('--train-texts', help='Optional training-set raw-text JSONL to exclude overlapping filings')
    ap.add_argument('--court', default='unnamed-court', help='Court label for the summary report')
    ap.add_argument('--metric', default='overlap', choices=('overlap', 'jaccard'))
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--level', type=float, default=0.95)
    ap.add_argument('--n-boot', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json-out', help='Optional path to write aggregate JSON report')
    a = ap.parse_args(argv)

    det = Detector.load(a.model)
    pre_feats = load_jsonl(a.pre_feats)
    post_feats = load_jsonl(a.post) if a.post else None
    raw_texts = load_jsonl(a.raw_texts) if a.raw_texts else None
    post_raw = load_jsonl(a.post_raw_texts) if a.post_raw_texts else None
    train_texts = load_jsonl(a.train_texts) if a.train_texts else None

    report = run_calibration(
        det,
        pre_feats,
        post_feats=post_feats,
        raw_texts=raw_texts,
        post_raw_texts=post_raw,
        train_texts=train_texts,
        court=a.court,
        metric=a.metric,
        threshold=a.threshold,
        level=a.level,
        n_boot=a.n_boot,
        seed=a.seed,
    )
    print(format_report(report))
    if a.json_out:
        os.makedirs(os.path.dirname(a.json_out) or '.', exist_ok=True)
        with open(a.json_out, 'w') as f:
            json.dump(report, f, indent=2)
    return report


if __name__ == '__main__':
    main()
