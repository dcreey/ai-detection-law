"""Evaluation utilities: deduplication, training-overlap checks, multi-court calibration, and partial-AI diagnostics."""
from collections import Counter, defaultdict
import hashlib
import re
import numpy as np
from sklearn.metrics import roc_auc_score

from fad.calibrate import clopper_pearson, mixture_share, prevalence, rate_diff_ci
from fad.editlens import summarise
from fad.text import clean

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def text_hash(text: str, prefix_chars: int = 3000) -> str:
    return hashlib.sha256(clean(text)[:prefix_chars].encode('utf-8')).hexdigest()


def word_shingles(text: str, k: int = 8) -> set[tuple[str, ...]]:
    if k <= 0:
        raise ValueError('k must be positive')
    tokens = _TOKEN_RE.findall(clean(text).lower())
    if not tokens:
        return set()
    return {tuple(tokens)} if len(tokens) < k else {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def _check_shingle_params(metric: str, threshold: float = 0.5) -> None:
    if metric not in ('overlap', 'jaccard'):
        raise ValueError(f"metric must be 'overlap' or 'jaccard', got {metric!r}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError('threshold must be between 0 and 1')


def _sim(shared: int, len_a: int, len_b: int, metric: str) -> float:
    if not len_a or not len_b:
        return 0.0
    return shared / (min(len_a, len_b) if metric == 'overlap' else (len_a + len_b - shared))


def shingle_similarity(a: set, b: set, metric: str = 'overlap') -> float:
    _check_shingle_params(metric)
    return _sim(len(a & b), len(a), len(b), metric)


def _index_shingles(records: list[dict], k: int, text_key: str) -> tuple[list[int], dict[tuple[str, ...], list[int]]]:
    lengths, inverted = [], defaultdict(list)
    for i, rec in enumerate(records):
        sset = word_shingles(rec.get(text_key, ''), k=k)
        lengths.append(len(sset))
        for sh in sset:
            inverted[sh].append(i)
    return lengths, inverted


def deduplicate_corpus(
    records: list[dict], *, k: int = 8, threshold: float = 0.5, metric: str = 'overlap',
    text_key: str = 'text', id_key: str = 'id', prefix_chars: int = 3000,
) -> tuple[list[dict], dict]:
    _check_shingle_params(metric, threshold)
    seen_hashes, after_exact, exact_dropped_ids = set(), [], []
    for idx, rec in enumerate(records):
        h = text_hash(rec.get(text_key, ''), prefix_chars)
        if h in seen_hashes:
            exact_dropped_ids.append(str(rec.get(id_key, idx)))
        else:
            seen_hashes.add(h)
            after_exact.append(rec)

    lengths, inverted = _index_shingles(after_exact, k, text_key)
    pair_counts = Counter(
        (doc_ids[a], doc_ids[b])
        for doc_ids in inverted.values() if len(doc_ids) >= 2
        for a in range(len(doc_ids)) for b in range(a + 1, len(doc_ids))
    )
    parent = list(range(len(after_exact)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j), shared in pair_counts.items():
        if _sim(shared, lengths[i], lengths[j], metric) > threshold:
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    kept, near_dropped_ids, merged_roots = [], [], set()
    for i, rec in enumerate(after_exact):
        root = find(i)
        if root == i:
            kept.append(rec)
        else:
            merged_roots.add(root)
            near_dropped_ids.append(str(rec.get(id_key, i)))

    return kept, {
        'n_input': len(records), 'n_exact_dropped': len(exact_dropped_ids),
        'n_near_dropped': len(near_dropped_ids), 'n_kept': len(kept),
        'n_clusters_merged': len(merged_roots), 'metric': metric, 'k': k, 'threshold': threshold,
        'exact_dropped_ids': exact_dropped_ids, 'near_dropped_ids': near_dropped_ids,
    }


def find_training_overlap(
    records: list[dict], train_records: list[dict], *, k: int = 8, threshold: float = 0.5,
    metric: str = 'overlap', text_key: str = 'text', id_key: str = 'id', prefix_chars: int = 3000,
) -> tuple[list[dict], list[dict]]:
    _check_shingle_params(metric, threshold)
    train_ids = [str(rec.get(id_key, i)) for i, rec in enumerate(train_records)]
    train_hashes: dict[str, str] = {}
    for tid, rec in zip(train_ids, train_records):
        train_hashes.setdefault(text_hash(rec.get(text_key, ''), prefix_chars), tid)
    train_lengths, inverted = _index_shingles(train_records, k, text_key)

    clean_records, overlaps = [], []
    for idx, rec in enumerate(records):
        rid, txt = str(rec.get(id_key, idx)), rec.get(text_key, '')
        h = text_hash(txt, prefix_chars)
        if h in train_hashes:
            overlaps.append({'id': rid, 'train_id': train_hashes[h], 'match_type': 'exact', 'similarity': 1.0})
            continue
        sset = word_shingles(txt, k=k)
        counts = Counter(t_idx for sh in sset for t_idx in inverted.get(sh, ()))
        best_sim, best_tid = max(
            ((_sim(shared, len(sset), train_lengths[t], metric), train_ids[t]) for t, shared in counts.items()),
            key=lambda p: p[0], default=(0.0, None),
        )
        if best_tid is not None and best_sim > threshold:
            overlaps.append({'id': rid, 'train_id': best_tid, 'match_type': 'shingle', 'similarity': round(best_sim, 4)})
        else:
            clean_records.append(rec)
    return clean_records, overlaps


def _score_and_flags(detector, docs: list[dict], cutoffs: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not docs:
        raise ValueError('docs must be non-empty')
    scores = np.array([detector.score(d) for d in docs], float)
    flags = {c: np.array([int(detector.flag(d, c)) for d in docs], int) for c in cutoffs}
    return scores, flags


def _summarize_false_flags(scores: np.ndarray, flags_by_cutoff: dict[str, np.ndarray], human_ref, level: float) -> dict:
    n, ref = len(scores), np.asarray(human_ref, float)
    med_pct = float(np.median([np.mean(ref < s) for s in scores]))
    cutoff_stats = {}
    for c, flags in flags_by_cutoff.items():
        k = int(flags.sum())
        lo, hi = clopper_pearson(k, n, level=level)
        cutoff_stats[c] = {'flagged': k, 'n': n, 'rate': k / n, 'ci_low': lo, 'ci_high': hi}
    return {
        'n': n, 'level': level, 'cutoffs': cutoff_stats,
        'score_mean': float(scores.mean()), 'score_median': float(np.median(scores)),
        'score_q25': float(np.quantile(scores, 0.25)), 'score_q75': float(np.quantile(scores, 0.75)),
        'median_human_percentile': med_pct, 'register_shift_warning': bool(abs(med_pct - 0.5) > 0.15),
    }


def evaluate_false_flags(
    detector, docs: list[dict], *, cutoffs: tuple[str, ...] = ('catch_80', 'catch_90', 'catch_95'), level: float = 0.95,
) -> dict:
    scores, flags_by_cutoff = _score_and_flags(detector, docs, cutoffs)
    return _summarize_false_flags(scores, flags_by_cutoff, detector.human_ref, level)


def _has_variance(scores: np.ndarray) -> bool:
    return len(scores) >= 2 and not np.all(scores == scores[0])


def _prevalence_dict(scores, human_ref, ai_ref, **kwargs) -> dict:
    return dict(zip(('estimate', 'ci_low', 'ci_high'), prevalence(scores, human_ref, ai_ref, **kwargs)))


def evaluate_before_after(
    detector, pre_docs: list[dict], post_docs: list[dict], *,
    cutoffs: tuple[str, ...] = ('catch_80', 'catch_90', 'catch_95'),
    level: float = 0.95, n_boot: int = 500, seed: int = 0, null_splits: int = 20,
) -> dict:
    pre_s, pre_f = _score_and_flags(detector, pre_docs, cutoffs)
    post_s, post_f = _score_and_flags(detector, post_docs, cutoffs)
    diffs = {c: dict(zip(('diff', 'ci_low', 'ci_high'), rate_diff_ci(post_f[c], pre_f[c], n_boot=n_boot, seed=seed, level=level))) for c in cutoffs}
    kw = {'n_boot': n_boot, 'seed': seed, 'level': level}
    has_var = _has_variance(pre_s)
    null_check = None
    if len(pre_s) >= 10 and has_var:
        rng, half = np.random.default_rng(seed), len(pre_s) // 2
        null_vals = [
            mixture_share(p[:half], p[half:], detector.ai_ref, iters=200)
            for p in (rng.permutation(pre_s) for _ in range(null_splits)) if _has_variance(p[half:])
        ]
        null_check = float(np.median(null_vals)) if null_vals else None
    return {
        'level': level,
        'pre': _summarize_false_flags(pre_s, pre_f, detector.human_ref, level),
        'post': _summarize_false_flags(post_s, post_f, detector.human_ref, level),
        'flag_rate_diff': diffs,
        'model_ref_prevalence': {
            'pre': _prevalence_dict(pre_s, detector.human_ref, detector.ai_ref, **kw),
            'post': _prevalence_dict(post_s, detector.human_ref, detector.ai_ref, **kw),
        },
        'matched_ref_prevalence': _prevalence_dict(post_s, pre_s, detector.ai_ref, resample_human=True, **kw) if has_var else None,
        'pre_null_check_median': null_check,
    }


def _repeat_to(seq: list, length: int) -> list:
    return (seq * ((length + len(seq) - 1) // len(seq)))[:length] if len(seq) < length else seq[:length]


def _splice_list(host: list, donor: list, n_ai: int, rng) -> list:
    if n_ai <= 0:
        return list(host)
    block = _repeat_to(donor, n_ai)
    if n_ai >= len(host):
        return block[:len(host)]
    start = int(rng.integers(0, len(host) - n_ai + 1))
    return host[:start] + block + host[start + n_ai:]


def splice_texts(human_text: str, ai_text: str, ai_share: float, *, target_words: int | None = None, seed: int = 0) -> str:
    if not (0.0 <= ai_share <= 1.0):
        raise ValueError('ai_share must be between 0 and 1')
    hw, aw = clean(human_text).split(), clean(ai_text).split()
    if not hw:
        return ' '.join(aw[:target_words] if target_words else aw) if ai_share > 0 else ''
    total = len(hw) if target_words is None else target_words
    n_ai = int(round(total * ai_share))
    if n_ai > 0 and not aw:
        raise ValueError('ai_text must be non-empty when ai_share > 0')
    return ' '.join(_splice_list(_repeat_to(hw, total), aw, n_ai, np.random.default_rng(seed)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float), -30.0, 30.0)))


def splice_features(host_doc: dict, donor_doc: dict, ai_share: float, *, seed: int = 0) -> dict:
    if not (0.0 <= ai_share <= 1.0):
        raise ValueError('ai_share must be between 0 and 1')
    rng = np.random.default_rng(seed)
    hg, dg = np.asarray(host_doc['grammar'], float), np.asarray(donor_doc['grammar'], float)
    n_p, n_ai_p = len(hg), int(round(len(hg) * ai_share))
    if n_ai_p == 0:
        g = hg.copy()
    elif n_ai_p >= n_p:
        g = dg[rng.integers(0, len(dg), size=n_p) if len(dg) < n_p else np.arange(n_p)].copy()
    else:
        start = int(rng.integers(0, n_p - n_ai_p + 1))
        g = np.vstack([hg[:start], dg[np.arange(n_ai_p) % len(dg)], hg[start + n_ai_p:]])

    if 'editlens_windows' in host_doc and 'editlens_windows' in donor_doc:
        hw, dw = list(host_doc['editlens_windows']), list(donor_doc['editlens_windows'])
        w = _splice_list(hw, dw, int(round(len(hw) * ai_share)), rng)
        return {'grammar': g, 'editlens': summarise(w), 'editlens_windows': w}

    # Synthesize window probabilities consistent with editlens summaries when raw windows are absent
    n_w = max(4, n_p)
    n_ai_w = int(round(n_w * ai_share))
    if n_ai_w == 0 or n_ai_w >= n_w:
        return {'grammar': g, 'editlens': list((host_doc if n_ai_w == 0 else donor_doc)['editlens'])}
    hp_mean, hp_max = float(_sigmoid(host_doc['editlens'][0])), float(_sigmoid(host_doc['editlens'][2]))
    dp_mean, dp_max = float(_sigmoid(donor_doc['editlens'][0])), float(_sigmoid(donor_doc['editlens'][2]))
    w = [hp_max] + [hp_mean] * (n_w - n_ai_w - 1) + [dp_max] + [dp_mean] * (n_ai_w - 1)
    return {'grammar': g, 'editlens': summarise(w), 'editlens_windows': w}


def evaluate_partial_ai(
    detector, host_docs: list[dict], donor_docs: list[dict], *,
    shares: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5),
    cutoff: str = 'catch_80', level: float = 0.95, seed: int = 0,
) -> list[dict]:
    if not host_docs or not donor_docs:
        raise ValueError('host_docs and donor_docs must both be non-empty')
    n = len(host_docs)
    base_scores = np.array([detector.score(d) for d in host_docs], float)
    y = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    rows = []
    for s_idx, share in enumerate(shares):
        diags = [
            detector.diagnose(
                h if share == 0.0 else splice_features(h, donor_docs[i % len(donor_docs)], share, seed=seed + s_idx * 10000 + i),
                cutoff=cutoff,
            )
            for i, h in enumerate(host_docs)
        ]
        scores = np.array([r['score'] for r in diags], float)
        k_flag = sum(r['flagged'] for r in diags)
        k_90 = sum(r['score'] > detector.cutoffs['catch_90'] and r['passes_grammar_half'] and r['passes_editlens_half'] for r in diags)
        k_peak = sum(r['localized_peak_only'] for r in diags)
        lo, hi = clopper_pearson(k_flag, n, level=level)
        rows.append({
            'ai_share': float(share), 'n': n,
            'auroc_vs_human': float(roc_auc_score(y, np.concatenate([base_scores, scores]))) if share > 0.0 else None,
            'flag_rate': k_flag / n, 'flag_ci_low': lo, 'flag_ci_high': hi,
            'flag_rate_catch_90': k_90 / n, 'localized_peak_only_rate': k_peak / n,
            'any_signal_rate': sum(r['flagged'] or r['localized_peak_only'] for r in diags) / n,
            'mean_score': float(scores.mean()),
            'mean_grammar_spike': float(np.mean([r['grammar_spike'] for r in diags])),
            'mean_editlens_spike': float(np.mean([r['editlens_spike'] for r in diags])),
        })
    return rows
