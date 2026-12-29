"""Evaluation utilities: deduplication, training-overlap checks, multi-court calibration, and partial-AI diagnostics.

Implements the evaluation discipline in AGENTS.md and docs/RESULTS.md:
- Exact prefix hashing and 8-word shingle deduplication (> 0.5 overlap or Jaccard, union-find, one kept per cluster).
- Overlap checking against training texts before scoring any new court corpus.
- Per-court pre-ChatGPT false-flag rates with exact 95% Clopper-Pearson confidence intervals.
- Matched-reference before/after group prevalence estimation (resampling both groups) and null checks.
- Controlled partial-AI mixture evaluation comparing default flagging with non-default localized-spike diagnostics.
"""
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
    """SHA-256 of the cleaned text's leading prefix (for exact-duplicate detection)."""
    return hashlib.sha256(clean(text)[:prefix_chars].encode('utf-8')).hexdigest()


def word_shingles(text: str, k: int = 8) -> set[tuple[str, ...]]:
    """Return the set of lowercased k-word shingles from cleaned text."""
    if k <= 0:
        raise ValueError('k must be positive')
    tokens = _TOKEN_RE.findall(clean(text).lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def shingle_similarity(a: set, b: set, metric: str = 'overlap') -> float:
    """Similarity between two shingle sets using Szymkiewicz-Simpson 'overlap' or 'jaccard'."""
    if metric not in ('overlap', 'jaccard'):
        raise ValueError(f"metric must be 'overlap' or 'jaccard', got {metric!r}")
    if not a or not b:
        return 0.0
    shared = len(a & b)
    if metric == 'overlap':
        return shared / min(len(a), len(b))
    return shared / (len(a) + len(b) - shared)


def _similarity_from_counts(shared: int, len_a: int, len_b: int, metric: str) -> float:
    if len_a == 0 or len_b == 0:
        return 0.0
    if metric == 'overlap':
        return shared / min(len_a, len_b)
    return shared / (len_a + len_b - shared)


def deduplicate_corpus(
    records: list[dict],
    *,
    k: int = 8,
    threshold: float = 0.5,
    metric: str = 'overlap',
    text_key: str = 'text',
    id_key: str = 'id',
    prefix_chars: int = 3000,
) -> tuple[list[dict], dict]:
    """Remove exact prefix duplicates and near-duplicates (k-word shingle similarity > threshold, union-find).

    Keeps the earliest record in each duplicate cluster. Returns ``(kept_records, summary)``.
    """
    if metric not in ('overlap', 'jaccard'):
        raise ValueError(f"metric must be 'overlap' or 'jaccard', got {metric!r}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError('threshold must be between 0 and 1')

    seen_hashes: set[str] = set()
    after_exact: list[dict] = []
    exact_dropped_ids: list[str] = []
    for idx, rec in enumerate(records):
        rec_id = str(rec.get(id_key, idx))
        h = text_hash(rec.get(text_key, ''), prefix_chars=prefix_chars)
        if h in seen_hashes:
            exact_dropped_ids.append(rec_id)
            continue
        seen_hashes.add(h)
        after_exact.append(rec)

    n = len(after_exact)
    shingle_sets = [word_shingles(rec.get(text_key, ''), k=k) for rec in after_exact]
    lengths = [len(s) for s in shingle_sets]

    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, sset in enumerate(shingle_sets):
        for sh in sset:
            inverted[sh].append(i)

    pair_counts: Counter[tuple[int, int]] = Counter()
    for doc_ids in inverted.values():
        if len(doc_ids) < 2:
            continue
        for pos_a in range(len(doc_ids)):
            a = doc_ids[pos_a]
            for pos_b in range(pos_a + 1, len(doc_ids)):
                pair_counts[(a, doc_ids[pos_b])] += 1

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for (i, j), shared in pair_counts.items():
        if _similarity_from_counts(shared, lengths[i], lengths[j], metric) > threshold:
            union(i, j)

    kept: list[dict] = []
    near_dropped_ids: list[str] = []
    merged_roots: set[int] = set()
    for i, rec in enumerate(after_exact):
        root = find(i)
        if root == i:
            kept.append(rec)
        else:
            merged_roots.add(root)
            near_dropped_ids.append(str(rec.get(id_key, i)))

    summary = {
        'n_input': len(records),
        'n_exact_dropped': len(exact_dropped_ids),
        'n_near_dropped': len(near_dropped_ids),
        'n_kept': len(kept),
        'n_clusters_merged': len(merged_roots),
        'metric': metric,
        'k': k,
        'threshold': threshold,
        'exact_dropped_ids': exact_dropped_ids,
        'near_dropped_ids': near_dropped_ids,
    }
    return kept, summary


def find_training_overlap(
    records: list[dict],
    train_records: list[dict],
    *,
    k: int = 8,
    threshold: float = 0.5,
    metric: str = 'overlap',
    text_key: str = 'text',
    id_key: str = 'id',
    prefix_chars: int = 3000,
) -> tuple[list[dict], list[dict]]:
    """Identify and exclude candidate records that overlap with training records.

    Matches either by exact cleaned-text prefix hash or by k-word shingle similarity > threshold.
    Returns ``(non_overlapping_records, overlaps)``.
    """
    if metric not in ('overlap', 'jaccard'):
        raise ValueError(f"metric must be 'overlap' or 'jaccard', got {metric!r}")

    train_hashes: dict[str, str] = {}
    train_ids: list[str] = []
    train_lengths: list[int] = []
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)

    for idx, rec in enumerate(train_records):
        tid = str(rec.get(id_key, idx))
        txt = rec.get(text_key, '')
        h = text_hash(txt, prefix_chars=prefix_chars)
        train_hashes.setdefault(h, tid)
        sset = word_shingles(txt, k=k)
        train_ids.append(tid)
        train_lengths.append(len(sset))
        for sh in sset:
            inverted[sh].append(idx)

    clean_records: list[dict] = []
    overlaps: list[dict] = []
    for idx, rec in enumerate(records):
        rid = str(rec.get(id_key, idx))
        txt = rec.get(text_key, '')
        h = text_hash(txt, prefix_chars=prefix_chars)
        if h in train_hashes:
            overlaps.append({'id': rid, 'train_id': train_hashes[h], 'match_type': 'exact', 'similarity': 1.0})
            continue
        sset = word_shingles(txt, k=k)
        counts: Counter[int] = Counter()
        for sh in sset:
            for t_idx in inverted.get(sh, ()):
                counts[t_idx] += 1
        best_sim = 0.0
        best_tid = None
        for t_idx, shared in counts.items():
            sim = _similarity_from_counts(shared, len(sset), train_lengths[t_idx], metric)
            if sim > best_sim:
                best_sim = sim
                best_tid = train_ids[t_idx]
        if best_tid is not None and best_sim > threshold:
            overlaps.append({'id': rid, 'train_id': best_tid, 'match_type': 'shingle', 'similarity': round(best_sim, 4)})
        else:
            clean_records.append(rec)

    return clean_records, overlaps


def evaluate_false_flags(
    detector,
    docs: list[dict],
    *,
    cutoffs: tuple[str, ...] = ('catch_80', 'catch_90', 'catch_95'),
    level: float = 0.95,
) -> dict:
    """Compute per-cutoff false-flag rates with exact Clopper-Pearson CIs and register-shift diagnostics."""
    if not docs:
        raise ValueError('docs must be non-empty')
    n = len(docs)
    scores = np.array([detector.score(d) for d in docs], dtype=float)
    human_ref = np.asarray(detector.human_ref, dtype=float)
    percentiles = np.array([float(np.mean(human_ref < s)) for s in scores], dtype=float)

    cutoff_stats = {}
    for c in cutoffs:
        flags = np.array([int(detector.flag(d, c)) for d in docs], dtype=int)
        k = int(flags.sum())
        lo, hi = clopper_pearson(k, n, level=level)
        cutoff_stats[c] = {
            'flagged': k,
            'n': n,
            'rate': k / n,
            'ci_low': lo,
            'ci_high': hi,
        }

    med_pct = float(np.median(percentiles))
    return {
        'n': n,
        'level': level,
        'cutoffs': cutoff_stats,
        'score_mean': float(scores.mean()),
        'score_median': float(np.median(scores)),
        'score_q25': float(np.quantile(scores, 0.25)),
        'score_q75': float(np.quantile(scores, 0.75)),
        'median_human_percentile': med_pct,
        'register_shift_warning': bool(abs(med_pct - 0.5) > 0.15),
    }


def evaluate_before_after(
    detector,
    pre_docs: list[dict],
    post_docs: list[dict],
    *,
    cutoffs: tuple[str, ...] = ('catch_80', 'catch_90', 'catch_95'),
    level: float = 0.95,
    n_boot: int = 500,
    seed: int = 0,
    null_splits: int = 20,
) -> dict:
    """Compare pre-ChatGPT and post-ChatGPT filings from the same court with matched-reference calibration."""
    pre_eval = evaluate_false_flags(detector, pre_docs, cutoffs=cutoffs, level=level)
    post_eval = evaluate_false_flags(detector, post_docs, cutoffs=cutoffs, level=level)

    pre_scores = np.array([detector.score(d) for d in pre_docs], dtype=float)
    post_scores = np.array([detector.score(d) for d in post_docs], dtype=float)

    diffs = {}
    for c in cutoffs:
        pre_f = [int(detector.flag(d, c)) for d in pre_docs]
        post_f = [int(detector.flag(d, c)) for d in post_docs]
        diff, lo, hi = rate_diff_ci(post_f, pre_f, n_boot=n_boot, seed=seed, level=level)
        diffs[c] = {'diff': diff, 'ci_low': lo, 'ci_high': hi}

    post_model_est, post_model_lo, post_model_hi = prevalence(
        post_scores, detector.human_ref, detector.ai_ref, n_boot=n_boot, seed=seed, level=level
    )
    pre_model_est, pre_model_lo, pre_model_hi = prevalence(
        pre_scores, detector.human_ref, detector.ai_ref, n_boot=n_boot, seed=seed, level=level
    )

    matched = None
    if len(pre_scores) >= 2 and not np.all(pre_scores == pre_scores[0]):
        m_est, m_lo, m_hi = prevalence(
            post_scores, pre_scores, detector.ai_ref, n_boot=n_boot, seed=seed, level=level, resample_human=True
        )
        matched = {'estimate': m_est, 'ci_low': m_lo, 'ci_high': m_hi}

    null_check = None
    if len(pre_scores) >= 10 and not np.all(pre_scores == pre_scores[0]):
        rng = np.random.default_rng(seed)
        half = len(pre_scores) // 2
        null_vals = []
        for _ in range(null_splits):
            perm = rng.permutation(pre_scores)
            a_half, b_half = perm[:half], perm[half:]
            if not np.all(b_half == b_half[0]):
                null_vals.append(mixture_share(a_half, b_half, detector.ai_ref, iters=200))
        if null_vals:
            null_check = float(np.median(null_vals))

    return {
        'level': level,
        'pre': pre_eval,
        'post': post_eval,
        'flag_rate_diff': diffs,
        'model_ref_prevalence': {
            'pre': {'estimate': pre_model_est, 'ci_low': pre_model_lo, 'ci_high': pre_model_hi},
            'post': {'estimate': post_model_est, 'ci_low': post_model_lo, 'ci_high': post_model_hi},
        },
        'matched_ref_prevalence': matched,
        'pre_null_check_median': null_check,
    }


def splice_texts(
    human_text: str,
    ai_text: str,
    ai_share: float,
    *,
    target_words: int | None = None,
    seed: int = 0,
) -> str:
    """Create a synthetic partial-AI document by replacing `ai_share` of `human_text` with a contiguous block from `ai_text`."""
    if not (0.0 <= ai_share <= 1.0):
        raise ValueError('ai_share must be between 0 and 1')
    hw = clean(human_text).split()
    aw = clean(ai_text).split()
    if not hw:
        return ' '.join(aw[:target_words] if target_words else aw) if ai_share > 0 else ''
    total = target_words if target_words is not None else len(hw)
    if len(hw) < total:
        reps = (total + len(hw) - 1) // len(hw)
        hw = (hw * reps)[:total]
    else:
        hw = hw[:total]
    n_ai = int(round(total * ai_share))
    if n_ai == 0:
        return ' '.join(hw)
    if not aw:
        raise ValueError('ai_text must be non-empty when ai_share > 0')
    if len(aw) < n_ai:
        reps = (n_ai + len(aw) - 1) // len(aw)
        ai_block = (aw * reps)[:n_ai]
    else:
        ai_block = aw[:n_ai]
    if n_ai >= total:
        return ' '.join(ai_block[:total])
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, total - n_ai + 1))
    out = hw[:start] + ai_block + hw[start + n_ai:]
    return ' '.join(out)


def _sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def splice_features(host_doc: dict, donor_doc: dict, ai_share: float, *, seed: int = 0) -> dict:
    """Construct a synthetic partial-AI featurized document by splicing host and donor passages/windows."""
    if not (0.0 <= ai_share <= 1.0):
        raise ValueError('ai_share must be between 0 and 1')
    rng = np.random.default_rng(seed)
    hg = np.asarray(host_doc['grammar'], dtype=float)
    dg = np.asarray(donor_doc['grammar'], dtype=float)
    n_p = len(hg)
    n_ai_p = int(round(n_p * ai_share))
    if n_ai_p == 0:
        g = hg.copy()
    elif n_ai_p >= n_p:
        idx = rng.integers(0, len(dg), size=n_p) if len(dg) < n_p else np.arange(n_p)
        g = dg[idx].copy()
    else:
        start = int(rng.integers(0, n_p - n_ai_p + 1))
        d_idx = np.arange(n_ai_p) % len(dg)
        g = np.vstack([hg[:start], dg[d_idx], hg[start + n_ai_p:]])

    if 'editlens_windows' in host_doc and 'editlens_windows' in donor_doc:
        hw = list(host_doc['editlens_windows'])
        dw = list(donor_doc['editlens_windows'])
        n_w = len(hw)
        n_ai_w = int(round(n_w * ai_share))
        if n_ai_w == 0:
            w = hw
        elif n_ai_w >= n_w:
            w = [dw[i % len(dw)] for i in range(n_w)]
        else:
            start_w = int(rng.integers(0, n_w - n_ai_w + 1))
            w = hw[:start_w] + [dw[i % len(dw)] for i in range(n_ai_w)] + hw[start_w + n_ai_w:]
        return {'grammar': g, 'editlens': summarise(w), 'editlens_windows': w}

    # Synthesize window probabilities consistent with host/donor editlens summaries when raw windows are absent
    n_w = max(4, n_p)
    hp_mean = float(_sigmoid(host_doc['editlens'][0]))
    hp_max = float(_sigmoid(host_doc['editlens'][2]))
    dp_mean = float(_sigmoid(donor_doc['editlens'][0]))
    dp_max = float(_sigmoid(donor_doc['editlens'][2]))
    n_ai_w = int(round(n_w * ai_share))
    if n_ai_w == 0:
        return {'grammar': g, 'editlens': list(host_doc['editlens'])}
    if n_ai_w >= n_w:
        return {'grammar': g, 'editlens': list(donor_doc['editlens'])}
    hw_probs = [hp_mean] * (n_w - n_ai_w)
    if hw_probs:
        hw_probs[0] = hp_max
    dw_probs = [dp_mean] * n_ai_w
    dw_probs[0] = dp_max
    w = hw_probs + dw_probs
    return {'grammar': g, 'editlens': summarise(w), 'editlens_windows': w}


def evaluate_partial_ai(
    detector,
    host_docs: list[dict],
    donor_docs: list[dict],
    *,
    shares: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5),
    cutoff: str = 'catch_80',
    level: float = 0.95,
    seed: int = 0,
) -> list[dict]:
    """Measure default flag rate, AUROC, and non-default localized-spike diagnostics across AI mixture shares.

    Always evaluate share 0.0 alongside positive shares to observe the human false-flag tradeoff.
    """
    if not host_docs or not donor_docs:
        raise ValueError('host_docs and donor_docs must both be non-empty')
    n = len(host_docs)
    base_scores = np.array([detector.score(d) for d in host_docs], dtype=float)
    rows = []
    for s_idx, share in enumerate(shares):
        diags = []
        flags_90 = []
        for i, host in enumerate(host_docs):
            donor = donor_docs[i % len(donor_docs)]
            mixed = host if share == 0.0 else splice_features(host, donor, share, seed=seed + s_idx * 10000 + i)
            diags.append(detector.diagnose(mixed, cutoff=cutoff))
            flags_90.append(int(detector.flag(mixed, 'catch_90')))
        scores = np.array([r['score'] for r in diags], dtype=float)
        k_flag = sum(int(r['flagged']) for r in diags)
        k_90 = sum(flags_90)
        k_peak = sum(int(r['localized_peak_only']) for r in diags)
        k_any = sum(int(r['flagged'] or r['localized_peak_only']) for r in diags)
        lo, hi = clopper_pearson(k_flag, n, level=level)
        auroc = None
        if share > 0.0:
            y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
            auroc = float(roc_auc_score(y, np.concatenate([base_scores, scores])))
        rows.append({
            'ai_share': float(share),
            'n': n,
            'auroc_vs_human': auroc,
            'flag_rate': k_flag / n,
            'flag_ci_low': lo,
            'flag_ci_high': hi,
            'flag_rate_catch_90': k_90 / n,
            'localized_peak_only_rate': k_peak / n,
            'any_signal_rate': k_any / n,
            'mean_score': float(scores.mean()),
            'mean_grammar_spike': float(np.mean([r['grammar_spike'] for r in diags])),
            'mean_editlens_spike': float(np.mean([r['editlens_spike'] for r in diags])),
        })
    return rows
