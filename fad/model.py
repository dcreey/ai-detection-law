"""The combined detector: a grammar passage model + EditLens window scores, stacked with logistic regression.

Document features (6): grammar second-highest passage score, grammar mean passage score,
EditLens logit(mean), logit(second-highest window), logit(highest window).
Stacking weights are fit on out-of-fold base scores (grouped by case) so they are not optimistic.
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


class GrammarModel:
    def __init__(self, C=0.05):
        self.C = C

    def fit(self, docs):
        X = np.vstack([d['grammar'] for d in docs])
        y = np.concatenate([[d['label']] * len(d['grammar']) for d in docs])
        w = np.concatenate([[1.0 / len(d['grammar'])] * len(d['grammar']) for d in docs]) * len(docs)   # each filing counts once
        self.sc = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=5000, class_weight='balanced').fit(self.sc.transform(X), y, sample_weight=w)
        return self

    def passage_scores(self, grammar):
        return np.asarray(self.lr.decision_function(self.sc.transform(np.asarray(grammar))), dtype=float)

    def doc_features(self, grammar):
        s = np.sort(self.passage_scores(grammar))[::-1]
        return [float(s[1] if len(s) > 1 else s[0]), float(s.mean())]

    def to_dict(self):
        return {'mean': self.sc.mean_.tolist(), 'scale': self.sc.scale_.tolist(), 'coef': self.lr.coef_[0].tolist(), 'b': float(self.lr.intercept_[0])}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.d = d
        mean, scale, coef, b = np.asarray(d['mean']), np.asarray(d['scale']), np.asarray(d['coef']), float(d['b'])
        m.passage_scores = lambda g: ((np.asarray(g) - mean) / scale) @ coef + b
        return m


def doc_vector(gm, d):
    return gm.doc_features(d['grammar']) + list(d['editlens'])


class Detector:
    """fit(docs): docs are dicts with 'grammar' (n_passages x 68 array), 'editlens' (3 floats), 'label' (0/1), 'group' (case id)."""

    def fit(self, docs, folds=5):
        y = np.array([d['label'] for d in docs])
        groups = np.array([d['group'] for d in docs])
        Z = np.zeros((len(docs), 5))
        for tr, te in GroupKFold(folds).split(docs, y, groups):
            gm = GrammarModel().fit([docs[i] for i in tr])
            for i in te:
                Z[i] = doc_vector(gm, docs[i])
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.st = LogisticRegression(max_iter=3000, class_weight='balanced').fit((Z - self.mu) / self.sd, y)
        oof = self._stack(Z)
        self.cutoffs = {f'catch_{int(q * 100)}': float(np.quantile(oof[y == 1], 1 - q)) for q in (0.5, 0.8, 0.9, 0.95)}
        self.human_ref = np.sort(oof[y == 0]).tolist()          # out-of-fold scores of human filings, for calibration
        self.ai_ref = np.sort(oof[y == 1]).tolist()
        # each half's own cutoff (95% of AI filings pass it): a filing is only flagged if BOTH halves agree.
        # In testing this roughly halved false flags on honest pro se filings for the same recall.
        self.half_cutoffs = {'grammar': float(np.quantile(Z[y == 1, 1], 0.05)), 'editlens': float(np.quantile(Z[y == 1, 2], 0.05))}
        self.gm = GrammarModel().fit(docs)
        return self

    def flag(self, d, cutoff='catch_80'):
        """True if the filing passes the stacked cutoff AND both halves pass their own cutoffs."""
        v = doc_vector(self.gm, d)
        return bool(self._stack(np.array(v))[0] > self.cutoffs[cutoff] and v[1] > self.half_cutoffs['grammar'] and v[2] > self.half_cutoffs['editlens'])

    def _stack(self, Z):
        return ((np.atleast_2d(Z) - self.mu) / self.sd) @ self.st.coef_[0] + self.st.intercept_[0]

    def score(self, d):
        return float(self._stack(np.array(doc_vector(self.gm, d)))[0])

    def diagnose(self, d, cutoff='catch_80'):
        """Return non-default per-half and localized-spike diagnostics without altering flag()."""
        ps = self.gm.passage_scores(d['grammar'])
        ps_desc = np.sort(ps)[::-1]
        g_second = float(ps_desc[1] if len(ps_desc) > 1 else ps_desc[0])
        g_max = float(ps_desc[0])
        g_mean = float(ps.mean())
        g_median = float(np.median(ps))
        g_iqr = float(np.quantile(ps, 0.75) - np.quantile(ps, 0.25))
        e_mean, e_second, e_max = (float(x) for x in d['editlens'])
        v = [g_second, g_mean, e_mean, e_second, e_max]
        s = float(self._stack(np.array(v))[0])
        pct = float(np.mean(np.asarray(self.human_ref) < s))
        passes_stack = bool(s > self.cutoffs[cutoff])
        passes_grammar_half = bool(g_mean > self.half_cutoffs['grammar'])
        passes_editlens_half = bool(e_mean > self.half_cutoffs['editlens'])
        flagged = bool(passes_stack and passes_grammar_half and passes_editlens_half)
        localized_peak_only = bool(
            (not flagged)
            and (g_second > self.half_cutoffs['grammar'])
            and (e_second > self.half_cutoffs['editlens'])
        )
        out = {
            'score': s,
            'human_percentile': pct,
            'flagged': flagged,
            'passes_stack': passes_stack,
            'passes_grammar_half': passes_grammar_half,
            'passes_editlens_half': passes_editlens_half,
            'n_passages': int(len(ps)),
            'grammar_mean': g_mean,
            'grammar_median': g_median,
            'grammar_iqr': g_iqr,
            'grammar_second': g_second,
            'grammar_max': g_max,
            'grammar_spike': float(g_second - g_median),
            'grammar_max_spike': float(g_max - g_median),
            'grammar_share_above_half': float(np.mean(ps > self.half_cutoffs['grammar'])),
            'editlens_mean': e_mean,
            'editlens_second': e_second,
            'editlens_max': e_max,
            'editlens_spike': float(e_second - e_mean),
            'editlens_max_spike': float(e_max - e_mean),
            'localized_peak_only': localized_peak_only,
        }
        if 'editlens_windows' in d and d['editlens_windows']:
            from fad.editlens import logit
            wl = logit(d['editlens_windows'])
            out['n_windows'] = int(len(wl))
            out['editlens_window_median'] = float(np.median(wl))
            out['editlens_share_above_half'] = float(np.mean(wl > self.half_cutoffs['editlens']))
        return out

    def save(self, path):
        json.dump({'grammar': self.gm.to_dict(), 'mu': self.mu.tolist(), 'sd': self.sd.tolist(), 'coef': self.st.coef_[0].tolist(),
                   'b': float(self.st.intercept_[0]), 'cutoffs': self.cutoffs, 'half_cutoffs': self.half_cutoffs, 'human_ref': self.human_ref, 'ai_ref': self.ai_ref}, open(path, 'w'))

    @classmethod
    def load(cls, path):
        j = json.load(open(path))
        m = cls()
        m.gm = GrammarModel.from_dict(j['grammar'])
        m.mu, m.sd = np.array(j['mu']), np.array(j['sd'])
        coef, b = np.array(j['coef']), j['b']
        m._stack = lambda Z: ((np.atleast_2d(Z) - m.mu) / m.sd) @ coef + b
        m.cutoffs, m.half_cutoffs, m.human_ref, m.ai_ref = j['cutoffs'], j['half_cutoffs'], np.array(j['human_ref']), np.array(j['ai_ref'])
        return m
