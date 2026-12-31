"""Combined detector: grammar passage model + EditLens window scores stacked via out-of-fold logistic regression."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

_ARRAY_FIELDS = ('mu', 'sd', 'coef', 'human_ref', 'ai_ref')


class GrammarModel:
    def __init__(self, C=0.05):
        self.C = C

    def fit(self, docs):
        X = np.vstack([d['grammar'] for d in docs])
        y = np.concatenate([[d['label']] * len(d['grammar']) for d in docs])
        w = np.concatenate([[1.0 / len(d['grammar'])] * len(d['grammar']) for d in docs]) * len(docs)  # each filing counts once
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(C=self.C, max_iter=5000, class_weight='balanced').fit(sc.transform(X), y, sample_weight=w)
        self.mean, self.scale = np.asarray(sc.mean_, float), np.asarray(sc.scale_, float)
        self.coef, self.b = np.asarray(lr.coef_[0], float), float(lr.intercept_[0])
        return self

    def passage_scores(self, grammar):
        return np.asarray(((np.asarray(grammar, float) - self.mean) / self.scale) @ self.coef + self.b, float)

    def doc_features(self, grammar):
        s = np.sort(self.passage_scores(grammar))[::-1]
        if len(s) == 0:
            raise ValueError('grammar must contain at least one passage')
        return [float(s[1] if len(s) > 1 else s[0]), float(s.mean())]

    def to_dict(self):
        return {'mean': self.mean.tolist(), 'scale': self.scale.tolist(), 'coef': self.coef.tolist(), 'b': float(self.b)}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.mean, m.scale, m.coef, m.b = (
            np.asarray(d['mean'], float), np.asarray(d['scale'], float), np.asarray(d['coef'], float), float(d['b'])
        )
        return m


def doc_vector(gm, d):
    return gm.doc_features(d['grammar']) + list(d['editlens'])


class Detector:
    def fit(self, docs, folds=5):
        y = np.array([d['label'] for d in docs])
        groups = np.array([d['group'] for d in docs])
        Z = np.zeros((len(docs), 5))
        for tr, te in GroupKFold(folds).split(docs, y, groups):
            gm = GrammarModel().fit([docs[i] for i in tr])
            for i in te:
                Z[i] = doc_vector(gm, docs[i])
        self.mu = Z.mean(0)
        sd = Z.std(0)
        self.sd = np.where(sd == 0, 1.0, sd)
        st = LogisticRegression(max_iter=3000, class_weight='balanced').fit((Z - self.mu) / self.sd, y)
        self.coef, self.b = np.asarray(st.coef_[0], float), float(st.intercept_[0])
        oof = self._stack(Z)
        self.cutoffs = {f'catch_{int(q * 100)}': float(np.quantile(oof[y == 1], 1 - q)) for q in (0.5, 0.8, 0.9, 0.95)}
        self.human_ref, self.ai_ref = np.sort(oof[y == 0]), np.sort(oof[y == 1])
        # Both halves must pass their 5th-percentile AI cutoff to cut false flags on honest pro se filings.
        self.half_cutoffs = {'grammar': float(np.quantile(Z[y == 1, 1], 0.05)), 'editlens': float(np.quantile(Z[y == 1, 2], 0.05))}
        self.gm = GrammarModel().fit(docs)
        return self

    def _flag_parts(self, score, g_mean, e_mean, cutoff):
        ps = bool(score > self.cutoffs[cutoff])
        pg = bool(g_mean > self.half_cutoffs['grammar'])
        pe = bool(e_mean > self.half_cutoffs['editlens'])
        return ps, pg, pe, ps and pg and pe

    def flag(self, d, cutoff='catch_80'):
        v = doc_vector(self.gm, d)
        return self._flag_parts(float(self._stack(v)[0]), v[1], v[2], cutoff)[3]

    def _stack(self, Z):
        return ((np.atleast_2d(Z) - self.mu) / self.sd) @ self.coef + self.b

    def score(self, d):
        return float(self._stack(doc_vector(self.gm, d))[0])

    def diagnose(self, d, cutoff='catch_80'):
        ps = self.gm.passage_scores(d['grammar'])
        ps_desc = np.sort(ps)[::-1]
        g_max, g_second = float(ps_desc[0]), float(ps_desc[1] if len(ps_desc) > 1 else ps_desc[0])
        g_mean, g_med = float(ps.mean()), float(np.median(ps))
        e_mean, e_second, e_max = (float(x) for x in d['editlens'])
        s = float(self._stack([g_second, g_mean, e_mean, e_second, e_max])[0])
        passes_stack, passes_g, passes_e, flagged = self._flag_parts(s, g_mean, e_mean, cutoff)
        out = {
            'score': s, 'human_percentile': float(np.mean(self.human_ref < s)), 'flagged': flagged,
            'passes_stack': passes_stack, 'passes_grammar_half': passes_g, 'passes_editlens_half': passes_e,
            'n_passages': len(ps), 'grammar_mean': g_mean, 'grammar_median': g_med,
            'grammar_iqr': float(np.quantile(ps, 0.75) - np.quantile(ps, 0.25)),
            'grammar_second': g_second, 'grammar_max': g_max,
            'grammar_spike': g_second - g_med, 'grammar_max_spike': g_max - g_med,
            'grammar_share_above_half': float(np.mean(ps > self.half_cutoffs['grammar'])),
            'editlens_mean': e_mean, 'editlens_second': e_second, 'editlens_max': e_max,
            'editlens_spike': e_second - e_mean, 'editlens_max_spike': e_max - e_mean,
            'localized_peak_only': bool((not flagged) and (g_second > self.half_cutoffs['grammar']) and (e_second > self.half_cutoffs['editlens'])),
        }
        if d.get('editlens_windows'):
            from fad.editlens import logit
            wl = logit(d['editlens_windows'])
            out.update(n_windows=len(wl), editlens_window_median=float(np.median(wl)),
                       editlens_share_above_half=float(np.mean(wl > self.half_cutoffs['editlens'])))
        return out

    def save(self, path):
        payload = {
            'grammar': self.gm.to_dict(), 'b': float(self.b),
            'cutoffs': self.cutoffs, 'half_cutoffs': self.half_cutoffs,
            **{k: np.asarray(getattr(self, k), float).tolist() for k in _ARRAY_FIELDS},
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            j = json.load(f)
        m = cls()
        m.gm, m.b, m.cutoffs, m.half_cutoffs = GrammarModel.from_dict(j['grammar']), float(j['b']), j['cutoffs'], j['half_cutoffs']
        for k in _ARRAY_FIELDS:
            setattr(m, k, np.asarray(j[k], float))
        return m
