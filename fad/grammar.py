"""Grammar (register) features: Biber's 67 features (via pybiber) + a 'framing word' rate, per 110-word passage."""
import json, os, re
import numpy as np

FRAME = re.compile(r"\b(fundamental(ly)?|essential|critical(ly)?|crucial|pivotal|paramount|underscor\w+|highlight\w*|undermin\w+|"
                   r"integrity|significant(ly)?|clear pattern|well[- ]established|it is evident|squarely|precisely|meaningful|legitima\w+|"
                   r"not only|but also|whether considered|in light of|accordingly|thereby|ensur\w+|effectively|warrant\w*|demonstrat\w+|"
                   r"consistent(ly)?)\b", re.I)
FEATURES = json.load(open(os.path.join(os.path.dirname(__file__), 'biber_features.json')))
_nlp = None


def framing_rate(text: str) -> float:
    """Framing-word occurrences per 1,000 whitespace-separated tokens."""
    return 1000.0 * len(FRAME.findall(text)) / max(1, len(text.split()))


def transform_features(raw) -> np.ndarray:
    """Clamp non-negative feature rates and apply log1p, matching training."""
    return np.log1p(np.clip(np.asarray(raw, dtype=float), 0.0, None))


def passage_features(passages):
    """Return an (n_passages, 68) array of log1p feature rates. Passages pybiber cannot parse are dropped (returned index list)."""
    global _nlp
    if not passages:
        return np.zeros((0, len(FEATURES))), []
    import polars as pl, pybiber as pb, spacy
    if _nlp is None:
        _nlp = spacy.load('en_core_web_sm', disable=['ner'])
    df = pl.DataFrame({'doc_id': [str(i) for i in range(len(passages))], 'text': passages})
    F = pb.biber(pb.CorpusProcessor().process_corpus(df, nlp_model=_nlp, n_process=1))
    fr = pl.DataFrame({'doc_id': [str(i) for i in range(len(passages))],
                       'framing': [framing_rate(t) for t in passages]})
    F = F.join(fr, on='doc_id').sort(pl.col('doc_id').cast(pl.Int64))
    keep = [int(i) for i in F['doc_id'].to_list()]
    return transform_features(F.select(FEATURES).to_numpy()), keep
