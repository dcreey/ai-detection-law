"""Grammar (register) features: Biber's 67 features (via pybiber) + a 'framing word' rate, per 110-word passage."""
import json, os, re
import numpy as np

FRAME = re.compile(r"\b(fundamental(ly)?|essential|critical(ly)?|crucial|pivotal|paramount|underscor\w+|highlight\w*|undermin\w+|"
                   r"integrity|significant(ly)?|clear pattern|well[- ]established|it is evident|squarely|precisely|meaningful|legitima\w+|"
                   r"not only|but also|whether considered|in light of|accordingly|thereby|ensur\w+|effectively|warrant\w*|demonstrat\w+|"
                   r"consistent(ly)?)\b", re.I)
FEATURES = json.load(open(os.path.join(os.path.dirname(__file__), 'biber_features.json')))
_nlp = None


def passage_features(passages):
    """Return an (n_passages, 68) array of log1p feature rates. Passages pybiber cannot parse are dropped (returned index list)."""
    global _nlp
    import polars as pl, pybiber as pb, spacy
    if _nlp is None:
        _nlp = spacy.load('en_core_web_sm', disable=['ner'])
    if not passages:
        return np.zeros((0, len(FEATURES))), []
    df = pl.DataFrame({'doc_id': [str(i) for i in range(len(passages))], 'text': passages})
    F = pb.biber(pb.CorpusProcessor().process_corpus(df, nlp_model=_nlp, n_process=1))
    fr = pl.DataFrame({'doc_id': [str(i) for i in range(len(passages))],
                       'framing': [1000 * len(FRAME.findall(t)) / max(1, len(t.split())) for t in passages]})
    F = F.join(fr, on='doc_id').sort(pl.col('doc_id').cast(pl.Int64))
    keep = [int(i) for i in F['doc_id'].to_list()]
    return np.log1p(np.clip(F.select(FEATURES).to_numpy().astype(float), 0, None)), keep
