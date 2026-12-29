import json
import os
import numpy as np
from fad.editlens import logit, summarise
from fad.grammar import FEATURES, FRAME, framing_rate, passage_features, transform_features


def test_biber_features_order_matches_json_and_detector():
    root = os.path.join(os.path.dirname(__file__), '..')
    raw = json.load(open(os.path.join(root, 'fad', 'biber_features.json')))
    assert FEATURES == raw
    assert len(FEATURES) == 68
    assert len(set(FEATURES)) == 68
    assert FEATURES[0] == 'f_01_past_tense'
    assert FEATURES[66] == 'f_67_neg_analytic'
    assert FEATURES[-1] == 'framing'

    det = json.load(open(os.path.join(root, 'models', 'detector.json')))
    assert len(det['grammar']['mean']) == len(FEATURES)
    assert len(det['grammar']['scale']) == len(FEATURES)
    assert len(det['grammar']['coef']) == len(FEATURES)


def test_framing_rate_counts_matches_per_1000_words():
    plain = 'The court held a hearing on Tuesday to review the contract terms.'
    assert framing_rate(plain) == 0.0
    assert framing_rate('') == 0.0

    # 4 framing phrases in 10 words -> 400 per 1,000 words (case-insensitive)
    framed = 'FUNDAMENTALLY this Crucial record underscores a Clear Pattern of delay'
    assert len(FRAME.findall(framed)) == 4
    assert np.isclose(framing_rate(framed), 400.0)


def test_framing_regex_respects_word_boundaries_and_hyphen():
    assert FRAME.findall('well-established and well established') == [('', '', '', '', '', '', '', '', '', '')] * 2 or len(FRAME.findall('well-established and well established')) == 2
    assert len(FRAME.findall('insignificant uncritical nonessential')) == 0


def test_transform_features_clips_negative_and_applies_log1p():
    raw = [[-5.0, 0.0, 1.0, 9.0]]
    out = transform_features(raw)
    assert out.shape == (1, 4)
    assert np.allclose(out, [[0.0, 0.0, np.log1p(1.0), np.log1p(9.0)]])


def test_passage_features_empty_does_not_require_spacy():
    X, keep = passage_features([])
    assert X.shape == (0, 68)
    assert keep == []


def test_editlens_logit_and_summarise_pure_math():
    assert np.isclose(logit(0.5), 0.0)
    assert logit(0.0) < -9.0
    assert logit(1.0) > 9.0
    assert np.isclose(logit(0.2), -logit(0.8))

    s_one = summarise([0.75])
    assert len(s_one) == 3
    assert np.allclose(s_one, [logit(0.75)] * 3)

    s_multi = summarise([0.1, 0.2, 0.8, 0.95])
    # [logit(mean), logit(second_highest), logit(max)]
    assert np.isclose(s_multi[0], logit(np.mean([0.1, 0.2, 0.8, 0.95])))
    assert np.isclose(s_multi[1], logit(0.8))
    assert np.isclose(s_multi[2], logit(0.95))
    assert s_multi[0] < s_multi[1] < s_multi[2]
