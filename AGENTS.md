# AGENTS.md

Implementation context for coding agents and contributors. For usage, see README.md. For limits, see docs/MODEL_CARD.md.

## Layout

```
fad/                     the package
  text.py                clean(), editlens_windows(), grammar_passages(), readability(), MIN_READABILITY
  grammar.py             passage_features(), framing_rate(), transform_features(): Biber's 67 features (pybiber + spaCy en_core_web_sm) + framing-word rate, as log1p
  biber_features.json    feature names and ORDER; models depend on this order, so never reorder it
  editlens.py            EditLens class (Llama-3.2-3B + Pangram LoRA, NormedLinear head), summarise(), logit()
  model.py               GrammarModel (passage_scores(), doc_features()), Detector (stacker, cutoffs, flag(), diagnose(), save/load JSON)
  calibrate.py           ScoreMix-style mixture estimate (with matched-reference resampling), clopper_pearson(), rate_diff_ci()
  eval_utils.py          8-word shingle dedup/train-overlap checks, multi-court false-flag & before/after calibration, partial-AI mixture evaluation
scripts/                 command-line entry points: get_*.py (data), featurize.py, train.py, score.py, calibrate_court.py
tests/                   pytest unit tests (fast, CPU-only, synthetic data only; no spaCy/torch needed)
e2e/                     end-to-end pytest suite (real spaCy en_core_web_sm + CLI on synthetic filings; runs on demand in .github/workflows/e2e.yml)
smoke/                   smoke tests: the README's commands on invented filings, on every push and pull request (`Smoke tests` in tests.yml). EditLens's
                         code runs for real from a tiny stand-in model; expected.json pins the features and scores, so a package update can't shift them unseen
models/detector.json     released weights + calibration references (plain JSON)
docs/                    MODEL_CARD.md, RESULTS.md, CALIBRATION.md, COSTS.md
```

## Pipeline

1. **Text.** `clean()` removes ECF headers, bare line numbers and runs of whitespace. It **must stay idempotent**: an earlier version deleted most of a document when run twice, and `tests/test_text.py` guards this.
2. **Readability gate.** If `readability(text) < MIN_READABILITY` (0.75), the filing is not scored at all. This removes OCR garbage, forms and tables, which otherwise produce false flags.
3. **Grammar features.** `grammar_passages()` gives 110-word passages, drops number-heavy ones, and keeps at most 20, evenly spaced. A filing needs at least 3 passages. `passage_features()` turns each passage into a 68-dimensional vector.
4. **EditLens features.** Windows are 250 words with a 150-word stride, keeping the final window. The default cap is 20 windows, evenly spaced. Text is lowercased and whitespace-normalised before scoring. The window score is P(any AI) = 1 − P(bucket 0). The document features are the logit of the mean, the second-highest and the highest window score.
5. **Document vector** (5 values, in this order): `[grammar_second_highest, grammar_mean, editlens_mean, editlens_second, editlens_max]`.
6. **Stacker.** A logistic regression on the standardised document vector. It is fit on **out-of-fold** grammar scores from GroupKFold(5) grouped by `group` (the case), so the stacker never sees in-fold grammar fits.
7. **Cutoffs.**
   - `cutoffs[catch_X]` is the stacked-score quantile that X% of out-of-fold AI filings exceed.
   - `half_cutoffs` are the 5th percentiles of `grammar_mean` and `editlens_mean` among AI filings.
   - `Detector.flag(d, cutoff)` requires the stacked score > cutoff **and** both halves > their half cutoffs. The default cutoff is `catch_80`.
8. **Calibration references.** `human_ref` and `ai_ref` are the sorted out-of-fold scores of training human and AI filings. They are used for percentiles and for `calibrate.prevalence()`.

## Data conventions

- Input jsonl: `{"id", "text", "label": 1|0|null, "group": case id, "source": "PD"|"FED"|..., "subset"}`.
- `featurize.py` output adds `grammar` (n×68 list) and `editlens` (3 floats). Only labels 0/1 are used for training; `null` marks ambiguous filings, such as PhantomDocket same-party controls.
- Sources:
  - `PD`: PhantomDocket. AI = hallucination group; human = opposing-party and judge controls.
  - `FED`: pre-ChatGPT federal pro se filings, human only. Exact duplicates are removed by hashing the first 3,000 characters.
- Evaluate with a **whole source held out** (`train.py --holdout SRC`). In-source cross-validation on PhantomDocket overstates accuracy: 0.93 vs about 0.86–0.88 held out. Always report false flags on human filings alongside AUROC.

## Hard rules

- **No real litigants' data in the repo:** no filings, excerpts, IDs, names, case numbers, or scores for individual filings. Tests use synthetic data only. `models/detector.json` must contain numbers only.
- **No scrapers for sites whose `robots.txt` or terms forbid automated access.** Never get around CAPTCHAs, rate limits or logins. New data sources must be public datasets, or official bulk downloads or APIs.
- **Do not redistribute model weights** (Llama, EditLens). They download under the user's own Hugging Face credentials (`HF_TOKEN`).
- **Do not change defaults in a way that raises false flags on human filings** without reporting the new rate in docs/RESULTS.md.
- **Keep the README written for non-technical readers.** Put implementation detail here or in docs/.

## Commands

```bash
pip install -c requirements.txt -e ".[dev]" && pytest -q                       # unit tests (fast, CPU, no model downloads)
pytest -q e2e                                                                  # end-to-end tests (requires en_core_web_sm; synthetic filings)
pytest -q smoke                                                                # smoke tests (requires .[dev,editlens] and en_core_web_sm; no EditLens download)
pip install -c requirements.txt -e ".[editlens]" && python -m spacy download en_core_web_sm
python scripts/featurize.py IN.jsonl OUT.jsonl --windows 20  # resumable; ~0.5 s per window on Apple MPS
python scripts/train.py feats/*.jsonl --holdout PD
python scripts/train.py feats/*.jsonl --out models/detector.json
python scripts/score.py models/detector.json DIR_OR_JSONL --csv out.csv [--cutoff catch_80] [--diagnostics] [--reference pre.jsonl]
python scripts/calibrate_court.py models/detector.json feats/pre.jsonl [--post feats/post.jsonl] [--raw-texts data/pre.jsonl] [--train-texts data/train.jsonl]
python scripts/get_courtlistener.py --court cacd --before 2022-11-01 --delay 12 --out data/cacd_pre_chatgpt.jsonl  # needs COURTLISTENER_TOKEN (free account)
```

## Results not to regress (see docs/RESULTS.md; 20 EditLens windows)

- **Held-out PhantomDocket AUROC:** 0.889.
- **Held-out TX/WA AUROC:** 0.981, with 0% false flags.
- **False flags on pre-ChatGPT federal pro se filings:** 1.5% at `catch_80`, 5.1% at `catch_90`.
- **Partial-AI flag rate at 50% AI** (default cutoff): 55% in Test A, 25% in Test B.
- **Batch 5 human false flags** (Pile of Law, pre-ChatGPT; `catch_80` / `catch_90` / `catch_95`): pro se 0.3 / 7.0 / 19.5%, lawyers 1.3 / 10.9 / 24.3%, courts 0.2 / 9.5 / 28.2%.
- **Supreme Court IFP petitions, `catch_80`:** pre-ChatGPT 0/191 (0%), post 39/188 (20.7%); difference +20.7 points [+14.9, +26.6]. Matched-reference group estimate 27.8%.
- Report CIs as in docs/RESULTS.md: Clopper-Pearson for rates, bootstrap for differences and group estimates, all at 95% (`calibrate.prevalence(level=0.95)`). Deduplicate (8-word shingles > 0.5) and check overlap with training data before scoring any new set.

Ideas that were tried and **did not** generalize:
- gram2vec features instead of Biber (better in-source, worse held out, more false flags).
- A recalibrated DeBERTa probe.
- EditLens-RoBERTa.
- Calibrating against a human reference of a different register.

<!-- lab-rules:start -->
## Useful AI Lab rules

This repository is part of the Useful AI Lab (usefulailab.org). The full rules are docs/lab-rules.md in github.com/dcreey/useful-ai-lab; read them before changing this repo. The ones never to break:

- No running cost: no paid servers, no paid or metered APIs (AI included).
- No tracking, ads or third-party scripts.
- No secrets in the repo, ever.
- Pin everything: actions by commit SHA, dependencies in a lock file, tools by version.
- Nothing personal in a URL or link.
- Show unknown as unknown (rule 37); keep code, comments and text concise (rule 39).
- Commit freely; push to main only when the owner says so (main is live).
<!-- lab-rules:end -->
