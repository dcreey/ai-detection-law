# ai-detection-law

![tests](https://github.com/dcreey/ai-detection-law/actions/workflows/tests.yml/badge.svg)

**A free, open-source tool that estimates how much of a U.S. court filing reads like AI-generated text. It runs on your own computer, so filings never leave it.**

> ⚠️ **A score is evidence about writing style, not proof.** Formal human writers can score high; edited or partial AI text can score low. Don't use this to accuse or sanction anyone. Use it to study **groups** of filings, or to decide what to review more closely. See the [model card](docs/MODEL_CARD.md).

## How it works

1. **Clean.** Strip page headers and line numbers. Skip filings that are mostly unreadable (bad scans, forms, tables).
2. **Score in pieces, two ways:**
   - **AI-editing model.** [EditLens](https://huggingface.co/pangram/editlens_Llama-3.2-3B) (Pangram Labs) scores overlapping 250-word windows for signs of AI writing or editing.
   - **Grammar.** About 70 grammar measures (Biber's register features), plus stock AI emphasis words, scored on 110-word passages. AI legal text overuses "-ing" phrases, nouns made from verbs, actor-less passives, and words like *fundamental* and *underscores*.
3. **Combine.** For each signal, take the *average* piece score (catches AI throughout) and the *peak* piece scores (catches AI in one section). A small model trained on known AI and human filings weighs them into one score.
4. **Flag.** A filing is flagged only if the combined score passes the cutoff **and both signals agree**. The default cutoff (`catch_80`) is set so 80% of known AI filings pass it.

## Results

**Test data**

| Source | Contents (readable filings used) |
|---|---|
| PhantomDocket (Stanford RegLab) | 786 federal filings where a judge found AI-invented citations; 592 human filings from the same cases (opposing lawyers, judges) |
| Pre-ChatGPT pro se filings (Pile of Law, KL3M) | 196 federal filings by self-represented people, written before Nov 2022, so certainly human |
| State appellate briefs (TX, WA) | 42 flagged by courts for AI-invented citations; 64 pre-ChatGPT pro se briefs (not distributed) |

**How to read the numbers:**
- **Separation (AUROC):** how often a random AI filing outscores a random human one. 1.0 is perfect, 0.5 is chance.
- **Held out:** tested on a source the model never trained on. This is the honest number.

**Separating AI from human filings**

| Test | EditLens alone | Combined |
|---|---|---|
| PhantomDocket, held out | 0.87 | **0.89** (90% CI 0.87–0.90) |
| State briefs, held out | 0.98 | **0.98** |
| PhantomDocket, trained on other PhantomDocket cases | 0.87 | 0.93 |
| *Stanford's numbers on PhantomDocket: EditLens 0.90, Pangram (commercial) 0.95* | | |

**Catches vs. false flags**

| Setting | AI caught (state briefs, held out) | AI caught (PhantomDocket, held out) | False flags: federal pro se, pre-ChatGPT | False flags: state pro se briefs | False flags: lawyers and judges (PhantomDocket) |
|---|---|---|---|---|---|
| **Default** `catch_80` | 71% | 69% | **1.5%** | **0%** | 4% |
| `catch_90` | 79% | 80% | 5% | 0% | 13% |
| `catch_95` | — | — | 14% | — | — |

Most remaining false flags are very formal writing: lawyer-like self-represented filers, and polished filings by lawyers and judges. In development, two defaults cut the pro se false-flag rate at `catch_90` from 14% to about 5%: requiring both signals to agree, and training on pro se human filings.

## Partial AI use

Many filers paste in a paragraph or two rather than have AI write everything.

**Why it's hard.** A 130-word AI paragraph covers at most about half of a 250-word window and is averaged with the rest of the filing. The *peak* piece scores exist to catch it. We use the *second*-highest piece rather than the highest, so a single odd passage can't flag a filing on its own.

**How we tested.** We replaced 10%, 25% or 50% of each of 1,300-word human (pre-ChatGPT) filings with AI text, and compared each to its unaltered version. The model was trained without the host filings.
- **Test A:** AI-generated legal paragraphs, inserted into 55 state briefs.
- **Test B:** paragraphs taken from 150 real AI-flagged pro se filings, inserted into 60 federal filings. Those filings were flagged for fake citations, so some of their paragraphs are probably human. That makes this test **understate** detection; real performance likely falls between A and B.

| AI share | Score went up (A / B) | Separation (A / B) | Flagged, default (A / B) | Flagged, `catch_90` (A / B) |
|---|---|---|---|---|
| 0% | — | — | 0% / 0% | 5% / 5% |
| 10% (~1 paragraph) | 96% / 72% | 0.69 / 0.63 | 5% / 0% | 11% / 10% |
| 25% | 100% / 87% | 0.79 / 0.67 | 11% / 5% | 27% / 20% |
| 50% | 100% / 97% | 0.97 / 0.90 | 55% / 25% | 73% / 48% |

**Takeaways**
- **Mostly-AI filings** are usually flagged. **Half-AI filings** are flagged a quarter to a half of the time at the default setting.
- **One pasted paragraph** usually raises the score but is almost never flagged. A low score doesn't mean no AI was used.
- **The grammar signal sees partial AI better than EditLens.** At 50% AI it separated 0.93 / 0.83 against EditLens's 0.85 / 0.67, and combining both did best.
- **It can't reliably say *which* paragraph is AI.** The top-scoring window contained the AI paragraph only 59% / 38% of the time, against 28% / 27% by chance.
- **Across a group of filings, small nudges add up.** The group estimate in `score.py` is the better tool for measuring partial AI use.

## Quick start

You'll need:
- Python 3.10+.
- A free [Hugging Face](https://huggingface.co) account that has accepted Meta's [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) license.
- `poppler` and `tesseract` for PDFs (on a Mac: `brew install poppler tesseract`).

```bash
git clone https://github.com/dcreey/ai-detection-law && cd ai-detection-law
pip install -e ".[editlens]"
python -m spacy download en_core_web_sm
export HF_TOKEN=your_token

python scripts/score.py models/detector.json path/to/filings/ --csv results.csv
```

```
motion_to_dismiss.pdf: score -1.84 | higher than 41% of human reference filings | not flagged
amended_complaint.pdf: score +2.10 | higher than 99% of human reference filings | FLAGGED at catch_80
exhibit_scan.pdf: not scored - text is mostly unreadable (OCR noise, tables or form fields)
```

- **Score:** higher means more like known AI filings.
- **Percentile:** where the filing ranks among human-written reference filings.
- **Flagged:** passed the cutoff and both signals agreed. Use `--cutoff catch_90` to catch more, at the cost of more false flags.
- **Group estimate** (shown for 10+ filings): the estimated share of the group that resembles AI filings, with a range. It is only valid if the group resembles the reference filings. Scoring judges' orders against a pro se reference gave a meaningless "81% AI".

The first run downloads about 6 GB. After that, scoring takes about 10 s per filing on an Apple M-series Mac, and is much slower without a GPU.

## Retrain it

All training data is public:

```bash
python scripts/get_phantomdocket.py && python scripts/get_federal_prose.py
python scripts/featurize.py data/phantomdocket.jsonl feats/pd.jsonl
python scripts/featurize.py data/federal_pre_chatgpt_pro_se.jsonl feats/fed.jsonl
python scripts/train.py feats/*.jsonl --holdout PD      # honest test
python scripts/train.py feats/*.jsonl --out models/detector.json
```

Adding human filings from the court you care about is the best way to improve accuracy there. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licenses and credits

- **Code:** MIT.
- **EditLens and Llama-3.2-3B:** under Pangram's and Meta's licenses. Neither is redistributed; both download with your own Hugging Face account.
- **Data:** PhantomDocket (CC0), Pile of Law and KL3M. No court filings are stored in this repo.

Built on:
- [Stanford RegLab](https://reglab.stanford.edu/): PhantomDocket and *Detection Objection*.
- [Pangram Labs](https://www.pangram.com/): EditLens.
- [pybiber](https://github.com/browndw/pybiber).
- Damien Charlotin's [AI Hallucination Cases](https://www.damiencharlotin.com/hallucinations/) database.

Please cite them alongside this repo ([CITATION.cff](CITATION.cff)). Full results, including failed approaches, are in [docs/RESULTS.md](docs/RESULTS.md).
