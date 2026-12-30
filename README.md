# ai-detection-law

![tests](https://github.com/dcreey/ai-detection-law/actions/workflows/tests.yml/badge.svg)

**A free, open-source tool that estimates how much of a U.S. court filing reads like AI-generated text. It runs on your own computer, so filings never leave it.**

Part of [Useful AI Lab](https://usefulailab.org/projects/ai-court-filings).

> ⚠️ **A score is evidence about writing style, not proof.** Formal human writers can score high; edited or partial AI text can score low. Don't use this to accuse or sanction anyone. Use it to study **groups** of filings, or to decide what to review more closely. See the [model card](docs/MODEL_CARD.md).

## Background: why we built this

**AI has made it easy to file a lawsuit, whether or not the claim has merit.** Writing a complaint used to take a lawyer or many hours of work. A chatbot now drafts one in minutes, free, in confident legal language. Since ChatGPT launched in November 2022, the share of federal civil cases filed by people without a lawyer has risen:
- **About 10–12%** of non-prisoner federal civil cases in 2018–2021.
- **About 17–20%** in fiscal 2025, and about 19–20% in 2026: roughly 37,000–44,000 cases, about 2.4 times the 2021 count ([Federal Judicial Center data](https://www.fjc.gov/research/idb)). The exact share depends on which cases are counted; Shah and Levy, using an earlier release of the data, report 16.8% for 2025. Every version shows the same sharp rise ([details](docs/RESULTS.md#federal-pro-se-share-how-the-counts-differ)).

Two independent studies find the same rise ([Cohen-Sasson](https://arxiv.org/abs/2605.29493); [Shah and Levy](https://avshah1.github.io/assets/pdf/papers/pro-se/Pro_Se_Automation.pdf)). The numbers alone don't prove AI caused it, but the timing fits, and studies of the filings themselves find a growing share written with AI:
- **Federal complaints:** a commercial detector flagged 1 in 800 complaints from 2019–2022 and 18% in early 2026 (Shah and Levy). Most of their sample was written by lawyers, so the authors treat this as a lower bound for people without lawyers.
- **Santa Clara County:** Stanford estimated that 72% of 2026 civil complaints (other than debt collection) by self-represented filers used AI, against 34% of lawyers' complaints ([Stanford RegLab](https://news.stanford.edu/stories/2026/11/ai-use-court-filings)).

Reporting on the research also finds that the extra filings haven't brought more wins in court ([Law360](https://www.law360.com/pulse/articles/2512858)).

**Every filing still has to be answered.** A court can't set a complaint aside because it reads like a chatbot wrote it. Clerks docket it, a judge reads and rules on it, and the people and companies being sued usually pay lawyers to respond, often with a motion to dismiss, even when the claim is weak. Each new filing adds to that work for the courts and for defendants, whatever the outcome.

**The courts' safeguards catch fake citations, but they don't cover the cost.** Since the lawyers in *Mata v. Avianca* were sanctioned in 2023 for citing cases ChatGPT made up, courts have built up defenses:
- sanctions under Rule 11, which also applies to people without lawyers,
- standing orders that require parties to disclose AI use,
- a growing body of decisions that punish invented citations.

A [public database](https://www.damiencharlotin.com/hallucinations/) lists more than 950 U.S. court decisions, as of December 2026, that found AI-invented content in a self-represented party's filing. It counts decisions, not every filing that used AI. That's up from a handful a quarter in 2024 to 150–195 a quarter in 2026.

These safeguards have limits:
- **They work after the fact,** and only when someone checks the citations.
- **They rarely repay the other side:** about half of those cases ended with a warning, and fewer than 1 in 10 with a fine or an award of costs.
- **They miss weak claims with real citations,** which pass through untouched.

Either way, the time and money spent responding are already gone.

**What it may cost.** No one measures this directly, so we built a rough estimate from published lawyers' rates, court budgets and case counts ([details and sources](docs/COSTS.md)). For lawsuits that self-represented people drafted with AI:

| Per year | Low | Middle | High |
|---|---|---|---|
| Federal courts and defendants | $0.2B | **$1.0B** | $5.3B |
| State courts and defendants, nationwide | $0.8B | **$7.4B** | $52B |
| A county of 100,000 people | $0.25M | **$2.2M** | $15M |

- **For one defendant,** a typical weak case that ends at a motion to dismiss costs about **$38,000** in lawyers' fees in the middle scenario. A few cases run far longer and cost far more.
- **Most of the cost is lawyers' fees** paid by the people and companies being sued. Judges' and court staff's time adds about 5–10%.
- **The cost comes mainly from more cases,** not heavier ones. The typical AI-assisted case has about as many filings and pages as other self-represented cases, but in a small Texas sample the heaviest ones were about twice as heavy.

These are estimates with wide ranges, not measurements. The high column is an upper bound.

**No one is counting.** No court records whether a filing was written with AI, so the cases above are only the ones where someone got caught. Without a count, courts, lawmakers and the public can't tell how big the change is, where it's concentrated, or whether new rules are working.

**This tool is built to count.** It estimates how many filings in a group read like AI-assisted writing. For example, it can take all of a court's self-represented filings in one year and compare them with the same court's filings from before ChatGPT. It measures trends across many filings; it doesn't judge any one person. AI also helps some people with valid claims explain them clearly, and a writing-style score can't tell a baseless AI-written claim from a strong one. That's why the warning above matters.

## How it works

1. **Clean.** Strip page headers and line numbers. Skip filings that are mostly unreadable (bad scans, forms, tables).
2. **Score in pieces, two ways:**
   - **AI-editing model.** [EditLens](https://huggingface.co/pangram/editlens_Llama-3.2-3B) (Pangram Labs) scores overlapping 250-word windows for signs of AI writing or editing.
   - **Grammar.** About 70 grammar measures (Biber's register features), plus stock AI emphasis words, scored on 110-word passages. AI legal text overuses "-ing" phrases, nouns made from verbs, actor-less passives, and words like *fundamental* and *underscores*.
3. **Combine.** For each signal, take the *average* piece score (catches AI throughout) and the *peak* piece scores (catches AI in one section). A small model trained on known AI and human filings weighs them into one score.
4. **Flag.** A filing is flagged only if the combined score passes the cutoff **and both signals agree**. The default cutoff (`catch_80`) is set so 80% of the AI filings the model was trained on pass it. On sources it never saw, and with both signals required to agree, it catches about 70% (see below).

## Results

**Accuracy figures first published December 14, 2026** (95% ranges for the separation scores added December 15). The exact day of each test wasn't recorded, and the tests haven't been run again since. Source: this project's own tests on the filings listed below ([full results](docs/RESULTS.md)). Stanford's numbers are Stanford's own; we have no date on which they were last checked.

**Test data**

| Source | Contents (readable filings used) |
|---|---|
| PhantomDocket (Stanford RegLab) | 786 federal filings where a judge found AI-invented citations; 592 human filings from the same cases (opposing lawyers, judges) |
| Pre-ChatGPT pro se filings (Pile of Law, KL3M) | 196 federal filings by self-represented people, written before Nov 2022, so certainly human |
| State appellate briefs (TX, WA) | 42 flagged by courts for AI-invented citations; 64 pre-ChatGPT pro se briefs (not distributed) |

**How to read the numbers:**
- **Separation (AUROC):** how often a random AI filing outscores a random human one. 1.0 is perfect, 0.5 is chance.
- **Held out:** tested on a source the model never trained on. This is the honest number.
- **Ranges:** all ranges and CIs are 95%.

**Separating AI from human filings**

| Test | EditLens alone | Combined |
|---|---|---|
| PhantomDocket, held out | 0.87 | **0.89** (95% CI 0.87–0.91) |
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

**False flags on a fresh set of human writing**

We also scored 992 federal filings from late 2019 and early 2020, before ChatGPT existed, from the [Pile of Law](https://huggingface.co/datasets/pile-of-law/pile-of-law) collection of federal docket entries, taken from parts of the collection not used in training. We kept every readable self-represented filing and a random sample of lawyers' filings and court documents, skipping bankruptcy cases, short filings and copies of training filings. Every one is human-written, so every flag is a false flag.

| Who wrote it | Filings | `catch_80` (default) | `catch_90` | `catch_95` |
|---|---|---|---|---|
| Self-represented people | 343 | **0.3%** | 7.0% | 19.5% |
| Lawyers | 230 | **1.3%** | 10.9% | 24.3% |
| Judges and court staff | 419 | **0.2%** | 9.5% | 28.2% |

At the default setting, false flags stay near zero for every kind of writer. The stricter settings flag noticeably more human writing here than in the table above, so use them only to sort filings for a person to review.

**Supreme Court petitions from people without lawyers, before and after ChatGPT**

Petitions to the U.S. Supreme Court from people who can't afford the filing fee and have no lawyer. All were filed on paper and scanned the same way in both periods.

| Petitions | Filed | Flagged (default) | Group estimate of AI use |
|---|---|---|---|
| Before ChatGPT | 2020–21 terms | **0 of 191 (0%)** | about 0% |
| After ChatGPT | 2024–25 terms | **39 of 188 (21%)** | about 22% (95% range 14–28%) |

- The rise is about **21 percentage points** (95% range 15–27). At the stricter settings it is 22–24 points.
- It grew within the later period: **10%** of petitions in the 2024 term were flagged, and **26%** in the 2025 term.
- Using the pre-ChatGPT petitions themselves as the human baseline gives a similar estimate, about 28%. Two random halves of the pre-ChatGPT petitions compared this way show no difference, as they should.
- **False flags:** at the default setting, none of the 191 pre-ChatGPT petitions was flagged; at `catch_90` 5% were, and at `catch_95` 11%.

These are estimates for the group, not findings about any one petition.

## Partial AI use

**Partial-AI figures first published December 14, 2026,** and not run again since. Source: this project's own tests, described below.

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
- Python 3.11+.
- A free [Hugging Face](https://huggingface.co) account that has accepted two licenses: Meta's [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) and Pangram's [EditLens](https://huggingface.co/pangram/editlens_Llama-3.2-3B) (approved instantly).
- `poppler` and `tesseract` for PDFs (on a Mac: `brew install poppler tesseract`).

```bash
git clone https://github.com/dcreey/ai-detection-law && cd ai-detection-law
pip install -c requirements.txt -e ".[editlens]"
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
- **EditLens:** CC BY-NC-SA 4.0, **non-commercial use only**. Because the default setup uses it, commercial users (such as law firms or vendors) need Pangram's permission. The MIT license covers only this repo's code.
- **Llama-3.2-3B:** Meta's Llama 3.2 Community License.
- Neither model is redistributed; both download with your own Hugging Face account.
- **Data:** PhantomDocket (CC0), Pile of Law and KL3M. No court filings are stored in this repo.

Built on:
- [Stanford RegLab](https://reglab.stanford.edu/): PhantomDocket and *Detection Objection*.
- [Pangram Labs](https://www.pangram.com/): EditLens.
- [pybiber](https://github.com/browndw/pybiber).
- Damien Charlotin's [AI Hallucination Cases](https://www.damiencharlotin.com/hallucinations/) database.

Please cite them alongside this repo ([CITATION.cff](CITATION.cff)). Full results, including failed approaches, are in [docs/RESULTS.md](docs/RESULTS.md).
