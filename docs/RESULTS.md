# Results

**Accuracy figures first published December 14, 2026** (95% ranges for the separation scores added December 15). The exact day of each test wasn't recorded, and the tests haven't been run again since. Source: this project's own tests, on the data named in each section. Stanford's numbers are Stanford's own; we have no date on which they were last checked.

EditLens reads up to 20 windows per filing. AUROC is the chance that a random AI filing outscores a random human one (1.0 = perfect, 0.5 = chance). **Held out** means the source was excluded from training. All results use the release rule: the readability filter, pro se human filings included in training, and both signals required to agree.

## Data (readable filings)

| Source | AI | Human | Distributed? |
|---|---|---|---|
| PhantomDocket (federal, 2023–26) | 786 (court found AI-invented citations) | 592 (opposing party and judges, same cases) | via script (CC0) |
| Pre-ChatGPT federal pro se (Pile of Law, KL3M) | — | 196 (80 exact duplicates removed) | via script |
| TX + WA appellate briefs | 42 (court-flagged) | 64 (pre-ChatGPT pro se) | no |

## Separation (AUROC)

| Test | EditLens | Combined |
|---|---|---|
| PhantomDocket, held out | 0.866 | 0.889 (95% CI 0.870–0.906) |
| TX + WA, held out | 0.982 | 0.981 (95% CI 0.958–0.997) |
| PhantomDocket, 5-fold by case, other sources in training | 0.866 | 0.928 |
| *Stanford-reported on PhantomDocket: EditLens 0.896, Pangram 0.946 (settings tuned on PhantomDocket)* | | |

Going from 8 to 20 EditLens windows per filing raised held-out PhantomDocket from 0.878 to 0.889, and EditLens alone from 0.84 to 0.87.

## Catches and false flags

| Cutoff | PhantomDocket held out: AI caught / human flagged | TX + WA held out: AI caught / human flagged | Federal pro se pre-ChatGPT: flagged (5-fold) |
|---|---|---|---|
| `catch_80` (default) | 69% / 4.2% | 71% / 0% | 1.5% |
| `catch_90` | 80% / 12.8% | 79% / 0% | 5.1% |
| `catch_95` | — | — | 13.8% |

The PhantomDocket human filings are mostly lawyers' and judges' writing.

How the defaults reduced false flags on federal pro se filings (8-window development run, `catch_90`):

| Change | Flags |
|---|---|
| Starting point | 14% |
| + readability filter | 13% |
| + both signals must agree | 7% |
| + pro se human filings in training | 8% |
| + both | 6% |

## Federal pro se share: how the counts differ

Source: FJC Integrated Database, civil, `cv17to26` release; cases deduplicated on district, office, docket and filing date; fiscal year from the filing date; prisoner nature-of-suit codes (463, 510, 530, 535, 540, 550, 555, 560) excluded.

| Fiscal year | A: original filings, plaintiff pro se | C: Shah & Levy exclusions, plaintiff pro se | B: Shah & Levy exclusions, any party pro se | Shah & Levy (2026) |
|---|---|---|---|---|
| 2018 | 12.2% | 11.7% | 14.8% | ~11% |
| 2019 | 11.9% | 11.2% | 14.2% | ~11% |
| 2020 | 11.0% | 10.2% | 12.6% | ~11% |
| 2021 | 11.1% | 10.4% | 12.3% | ~11% |
| 2022 | 13.1% | 12.1% | 14.0% | 11.6% |
| 2023 | 14.0% | 12.9% | 15.1% | 11.4% |
| 2024 | 16.4% | 15.0% | 17.4% | 14.5% |
| 2025 | 19.9% | 18.2% | 20.5% | 16.8% |
| 2026 | 20.2% (36,894 cases) | 18.9% (43,919) | 20.6% (48,054) | — |

- **A** counts original proceedings only (ORIGIN = 1) with PROSE = 1 or 3. This is the series the README and COSTS.md used.
- **B and C** follow Shah and Levy's exclusions: all origins except multidistrict litigation (MDLDOCK = −8 and ORIGIN not 6 or 13). B counts any party pro se (PROSE 1–3), C plaintiff pro se only.
- Shah and Levy combine the IDB with the AO's C-13 tables from an earlier data release. Late-entered cases raise recent years in later releases, which likely explains most of the remaining gap.
- Growth from FY2021 to FY2026 is about 2.4× in both A and C. COSTS.md keeps series A (36,894) as the conservative case count.

## Batch 5: new human false-flag sets and Supreme Court before/after (Dec 2026)

Scored with the released `models/detector.json`, 20 EditLens windows, both-halves rule (`Detector.flag`). Rates use Clopper-Pearson exact 95% CIs (a bootstrap gives a degenerate [0,0] at zero flags).

**Sampling.** The Pile of Law sets come from four CourtListener docket-entry shards (`train.courtlistenerdocketentries.0–2`, `validation.…0`) not used for the training set (`workspace/pol/pol_more.py`, seed 7). Filings of 400+ words, non-bankruptcy, readability ≥ 0.75, deduplicated by hash against training: all pro se filings passing the `get_federal_prose.py` filter; a random 2% of lawyer party filings; a random 5% of court orders and opinions.

**Exclusions.** 1 Pile of Law pro se filing is an exact copy of a training filing (fedpre); excluded. Near-duplicates (8-word shingle overlap > 0.5, union-find, one kept per cluster) removed 17 filings (16 pro se, 1 court). 4 filings had fewer than 3 grammar passages. No Supreme Court duplicates within or across periods.

**Human false flags (Pile of Law, federal, Oct 2019 – Jan 2020, all pre-ChatGPT):**

| Set | n | `catch_80` | `catch_90` | `catch_95` |
|---|---|---|---|---|
| Pro se | 343 | 1 = 0.3% [0.0–1.6] | 24 = 7.0% [4.5–10.2] | 67 = 19.5% [15.5–24.1] |
| Lawyer | 230 | 3 = 1.3% [0.3–3.8] | 25 = 10.9% [7.2–15.6] | 56 = 24.3% [18.9–30.4] |
| Court | 419 | 1 = 0.2% [0.0–1.3] | 40 = 9.5% [6.9–12.8] | 118 = 28.2% [23.9–32.7] |

`catch_80` holds. `catch_90` and `catch_95` false-flag more than the 5-fold fedpre estimate (5.1% / 13.8%); treat the stricter cutoffs as triage only.

**Supreme Court IFP cert petitions without counsel (`workspace/scotus`):**

| Set | n | `catch_80` | `catch_90` | `catch_95` |
|---|---|---|---|---|
| Pre (2020–21 terms) | 191 | 0 = 0.0% [0.0–1.9] | 10 = 5.2% [2.5–9.4] | 21 = 11.0% [6.9–16.3] |
| Post (2024–25 terms) | 188 | 39 = 20.7% [15.2–27.2] | 52 = 27.7% [21.4–34.6] | 66 = 35.1% [28.3–42.4] |

- Post − pre flag rate (bootstrap 95%): +20.7 [+14.9, +26.6] at `catch_80`; +22.4 [+15.5, +29.8] at `catch_90`; +24.1 [+15.7, +32.1] at `catch_95`.
- By term at `catch_80`: 2024 term 6/61 = 9.8% [3.7–20.2]; 2025 term 33/127 = 26.0% [18.6–34.5]; 2020 term 0/43; 2021 term 0/148.
- Group estimate (`fad.calibrate.prevalence`, model `human_ref`/`ai_ref`, 95% CI): post 21.8% [14.4–28.4]; pre 0.0%; difference +21.8% [+14.6, +28.6]. The pre estimate sits at the 0 boundary because pre petitions score at about the 35th percentile of the model's human reference, i.e. the reference is not matched to this register. So we also report:
- Matched reference (pre petitions as the human reference, resampling both groups, 95% CI): post 27.8% [20.4–36.5]. Null check (pre half vs pre half, 50 splits): 0.0%.
- Confound checks: both periods are scanned paper (no OCR-flag difference); readability quartiles match (0.80 / 0.83 / 0.86 in both). Some scraped "filed" dates are artifacts; the period comes from the docket term.

Script: `workspace/seam/b5_analyze.py` (private workspace; not in this repo).

## Partial AI (spliced filings, 1,300 words; each compared with its unaltered version)

- **Test A:** AI-generated legal paragraphs, 55 TX/WA hosts.
- **Test B:** paragraphs from 150 AI-flagged pro se PhantomDocket filings, 60 federal hosts. The labels are noisy, so this test understates detection.
- Detector trained without the host filings.

| AI share | Combined AUROC A / B | Grammar A / B | EditLens A / B | Flagged default A / B | Flagged `catch_90` A / B |
|---|---|---|---|---|---|
| 0% | — | — | — | 0% / 0% | 5% / 5% |
| 10% | 0.69 / 0.63 | 0.64 / 0.58 | 0.59 / 0.53 | 5% / 0% | 11% / 10% |
| 25% | 0.79 / 0.67 | 0.75 / 0.64 | 0.68 / 0.54 | 11% / 5% | 27% / 20% |
| 50% | 0.97 / 0.90 | 0.93 / 0.83 | 0.85 / 0.67 | 55% / 25% | 73% / 48% |

Mean EditLens window score, for windows with no AI text vs. mostly AI text:
- Test A: 0.12 vs 0.29.
- Test B: 0.14 vs 0.20.

The top window contained the single AI paragraph 59% / 38% of the time, against 28% / 27% by chance.

## Released model

`models/detector.json` is trained on PhantomDocket (786 AI, 592 human) plus 196 federal pro se filings, with 20 EditLens windows per filing. It contains no Texas/Washington data.

## Didn't work

- **gram2vec instead of Biber:** 0.959 in-source, but no better held out, and 21% false flags vs 4%.
- **Calibrating against a different register:** judges' orders against a pro se reference came out "81% AI".
- **Recalibrated DeBERTa (Desklib) and EditLens-RoBERTa:** weaker than EditLens-Llama, and their calibration broke on state-court documents.
