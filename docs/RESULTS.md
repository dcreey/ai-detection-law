# Results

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
| PhantomDocket, held out | 0.866 | 0.889 (90% CI 0.873–0.903) |
| TX + WA, held out | 0.982 | 0.981 (90% CI 0.963–0.995) |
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
