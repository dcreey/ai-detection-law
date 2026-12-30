# Model card

**Accuracy figures first published December 14, 2026** (95% ranges for the separation scores added December 15). The exact day of each test wasn't recorded, and the tests haven't been run again since. Source: this project's own tests ([full results](RESULTS.md)).

## Use it for
- **Measuring** how common AI drafting is across groups of filings, by court, period or filer type.
- **Research** on AI in litigation.
- **Triage:** deciding what a person should review first, such as which filings to citation-check.

## Don't use it for
- **Accusing, sanctioning or discrediting an individual.** Stanford RegLab warns that detectors are unreliable for single filings, and our tests agree:
  - About 1.5% of honest pre-ChatGPT pro se filings are flagged at the default setting (5% at `catch_90`, 14% at `catch_95`). About 4% of lawyers' and judges' filings are flagged at the default setting.
  - Most of these are very formal writing by experienced self-represented filers.
- **Detecting light AI use.** One pasted AI paragraph is almost never flagged, so a low score doesn't mean no AI was used.
- **Locating which paragraph is AI-written.**
- **Short or non-English filings.** The tool needs at least 3 readable 110-word passages.

## Reading a score
- **Score:** log-odds; higher means more like known AI filings.
- **Percentile:** rank among the human filings the model was trained with.
- **Flag:** the combined score passes the cutoff, and **both** signals pass their own cutoffs. The `catch_X` cutoff is the score that X% of known AI filings exceed.
- **Group estimate:** valid only when the human reference matches the group's kind of writing. In one state trial court we looked at, most judges' orders tripped the grammar signal, and a pro se reference rated judges' orders "81% AI".

## Known weaknesses
- **New courts.** Accuracy drops on courts unlike the training data (0.93 in-source vs. 0.89 held out). Recalibrate with local human filings.
- **Noisy labels.** "AI" filings are ones a court flagged for fake citations; some are partly human, and many AI filings were never caught.
- **Era.** Human reference filings predate ChatGPT, so they also differ in time.
- **Boilerplate** dilutes the signal.
- **Untested:** paraphrasing or "humanizing" tools.
