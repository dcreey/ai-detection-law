# Multi-Court Calibration & Partial-AI Diagnostics

Technical workflow for auditing `models/detector.json` on a new court's filings and studying partial-AI sensitivity without changing default flagging thresholds.

> **Hard rule:** Never commit real litigants' filings, excerpts, names, case numbers, or per-filing scores to this repository. Keep raw downloads and feature files under `data/` and `feats/` (both gitignored) and commit only aggregate counts, rates, and confidence intervals.

## 1. Pulling public pre-ChatGPT court filings

Use public datasets, official bulk downloads, or CourtListener's API (Free Law Project).

**CourtListener needs a free login token.** Its search refuses requests without one (HTTP 401, checked December 30, 2026). To get one:
1. Make a free account at [courtlistener.com](https://www.courtlistener.com/) and sign in.
2. Copy your token from [your API token page](https://www.courtlistener.com/profile/api-token/). Keep it private, like a password.
3. Set it in your terminal, as below. Without it, the script stops with these steps and saves nothing.

Free accounts may make 5 requests a minute, 50 an hour and 125 a day ([source](https://free.law/membership/), checked December 30, 2026), so the example waits 12 seconds between pages.

```bash
# Small-to-medium pre-ChatGPT sample via CourtListener v4 API (respects robots.txt & rate limits)
export COURTLISTENER_TOKEN=your_token   # required
python scripts/get_courtlistener.py --court cacd --before 2022-11-01 --max-records 200 --delay 12 \
    --out data/cacd_pre_chatgpt.jsonl
```

For large corpora (thousands of filings), prefer Free Law Project's free bulk S3 dumps (`https://storage.courtlistener.com/bulk-data/`) rather than paging the search API.

`get_courtlistener.py` automatically:
- verifies `robots.txt` before making requests and paces pages with `--delay` (honoring HTTP 429 `Retry-After`),
- enforces the pre-ChatGPT filing-date upper bound (`--before 2022-11-01`),
- cleans text (`fad.text.clean`) and drops unreadable (`readability < 0.75`) or short (`< 400` words) filings,
- removes exact duplicates and 8-word shingle near-duplicates (`overlap > 0.5`, union-find).

## 2. Featurizing and calibrating a court

1. Featurize the local pre-ChatGPT (and optional post-ChatGPT) filings:

```bash
python scripts/featurize.py data/cacd_pre_chatgpt.jsonl feats/cacd_pre.jsonl --windows 20
python scripts/featurize.py data/cacd_post.jsonl feats/cacd_post.jsonl --windows 20
```

2. Run `scripts/calibrate_court.py` to deduplicate, exclude any overlap with training data, and compute exact 95% Clopper-Pearson false-flag CIs plus matched-reference prevalence:

```bash
python scripts/calibrate_court.py models/detector.json feats/cacd_pre.jsonl \
    --post feats/cacd_post.jsonl \
    --raw-texts data/cacd_pre_chatgpt.jsonl \
    --post-raw-texts data/cacd_post.jsonl \
    --train-texts data/federal_pre_chatgpt_pro_se.jsonl \
    --court "C.D. Cal. (pro se)" \
    --json-out /tmp/cacd_summary.json
```

3. You can also pass a local pre-ChatGPT featurized file directly to `scripts/score.py` so the group prevalence estimate uses a matched human reference (resampling both groups):

```bash
python scripts/score.py models/detector.json feats/cacd_post.jsonl \
    --reference feats/cacd_pre.jsonl --csv /tmp/cacd_scores.csv
```

When a court's pre-ChatGPT filings sit far from the 50th percentile of the model's `human_ref` (e.g., Supreme Court IFP petitions sat around the 35th percentile in `docs/RESULTS.md`), `calibrate_court.py` prints a register-shift warning and reports both the model-reference and matched-reference prevalence estimates alongside a pre-vs-pre split null check.

## 3. Partial-AI diagnostics (non-default)

By default, `Detector.flag()` requires the stacked score to pass `cutoffs[cutoff]` **and** both document means (`grammar_mean`, `editlens_mean`) to pass `half_cutoffs`. That both-halves mean gate keeps pre-ChatGPT human false flags at 0–1.5%, at the cost of diluting localized AI sections (55% / 25% flagged at 50% AI in `docs/RESULTS.md`).

To inspect localized-spike evidence **without** altering default flagging:
- Pass `--diagnostics` to `scripts/score.py` (adds `grammar_mean`, `grammar_second`, `grammar_spike`, `editlens_mean`, `editlens_second`, `editlens_spike`, `localized_peak_only` columns to the CSV while keeping `flagged_<cutoff>` identical).
- Call `Detector.diagnose(doc, cutoff='catch_80')` in Python.
- Run controlled synthetic mixture sweeps via `fad.eval_utils.evaluate_partial_ai(detector, host_docs, donor_docs, shares=(0.0, 0.1, 0.25, 0.5))`, which always reports the `0.0` human baseline alongside positive AI shares so localized-peak sensitivity can be evaluated directly against human false flags.
