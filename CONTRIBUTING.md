# Contributing

Most wanted:
- **New evaluation sources,** especially human filings written before Nov 2022, from courts not yet tested.
- **Robustness tests:** paraphrased or "humanized" AI text, and newer models.
- **Speed:** batching, quantization, CPU paths.

## Rules
- **Never commit real litigants' filings, excerpts, names, case numbers, or per-filing scores.** Add a download script instead (`scripts/get_*.py`) and use synthetic data in tests.
- **Only use public datasets or official bulk downloads and APIs.** Respect `robots.txt` and terms of use, and never get around CAPTCHAs or rate limits.
- **Report held-out results** (`train.py --holdout SRC`) **with false-flag rates,** not just AUROC.

## Tests
```bash
pip install -c requirements.txt -e ".[dev]" && pytest -q
```
The unit tests need only numpy, scipy and scikit-learn. The smoke tests (`pytest -q smoke`) run the real commands, feature extraction included, on every pull request. They run the EditLens code with a tiny stand-in model; the real EditLens weights are never run in CI.
