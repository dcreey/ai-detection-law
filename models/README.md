# Model weights

`detector.json` is plain JSON: the grammar and combined-model weights, the cutoffs, and the sorted training scores used for calibration. It contains no text or filing IDs. It is trained only on public data: PhantomDocket, plus pre-ChatGPT federal pro se filings.

EditLens and Llama-3.2-3B are not included; they download with your Hugging Face account.
