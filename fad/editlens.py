"""Pangram's open EditLens model (Llama-3.2-3B LoRA, 4 edit-level buckets), scored over 250-word windows.

Needs a Hugging Face token with access to `pangram/editlens_Llama-3.2-3B` and the gated `meta-llama/Llama-3.2-3B`
(set HF_TOKEN). Runs on Apple-silicon GPU (MPS), CUDA, or CPU (slow).
"""
import os, re
import numpy as np

ADAPTER, BASE = 'pangram/editlens_Llama-3.2-3B', 'meta-llama/Llama-3.2-3B'


class EditLens:
    def __init__(self, device=None, batch=4):
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from peft import PeftModel
        self.torch = torch
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        dtype = torch.float32 if self.dev == 'cpu' else torch.float16

        class NormedLinear(torch.nn.Module):          # the head used in EditLens training
            def __init__(self, hidden, n):
                super().__init__()
                self.norm = torch.nn.LayerNorm(hidden, dtype=dtype)
                self.linear = torch.nn.Linear(hidden, n, bias=False, dtype=dtype)

            def forward(self, x):
                return self.linear(self.norm(x))

        st = hf_hub_download(ADAPTER, 'adapter_model.safetensors')
        with safe_open(st, framework='pt') as f:
            self.nb = next(f.get_tensor(k).shape[0] for k in f.keys() if 'score' in k and 'linear.weight' in k)
        self.tok = AutoTokenizer.from_pretrained(BASE)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
            self.tok.padding_side = 'left'
        base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=self.nb, dtype=dtype)
        base.config.pad_token_id = self.tok.pad_token_id
        base.score = NormedLinear(base.config.hidden_size, self.nb)
        self.model = PeftModel.from_pretrained(base, ADAPTER).to(self.dev).eval()
        self.batch = batch

    def score_windows(self, windows):
        """P(any AI editing) = 1 - P(bucket 0) for each window (lowercased, whitespace-normalised as in EditLens)."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(windows), self.batch):
                x = [re.sub(r'\s+', ' ', w.lower()).strip() for w in windows[i:i + self.batch]]
                enc = self.tok(x, truncation=True, max_length=1024, padding=True, return_tensors='pt').to(self.dev)
                pr = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
                out += (1 - pr[:, 0]).tolist()
        return out


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def summarise(p_windows):
    """Document features: logit of mean, second-highest and highest window score."""
    p = np.asarray(p_windows, float)
    s = np.sort(p)[::-1]
    return [float(logit(p.mean())), float(logit(s[min(1, len(s) - 1)])), float(logit(s[0]))]
