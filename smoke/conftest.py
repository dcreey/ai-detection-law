"""A stand-in for Hugging Face, so the smoke tests run the real EditLens code without its 6 GB of gated weights.

`tiny_hub` builds a tiny random Llama, a tokenizer and a LoRA adapter with the same layout as the real ones, and serves
them from a local web server under the real names. fad/editlens.py runs unchanged: huggingface_hub downloads the files,
tokenizers splits the text, transformers loads the model and peft applies the adapter. The scores mean nothing about AI
writing; they only show that the whole chain still gives the same numbers.
"""
import hashlib
import http.server
import json
import os
import pathlib
import threading
import urllib.parse

import numpy as np
import pytest

HERE = pathlib.Path(__file__).parent
COMMIT = '0' * 40
# Llama 3's own rule for splitting text into words (it runs in tokenizers' regex engine)
LLAMA_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _randomise(module):
    """Fill every weight from numpy's generator, so the numbers are the same on every machine and torch version."""
    import torch
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for _, p in sorted(module.named_parameters()):
            p.copy_(torch.from_numpy(rng.normal(0, 0.3, tuple(p.shape)).astype('float32')))


def _build(root):
    import torch
    from peft import LoraConfig, get_peft_model
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForSequenceClassification, PreTrainedTokenizerFast
    from fad.editlens import ADAPTER, BASE

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(LLAMA_SPLIT), 'isolated'), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        [(HERE / 'filings' / f).read_text().lower() for f in ('plain.txt', 'formal.txt')],
        trainers.BpeTrainer(vocab_size=600, special_tokens=['<|end_of_text|>'], show_progress=False,
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token='<|end_of_text|>').save_pretrained(root / BASE)

    base = LlamaForSequenceClassification(LlamaConfig(
        vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=1024, num_labels=4, pad_token_id=0, bos_token_id=None, eos_token_id=0))
    _randomise(base)
    base.save_pretrained(root / BASE)

    class Head(torch.nn.Module):          # same shape as NormedLinear in fad/editlens.py
        def __init__(self):
            super().__init__()
            self.norm, self.linear = torch.nn.LayerNorm(32), torch.nn.Linear(32, 4, bias=False)

        def forward(self, x):
            return self.linear(self.norm(x))

    base.score = Head()
    adapted = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj'], modules_to_save=['score'],
                                              task_type='SEQ_CLS'))
    _randomise(adapted)
    adapted.save_pretrained(root / ADAPTER)


def _handler(root, seen):
    class Hub(http.server.BaseHTTPRequestHandler):
        def do_GET(self, body=True):
            path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).strip('/')
            seen.append(f'{self.command} {path}')
            data, headers = None, {}
            parts = path.split('/')
            if parts[0] == 'api' and len(parts) >= 4:                      # what files does this model have?
                repo = root / parts[2] / parts[3]
                files = sorted(p.name for p in repo.iterdir()) if repo.is_dir() else []
                listing = 'tree' in parts
                data = json.dumps([{'type': 'file', 'path': f, 'size': (repo / f).stat().st_size, 'oid': COMMIT} for f in files] if listing else
                                  {'id': '/'.join(parts[2:4]), 'sha': COMMIT, 'siblings': [{'rfilename': f} for f in files]}).encode()
                headers['Content-Type'] = 'application/json'
            elif len(parts) >= 5 and parts[2] == 'resolve':                # download one file
                f = root / parts[0] / parts[1] / '/'.join(parts[4:])
                if f.is_file():
                    data = f.read_bytes()
                    headers['ETag'] = f'"{hashlib.sha256(data).hexdigest()}"'
            self.send_response(200 if data is not None else 404)
            if data is None:
                data, headers['X-Error-Code'] = b'', 'EntryNotFound'
            headers |= {'X-Repo-Commit': COMMIT, 'Content-Length': str(len(data))}
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(data)

        def do_HEAD(self):
            self.do_GET(body=False)

        def log_message(self, *a):
            pass
    return Hub


@pytest.fixture(scope='session')
def tiny_hub(tmp_path_factory):
    """Environment for a command that should download EditLens from the stand-in, and the list of requests it received."""
    root = tmp_path_factory.mktemp('hub')
    _build(root)
    seen = []
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _handler(root, seen))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if not k.startswith(('HF_', 'HUGGING', 'TRANSFORMERS_'))}
    env |= {'HF_ENDPOINT': f'http://127.0.0.1:{server.server_port}', 'HF_HOME': str(tmp_path_factory.mktemp('hf_home')),
            'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_XET': '1', 'NO_PROXY': '127.0.0.1',
            'CUDA_VISIBLE_DEVICES': ''}
    yield env, seen
    server.shutdown()
