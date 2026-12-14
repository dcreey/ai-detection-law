"""Build a human reference set: federal filings by self-represented parties written BEFORE ChatGPT (pre-Nov 2022),
from two public dumps — Pile of Law (CourtListener docket entries) and KL3M PACER documents.
Keeps party filings that identify the filer as pro se and show no attorney signature block; drops court orders/opinions.
Exact-duplicate texts are removed. Writes data/federal_pre_chatgpt_pro_se.jsonl (label 0, source 'FED').
Download size is large (tens of GB for KL3M); set KL3M_SHARDS to limit.
"""
import glob, hashlib, json, lzma, os, re, sys
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.text import clean
PROSE = re.compile(r'\bpro se\b|in propria persona|\bpro per\b|self[- ]represented|\bsui juris\b', re.I)
LAWYER = re.compile(r'Attorneys? for (?:Plaintiff|Petitioner|Defendant|Respondent|Appellant)|Counsel for (?:Plaintiff|Petitioner|Appellant)|Bar (?:No|Number|ID|#)\.?\s*:?\s*\d|\bEsq\.|\bSBN\s*\d|\bState Bar\b', re.I)
COURTDOC = re.compile(r'IT IS (?:HEREBY )?ORDERED|MEMORANDUM (?:OPINION|AND ORDER|DECISION)|OPINION AND ORDER|REPORT AND RECOMMENDATION|FINDINGS AND RECOMMENDATION|ORDER (?:GRANTING|DENYING|DISMISSING|TO SHOW CAUSE)|^\s*ORDER\b|JUDGMENT IN A CIVIL CASE|MINUTE (?:ORDER|ENTRY)', re.I | re.M)
PARTY = re.compile(r'COMPLAINT|MOTION|BRIEF|PETITION|OBJECTION|RESPONSE|REPLY|OPPOSITION|MEMORANDUM (?:OF LAW|IN SUPPORT)|NOTICE OF APPEAL|AFFIDAVIT|DECLARATION', re.I)
BANKR = re.compile(r'BANKRUPTCY\s+COURT', re.I)
SELF = re.compile(r'(?:Plaintiff|Petitioner|Appellant|Defendant|Movant|Relator|Applicant)s?[\s,()\-–]*(?:acting\s+)?(?:in\s+)?(?:pro\s*se|propria\s+persona|pro\s+per)\b|\bpro\s*se\s+(?:Plaintiff|Petitioner|Appellant|Defendant|Litigant|Movant|Party)|\bin\s+propria\s+persona\b|\bsui\s+juris\b|^\s*(?:Pro\s*Se|PRO\s*SE)\s*,?\s*$', re.I | re.M)
NARR = re.compile(r'\b(?:is|are|was|were)\s+proceeding\s+pro\s+se|,\s*(?:acting|proceeding)\s+pro\s+se,\s+(?:appeals|challenges|seeks)|filed\s+a\s+pro\s+se|proceeds\s+pro\s+se|appearing\s+pro\s+se\b', re.I)
OPIN = re.compile(r'\bUNPUBLISHED\b|\[PUBLISH\]|\bPUBLISH\b\s|PER\s+CURIAM|Non-Argument\s+Calend|COUNSEL\s+OF\s+RECORD|\bBefore\s+[A-Z][A-Za-z]+,\s|\bOPINION\b|GRANTING\s+MOTION|DENYING\s+MOTION|SCREENING\s+ORDER|IT\s+IS\s+SO\s+ORDERED|\bJudge:\s', re.I)


def keep(t, date):
    if not date or date[:10] >= '2022-11-01' or len(t.split()) < 400: return False
    head, tail = t[:4000], t[-5000:]
    if BANKR.search(head) or COURTDOC.search(t[:1500]) or OPIN.search(t[:2500]) or NARR.search(t[:3500]): return False
    return bool(PARTY.search(head) and PROSE.search(head + tail) and SELF.search(t[:3500] + '\n' + t[-4500:]) and not LAWYER.search(head + tail))


if __name__ == '__main__':
    os.makedirs('data/raw', exist_ok=True); seen = set(); n = 0
    out = open('data/federal_pre_chatgpt_pro_se.jsonl', 'w')
    def emit(src, i, t):
        global n
        h = hashlib.md5(t[:3000].encode()).hexdigest()
        if h in seen: return
        seen.add(h); n += 1
        out.write(json.dumps({'id': f'fed:{src}:{i}', 'text': clean(t), 'label': 0, 'group': f'fed:{src}:{i}', 'source': 'FED'}) + '\n')
    for f in ['data/validation.courtlistenerdocketentries.1.jsonl.xz', 'data/train.courtlistenerdocketentries.3.jsonl.xz']:
        p = hf_hub_download('pile-of-law/pile-of-law', f, repo_type='dataset', local_dir='data/raw/pol')
        for line in lzma.open(p, 'rt'):
            r = json.loads(line)
            if keep(r['text'], r.get('created_timestamp', '')): emit('pol', r['url'].rstrip('/').split('/')[-1], r['text'])
        print(f, n, flush=True)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(hf_hub_download('alea-institute/kl3m-004-128k-cased', 'tokenizer.json'))
    shards = sorted(x.path for x in HfApi().list_repo_tree('alea-institute/kl3m-data-pacer-docs', repo_type='dataset', recursive=True) if x.path.endswith('.parquet'))
    for f in shards[:int(os.environ.get('KL3M_SHARDS', len(shards)))]:
        for r in pq.read_table(hf_hub_download('alea-institute/kl3m-data-pacer-docs', f, repo_type='dataset', local_dir='data/raw/kl3m')).to_pylist():
            if r['mime_type'] != 'text/plain': continue
            m = re.search(r'/(\d{4})/(\d{2})/(\d{2})/', r['identifier'])
            t = tk.decode(r['tokens'])
            if m and keep(t, '-'.join(m.groups())): emit('kl3m', r['identifier'].split('/documents/')[-1], t)
        print(f, n, flush=True)
    print('kept', n)
