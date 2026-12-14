"""Download Stanford RegLab's PhantomDocket benchmark (CC0, Hugging Face: Arifov/PhantomDocket) and extract text.
Needs poppler (pdftotext, pdftoppm, pdfinfo) and tesseract for scanned PDFs.
Writes data/phantomdocket.jsonl with id, text, label (1 = AI-flagged filing, 0 = control), group (case), source='PD', subset.
Same-party controls (other filings by the AI-flagged party) are kept with label=None: they may also contain AI.
"""
import glob, json, os, re, subprocess, sys, tempfile
from multiprocessing import Pool
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.text import clean
D = 'data/phantomdocket'


def text_of(r):
    pdf = os.path.join(D, r['pdf_path'])
    if not os.path.exists(pdf): return None
    t = subprocess.run(['pdftotext', '-layout', pdf, '-'], capture_output=True, timeout=300).stdout.decode('utf8', 'ignore')
    try: pages = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', pdf], capture_output=True, text=True).stdout).group(1))
    except Exception: pages = 1
    if len(t.split()) < 60 * min(pages, 12):                 # scanned: OCR the first 12 pages
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(['pdftoppm', '-r', '150', '-gray', '-l', '12', pdf, f'{d}/p'], capture_output=True, timeout=600)
            t = ''.join(subprocess.run(['tesseract', p, '-', '--psm', '6'], capture_output=True, timeout=300).stdout.decode('utf8', 'ignore')
                        for p in sorted(glob.glob(f'{d}/p*')))
    return r, clean(t)


if __name__ == '__main__':
    snapshot_download('Arifov/PhantomDocket', repo_type='dataset', local_dir=D, allow_patterns=['documents/*', 'data/*', 'README.md'], max_workers=4)
    rows = pq.read_table(f'{D}/data/corpus.parquet').to_pylist()
    lab = {'hallucination': 1, 'control_other_party': 0, 'control_judge': 0, 'same_party': None}
    os.makedirs('data', exist_ok=True)
    with Pool(int(os.environ.get('WORKERS', 2))) as pool, open('data/phantomdocket.jsonl', 'w') as out:
        for k, res in enumerate(pool.imap_unordered(text_of, rows)):
            if res and len(res[1].split()) >= 300:
                r, t = res
                out.write(json.dumps({'id': 'phantom:' + r['document_id'], 'text': t, 'label': lab[r['group']], 'group': r['case_key'],
                                      'source': 'PD', 'subset': r['group']}) + '\n')
            if k % 200 == 0: print(k, len(rows), flush=True)
