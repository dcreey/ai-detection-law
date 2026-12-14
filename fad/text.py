"""Text cleaning and windowing shared by all detectors."""
import re

ECF_HEADER = re.compile(r'Case \d:\d\d-[a-z]{2}-\d+[^\n]{0,80}?Page \d+ of \d+(?:\s*PageID\s*#?:?\s*\d+)?')   # bounded: safe on text that is already one line
LINE_NUMBER = re.compile(r'(?m)^\s*\d{1,4}\.?\s*$')


def clean(text: str) -> str:
    """Remove ECF page headers, bare line numbers and runs of whitespace."""
    text = re.sub(r'=====[^\n]{0,80}?=====', ' ', text)
    text = ECF_HEADER.sub(' ', text)
    text = LINE_NUMBER.sub(' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def editlens_windows(text: str, size: int = 250, stride: int = 150, cap: int = 20):
    """250-word windows with a 150-word stride (Stanford RegLab settings), keeping the final window.
    If there are more than `cap`, take `cap` evenly spaced windows."""
    w = text.split()
    if len(w) <= size:
        ws = [' '.join(w)]
    else:
        starts = list(range(0, len(w) - size + 1, stride))
        if starts[-1] + size < len(w):
            starts.append(len(w) - size)
        ws = [' '.join(w[s:s + size]) for s in starts]
    if len(ws) > cap:
        ws = [ws[int(i * len(ws) / cap)] for i in range(cap)]
    return ws


def grammar_passages(text: str, size: int = 110, cap: int = 20):
    """110-word passages for the grammar model; drops passages that are mostly numbers (tables, citations lists)."""
    w = text.split()
    ps = [' '.join(w[i:i + size]) for i in range(0, max(len(w) - 60, 0), size)]
    ps = [p for p in ps if len(re.findall(r'\d', p)) < 0.08 * len(p)]
    if len(ps) > cap:
        ps = [ps[int(k * len(ps) / cap)] for k in range(cap)]
    return ps


_WORD = re.compile(r"^[A-Za-z][a-z]{1,}[.,;:)?!'\"\u2019\u201d]*$|^[A-Z]{2,}[.,;:]*$|^[a-z]$|^(I|A)$")
MIN_READABILITY = 0.75      # below this, the text is mostly OCR noise, tables or form fields: refuse to score


def readability(text: str) -> float:
    """Share of the first 3,000 tokens that look like ordinary words. Scanned/OCR-garbled filings score low."""
    w = text.split()[:3000]
    return sum(bool(_WORD.match(x)) for x in w) / max(1, len(w))
