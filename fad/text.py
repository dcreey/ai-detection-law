"""Text cleaning and windowing shared by all detectors."""
import re

ECF_HEADER = re.compile(r'Case \d:\d\d-[a-z]{2}-\d+[^\n]{0,80}?Page \d+ of \d+(?:\s*PageID\s*#?:?\s*\d+)?')  # bounded: safe on single-line text
LINE_NUMBER = re.compile(r'(?m)^\s*\d{1,4}\.?\s*$')
_WORD = re.compile(r"^[A-Za-z][a-z]{1,}[.,;:)?!'\"\u2019\u201d]*$|^[A-Z]{2,}[.,;:]*$|^[a-z]$|^(I|A)$")
MIN_READABILITY = 0.75  # below this, text is mostly OCR noise/tables/forms


def clean(text: str) -> str:
    text = re.sub(r'=====[^\n]{0,80}?=====', ' ', text)
    text = LINE_NUMBER.sub(' ', ECF_HEADER.sub(' ', text))
    return re.sub(r'\s+', ' ', text).strip()


def _subsample(items, cap: int):
    return [items[int(i * len(items) / cap)] for i in range(cap)] if len(items) > cap else items


def editlens_windows(text: str, size: int = 250, stride: int = 150, cap: int = 20):
    w = text.split()
    if len(w) <= size:
        return [' '.join(w)]
    starts = list(range(0, len(w) - size + 1, stride))
    if starts[-1] + size < len(w):
        starts.append(len(w) - size)
    return _subsample([' '.join(w[s:s + size]) for s in starts], cap)


def grammar_passages(text: str, size: int = 110, cap: int = 20):
    w = text.split()
    ps = [' '.join(w[i:i + size]) for i in range(0, max(len(w) - 60, 0), size)]
    return _subsample([p for p in ps if len(re.findall(r'\d', p)) < 0.08 * len(p)], cap)


def readability(text: str) -> float:
    w = text.split()[:3000]
    return sum(bool(_WORD.match(x)) for x in w) / max(1, len(w))
