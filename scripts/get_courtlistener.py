"""Pull public pre-ChatGPT court filings metadata/text from CourtListener's API (Free Law Project). Needs a free login token.

Respects robots.txt, rate limits (configurable delay + Retry-After backoff), and never scrapes restricted sites
or bypasses logins/CAPTCHAs. Writes ONLY to local gitignored data/ files — never commit real litigants' filings.

For large corpora (thousands of filings), prefer Free Law Project's free bulk S3 dumps instead of paging the API:
  https://storage.courtlistener.com/bulk-data/

Token (required): CourtListener's search refuses requests without one (HTTP 401, checked 2026-12-30). To get one free:
  1. Make a free account at https://www.courtlistener.com/ and sign in.
  2. Copy your token from https://www.courtlistener.com/profile/api-token/
  3. In your terminal: export COURTLISTENER_TOKEN=your_token
Free accounts may make 5 requests a minute, 50 an hour and 125 a day (https://free.law/membership/, checked 2026-12-30).

Example:
  python scripts/get_courtlistener.py --court cacd --before 2022-11-01 --max-records 100 \
      --out data/cacd_pre_chatgpt.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fad.eval_utils import deduplicate_corpus
from fad.text import MIN_READABILITY, clean, readability

BASE_URL = 'https://www.courtlistener.com/api/rest/v4/search/'
ROBOTS_URL = 'https://www.courtlistener.com/robots.txt'
TOKEN_HELP = """How to get a free token:
  1. Make a free account at https://www.courtlistener.com/ and sign in.
  2. Copy your token from https://www.courtlistener.com/profile/api-token/
  3. In this terminal, run: export COURTLISTENER_TOKEN=your_token
Then run this command again. Keep the token private, like a password."""
USER_AGENT = 'ai-detection-law-research/0.1 (+https://github.com/dcreey/ai-detection-law)'


class TokenError(RuntimeError):
    """CourtListener needs a login token, or refused the one it was given."""


def check_robots_allowed(url: str, user_agent: str = USER_AGENT, *, robots_text: str | None = None, timeout: float = 15.0) -> bool:
    """Return True if robots.txt allows `user_agent` to fetch `url`."""
    rp = urllib.robotparser.RobotFileParser()
    parsed = urllib.parse.urlsplit(url)
    robots_url = f'{parsed.scheme}://{parsed.netloc}/robots.txt'
    if robots_text is None:
        req = urllib.request.Request(robots_url, headers={'User-Agent': user_agent})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            robots_text = resp.read().decode('utf-8', 'ignore')
    rp.parse(robots_text.splitlines())
    return bool(rp.can_fetch(user_agent, url))


def build_search_url(
    *,
    court: str,
    before: str = '2022-11-01',
    after: str | None = None,
    query: str = '',
    search_type: str = 'r',
    page_size: int = 20,
    base_url: str = BASE_URL,
) -> str:
    """Build a CourtListener v4 search URL for pre-ChatGPT filings.

    `search_type`: 'r' = RECAP docket documents/entries, 'o' = opinions.
    """
    if search_type not in ('r', 'o'):
        raise ValueError("search_type must be 'r' (RECAP documents) or 'o' (opinions)")
    params = {
        'type': search_type,
        'court': court,
        'filed_before': before,
        'page_size': str(max(1, min(page_size, 100))),
    }
    if after:
        params['filed_after'] = after
    if query:
        params['q'] = query
    return f'{base_url}?{urllib.parse.urlencode(params)}'


def fetch_json(
    url: str,
    *,
    user_agent: str = USER_AGENT,
    token: str | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    sleep_fn=time.sleep,
    urlopen_fn=urllib.request.urlopen,
) -> dict:
    """Fetch a JSON response while honoring HTTP 429/503 Retry-After and capping retries."""
    headers = {'User-Agent': user_agent, 'Accept': 'application/json'}
    if token:
        headers['Authorization'] = f'Token {token}'
    last_err = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urlopen_fn(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 401 or (e.code == 403 and not token):
                why = ('CourtListener did not accept your token. It may be mistyped or replaced by a newer one.' if token
                       else 'CourtListener needs a free login token, and none was sent.')
                raise TokenError(f'{why}\n\n{TOKEN_HELP}') from None
            if e.code == 403:
                raise TokenError('CourtListener refused this request (HTTP 403), even with your token. Your account may not '
                                 'have access to this data. See https://www.courtlistener.com/help/api/rest/') from None
            if e.code in (429, 503) and attempt < max_retries:
                retry_after = e.headers.get('Retry-After') if e.headers else None
                wait = float(retry_after) if (retry_after and retry_after.isdigit()) else min(60.0, 2.0 ** (attempt + 1))
                sleep_fn(wait)
                continue
            raise
    raise last_err


def _extract_text(item: dict) -> str:
    for key in ('plain_text', 'text', 'snippet'):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val
    # RECAP search results may nest document entries under recap_documents
    docs = item.get('recap_documents') or []
    if isinstance(docs, list):
        parts = [d.get('plain_text') or d.get('snippet') or '' for d in docs if isinstance(d, dict)]
        joined = '\n'.join(p for p in parts if p.strip())
        if joined:
            return joined
    return ''


def _extract_date(item: dict) -> str:
    for key in ('dateFiled', 'date_filed', 'entry_date_filed', 'dateCreated'):
        val = item.get(key)
        if isinstance(val, str) and len(val) >= 10:
            return val[:10]
    return ''


def extract_pre_chatgpt_records(
    results: list[dict],
    *,
    court: str,
    before: str = '2022-11-01',
    min_words: int = 400,
    min_readability: float = MIN_READABILITY,
) -> list[dict]:
    """Filter CourtListener search results to readable pre-ChatGPT human filings in fad JSONL schema."""
    out = []
    for item in results:
        date_filed = _extract_date(item)
        if not date_filed or date_filed >= before:
            continue
        text = clean(_extract_text(item))
        if len(text.split()) < min_words:
            continue
        if readability(text) < min_readability:
            continue
        raw_id = item.get('document_id') or item.get('id') or item.get('cluster_id') or item.get('docket_id')
        if raw_id is None:
            continue
        group_id = item.get('docket_id') or item.get('docketNumber') or raw_id
        out.append({
            'id': f'cl:{court}:{raw_id}',
            'text': text,
            'label': 0,
            'group': f'cl:{court}:{group_id}',
            'source': f'CL_{court.upper()}',
            'date_filed': date_filed,
        })
    return out


def collect_court_filings(
    *,
    court: str,
    before: str = '2022-11-01',
    after: str | None = None,
    query: str = '',
    search_type: str = 'r',
    max_records: int = 100,
    max_pages: int = 20,
    min_words: int = 400,
    delay: float = 1.5,
    token: str | None = None,
    check_robots: bool = True,
    fetch_fn=fetch_json,
    sleep_fn=time.sleep,
) -> tuple[list[dict], dict]:
    """Paginate CourtListener's public search API, filter pre-ChatGPT readable filings, and deduplicate."""
    url = build_search_url(court=court, before=before, after=after, query=query, search_type=search_type)
    if check_robots and not check_robots_allowed(url):
        raise PermissionError(f'robots.txt disallows fetching {url}')

    collected: list[dict] = []
    pages = 0
    next_url: str | None = url
    while next_url and pages < max_pages and len(collected) < max_records:
        if pages > 0 and delay > 0:
            sleep_fn(delay)
        payload = fetch_fn(next_url, token=token)
        pages += 1
        batch = extract_pre_chatgpt_records(
            payload.get('results', []),
            court=court,
            before=before,
            min_words=min_words,
        )
        collected.extend(batch)
        next_url = payload.get('next')

    kept, dedup_summary = deduplicate_corpus(collected[:max_records], k=8, threshold=0.5, metric='overlap')
    meta = {
        'court': court,
        'before': before,
        'pages_fetched': pages,
        'dedup': dedup_summary,
    }
    return kept, meta


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        description='Pull public pre-ChatGPT filings from CourtListener API (writes to gitignored data/). Needs a free login token.',
        epilog=TOKEN_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--court', required=True, help='CourtListener court id (e.g. cacd, nysd, scotus, ca9)')
    ap.add_argument('--before', default='2022-11-01', help='Strict pre-ChatGPT filing date upper bound (YYYY-MM-DD)')
    ap.add_argument('--after', help='Optional lower bound filing date (YYYY-MM-DD)')
    ap.add_argument('--query', default='', help='Optional search query string')
    ap.add_argument('--type', dest='search_type', default='r', choices=('r', 'o'), help='r=RECAP documents, o=opinions')
    ap.add_argument('--max-records', type=int, default=100)
    ap.add_argument('--max-pages', type=int, default=20)
    ap.add_argument('--min-words', type=int, default=400)
    ap.add_argument('--delay', type=float, default=1.5, help='Seconds to wait between API pages (minimum 1.0 recommended)')
    ap.add_argument('--out', help='Output JSONL path (defaults to data/<court>_pre_chatgpt.jsonl)')
    a = ap.parse_args(argv)

    out_path = a.out or os.path.join('data', f'{a.court}_pre_chatgpt.jsonl')
    token = os.environ.get('COURTLISTENER_TOKEN', '').strip()
    if not token:
        raise SystemExit('Nothing was downloaded: CourtListener needs a free login token, and COURTLISTENER_TOKEN is not set.'
                         f'\n\n{TOKEN_HELP}')
    try:
        kept, meta = collect_court_filings(
            court=a.court,
            before=a.before,
            after=a.after,
            query=a.query,
            search_type=a.search_type,
            max_records=a.max_records,
            max_pages=a.max_pages,
            min_words=a.min_words,
            delay=max(a.delay, 0.5),
            token=token,
        )
    except TokenError as e:
        raise SystemExit(f'Nothing was saved. {e}') from None
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w') as f:
        for rec in kept:
            f.write(json.dumps(rec) + '\n')
    print(f"wrote {len(kept)} deduplicated pre-ChatGPT filings to {out_path} ({meta['pages_fetched']} pages fetched)")
    return meta


if __name__ == '__main__':
    main()
