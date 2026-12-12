"""Download published DDInter 2.0 bulk files with retry and local caching."""
import hashlib
import json
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://ddinter2.scbdd.com/static/media/download/'
# Only the eight links actually published on the official download page.
GROUPS = ('A', 'B', 'D', 'H', 'L', 'P', 'R', 'V')


def download():
    directory = ROOT / 'data/raw/ddinter'
    directory.mkdir(parents=True, exist_ok=True)
    (ROOT / 'reports').mkdir(exist_ok=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504])))
    manifest = []
    for group in GROUPS:
        name = f'ddinter_downloads_code_{group}.csv'
        path = directory / name
        url = BASE + name
        if not path.exists():
            partial = path.with_suffix('.partial')
            try:
                with session.get(url, stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with partial.open('wb') as handle:
                        for block in response.iter_content(1024 * 1024):
                            handle.write(block)
                sample = partial.read_bytes()[:1024].lower()
                if b'<html' in sample or b'<!doctype' in sample or not partial.stat().st_size:
                    raise ValueError(f'Expected CSV, received empty/HTML content: {url}')
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
            time.sleep(.5)
        manifest.append({'path': str(path.relative_to(ROOT)), 'url': url,
                         'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f'{name}: {path.stat().st_size:,} bytes', flush=True)
    for name, url in [('download_page.html', 'https://ddinter2.scbdd.com/download/'),
                      ('terms.html', 'https://ddinter2.scbdd.com/terms/')]:
        path = directory / name
        if not path.exists():
            response = session.get(url, timeout=30)
            response.raise_for_status()
            path.write_text(response.text, encoding='utf-8')
            time.sleep(.5)
    (ROOT / 'reports/ddinter_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    download()
