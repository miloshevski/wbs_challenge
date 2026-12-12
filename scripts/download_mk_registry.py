"""Download the public North Macedonia medicines register: list, detail pages and documents.

Source: https://lekovi.zdravstvo.gov.mk/drugsregister/overview (Ministry of Health, public pages).
The site publishes no robots.txt. Requests are sequential with a pause, cached on disk and resumable.

Stages (run in order; each reuses earlier caches):
  list       all overview pages at 200 rows/page  -> data/raw/mk_registry/pages/
  details    one detail page per registry ID       -> data/raw/mk_registry/details/
  documents  patient leaflet (downloadguide) and summary/report (downloadreport) PDFs
             -> data/raw/mk_registry/documents/

Outputs: data/raw/mk_registry/registry_list.csv, registry_details.csv and
reports/mk_registry_manifest.json. Online registry IDs are *not* the local MKROW IDs.
"""
import argparse
import csv
import hashlib
import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://lekovi.zdravstvo.gov.mk'
PAUSE = 1.5
ROWS = 200
DIR = ROOT / 'data/raw/mk_registry'


def session():
    s = requests.Session()
    s.headers['User-Agent'] = 'wbs-medication-kg/1.0 (academic research; sequential cached download)'
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=5, status_forcelist=[429, 500, 502, 503, 504])))
    return s


def text(fragment):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', fragment))).strip()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- list pages
def form_data(page_html, form_id):
    start = page_html.find(f'id="{form_id}"')
    match = re.search(r'value="([^"]+)" name="t:formdata"', page_html[start:])
    return match.group(1) if match else None


def parse_rows(page_html):
    rows = []
    body = page_html[page_html.find('<tbody'):page_html.find('</tbody>')]
    for row in re.findall(r'<tr.*?</tr>', body, re.S):
        found = re.search(r'detaileddrug/(\d+)', row)
        if not found:
            continue
        cells = {}
        for cls, value in re.findall(r'<td[^>]*class="([^"]*)"[^>]*>(.*?)</td>', row, re.S):
            cells[cls.split()[0]] = text(value)
        cells['registry_id'] = found.group(1)
        rows.append(cells)
    return rows


def fetch_list(s, directory):
    pages = directory / 'pages'
    pages.mkdir(parents=True, exist_ok=True)
    first = pages / 'page_001.html'

    def expected_range(number):
        return f'{(number - 1) * ROWS + 1}-'

    def valid(path, number):
        if not path.exists():
            return False
        match = re.search(r'(\d+)-(\d+) од \d+', path.read_text(encoding='utf-8'))
        return bool(match) and match.group(0).startswith(expected_range(number))

    # Discard cached pages fetched with the wrong page size (e.g. after a session reset).
    for path in pages.glob('page_*.html'):
        number = int(path.stem.split('_')[1])
        if not valid(path, number):
            print(f'discarding invalid cached {path.name}', flush=True)
            path.unlink()

    # The page size lives in the server session, so set it on every run before paging.
    overview = s.get(f'{BASE}/drugsregister/overview', timeout=180)
    overview.raise_for_status()
    time.sleep(PAUSE)
    response = s.post(f'{BASE}/drugsregister.grid.form', timeout=180,
                      data={'t:ac': 'overview', 't:formdata': form_data(overview.text, 'form'), 'rowsPerPage': str(ROWS)})
    response.raise_for_status()
    if not re.search(rf'1-{ROWS} од', response.text):
        raise RuntimeError('Rows-per-page setting was not applied; refusing to page at the default size.')
    if not first.exists():
        first.write_text(response.text, encoding='utf-8')
    time.sleep(PAUSE)
    first_html = first.read_text(encoding='utf-8')
    total = int(re.search(r'од (\d+)', first_html).group(1))
    count = -(-total // ROWS)
    for number in range(2, count + 1):
        path = pages / f'page_{number:03d}.html'
        if path.exists():
            continue
        response = s.get(f'{BASE}/drugsregister.grid.pager/{number}/grid_0?t:ac=overview', timeout=180,
                         headers={'X-Requested-With': 'XMLHttpRequest'})
        response.raise_for_status()
        content = response.text
        if content.lstrip().startswith('{'):
            payload = response.json()
            content = payload.get('content') or json.dumps(payload)
        if 'detaileddrug/' not in content:
            raise RuntimeError(f'Page {number} returned no registry rows; stopping to avoid caching an error page.')
        found = re.search(r'(\d+)-(\d+) од \d+', content)
        if not found or not found.group(0).startswith(expected_range(number)):
            raise RuntimeError(f'Page {number} has unexpected row range {found and found.group(0)}; stopping.')
        path.write_text(content, encoding='utf-8')
        print(f'list page {number}/{count}', flush=True)
        time.sleep(PAUSE)
    rows = {}
    for path in sorted(pages.glob('page_*.html')):
        for row in parse_rows(path.read_text(encoding='utf-8')):
            row['list_page'] = path.name
            rows.setdefault(row['registry_id'], row)
    columns = sorted({key for row in rows.values() for key in row})
    with (directory / 'registry_list.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows.values())
    print(f'{len(rows)} registry IDs listed (site reports {total})', flush=True)
    return list(rows)


# ----------------------------------------------------------------------------- details
DETAIL_LINKS = {'report': 'downloadreport', 'guide': 'downloadguide'}


def parse_detail(page_html, registry_id):
    record = {'registry_id': registry_id}
    for label, value in re.findall(r'<(?:dt|th|td|label|strong|b)[^>]*>\s*([^<]{2,80}?):?\s*</(?:dt|th|td|label|strong|b)>\s*'
                                   r'<(?:dd|td|span|div)[^>]*>(.*?)</(?:dd|td|span|div)>', page_html, re.S):
        record[text(label).rstrip(':')] = text(value)
    for kind, action in DETAIL_LINKS.items():
        match = re.search(rf'href="([^"]*{action}/{registry_id}[^"]*)"', page_html)
        record[f'{kind}_url'] = BASE + html.unescape(match.group(1)) if match else ''
    plain = text(page_html)
    for key, pattern in {'ean': r'EAN код:\s*(\d{8,14})', 'latin_name': r'Име на лекот \(латиница\):\s*(.+?)\s+EAN',
                         'cyrillic_name': r'Име на лекот \(кирилица\):\s*(.+?)\s+Име на лекот'}.items():
        match = re.search(pattern, plain)
        record[key] = match.group(1).strip() if match else ''
    return record


def fetch_details(s, directory, ids, limit=None):
    folder = directory / 'details'
    folder.mkdir(parents=True, exist_ok=True)
    done = 0
    for registry_id in ids:
        path = folder / f'{registry_id}.html'
        if path.exists():
            continue
        response = s.get(f'{BASE}/drugsregister/detailview/{registry_id}', timeout=180)
        response.raise_for_status()
        if 'Детален преглед' not in response.text:
            raise RuntimeError(f'Unexpected detail page for {registry_id}; stopping.')
        path.write_text(response.text, encoding='utf-8')
        done += 1
        if done % 50 == 0:
            print(f'details {done} new', flush=True)
        if limit and done >= limit:
            break
        time.sleep(PAUSE)
    records = [parse_detail(p.read_text(encoding='utf-8'), p.stem) for p in sorted(folder.glob('*.html'))]
    columns = sorted({key for record in records for key in record})
    with (directory / 'registry_details.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    print(f'{len(records)} detail pages cached', flush=True)
    return records


# ----------------------------------------------------------------------------- documents
def fetch_documents(s, directory, records, limit=None):
    folder = directory / 'documents'
    folder.mkdir(parents=True, exist_ok=True)
    log_path = directory / 'documents_log.jsonl'
    seen = set()
    if log_path.exists():
        seen = {(r['registry_id'], r['kind']) for r in map(json.loads, log_path.read_text().splitlines())}
    done = 0
    with log_path.open('a', encoding='utf-8') as log:
        for record in records:
            for kind in DETAIL_LINKS:
                url = record.get(f'{kind}_url')
                key = (record['registry_id'], kind)
                if not url or key in seen:
                    continue
                entry = {'registry_id': record['registry_id'], 'kind': kind, 'url': url,
                         'retrieved_at': datetime.now(timezone.utc).isoformat()}
                response = s.get(url, timeout=300)
                entry['status'] = response.status_code
                entry['content_type'] = response.headers.get('Content-Type', '')
                disposition = response.headers.get('Content-Disposition', '')
                entry['filename'] = (re.search(r'filename="?([^";]+)', disposition) or [None, ''])[1]
                if response.ok and response.content[:4] == b'%PDF':
                    path = folder / f"{record['registry_id']}_{kind}.pdf"
                    path.write_bytes(response.content)
                    entry.update(path=str(path.relative_to(ROOT)), bytes=len(response.content), sha256=sha256(path))
                else:
                    entry['note'] = 'no_pdf_returned'
                log.write(json.dumps(entry, ensure_ascii=False) + '\n')
                log.flush()
                seen.add(key)
                done += 1
                if done % 50 == 0:
                    print(f'documents {done} new', flush=True)
                time.sleep(PAUSE)
                if limit and done >= limit:
                    return


def manifest(directory):
    details = len(list((directory / 'details').glob('*.html'))) if (directory / 'details').exists() else 0
    log = directory / 'documents_log.jsonl'
    entries = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    summary = {'source': BASE + '/drugsregister/overview', 'retrieved_at': datetime.now(timezone.utc).isoformat(),
               'list_pages': len(list((directory / 'pages').glob('*.html'))) if (directory / 'pages').exists() else 0,
               'detail_pages': details,
               'documents_attempted': len(entries),
               'pdfs': sum(1 for e in entries if e.get('path')),
               'pdf_bytes': sum(e.get('bytes', 0) for e in entries),
               'license_note': 'Public government register; dataset licence not stated. Keep local, cite the source.'}
    (ROOT / 'reports/mk_registry_manifest.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stages', nargs='*', default=['list', 'details', 'documents'], choices=['list', 'details', 'documents'])
    parser.add_argument('--limit', type=int, help='Fetch at most N new items per stage (testing)')
    args = parser.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    client = session()
    ids = fetch_list(client, DIR) if 'list' in args.stages or 'details' in args.stages else []
    records = fetch_details(client, DIR, ids, args.limit) if 'details' in args.stages else []
    if 'documents' in args.stages:
        if not records:
            records = list(csv.DictReader((DIR / 'registry_details.csv').open(encoding='utf-8')))
        fetch_documents(client, DIR, records, args.limit)
    manifest(DIR)
