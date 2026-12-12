"""Cache a small, rate-limited source availability and registry HTML audit.

Existing downloads are never overwritten. This audit does not validate leaflets.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/intermediate/source_checks'
URLS = ['https://sideeffects.embl.de/media/download/' + name for name in
        ['README', 'drug_names.tsv', 'drug_atc.tsv', 'meddra_freq.tsv.gz',
         'meddra_all_se.tsv.gz', 'meddra_all_indications.tsv.gz']]
URLS += ['https://sideeffects.embl.de/download/', 'https://sideeffects.embl.de/about/',
         'https://lekovi.zdravstvo.gov.mk/drugsregister/overview',
         'https://lekovi.zdravstvo.gov.mk/drugsregister/detailview/50858']


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    (ROOT / 'reports').mkdir(exist_ok=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    results = []
    for url in URLS:
        key = hashlib.sha256(url.encode()).hexdigest()[:16]
        checkpoint = CACHE / (key + '.json')
        if checkpoint.exists():
            results.append(json.loads(checkpoint.read_text()))
            continue
        result = {'url': url}
        try:
            with session.get(url, timeout=20, stream=True) as response:
                result.update(status=response.status_code, final_url=response.url,
                              content_type=response.headers.get('Content-Type', ''))
                # Sample only: availability checks must not re-download datasets.
                sample = next(response.iter_content(65536), b'')
                is_html = b'<html' in sample.lower() or b'<!doctype html' in sample.lower()
                result['html_instead_of_data'] = is_html and '/media/download/' in url
                result['gzip_magic_valid'] = sample.startswith(b'\x1f\x8b') if url.endswith('.gz') else None
                if is_html:
                    (CACHE / (key + '.html')).write_bytes(sample)
                    text = sample.decode('utf-8', errors='replace')
                    result['document_links'] = re.findall(r'''(?:href|src)=["']([^"']*(?:downloadguide|download|\.pdf)[^"']*)''', text, re.I)
                result['usable'] = response.ok and not result['html_instead_of_data'] and (result['gzip_magic_valid'] is not False)
        except requests.RequestException as exc:
            result['error'] = str(exc)
        checkpoint.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        results.append(result)
        time.sleep(.5)
    (ROOT / 'reports/source_checks.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
