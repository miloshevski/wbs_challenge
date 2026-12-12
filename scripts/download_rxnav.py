"""Cache NLM RxNav identity data for registry ingredient names and DDInter drug names.

For every name it stores the exact-name RxCUI lookup (search=0, no approximate matching), the
concept properties (name, term type) and related ingredient / precise-ingredient concepts.
The related IN <-> PIN links are RxNorm's own salt/base relationships, so later mapping can
cite a source instead of stripping salt words from strings.

RxNav is a free NLM service (https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html);
requests are throttled well below the documented 20 requests/second limit.
"""
import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://rxnav.nlm.nih.gov/REST'
CACHE = ROOT / 'data/raw/rxnav/rxnav_identity.jsonl'
PAUSE = 0.12


def names_to_resolve(root=ROOT):
    db = sqlite3.connect((root / 'data/intermediate/medication_kg.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    registry = [r[0] for r in db.execute('''SELECT DISTINCT normalized_ingredient FROM product_ingredients
        WHERE parse_status != 'complex_description_requires_review' AND normalized_ingredient != '' ''')]
    ddinter = [r[0] for r in db.execute('SELECT drug_name FROM drugs')]
    db.close()
    return sorted({name.strip() for name in registry + ddinter if name and name.strip()}, key=str.casefold)


def load_cache(path=CACHE):
    cache = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            cache[record['query'].casefold()] = record
    return cache


def resolve(session, name):
    record = {'query': name, 'retrieved_at': datetime.now(timezone.utc).isoformat(), 'concepts': []}
    url = f'{BASE}/rxcui.json?name={quote(name)}&search=0'
    response = session.get(url, timeout=30)
    response.raise_for_status()
    record['lookup_url'] = url
    record['rxcuis'] = response.json().get('idGroup', {}).get('rxnormId', [])
    time.sleep(PAUSE)
    for rxcui in record['rxcuis']:
        concept = {'rxcui': rxcui}
        props = session.get(f'{BASE}/rxcui/{rxcui}/properties.json', timeout=30)
        props.raise_for_status()
        properties = props.json().get('properties') or {}
        concept.update(name=properties.get('name'), tty=properties.get('tty'))
        time.sleep(PAUSE)
        related = session.get(f'{BASE}/rxcui/{rxcui}/related.json?tty=IN+PIN+MIN', timeout=30)
        related.raise_for_status()
        concept['related'] = [{'rxcui': c['rxcui'], 'name': c['name'], 'tty': c['tty']}
                              for group in related.json().get('relatedGroup', {}).get('conceptGroup', []) or []
                              for c in group.get('conceptProperties', []) or []]
        time.sleep(PAUSE)
        record['concepts'].append(concept)
    return record


def download(root=ROOT, limit=None):
    session = requests.Session()
    session.headers['User-Agent'] = 'wbs-medication-kg/1.0 (academic research)'
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2,
                                                            status_forcelist=[429, 500, 502, 503, 504])))
    path = root / 'data/raw/rxnav/rxnav_identity.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(path)
    pending = [name for name in names_to_resolve(root) if name.casefold() not in cache][:limit]
    print(f'{len(cache)} cached, {len(pending)} to resolve', flush=True)
    with path.open('a', encoding='utf-8') as handle:
        for index, name in enumerate(pending, 1):
            handle.write(json.dumps(resolve(session, name), ensure_ascii=False) + '\n')
            handle.flush()
            if index % 100 == 0:
                print(f'{index}/{len(pending)}', flush=True)
    cache = load_cache(path)
    summary = {'names': len(cache), 'with_rxcui': sum(1 for r in cache.values() if r['rxcuis']),
               'ambiguous': sum(1 for r in cache.values() if len(r['rxcuis']) > 1),
               'by_tty': {}, 'source': 'NLM RxNav REST (rxcui, properties, related IN/PIN/MIN)',
               'terms': 'https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html'}
    for record in cache.values():
        for concept in record['concepts']:
            summary['by_tty'][concept.get('tty') or 'none'] = summary['by_tty'].get(concept.get('tty') or 'none', 0) + 1
    (root / 'reports/rxnav_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Resolve at most N new names (for testing)')
    download(limit=parser.parse_args().limit)
