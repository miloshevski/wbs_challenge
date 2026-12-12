"""Download additional public sources for interaction mechanisms and pair-level signals.

Each source is cached under data/raw/<name>/ with its URL, licence note, size and SHA-256 in
reports/open_sources_manifest.json. Downloads resume from the cache; nothing is overwritten.

Sources
  fda_ddi_tables   FDA tables of CYP/transporter substrates, inhibitors and inducers (US Government work)
  zenodo_enzyme    Enzyme-resolved DDI mechanism dataset v2.4.0 (CC BY-NC-SA 4.0)
  twosides         TWOSIDES pair-level FAERS signals (Tatonetti lab; no licence stated: local research use only)
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = 'wbs-medication-kg/1.0 (academic research; local data download)'

SOURCES = {
    'fda_ddi_tables': {
        'license': 'US Government work (public domain); see https://www.fda.gov/about-fda/about-website/website-policies',
        'files': {
            'table_substrates_inhibitors_inducers.html':
                'https://www.fda.gov/drugs/drug-interactions-labeling/drug-development-and-drug-interactions-table-substrates-inhibitors-and-inducers',
            'examples_cyp_transporter_interactions.html':
                'https://www.fda.gov/drugs/drug-interactions-labeling/healthcare-professionals-fdas-examples-drugs-interact-cyp-enzymes-and-transporter-systems',
        },
    },
    'zenodo_enzyme': {
        'license': 'CC BY-NC-SA 4.0 (data), MIT (code); https://zenodo.org/records/24542538',
        'files': {
            'Zenodo_dataset_v2.4.0.zip': 'https://zenodo.org/api/records/24542538/files/Zenodo_dataset_v2.4.0.zip/content',
            'record.json': 'https://zenodo.org/api/records/24542538',
        },
    },
    'twosides': {
        'license': 'No licence stated on https://tatonettilab.org/offsides/ — local academic research only; do not redistribute',
        'files': {
            'TWOSIDES.csv.gz': 'https://tatonettilab-resources.s3.amazonaws.com/nsides/TWOSIDES.csv.gz',
            'offsides_page.html': 'https://tatonettilab.org/offsides/',
        },
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(session, url, path):
    if path.exists():
        return False
    partial = path.with_name(path.name + '.partial')
    try:
        with session.get(url, stream=True, timeout=(20, 600)) as response:
            response.raise_for_status()
            with partial.open('wb') as handle:
                for block in response.iter_content(1 << 20):
                    handle.write(block)
        if not partial.stat().st_size:
            raise ValueError(f'Empty response from {url}')
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return True


def download(names, root=ROOT):
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2,
                                                            status_forcelist=[429, 500, 502, 503, 504])))
    manifest_path = root / 'reports/open_sources_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        source = SOURCES[name]
        directory = root / 'data/raw' / name
        directory.mkdir(parents=True, exist_ok=True)
        entries = []
        for filename, url in source['files'].items():
            path = directory / filename
            fetched = fetch(session, url, path)
            entries.append({'path': str(path.relative_to(root)), 'url': url, 'bytes': path.stat().st_size,
                            'sha256': sha256(path)})
            print(f"{name}/{filename}: {path.stat().st_size:,} bytes{' (downloaded)' if fetched else ' (cached)'}", flush=True)
            if fetched:
                time.sleep(1)
        manifest[name] = {'license': source['license'], 'files': entries,
                          'checked_at': datetime.now(timezone.utc).isoformat()}
        manifest_path.parent.mkdir(exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sources', nargs='*', choices=sorted(SOURCES), default=sorted(SOURCES))
    download(parser.parse_args().sources)
