"""Download the OnSIDES data release (CC BY 4.0) with caching and a checksum manifest.

OnSIDES: adverse drug events extracted from US/EU/UK/JP product labels
(Tatonetti lab; Med 2025, doi:10.1016/j.medj.2025.100642). Data files are CC BY 4.0;
the release notes state the data must not be used for clinical decision-making.
"""
import hashlib
import json
import zipfile
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v3.1.1'
URL = f'https://github.com/tatonetti-lab/onsides/releases/download/{VERSION}/onsides-{VERSION}.zip'
LICENSE_URLS = {
    'LICENSE-DATA': 'https://raw.githubusercontent.com/tatonetti-lab/onsides/main/LICENSE-DATA',
    'README.md': 'https://raw.githubusercontent.com/tatonetti-lab/onsides/main/README.md',
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(root=ROOT):
    directory = root / 'data/raw/onsides'
    directory.mkdir(parents=True, exist_ok=True)
    (root / 'reports').mkdir(exist_ok=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                                                            status_forcelist=[429, 500, 502, 503, 504])))
    archive = directory / f'onsides-{VERSION}.zip'
    if not archive.exists():
        partial = archive.with_suffix('.partial')
        try:
            with session.get(URL, stream=True, timeout=(20, 300)) as response:
                response.raise_for_status()
                with partial.open('wb') as handle:
                    for block in response.iter_content(1 << 20):
                        handle.write(block)
            if not zipfile.is_zipfile(partial):
                raise ValueError(f'Expected a ZIP archive from {URL}')
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)
    for name, url in LICENSE_URLS.items():
        path = directory / name
        if not path.exists():
            response = session.get(url, timeout=30)
            response.raise_for_status()
            path.write_text(response.text, encoding='utf-8')
    with zipfile.ZipFile(archive) as bundle:
        members = [{'name': info.filename, 'bytes': info.file_size, 'crc32': f'{info.CRC:08x}'}
                   for info in bundle.infolist() if not info.is_dir()]
    manifest = {'source': 'OnSIDES', 'version': VERSION, 'url': URL, 'license': 'CC BY 4.0 (data); MIT (code)',
                'archive': str(archive.relative_to(root)), 'bytes': archive.stat().st_size,
                'sha256': sha256(archive), 'members': members}
    (root / 'reports/onsides_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{archive.name}: {archive.stat().st_size:,} bytes, {len(members)} files')
    return manifest


if __name__ == '__main__':
    download()
