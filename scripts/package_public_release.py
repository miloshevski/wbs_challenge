"""Package the public part of a challenge release into a ZIP ready to publish.

    .venv/bin/python -m scripts.package_public_release --version v1 [--output dist/wbs-severity-v1-public.zip]

Includes only files the release manifest marks public, plus public/catalog.jsonld (run
scripts/build_dcat_catalog.py first), a README with licence attribution and the safety statement, and a
SHA-256 checksum list. Refuses to run if anything hidden would be included or a checksum differs from the
manifest. Writes nothing outside --output.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED_TIME = (2026, 1, 1, 0, 0, 0)  # deterministic archive entries

README = """Interaction-severity challenge — public data ({version})
=========================================================

Task: predict the source-reported severity class (none_documented, minor, moderate, major) of drug pairs
between medicines registered in North Macedonia. Specification: docs/challenge_spec.md.

SAFETY: none_documented means no interaction record was found in the reference source. It does not mean
a combination is safe. Research use only; not for prescribing or any patient-specific decision.

Files: registry.csv, brand_to_drug.csv, drugs.csv, train.csv, test_input.jsonl, sample_submission.jsonl,
catalog.jsonld (DCAT-AP metadata), SHA256SUMS. Test labels are held by the organisers and not included.

Licences and attribution
- Interaction severity labels are derived from DDInter 2.0 bulk downloads (https://ddinter2.scbdd.com/),
  licensed CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). This derived data is
  shared under the same licence: attribution, non-commercial use only, share-alike. Cite DDInter 2.0.
- Brand, ATC and ingredient data come from a snapshot of the North Macedonia medicines register
  (https://lekovi.zdravstvo.gov.mk/). Its redistribution licence {registry_note}
"""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(release, output, registry_note='has not yet been confirmed; see catalog.jsonld.'):
    manifest = json.loads((release / 'manifest.json').read_text())
    public = {path: info for path, info in manifest['files'].items() if info['access'] == 'public'}
    if any(not path.startswith('public/') for path in public):
        raise ValueError('Manifest lists a public file outside public/')
    catalog = release / 'public/catalog.jsonld'
    if not catalog.exists():
        raise FileNotFoundError('public/catalog.jsonld missing; run scripts/build_dcat_catalog.py first')
    entries = {}
    for path, info in sorted(public.items()):
        source = release / path
        if sha256(source) != info['sha256']:
            raise ValueError(f'{path} differs from the release manifest; rebuild the release')
        entries[Path(path).name] = source.read_bytes()
    entries.pop('README.txt', None)
    entries['catalog.jsonld'] = catalog.read_bytes()
    entries['README.txt'] = README.format(version=manifest['version'], registry_note=registry_note).encode('utf-8')
    hidden_names = {Path(p).name for p, i in manifest['files'].items() if i['access'] == 'hidden'}
    if hidden_names & set(entries):
        raise ValueError(f'Refusing to package hidden files: {sorted(hidden_names & set(entries))}')
    sums = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name, data in sorted(entries.items()))
    entries['SHA256SUMS'] = sums.encode('utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = f"wbs-severity-{manifest['version']}-public"
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(f'{folder}/{name}', date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return {'output': str(output), 'bytes': output.stat().st_size, 'sha256': sha256(output), 'files': sorted(entries)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', default='v1')
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--output', help='ZIP path (default: dist/wbs-severity-<version>-public.zip)')
    args = parser.parse_args(argv)
    root = Path(args.root)
    output = Path(args.output) if args.output else root / f'dist/wbs-severity-{args.version}-public.zip'
    print(json.dumps(package(root / 'data/challenge' / args.version, output), indent=2))


if __name__ == '__main__':
    main()
