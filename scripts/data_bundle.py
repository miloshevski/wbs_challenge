"""Package local datasets or restore a checksum-verified bundle into a clone.

Uses only Python's standard library; no virtual environment is required.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pack(root, output):
    files = sorted(p for folder in ('data', 'reports') for p in (root / folder).rglob('*') if p.is_file())
    if not files:
        raise ValueError('No data or reports to package')
    if output.exists():
        raise FileExistsError(f'Use a new versioned filename: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'format_version': 1, 'files': []}
    temporary = output.with_suffix('.partial')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in files:
                if path.is_symlink():
                    raise ValueError(f'Symlinks are not supported: {path}')
                name = path.relative_to(root).as_posix()
                manifest['files'].append({'path': name, 'bytes': path.stat().st_size, 'sha256': sha256(path)})
                archive.write(path, name)
            archive.writestr('DATA_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    checksum = sha256(output)
    output.with_suffix(output.suffix + '.sha256').write_text(f'{checksum}  {output.name}\n')
    print(f'Created {output}: {len(files)} files, {output.stat().st_size:,} bytes')
    print(f'SHA-256: {checksum}')


def unpack(root, source):
    root.mkdir(parents=True, exist_ok=True)
    # Stage and validate every file before modifying the destination. Existing
    # files may be reused only if their checksum agrees; never silently replace.
    with zipfile.ZipFile(source) as archive, tempfile.TemporaryDirectory(prefix='wbs-data-import-') as staging:
        manifest = json.loads(archive.read('DATA_MANIFEST.json'))
        if manifest.get('format_version') != 1:
            raise ValueError('Unsupported bundle format')
        records = manifest['files']
        listed = [record['path'] for record in records]
        members = archive.namelist()
        if len(listed) != len(set(listed)) or len(members) != len(set(members)):
            raise ValueError('Duplicate bundle paths')
        if set(members) != set(listed) | {'DATA_MANIFEST.json'}:
            raise ValueError('Archive does not agree with its manifest')
        pending = []
        for record in records:
            name = record['path']
            relative = PurePosixPath(name)
            if (relative.is_absolute() or not relative.parts or relative.parts[0] not in ('data', 'reports')
                    or '..' in relative.parts or '\\' in name or ':' in name):
                raise ValueError(f'Invalid bundle path: {name}')
            target = root.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError(f'Path escapes the destination: {name}')
            if target.exists():
                if not target.is_file() or sha256(target) != record['sha256']:
                    raise FileExistsError(f'Existing file differs; preserved: {target}')
            staged = Path(staging).joinpath(*relative.parts)
            staged.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as incoming, staged.open('wb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if staged.stat().st_size != record['bytes'] or sha256(staged) != record['sha256']:
                raise ValueError(f'Checksum or size mismatch: {name}')
            if not target.exists():
                pending.append((staged, target))
        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staged, target)
    print(f'Verified {len(records)} files; imported {len(pending)} into {root}')


def split_bundle(source, part_bytes=80 * 1024 * 1024):
    """Split a ZIP for connectors with upload-size limits; preserve all bytes."""
    if part_bytes < 1:
        raise ValueError('Part size must be positive')
    parts = []
    with source.open('rb') as handle:
        number = 1
        while block := handle.read(part_bytes):
            part = source.with_name(source.name + f'.part{number:03d}')
            part.write_bytes(block)
            parts.append({'file': part.name, 'bytes': len(block), 'sha256': sha256(part)})
            number += 1
    if not parts:
        raise ValueError('Cannot split an empty archive')
    manifest = {'format': 'wbs-data-bundle-parts-v1', 'archive': source.name,
                'bytes': source.stat().st_size, 'sha256': sha256(source), 'parts': parts}
    path = source.with_suffix('.parts.json')
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Created {len(parts)} parts and {path}')
    return path


def import_bundle(root, source):
    if source.suffix != '.json':
        return unpack(root, source)
    manifest = json.loads(source.read_text())
    if manifest.get('format') != 'wbs-data-bundle-parts-v1' or not manifest.get('parts'):
        raise ValueError('Unsupported multipart manifest')
    names = set()
    with tempfile.TemporaryDirectory(prefix='wbs-bundle-join-') as directory:
        combined = Path(directory) / 'combined.zip'
        with combined.open('wb') as output:
            for item in manifest['parts']:
                name = item['file']
                if not isinstance(name, str) or Path(name).name != name or name in ('.', '..') or '\\' in name or ':' in name or name in names:
                    raise ValueError(f'Invalid or duplicate part filename: {name}')
                names.add(name)
                part = source.parent / name
                if not part.is_file():
                    raise FileNotFoundError(f'Download this part into the manifest folder: {name}')
                if part.stat().st_size != item['bytes'] or sha256(part) != item['sha256']:
                    raise ValueError(f'Part checksum or size mismatch: {name}')
                with part.open('rb') as incoming:
                    shutil.copyfileobj(incoming, output)
        if combined.stat().st_size != manifest['bytes'] or sha256(combined) != manifest['sha256']:
            raise ValueError('Reassembled archive checksum or size mismatch')
        return unpack(root, combined)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['pack', 'import', 'split'])
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == 'pack':
        pack(args.root.resolve(), args.archive.resolve())
    elif args.action == 'split':
        split_bundle(args.archive.resolve())
    else:
        import_bundle(args.root.resolve(), args.archive.resolve())
