"""Create editor-sized CSV parts and a preview without loading the file in RAM."""
import argparse
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def split(source, rows_per_part=10000, preview_rows=1000, output_dir=None):
    if rows_per_part < 1 or preview_rows < 1:
        raise ValueError('Row limits must be positive')
    output_dir = output_dir or ROOT / 'data/previews'
    name = source.name.removesuffix('.gz').removesuffix('.csv')
    destination = output_dir / (name + '_parts')
    destination.mkdir(parents=True, exist_ok=True)
    preview = output_dir / (name + '_preview.csv')
    part_handle = None
    parts = []
    total = 0
    try:
        opener = gzip.open if source.suffix == '.gz' else open
        with opener(source, 'rt', newline='', encoding='utf-8') as handle, preview.open('w', newline='', encoding='utf-8') as sample:
            reader = csv.reader(handle)
            header = next(reader)
            sample_writer = csv.writer(sample)
            sample_writer.writerow(header)
            for row in reader:
                if total % rows_per_part == 0:
                    if part_handle:
                        part_handle.close()
                    path = destination / f'part_{len(parts)+1:04d}.csv'
                    part_handle = path.open('w', newline='', encoding='utf-8')
                    writer = csv.writer(part_handle)
                    writer.writerow(header)
                    parts.append({'file': path.name, 'rows': 0})
                writer.writerow(row)
                parts[-1]['rows'] += 1
                if total < preview_rows:
                    sample_writer.writerow(row)
                total += 1
    finally:
        if part_handle:
            part_handle.close()
    # Remove stale numbered parts if a later run has fewer source rows.
    current = {part['file'] for part in parts}
    for stale in destination.glob('part_[0-9][0-9][0-9][0-9].csv'):
        if stale.name not in current:
            stale.unlink()
    verified = 0
    for part in parts:
        path = destination / part['file']
        with path.open(newline='', encoding='utf-8') as handle:
            reader = csv.reader(handle)
            assert next(reader) == header, f'Header mismatch: {path}'
            count = sum(1 for _ in reader)
        assert count == part['rows'], f'Row count mismatch: {path}'
        part['bytes'] = path.stat().st_size
        verified += count
    assert verified == total
    manifest = {'source': str(source), 'total_rows': total, 'rows_per_part': rows_per_part,
                'preview': str(preview), 'preview_rows': min(total, preview_rows), 'parts': parts}
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{source.name}: {total:,} rows in {len(parts)} verified parts; largest part {max((p["bytes"] for p in parts), default=0):,} bytes')
    print(f'Preview: {preview}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path, default=ROOT / 'data/processed/macedonian_side_effects.csv.gz')
    parser.add_argument('--rows-per-part', type=int, default=10000)
    parser.add_argument('--preview-rows', type=int, default=1000)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    split(args.source.resolve(), args.rows_per_part, args.preview_rows, args.output_dir)
