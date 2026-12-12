"""Inspect all published DDInter bulk CSVs and export auditable pair records."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('A', 'B', 'D', 'H', 'L', 'P', 'R', 'V')
EXPECTED = ['DDInterID_A', 'Drug_A', 'DDInterID_B', 'Drug_B', 'Level']


def prepare():
    frames = []
    counts = {}
    for group in GROUPS:
        path = ROOT / 'data/raw/ddinter' / f'ddinter_downloads_code_{group}.csv'
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        if frame.columns.tolist() != EXPECTED:
            raise ValueError(f'Unexpected columns in {path}')
        frame['source_file'] = path.name
        frame['source_csv_row'] = range(2, len(frame) + 2)
        counts[path.name] = len(frame)
        frames.append(frame)
    observations = pd.concat(frames, ignore_index=True)
    if (observations[EXPECTED] == '').any().any():
        raise ValueError('Missing identifiers, names or severity; inspect sources before continuing')
    observations['pair_id'] = ['|'.join(sorted((a, b))) for a, b in
                               zip(observations.DDInterID_A, observations.DDInterID_B)]
    # Canonical pair key supports lookup in either input order. Original A/B
    # ordering stays in the evidence export; no mechanistic direction is inferred.
    records = []
    for (pair, level), group in observations.groupby(['pair_id', 'Level'], sort=True):
        row = group.iloc[0]
        first, second = pair.split('|')
        names = {row.DDInterID_A: row.Drug_A, row.DDInterID_B: row.Drug_B}
        records.append({'pair_id': pair, 'drug_a_id': first, 'drug_a_name': names[first],
                        'drug_b_id': second, 'drug_b_name': names[second], 'severity': level,
                        'source_files': '|'.join(sorted(group.source_file.unique())),
                        'source_record_count': len(group), 'source': 'DDInter 2.0'})
    pairs = pd.DataFrame(records)
    conflict_keys = set(pairs.groupby('pair_id').severity.nunique().loc[lambda s: s > 1].index)
    pairs['severity_conflict'] = pairs.pair_id.isin(conflict_keys)
    processed = ROOT / 'data/processed'
    preview = ROOT / 'data/previews'
    reports = ROOT / 'reports'
    for directory in (processed, preview, reports):
        directory.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(processed / 'ddi_interactions.csv', index=False)
    pairs.to_csv(processed / 'ddi_interactions.csv.gz', index=False)
    observations.to_csv(processed / 'ddi_interaction_observations.csv.gz', index=False)
    pairs.head(1000).to_csv(preview / 'ddi_interactions_preview.csv', index=False)
    summary = {'source': 'DDInter 2.0 published bulk downloads',
               'source_rows': counts, 'total_source_rows': len(observations),
               'unique_unordered_pairs': observations.pair_id.nunique(),
               'unique_drug_ids': len(set(observations.DDInterID_A) | set(observations.DDInterID_B)),
               'pair_severity_records': len(pairs), 'pairs_with_severity_conflicts': len(conflict_keys),
               'severity_distribution': pairs.severity.value_counts().to_dict(),
               'self_pair_source_rows': int((observations.DDInterID_A == observations.DDInterID_B).sum()),
               'available_download_columns': EXPECTED,
               'mechanism_and_management_in_bulk_files': False,
               'full_database_coverage_verified': False,
               'license': 'CC BY-NC-SA 4.0',
               'download_page': 'https://ddinter2.scbdd.com/download/',
               'terms': 'https://ddinter2.scbdd.com/terms/'}
    (reports / 'ddinter_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    prepare()
