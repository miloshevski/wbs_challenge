"""Read-only evidence for the explorer; never used by GraphSAGE inference."""
import hashlib
from pathlib import Path
from scripts.gnn_dataset import read_csv


class SourceEvidence:
    def __init__(self, data):
        data = Path(data)
        path = data / 'source_evidence.csv'
        self.available = path.is_file()
        protected = data / 'protected_pairs.csv'
        self.protected = {tuple(sorted((r['drug_a_id'], r['drug_b_id'])))
                          for r in read_csv(protected)} if protected.is_file() else set()
        self.records = {}
        self.snapshot = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if self.available else None
        if self.available:
            for row in read_csv(path):
                pair = tuple(sorted((row['drug_a_id'], row['drug_b_id'])))
                if pair in self.protected:
                    continue
                if pair in self.records:
                    raise ValueError('Duplicate source evidence pair')
                self.records[pair] = row

    def lookup(self, a, b):
        if not a or not b:
            return dict(status='unresolved', note='Ingredient identity is unresolved; source lookup cannot be completed.')
        if a == b:
            return dict(status='shared_ingredient', note='Shared ingredient; this pairwise source lookup does not assess duplicate doses.')
        pair = tuple(sorted((a, b)))
        if pair in self.protected:
            return dict(status='withheld', note='Source evidence withheld for the protected benchmark pair.')
        if not self.available:
            return dict(status='not_configured', note='No local source-evidence artifact loaded. This is not an absence-of-interaction finding.')
        row = self.records.get(pair)
        if row is None:
            return dict(status='no_record', snapshot=self.snapshot,
                        note='No record in this local download. Source coverage is incomplete; this does not establish safety.')
        level = row['severity'].lower()
        graded = level in ('minor', 'moderate', 'major')
        conflict = row.get('severity_conflict', '').lower() == 'true'
        return dict(status='graded' if graded else 'ungraded', severity=level if graded else None,
                    source_level=row['severity'], conflict=conflict,
                    source='DDInter 2.0', url='https://ddinter2.scbdd.com/download/',
                    source_files=[s for s in row.get('source_files', '').split('|') if s],
                    source_record_count=row.get('source_record_count', ''), snapshot=self.snapshot,
                    note='Ingredient-level source record; product dose, route and formulation are not validated.' +
                         (' Source grades conflict; the prepared export reports the most severe grade.' if conflict else ''))
