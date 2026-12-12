import tempfile
import unittest
from pathlib import Path
from scripts.gnn_dataset import write_csv
from webapp.gnn_evidence import SourceEvidence


class EvidenceTests(unittest.TestCase):
    def test_missing_artifact_differs_from_missing_record(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(SourceEvidence(root).lookup('a', 'b')['status'], 'not_configured')
            write_csv(root / 'source_evidence.csv', [], ['drug_a_id', 'drug_b_id', 'severity'])
            store = SourceEvidence(root)
            self.assertEqual(store.lookup('a', 'b')['status'], 'no_record')
            self.assertEqual(store.lookup('', 'b')['status'], 'unresolved')
            self.assertEqual(store.lookup('a', 'a')['status'], 'shared_ingredient')

    def test_graded_unknown_provenance_and_protected_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [dict(drug_a_id='a', drug_b_id=b, severity=s, source_files='file1.csv|file2.csv',
                         source_record_count='2', severity_conflict='False')
                    for b, s in [('b', 'Major'), ('c', 'Unknown'), ('d', 'Moderate')]]
            write_csv(root / 'source_evidence.csv', rows, list(rows[0]))
            write_csv(root / 'protected_pairs.csv', [dict(drug_a_id='d', drug_b_id='a')], ['drug_a_id', 'drug_b_id'])
            store = SourceEvidence(root)
            result = store.lookup('b', 'a')
            self.assertEqual(result['severity'], 'major')
            self.assertEqual(len(result['source_files']), 2)
            self.assertEqual(store.lookup('a', 'c')['status'], 'ungraded')
            self.assertIsNone(store.lookup('a', 'c')['severity'])
            self.assertEqual(store.lookup('a', 'd')['status'], 'withheld')
            self.assertNotIn(('a', 'd'), store.records)
