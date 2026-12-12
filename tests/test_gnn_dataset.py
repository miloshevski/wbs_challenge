import unittest
from collections import Counter
from scripts.gnn_dataset import CLASSES, split_pairs


class ChallengeSplitTests(unittest.TestCase):
    def test_deterministic_disjoint_stratified_coverage(self):
        rows = [dict(drug_a_id=str(a), drug_b_id=str(b), severity=CLASSES[(a+b) % 4])
                for a in range(16) for b in range(a+1, 16)]
        train, test = split_pairs(rows, .2, 42)
        self.assertEqual((train, test), split_pairs(rows, .2, 42))
        keys = lambda rs: {(r['drug_a_id'], r['drug_b_id']) for r in rs}
        self.assertFalse(keys(train) & keys(test))
        self.assertEqual(len(train) + len(test), len(rows))
        degree = Counter(d for r in train for d in (r['drug_a_id'], r['drug_b_id']))
        self.assertTrue(all(degree[d] >= 3 for r in test for d in (r['drug_a_id'], r['drug_b_id'])))
        for c in CLASSES:
            self.assertEqual(sum(r['severity'] == c for r in test), round(.2 * sum(r['severity'] == c for r in rows)))

    def test_impossible_coverage_fails(self):
        rows = [dict(drug_a_id='a', drug_b_id=str(i), severity='major') for i in range(10)]
        with self.assertRaisesRegex(ValueError, 'coverage'):
            split_pairs(rows, .2, 42)
