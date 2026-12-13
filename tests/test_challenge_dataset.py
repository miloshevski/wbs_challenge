import unittest

import numpy as np
import pandas as pd

from scripts.build_challenge_dataset import (CLASSES, audit, coverage_shortcut, labelled_pairs, macro_f1,
                                             none_candidates, repair_coverage, stratified_split)


class LabelTests(unittest.TestCase):
    def test_max_severity_unknown_excluded_and_documented_set(self):
        pairs = pd.DataFrame([
            ('A', 'B', 'Minor'), ('B', 'A', 'Major'),  # both orders, keep most severe
            ('A', 'C', 'Unknown'),                    # unknown only: excluded, still documented
            ('C', 'D', 'Moderate'), ('C', 'X', 'Major'),  # X not eligible
        ], columns=['drug_a_id', 'drug_b_id', 'severity'])
        graded, documented, unknown_only = labelled_pairs(pairs, ['A', 'B', 'C', 'D'])
        self.assertEqual(sorted(map(tuple, graded.to_numpy())), [('A', 'B', 'major'), ('C', 'D', 'moderate')])
        self.assertEqual(unknown_only, {('A', 'C')})
        self.assertEqual(documented, {('A', 'B'), ('A', 'C'), ('C', 'D')})

    def test_none_candidates_need_both_drugs_complete_and_no_record(self):
        documented = {('A', 'B')}
        candidates = none_candidates(['A', 'B', 'C', 'D'], documented, complete={'A', 'B', 'C'})
        self.assertEqual(candidates, [('A', 'C'), ('B', 'C')])


class SplitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        drugs = [f'D{i:02d}' for i in range(50)]  # 1,225 possible pairs for 600 samples
        rows, seen = [], set()
        while len(rows) < 600:
            a, b = sorted(rng.choice(drugs, 2, replace=False))
            if (a, b) not in seen:
                seen.add((a, b))
                rows.append((a, b, CLASSES[len(rows) % 4]))
        self.frame = pd.DataFrame(rows, columns=['drug_a_id', 'drug_b_id', 'severity'])

    def test_stratified_split_preserves_class_proportions(self):
        train, test = stratified_split(self.frame, 0.2, np.random.default_rng(1))
        self.assertEqual(len(test), 120)
        self.assertEqual(test.severity.value_counts().to_dict(), {c: 30 for c in CLASSES})
        self.assertFalse(set(train.index) & set(test.index))

    def test_repair_coverage_guarantees_min_training_degree(self):
        frame = pd.concat([self.frame, pd.DataFrame([('D00', 'RARE', 'minor')],
                                                    columns=['drug_a_id', 'drug_b_id', 'severity'])], ignore_index=True)
        train = frame.drop(index=frame.index[-1])
        test = frame.loc[[frame.index[-1]]]
        train, test = repair_coverage(train, test, 3, np.random.default_rng(2))
        self.assertNotIn('RARE', set(test.drug_a_id) | set(test.drug_b_id))
        self.assertIn('RARE', set(train.drug_b_id))
        self.assertEqual(len(train) + len(test), len(frame))


class MetricAndAuditTests(unittest.TestCase):
    def test_macro_f1_and_shortcut(self):
        self.assertAlmostEqual(macro_f1(list(CLASSES), list(CLASSES)), 1.0)
        self.assertAlmostEqual(macro_f1(['major', 'minor'], ['major', 'major']), (2 / 3) / 4)
        test = pd.DataFrame({'drug_a_id': ['A', 'A'], 'drug_b_id': ['B', 'C'], 'severity': ['none_documented', 'moderate']})
        shortcut, constant = coverage_shortcut(test, complete={'A', 'B'})
        self.assertGreater(shortcut, constant)  # coverage separates the classes here: the audit must flag it

    def test_audit_detects_leaks(self):
        brands = pd.DataFrame({'brand_id': ['b1', 'b2', 'b3'], 'drug_id': ['A', 'B', 'C']})
        train = pd.DataFrame({'drug_a_id': ['A'] * 3 + ['B'] * 3, 'drug_b_id': ['B', 'C', 'D', 'C', 'D', 'E'],
                              'severity': ['major', 'minor', 'moderate', 'none_documented', 'major', 'minor']})
        test = pd.DataFrame({'drug_a_id': ['A'], 'drug_b_id': ['B'], 'severity': ['major']})  # leaked pair
        labels = pd.DataFrame({'pair_id': ['p1'], 'severity': ['major']})
        inputs = [{'pair_id': 'p1', 'drug_a': 'X', 'drug_b': 'Y', 'brand_a_id': 'b1', 'brand_b_id': 'b2'}]
        checks, _ = audit(train, test, labels, inputs, brands, unknown_only=set(), min_degree=3)
        self.assertFalse(checks['no_test_pair_in_train'])
        self.assertFalse(checks['no_overlap_after_brand_mapping'])
        self.assertFalse(checks['all_classes_in_test'])


class CoverageShortcutCheckTests(unittest.TestCase):
    def test_flags_split_where_completeness_predicts_class(self):
        from scripts.check_coverage_shortcut import check
        leaky = pd.DataFrame({'drug_a_id': ['A', 'A', 'X', 'Y'], 'drug_b_id': ['B', 'C', 'B', 'C'],
                              'severity': ['none_documented', 'none_documented', 'moderate', 'major']})
        report = check(leaky, complete={'A', 'B', 'C'})
        self.assertTrue(report['shortcut_informative'])
        clean = pd.DataFrame({'drug_a_id': ['A', 'A', 'B', 'B'], 'drug_b_id': ['B', 'C', 'C', 'D'],
                              'severity': ['none_documented', 'moderate', 'major', 'minor']})
        report = check(clean, complete={'A', 'B', 'C', 'D'})
        self.assertFalse(report['shortcut_informative'])
        self.assertEqual(report['graded_pairs_with_both_drugs_complete'], 1.0)


if __name__ == '__main__':
    unittest.main()
