import unittest

import numpy as np
import pandas as pd

from scripts.build_interaction_risk import (DrugFeatures, documented_pairs, listing_complete_drugs,
                                            map_ddinter_to_onsides, universe)
from scripts.risk_model import LogisticModel, assign_folds, auroc, average_precision


class MetricTests(unittest.TestCase):
    def test_auroc_and_average_precision(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auroc(y, [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(auroc(y, [1, 1, 1, 1]), 0.5)  # ties average
        self.assertAlmostEqual(average_precision(y, [0.1, 0.4, 0.35, 0.8]), (1 + 2 / 3) / 2)

    def test_logistic_model_recovers_signal(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2000, 2))
        y = (x[:, 0] + 0.1 * rng.normal(size=2000) > 0).astype(int)
        model = LogisticModel(l2=0.1).fit(x, y)
        self.assertGreater(model.coef_[0], 1.0)
        self.assertLess(abs(model.coef_[1]), 0.3)
        self.assertGreater(auroc(y, model.decision_function(x)), 0.95)
        self.assertEqual(model.contributions(x).shape, x.shape)

    def test_folds_are_deterministic_and_balanced(self):
        first = assign_folds([f'd{i}' for i in range(10)], folds=5)
        self.assertEqual(first, assign_folds([f'd{i}' for i in reversed(range(10))], folds=5))
        self.assertEqual(sorted(np.bincount(list(first.values()))), [2] * 5)


class MappingTests(unittest.TestCase):
    def test_mapping_rules(self):
        drugs = pd.DataFrame([
            ('D1', 'Aspirin', 'unspecified'), ('D2', 'Salbutamol', 'unspecified'), ('D3', 'Timolol (ophthalmic)', 'ophthalmic'),
            ('D4', 'Mystery', 'unspecified'), ('D5', 'Multihit', 'unspecified'), ('D6', 'Albuterol', 'unspecified'),
        ], columns=['drug_id', 'drug_name', 'source_route'])
        ingredients = pd.DataFrame({'rxnorm_id': ['1191', '435', '999'], 'rxnorm_name': ['aspirin', 'albuterol', 'other']})
        rxnav = {'salbutamol': {'rxcuis': ['435'], 'url': 'u1'}, 'multihit': {'rxcuis': ['1', '2'], 'url': 'u2'}}
        mapping = map_ddinter_to_onsides(drugs, ingredients, rxnav).set_index('drug_id')
        self.assertEqual((mapping.loc['D1', 'rxnorm_id'], mapping.loc['D1', 'method']), ('1191', 'exact_name'))
        self.assertEqual(mapping.loc['D3', 'reason'], 'route_specific_variant_not_mapped')
        self.assertEqual(mapping.loc['D4', 'reason'], 'no_onsides_ingredient')
        self.assertEqual(mapping.loc['D5', 'reason'], 'ambiguous_rxnav_result')
        # Salbutamol (RxNav) and Albuterol (exact) both claim 435: both rejected rather than merged silently.
        self.assertEqual(mapping.loc['D2', 'reason'], 'ingredient_claimed_by_multiple_ddinter_ids')
        self.assertEqual(mapping.loc['D6', 'accepted'], 0)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        effects = pd.DataFrame([
            # ingredient, meddra, support, sections (AR=1, BW=2, WP=4), name
            ('r1', 1, 1.0, 1, 'Haemorrhage'), ('r1', 2, 0.9, 6, 'Electrocardiogram QT prolonged'), ('r1', 3, 0.1, 1, 'Nausea'),
            ('r2', 1, 0.5, 1, 'Haemorrhage'), ('r2', 2, 0.6, 4, 'Electrocardiogram QT prolonged'), ('r2', 4, 1.0, 1, 'Rash'),
            ('r3', 4, 1.0, 1, 'Rash'),
        ], columns=['ingredient_id', 'meddra_id', 'support', 'sections', 'meddra_name'])
        categories = {'bleeding': ['haemorrhag'], 'qt_prolongation': ['qt prolong']}
        self.features = DrugFeatures(['A', 'B', 'C'], {'A': 'r1', 'B': 'r2', 'C': 'r3'}, effects, categories, threshold=0.2)

    def test_pair_features(self):
        f = self.features
        names = f.feature_names('full')
        row = dict(zip(names, f.pair_matrix([0], [1])[0]))
        self.assertEqual(f.shared[0, 1], 2)  # nausea below threshold is excluded
        self.assertAlmostEqual(row['jaccard'], 2 / 3)
        self.assertAlmostEqual(row['log_shared_warning'], np.log1p(1))
        self.assertAlmostEqual(row['log_shared_boxed'], 0.0)
        self.assertAlmostEqual(row['both_bleeding'], 0.5)
        self.assertAlmostEqual(row['both_qt_prolongation'], 0.6)
        self.assertEqual(f.shared_categories(0, 1), ['bleeding', 'qt_prolongation'])
        self.assertEqual(f.shared_categories(0, 2), [])
        self.assertEqual(f.pair_matrix([0, 1], [2, 2]).shape, (2, len(names)))


class LabelTests(unittest.TestCase):
    def test_listing_completeness_documented_pairs_and_universe(self):
        observations = pd.DataFrame([
            ('A|B', 'file_A', 'A', 'B'), ('A|C', 'file_A', 'A', 'C'), ('B|C', 'file_B', 'B', 'C'),
        ], columns=['pair_id', 'source_file', 'DDInterID_A', 'DDInterID_B'])
        complete = listing_complete_drugs(observations)
        self.assertEqual(complete, {'A'})  # B and C appear across two files
        pairs = pd.DataFrame([('A|B', 'A', 'B', 'Minor'), ('A|B', 'A', 'B', 'Major'), ('B|C', 'B', 'C', 'Moderate')],
                             columns=['pair_id', 'drug_a_id', 'drug_b_id', 'severity'])
        documented = documented_pairs(pairs, {'A', 'B', 'C'})
        self.assertEqual(documented[('A', 'B')], 'Major')

        class Stub:
            drug_ids = ['A', 'B', 'C']
        i, j, severity = universe(Stub(), complete, documented)
        self.assertEqual(sorted(zip(i.tolist(), j.tolist())), [(0, 1), (0, 2)])  # B-C excluded: neither complete
        self.assertEqual(sorted(severity.tolist()), ['', 'Major'])


if __name__ == '__main__':
    unittest.main()
