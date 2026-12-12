import json
import tempfile
import unittest
from http import HTTPStatus
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # optional dependency
    torch = None


def make_release(directory):
    """Tiny challenge release plus a randomly initialised model artifact."""
    from scripts.gnn_reference import CONFIG, GraphSAGEClassifier, node_features

    public = directory / 'public'
    (directory / 'reference').mkdir(parents=True)
    public.mkdir(parents=True)
    drugs = pd.DataFrame({'drug_id': ['D1', 'D2', 'D3', 'D4'], 'drug_name': ['Alpha', 'Beta', 'Gamma', 'Delta'],
                          'atc_codes': ['N02BA01', 'B01AC04', 'J02AB02', 'C10AA01'], 'brand_count': ['2', '1', '1', '1']})
    drugs.to_csv(public / 'drugs.csv', index=False)
    pd.DataFrame({'brand_id': ['B1', 'B1b', 'B2', 'B3', 'B4'], 'brand_latin': ['ALPHIN', 'ALPHIN FORTE', 'BETAX', 'GAMMOL', 'DELTA'],
                  'brand_cyrillic': ['АЛФИН', 'АЛФИН ФОРТЕ', 'БЕТАКС', 'ГАМОЛ', 'ДЕЛТА'],
                  'atc_code': ['N02BA01', 'N02BA01', 'B01AC04', 'J02AB02', 'C10AA01'],
                  'pharmaceutical_form': ['tablet'] * 5, 'strength': ['1 mg'] * 5}).to_csv(public / 'registry.csv', index=False)
    pd.DataFrame({'brand_id': ['B1', 'B1b', 'B2', 'B3', 'B4'], 'drug_id': ['D1', 'D1', 'D2', 'D3', 'D4'],
                  'drug_name': ['Alpha', 'Alpha', 'Beta', 'Gamma', 'Delta'], 'match_status': ['Exact match'] * 5,
                  'match_evidence': ['complete_name_and_route'] * 5}).to_csv(public / 'brand_to_drug.csv', index=False)
    pd.DataFrame({'drug_a_id': ['D1', 'D1', 'D2'], 'drug_b_id': ['D2', 'D3', 'D3'],
                  'drug_a_name': ['Alpha', 'Alpha', 'Beta'], 'drug_b_name': ['Beta', 'Gamma', 'Gamma'],
                  'severity': ['major', 'none_documented', 'moderate']}).to_csv(public / 'train.csv', index=False)
    (public / 'test_input.jsonl').write_text(json.dumps(
        {'pair_id': 'p00001', 'drug_a': 'ALPHIN', 'drug_b': 'DELTA', 'brand_a_id': 'B1', 'brand_b_id': 'B4'}) + '\n')
    atc = {d: [c] for d, c in zip(drugs.drug_id, drugs.atc_codes)}
    x, vocabulary = node_features(list(drugs.drug_id), atc, CONFIG['atc_lengths'])
    states = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        states.append(GraphSAGEClassifier(x.shape[1] + 1, CONFIG['hidden'], 4, CONFIG['dropout']).state_dict())
    torch.save({'config': CONFIG, 'drug_ids': list(drugs.drug_id), 'vocabulary': vocabulary, 'state_dicts': states,
                'input_dim': x.shape[1] + 1, 'classes': ['none_documented', 'minor', 'moderate', 'major'],
                'release': 'test', 'torch_version': str(torch.__version__)}, directory / 'reference/gnn_model.pt')


@unittest.skipIf(torch is None, 'PyTorch not installed (requirements-gnn.txt)')
class GNNPredictorTests(unittest.TestCase):
    def setUp(self):
        from webapp.gnn import load_predictor
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'release'
        make_release(self.dir)
        self.predictor, reason = load_predictor(self.dir)
        self.assertIsNone(reason)

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_returns_only_release_brands(self):
        found = self.predictor.search('alph')
        self.assertEqual([p['product_id'] for p in found['products']], ['B1', 'B1b'])
        self.assertEqual(self.predictor.search('gamma')['products'][0]['product_id'], 'B3')  # by ingredient
        self.assertEqual(self.predictor.search('x')['total_matches'], 0)

    def test_predictions_and_pair_status(self):
        result = self.predictor.predict('B1', 'B2')
        self.assertEqual(result['pair_status'], 'training_pair')
        self.assertEqual(result['training_label'], 'major')
        self.assertAlmostEqual(sum(result['probabilities'].values()), 1.0, places=3)
        self.assertEqual(result['prediction'], max(result['probabilities'], key=result['probabilities'].get))
        self.assertIn('never "safe"', result['note'])
        # Order of the two medicines does not change the prediction.
        self.assertEqual(self.predictor.predict('B2', 'B1')['probabilities'], result['probabilities'])
        held_out = self.predictor.predict('B4', 'B1b')
        self.assertEqual(held_out['pair_status'], 'held_out_test_pair')
        self.assertIsNone(held_out['training_label'])
        self.assertEqual(self.predictor.predict('B3', 'B4')['pair_status'], 'unseen_pair')
        same = self.predictor.predict('B1', 'B1b')
        self.assertTrue(same['same_drug'])
        self.assertIsNone(same['prediction'])
        with self.assertRaises(KeyError):
            self.predictor.predict('B1', 'NOPE')

    def test_shared_neighbours_use_graded_edges_only(self):
        result = self.predictor.predict('B1', 'B3')  # D1-D3 is none_documented, so not an edge
        self.assertEqual(result['shared_training_neighbors']['examples'], ['Beta'])

    def test_routes(self):
        from webapp.server import ApiError, App
        app = App(store=None, gnn=self.predictor)
        self.assertTrue(app.route('GET', '/api/gnn/status', {}, {})['available'])
        self.assertEqual(app.route('GET', '/api/gnn/predict', {'a': ['B1'], 'b': ['B2']}, {})['pair_status'], 'training_pair')
        with self.assertRaises(ApiError) as missing:
            app.route('GET', '/api/gnn/predict', {'a': ['B1']}, {})
        self.assertEqual(missing.exception.status, HTTPStatus.BAD_REQUEST)
        with self.assertRaises(ApiError) as unknown:
            app.route('GET', '/api/gnn/predict', {'a': ['B1'], 'b': ['ZZ']}, {})
        self.assertEqual(unknown.exception.status, HTTPStatus.NOT_FOUND)


class GNNUnavailableTests(unittest.TestCase):
    def test_missing_model_disables_routes(self):
        from webapp.gnn import load_predictor
        from webapp.server import ApiError, App
        with tempfile.TemporaryDirectory() as tmp:
            predictor, reason = load_predictor(Path(tmp))
        self.assertIsNone(predictor)
        self.assertIn('make challenge-gnn', reason)
        app = App(store=None, gnn=None, gnn_reason=reason)
        self.assertEqual(app.route('GET', '/api/gnn/status', {}, {}), {'available': False, 'reason': reason})
        with self.assertRaises(ApiError) as error:
            app.route('GET', '/api/gnn/brands', {'q': ['alp']}, {})
        self.assertEqual(error.exception.status, HTTPStatus.SERVICE_UNAVAILABLE)


if __name__ == '__main__':
    unittest.main()
