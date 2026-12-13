import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.challenge_baselines import PairFeatures, shared_depth
from scripts.evaluate_submission import (CLASSES, bootstrap_interval, evaluate, evaluate_file, load_submission,
                                         macro_f1_codes, score_subset)
from scripts.risk_model import SoftmaxModel


def write_lines(path, records):
    path.write_text(''.join((r if isinstance(r, str) else json.dumps(r)) + '\n' for r in records), encoding='utf-8')


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.labels = pd.DataFrame({'pair_id': ['p1', 'p2', 'p3', 'p4'],
                                    'severity': ['none_documented', 'minor', 'moderate', 'major'],
                                    'leaderboard': ['private', 'private', 'public', 'private']})
        self.labels.to_csv(self.dir / 'labels.csv', index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_perfect_and_partial_scores(self):
        perfect = dict(zip(self.labels.pair_id, self.labels.severity))
        report = evaluate(perfect, self.labels, with_interval=False)
        self.assertEqual(report['ranking_score'], 1.0)
        self.assertEqual(report['private']['pairs'], 3)
        partial = score_subset(['major', 'major', 'minor'], ['major', 'minor', 'minor'], with_interval=False)
        # major: P=1, R=.5 -> .667 ; minor: P=.5, R=1 -> .667 ; classes absent from truth and predictions are skipped
        self.assertAlmostEqual(partial['macro_f1'], round(2 / 3, 4))
        never_predicted = score_subset(['major', 'minor'], ['major', 'major'], with_interval=False)
        self.assertAlmostEqual(never_predicted['macro_f1'], round((2 / 3 + 0) / 2, 4))
        self.assertEqual(partial['confusion_matrix']['matrix'][3], [0, 1, 0, 1])

    def test_validation_errors_score_zero(self):
        path = self.dir / 'bad.jsonl'
        write_lines(path, [{'pair_id': 'p1', 'severity': 'Major'}, 'not json', {'pair_id': 'p2', 'severity': 'minor'},
                           {'pair_id': 'p2', 'severity': 'minor'}, {'pair_id': 'zz', 'severity': 'minor'}])
        report = evaluate_file(path, self.dir / 'labels.csv', with_interval=False)
        self.assertFalse(report['valid'])
        self.assertEqual(report['ranking_score'], 0.0)
        joined = ' '.join(report['errors'])
        for fragment in ('invalid severity', 'not valid JSON', 'duplicate pair_id', 'unknown pair_id', 'missing'):
            self.assertIn(fragment, joined)

    def test_extra_keys_ignored_and_valid_file_scores(self):
        path = self.dir / 'ok.jsonl'
        write_lines(path, [{'pair_id': p, 'severity': s, 'confidence': 0.9} for p, s in zip(self.labels.pair_id, self.labels.severity)])
        predictions, errors = load_submission(path, self.labels.pair_id)
        self.assertEqual(errors, [])
        self.assertEqual(evaluate_file(path, self.dir / 'labels.csv')['ranking_score'], 1.0)

    def test_bootstrap_interval_contains_point_estimate(self):
        rng = np.random.default_rng(0)
        truth = rng.integers(0, 4, 400)
        pred = np.where(rng.random(400) < 0.6, truth, rng.integers(0, 4, 400))
        low, high = bootstrap_interval(truth, pred, samples=200)
        point = macro_f1_codes(truth, pred)
        self.assertLessEqual(low, point)
        self.assertGreaterEqual(high, point)


class BaselineFeatureTests(unittest.TestCase):
    def test_shared_depth_levels(self):
        self.assertEqual(shared_depth(['N02BA01'], ['N02BE01']), 3)  # share N02B
        self.assertEqual(shared_depth(['N02BA01'], ['N02BA01']), 5)
        self.assertEqual(shared_depth(['N02BA01'], ['M01AE01']), 0)
        self.assertEqual(shared_depth(['N02BA01', 'M01AE01'], ['M01AB05']), 3)

    def test_profile_features_are_leave_one_out_and_symmetric(self):
        train = pd.DataFrame({'drug_a_id': ['A', 'A', 'B'], 'drug_b_id': ['B', 'C', 'C'],
                              'severity': ['major', 'minor', 'major']})
        atc = {'A': ['N02BA01'], 'B': ['B01AA03'], 'C': ['N06AB04']}
        features = PairFeatures(train, atc, with_profile=True)
        own = features.matrix(['A'], ['B'], ['major'])[0]
        # Without its own label, A has only 'minor' and B only 'major' left: profile sum = minor + major.
        profile_sum = own[-8:-4]
        self.assertEqual(profile_sum.tolist(), [0, 1, 0, 1])
        forward = features.matrix(['A'], ['C'])[0]
        backward = features.matrix(['C'], ['A'])[0]
        np.testing.assert_allclose(forward, backward)

    def test_softmax_model_learns_separable_classes(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(400, 2))
        y = (x[:, 0] > 0).astype(int) + 2 * (x[:, 1] > 0).astype(int)
        model = SoftmaxModel(epochs=300, seed=1).fit(x, y, 4)
        self.assertGreater((model.predict(x) == y).mean(), 0.9)
        np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1.0)


if __name__ == '__main__':
    unittest.main()
