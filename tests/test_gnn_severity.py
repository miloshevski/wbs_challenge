import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

from scripts.gnn_dataset import CLASSES, write_csv
if torch is not None:
    from scripts.gnn_severity import (SeverityModel, encode_pairs, evaluate, features_and_graph,
                                      fit, predict, score)


@unittest.skipIf(torch is None, "Install requirements-gnn.txt to run GNN tests")
class GNNTests(unittest.TestCase):
    def test_graph_excludes_negatives_and_held_out_edges(self):
        drugs = [dict(drug_id=d, atc_codes=a) for d, a in [('a', 'N02BA01'), ('b', 'N02BA01'), ('c', '')]]
        rows = [dict(drug_a_id='a', drug_b_id='b', severity='major'),
                dict(drug_a_id='a', drug_b_id='c', severity='none_documented')]
        x, graph = features_and_graph(drugs, rows)
        self.assertEqual(graph[0, 1], 1)
        self.assertEqual(graph[0, 2], 0)
        self.assertEqual(graph[1, 2], 0)
        self.assertEqual(graph[2].sum(), 0)
        self.assertAlmostEqual(x[0, -1].item(), np.log(2), places=6)
        self.assertEqual(x.shape[1], 5)

    def test_decoder_is_symmetric_with_finite_isolated_nodes(self):
        torch.manual_seed(42)
        x, graph = torch.randn(4, 8), torch.zeros(4, 4)
        for kind in ('gnn', 'atc_linear'):
            model = SeverityModel(8, kind).eval()
            pred = model(x, graph, torch.tensor([[0, 3], [3, 0]]))
            torch.testing.assert_close(pred[0], pred[1])
            self.assertTrue(torch.isfinite(pred).all())

    def test_encoder_returns_vectors_used_by_the_decoder(self):
        torch.manual_seed(7)
        model = SeverityModel(8).eval()
        x, graph, pairs = torch.randn(4, 8), torch.eye(4), torch.tensor([[0, 1], [2, 3]])
        embeddings = model.encode(x, graph)
        self.assertEqual(embeddings.shape, (4, 64))
        a, b = embeddings[pairs[:, 0]], embeddings[pairs[:, 1]]
        direct = model.decoder(torch.cat((a * b, torch.abs(a-b)), dim=1))
        torch.testing.assert_close(model(x, graph, pairs), direct)

    def test_known_macro_f1_and_invalid_pairs(self):
        result = score([0, 1, 2, 3], [0, 0, 0, 0])
        self.assertAlmostEqual(result['macro_f1'], .1)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            encode_pairs([dict(drug_a_id=a, drug_b_id=b, severity='minor') for a, b in [('a', 'b'), ('b', 'a')]], {'a': 0, 'b': 1})

    def test_train_without_test_files_predict_reload_and_evaluate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, output = root / 'data', root / 'output'
            data.mkdir()
            drugs = [dict(drug_id=str(i), drug_name=str(i), atc_codes=f'N{i % 3:02d}BA01') for i in range(16)]
            rows = [dict(drug_a_id=str(a), drug_b_id=str(b), severity=CLASSES[(a + b) % 4])
                    for a in range(16) for b in range(a+1, 16)]
            write_csv(data / 'drugs.csv', drugs, ['drug_id', 'drug_name', 'atc_codes'])
            write_csv(data / 'train.csv', rows, ['drug_a_id', 'drug_b_id', 'severity'])
            write_csv(data / 'brand_to_drug.csv', [dict(brand_id=f'b{i}', drug_id=str(i)) for i in range(16)], ['brand_id', 'drug_id'])
            first = fit(data, output, seeds=(42,), epochs=2)
            second = fit(data, root / 'repeat', seeds=(42,), epochs=2)
            self.assertEqual(first, second)
            inputs = root / 'inputs.jsonl'
            inputs.write_text(json.dumps(dict(pair_id='p1', drug_a='b0', drug_b='b1')) + '\n')
            predictions = root / 'predictions.jsonl'
            predict(data, output / 'model.pt', inputs, predictions)
            prediction = json.loads(predictions.read_text())
            self.assertEqual(prediction['pair_id'], 'p1')
            self.assertIn(prediction['severity'], CLASSES)
            labels = root / 'labels.csv'
            write_csv(labels, [dict(pair_id='p1', severity=prediction['severity'], leaderboard='private')], ['pair_id', 'severity', 'leaderboard'])
            metrics = evaluate(labels, predictions, root / 'metrics.json', bootstrap=10)
            self.assertEqual(metrics['private']['accuracy'], 1)
            predictions.write_text(predictions.read_text() * 2)
            with self.assertRaisesRegex(ValueError, 'exactly once'):
                evaluate(labels, predictions, root / 'bad.json')
