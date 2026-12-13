import unittest

import numpy as np
import torch

from scripts.gnn_reference import (CLASS_INDEX, CONFIG, GraphSAGEClassifier, node_features, normalized_adjacency,
                                   stratified_holdout, train_one, with_degree)


class GraphPartsTests(unittest.TestCase):
    def test_node_features_use_atc_prefix_levels(self):
        x, vocabulary = node_features(['A', 'B'], {'A': ['N02BA01'], 'B': ['N02BE01', 'B01AC06']}, [1, 3, 4, 5])
        self.assertEqual(vocabulary, ['B', 'B01', 'B01A', 'B01AC', 'N', 'N02', 'N02B', 'N02BA', 'N02BE'])
        self.assertEqual(x[0].tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 0])
        self.assertEqual(x[1].sum(), 8)

    def test_mean_adjacency_rows_sum_to_one(self):
        adjacency, degree = normalized_adjacency(np.array([[0, 1], [0, 2]]), 4)
        dense = adjacency.to_dense().numpy()
        np.testing.assert_allclose(dense.sum(axis=1), [1, 1, 1, 0])
        self.assertEqual(degree.tolist(), [2, 1, 1, 0])
        empty, zero = normalized_adjacency(np.zeros((0, 2), dtype=int), 3)
        self.assertEqual(empty.to_dense().abs().sum().item(), 0)

    def test_decoder_is_symmetric(self):
        torch.manual_seed(0)
        model = GraphSAGEClassifier(5, 8, 4, dropout=0.0).eval()
        adjacency, degree = normalized_adjacency(np.array([[0, 1], [1, 2], [2, 3]]), 4)
        x = with_degree(np.random.default_rng(0).random((4, 4)).astype(np.float32), degree)
        a, b = torch.tensor([0, 1]), torch.tensor([3, 2])
        with torch.no_grad():
            torch.testing.assert_close(model(x, adjacency, a, b), model(x, adjacency, b, a))

    def test_stratified_holdout_keeps_every_class(self):
        labels = np.array([0] * 50 + [1] * 10 + [2] * 30 + [3] * 10)
        mask = stratified_holdout(labels, 0.1, np.random.default_rng(0))
        self.assertEqual(np.bincount(labels[mask]).tolist(), [5, 1, 3, 1])


class TrainingTests(unittest.TestCase):
    def test_training_learns_structured_toy_graph(self):
        # Two communities: pairs inside a community are 'major', across communities 'none_documented'.
        rng = np.random.default_rng(1)
        n = 40
        community = np.array([0] * 20 + [1] * 20)
        pairs, labels = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.35:
                    pairs.append([i, j])
                    labels.append(CLASS_INDEX['major'] if community[i] == community[j] else CLASS_INDEX['none_documented'])
        pairs, labels = np.array(pairs), np.array(labels)
        x = np.eye(2, dtype=np.float32)[community]
        val = stratified_holdout(labels, 0.2, np.random.default_rng(2))
        config = {**CONFIG, 'epochs': 60, 'patience': 60}
        model, score, epoch = train_one(5, x, pairs, labels, ~val, val, n, config)
        self.assertGreater(score, 0.9)  # macro over the two present classes
        self.assertLessEqual(epoch, 60)


if __name__ == '__main__':
    unittest.main()
