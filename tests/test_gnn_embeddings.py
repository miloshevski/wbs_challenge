import unittest
try:
    import numpy as np
    from webapp.gnn_embeddings import project_embeddings
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Install GNN dependencies')
class EmbeddingProjectionTests(unittest.TestCase):
    def test_three_dimensional_pca_preserves_distances_for_rank_three(self):
        vectors = np.array([[1., 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0]])
        result = project_embeddings(vectors)
        coords = np.array(result['coordinates'])
        self.assertEqual(coords.shape, (4, 3))
        np.testing.assert_allclose(coords.mean(0), 0, atol=1e-12)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(np.linalg.norm(vectors[i]-vectors[j]), np.linalg.norm(coords[i]-coords[j]))
        self.assertAlmostEqual(result['retained_variance'], 1)
        self.assertEqual(result, project_embeddings(vectors))

    def test_high_dimensional_neighbors_are_not_projected_neighbors(self):
        vectors = np.random.default_rng(42).normal(size=(20, 64))
        result = project_embeddings(vectors)
        self.assertEqual(result['dimensions'], 64)
        self.assertLess(result['retained_variance'], 1)
        for i, neighbors in enumerate(result['nearest']):
            distances = np.linalg.norm(vectors-vectors[i], axis=1)
            distances[i] = np.inf
            self.assertEqual([j for j, _ in neighbors], np.argsort(distances, kind='stable')[:5].tolist())

    def test_degenerate_and_invalid_embeddings(self):
        result = project_embeddings(np.ones((2, 64)))
        self.assertEqual(result['coordinates'], [[0.,0.,0.], [0.,0.,0.]])
        self.assertEqual(result['retained_variance'], 0)
        for value in ([], [[float('nan')]], [1,2,3]):
            with self.assertRaises(ValueError):
                project_embeddings(value)
