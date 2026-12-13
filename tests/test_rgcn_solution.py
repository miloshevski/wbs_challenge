import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch not installed (requirements-gnn.txt)')
class RGCNSolutionTests(unittest.TestCase):
    def setUp(self):
        from tests.test_gnn_webapp import make_release
        self.tmp = tempfile.TemporaryDirectory()
        make_release(Path(self.tmp.name) / 'release')
        self.public = Path(self.tmp.name) / 'release/public'

    def tearDown(self):
        self.tmp.cleanup()

    def test_atc_level3_uses_registry_then_drugs_then_placeholder(self):
        from scripts.rgcn_solution import PLACEHOLDER_ATC, drug_atc_level3
        drugs = pd.DataFrame({'drug_id': ['D1', 'D2', 'D3'], 'atc_codes': ['N02BA01', 'B01AC04|B01AC06', '/']})
        registry = pd.DataFrame({'brand_id': ['B1', 'B2', 'B3'], 'atc_code': ['N02BE01', 'N02BE01', 'N02BA01']})
        result = drug_atc_level3(drugs, {'B1': 'D1', 'B2': 'D1', 'B3': 'D1'}, registry)
        self.assertEqual(result, {'D1': 'N02B', 'D2': 'B01A', 'D3': PLACEHOLDER_ATC})

    def test_supervision_pairs_are_not_message_edges(self):
        from scripts.rgcn_solution import CLASS_INDEX, Graph
        graph = Graph(['D1', 'D2', 'D3'], {'D1': 'N02B', 'D2': 'B01A', 'D3': 'J02A'})
        a, b = torch.tensor([graph.drug_index['D1'], graph.drug_index['D2']]), torch.tensor([graph.drug_index['D2'], graph.drug_index['D3']])
        y = torch.tensor([CLASS_INDEX['major'], CLASS_INDEX['none_documented']])
        src, dst, rel = graph.edges(a[:0], b[:0], y[:0])
        self.assertEqual(len(src), 18)  # hierarchy only: 3 drugs x 3 levels x 2 directions
        src, dst, rel = graph.edges(a, b, y)
        pairs = set(zip(src.tolist(), dst.tolist()))
        self.assertIn((int(a[0]), int(b[0])), pairs)  # graded pair is a message edge, both directions
        self.assertIn((int(b[0]), int(a[0])), pairs)
        self.assertNotIn((int(a[1]), int(b[1])), pairs)  # none_documented never is
        self.assertEqual(len(src), 20)

    def test_layer_is_symmetric_mean_per_relation(self):
        from scripts.rgcn_solution import RGCNLayer
        torch.manual_seed(0)
        layer = RGCNLayer(4, 2, 2)
        x = torch.randn(3, 4)
        edges = (torch.tensor([0, 1]), torch.tensor([2, 2]), torch.tensor([0, 0]))
        out = layer(x, edges)
        weight = torch.einsum('rb,bio->rio', layer.comp, layer.basis)
        expected = ((x[0] + x[1]) / 2) @ weight[0] + x[2] @ layer.root + layer.bias
        self.assertTrue(torch.allclose(out[2], expected, atol=1e-6))
        self.assertTrue(torch.allclose(out[0], x[0] @ layer.root + layer.bias, atol=1e-6))  # no incoming edges

    def test_container_mode_writes_valid_deterministic_predictions(self):
        from scripts.rgcn_solution import main
        out1, out2 = Path(self.tmp.name) / 'o1.jsonl', Path(self.tmp.name) / 'o2.jsonl'
        config_patch = {'epochs': 3, 'min_epochs': 1, 'patience': 1, 'seeds': [1, 2]}
        import scripts.rgcn_solution as module
        saved = dict(module.CONFIG)
        module.CONFIG.update(config_patch)
        try:
            main(['--data', str(self.public), '--output', str(out1)])
            main(['--data', str(self.public), '--output', str(out2)])
        finally:
            module.CONFIG.clear()
            module.CONFIG.update(saved)
        rows = [json.loads(line) for line in out1.read_text().splitlines()]
        self.assertEqual(rows[0]['pair_id'], 'p00001')
        self.assertIn(rows[0]['severity'], ('none_documented', 'minor', 'moderate', 'major'))
        self.assertEqual(out1.read_bytes(), out2.read_bytes())

    def test_macro_f1_ignores_absent_classes(self):
        from scripts.rgcn_solution import macro_f1
        self.assertEqual(macro_f1(np.array([0, 0, 3]), np.array([0, 0, 3])), 1.0)


if __name__ == '__main__':
    unittest.main()
