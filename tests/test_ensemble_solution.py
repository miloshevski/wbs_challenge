import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch not installed (requirements-gnn.txt)')
class EnsembleSolutionTests(unittest.TestCase):
    def setUp(self):
        from tests.test_gnn_webapp import make_release
        self.tmp = tempfile.TemporaryDirectory()
        make_release(Path(self.tmp.name) / 'release')
        self.public = Path(self.tmp.name) / 'release/public'

    def tearDown(self):
        self.tmp.cleanup()

    def test_container_mode_averages_both_models_deterministically(self):
        import scripts.gnn_reference as sage
        import scripts.rgcn_solution as rgcn
        from scripts.ensemble_solution import main
        saved = dict(sage.CONFIG), dict(rgcn.CONFIG)
        sage.CONFIG.update({'epochs': 2, 'patience': 1, 'seeds': [1]})
        rgcn.CONFIG.update({'epochs': 2, 'min_epochs': 1, 'patience': 1, 'seeds': [1]})
        outputs = [Path(self.tmp.name) / f'o{i}.jsonl' for i in (1, 2)]
        try:
            for out in outputs:
                main(['--data', str(self.public), '--output', str(out)])
        finally:
            for config, original in zip((sage.CONFIG, rgcn.CONFIG), saved):
                config.clear()
                config.update(original)
        rows = [json.loads(line) for line in outputs[0].read_text().splitlines()]
        self.assertEqual([r['pair_id'] for r in rows], ['p00001'])
        self.assertIn(rows[0]['severity'], ('none_documented', 'minor', 'moderate', 'major'))
        self.assertEqual(outputs[0].read_bytes(), outputs[1].read_bytes())


if __name__ == '__main__':
    unittest.main()
