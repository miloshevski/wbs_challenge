import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch not installed (requirements-gnn.txt)')
class ContainerEntrypointTests(unittest.TestCase):
    def setUp(self):
        from tests.test_gnn_webapp import make_release
        self.tmp = tempfile.TemporaryDirectory()
        self.release = Path(self.tmp.name) / 'release'
        make_release(self.release)
        self.public = self.release / 'public'

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, records, model=True):
        from scripts.gnn_container import main
        input_path = Path(self.tmp.name) / 'input.jsonl'
        input_path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
        output = Path(self.tmp.name) / 'out/predictions.jsonl'
        args = ['--data', str(self.public), '--input', str(input_path), '--output', str(output)]
        if model:
            args += ['--model', str(self.release / 'reference/gnn_model.pt')]
        main(args)
        return [json.loads(line) for line in output.read_text().splitlines()]

    def test_predicts_by_brand_id_and_unique_brand_name(self):
        predictions = self.run_main([
            {'pair_id': 'p1', 'drug_a': 'ALPHIN', 'drug_b': 'DELTA', 'brand_a_id': 'B1', 'brand_b_id': 'B4'},
            {'pair_id': 'p2', 'drug_a': 'betax', 'drug_b': 'GAMMOL'},  # names only, case-insensitive
        ])
        self.assertEqual([p['pair_id'] for p in predictions], ['p1', 'p2'])
        self.assertTrue(all(p['severity'] in ('none_documented', 'minor', 'moderate', 'major') for p in predictions))
        self.assertTrue(all(set(p) == {'pair_id', 'severity'} for p in predictions))

    def test_trains_when_no_model_given(self):
        predictions = self.run_main([{'pair_id': 'p1', 'drug_a': 'ALPHIN', 'drug_b': 'GAMMOL'}], model=False)
        self.assertEqual(len(predictions), 1)

    def test_unknown_medicine_fails_loudly(self):
        with self.assertRaises(ValueError):
            self.run_main([{'pair_id': 'p1', 'drug_a': 'NOPE', 'drug_b': 'GAMMOL'}])


if __name__ == '__main__':
    unittest.main()
