import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from scripts.gnn_dataset import CLASSES, write_csv
    from scripts.gnn_severity import SeverityModel
    from webapp.gnn_server import Predictor, create_server


@unittest.skipIf(torch is None, 'Install requirements-gnn.txt to run GNN UI tests')
class GNNUIBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.model = root / 'model.pt'
        torch.manual_seed(7)
        self.network = SeverityModel(3).eval()
        torch.save(dict(drug_ids=['a', 'b'], classes=list(CLASSES), features=torch.ones(2, 3),
                        graph=torch.zeros(2, 2), models=[dict(kind='gnn', state=self.network.state_dict())]), self.model)
        write_csv(root / 'drugs.csv', [dict(drug_id=d, drug_name=d, atc_codes='N01') for d in ('a', 'b')], ['drug_id', 'drug_name', 'atc_codes'])
        write_csv(root / 'brand_to_drug.csv', [dict(brand_id=i, drug_id=d, brand_latin=i, brand_cyrillic='лек')
                  for i, d in [('A', 'a'), ('B', 'b'), ('A2', 'a')]], ['brand_id', 'drug_id', 'brand_latin', 'brand_cyrillic'])
        self.predictor = Predictor(root, self.model)

    def test_matches_checkpoint_and_is_symmetric(self):
        result = self.predictor.predict('A', 'B')
        with torch.inference_mode():
            expected = self.network(torch.ones(2, 3), torch.zeros(2, 2), torch.tensor([[0, 1]])).softmax(1)[0]
        torch.testing.assert_close(torch.tensor(list(result['scores'].values())), expected)
        self.assertEqual(result['scores'], self.predictor.predict('B', 'A')['scores'])
        self.assertAlmostEqual(sum(result['scores'].values()), 1, places=6)
        self.assertIn(result['severity'], CLASSES)
        self.assertEqual(len(self.predictor.catalog()['medicines']), 3)

    def test_rejects_unmapped_and_same_ingredient_brands(self):
        for a, b in [('A', 'unknown'), ('A', 'A'), ('A', 'A2'), (None, 'B'), ([], 'B')]:
            with self.assertRaises(ValueError):
                self.predictor.predict(a, b)

    def test_full_registry_includes_unsupported_combinations(self):
        root = Path(self.temp.name)
        registry = root / 'registry_all.csv'
        write_csv(registry, [dict(product_id='HOT', latin_name='TYLOL HOT', cyrillic_name='ТИЛОЛ ХОТ',
                    generic_name_multiple='paracetamol, chlorpheniramine, pseudoephedrine',
                    code='N02BE51', component_count='3', route_context='unknown')],
                  ['product_id', 'latin_name', 'cyrillic_name', 'generic_name_multiple', 'code', 'component_count', 'route_context'])
        predictor = Predictor(root, self.model)
        catalog = predictor.catalog()
        self.assertEqual(len(catalog['medicines']), 4)
        self.assertTrue(catalog['full_registry'])
        self.assertEqual(catalog['supported_count'], 3)
        hot = next(m for m in catalog['medicines'] if m['brand_id'] == 'HOT')
        self.assertFalse(hot['supported'])
        self.assertIn('Combination', hot['unavailable_reason'])
        self.assertIn('unknown', hot['unavailable_reason'])
        with self.assertRaisesRegex(ValueError, 'Prediction unavailable'):
            predictor.predict('HOT', 'B')
        graph = predictor.neighborhood('HOT', 'B')
        self.assertTrue(any(n['kind'] == 'unsupported' for n in graph['nodes']))
        self.assertFalse(any(e['kind'] == 'query' for e in graph['edges']))

    def test_neighborhood_is_from_checkpoint_graph(self):
        self.predictor.graph = torch.tensor([[0., 1.], [1., 0.]])
        graph = self.predictor.neighborhood('A', '')
        nodes = {n['id']: n for n in graph['nodes']}
        self.assertEqual(graph['total_neighbors'], 1)
        self.assertFalse(nodes['b']['selected'])
        self.assertIn(dict(source='a', target='b', kind='training'), graph['edges'])
        self.assertIn(dict(source='brand:A', target='a', kind='mapping'), graph['edges'])
        graph = self.predictor.neighborhood('A', 'B')
        self.assertIn(dict(source='a', target='b', kind='query'), graph['edges'])
        self.assertEqual(self.predictor.neighborhood('', '')['nodes'], [])
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            self.predictor.neighborhood('missing', '')

    def test_http_validation_and_api(self):
        server = create_server(self.predictor, port=0)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}'
        with urlopen(base + '/api/medicines') as response:
            self.assertEqual(len(json.load(response)['medicines']), 3)
        for path, content_type in [('/', 'text/html'), ('/app.js', 'text/javascript'), ('/style.css', 'text/css')]:
            with urlopen(base + path) as response:
                self.assertTrue(response.headers['Content-Type'].startswith(content_type))
                self.assertTrue(response.read())
        with urlopen(Request(base + '/api/graph', data=b'{"medicine_a":"A","medicine_b":"B"}')) as response:
            self.assertTrue(json.load(response)['nodes'])
        def request(body):
            return Request(base + '/api/predict', data=body, headers={'Content-Type': 'application/json'})
        with urlopen(request(b'{"medicine_a":"A","medicine_b":"B"}')) as response:
            self.assertIn(json.load(response)['severity'], CLASSES)
        for body in (b'[]', b'{', b'{"medicine_a":"A","medicine_b":"A2"}'):
            with self.assertRaises(HTTPError) as caught:
                urlopen(request(body))
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
        with self.assertRaises(HTTPError) as caught:
            urlopen(request(b' ' * 4097))
        self.assertEqual(caught.exception.code, 413)
        caught.exception.close()
        with self.assertRaises(HTTPError) as caught:
            urlopen(base + '/../../reports/gnn/model.pt')
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()
