"""Local medicine-pair UI backed by the frozen Codex GraphSAGE ensemble.

Run: .venv/bin/python -m webapp.gnn_server --port 8766
"""
import argparse
import hashlib
import json
import logging
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch

from scripts.gnn_dataset import CLASSES, read_csv
from scripts.gnn_severity import SeverityModel

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / 'gnn_static'
INTERPRETATION = ('Research model estimate, not a source-confirmed interaction or clinical advice. '
                  'none_documented means no record in the reference source, not that a combination is safe. '
                  'Class scores are not calibrated probabilities of harm.')


class Predictor:
    def __init__(self, data, model_path):
        data, model_path = Path(data), Path(model_path)
        torch.set_num_threads(2)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if checkpoint['classes'] != list(CLASSES):
            raise ValueError('Checkpoint class order does not match this application')
        self.index = {drug: i for i, drug in enumerate(checkpoint['drug_ids'])}
        self.features, self.graph = checkpoint['features'], checkpoint['graph']
        if len(self.index) != len(self.features) or self.graph.shape != (len(self.index), len(self.index)):
            raise ValueError('Checkpoint node dimensions do not match')
        drugs = {r['drug_id']: r for r in read_csv(data / 'drugs.csv')}
        if set(drugs) != set(self.index):
            raise ValueError('Drug metadata does not match the checkpoint nodes')
        self.medicines = {}
        for row in read_csv(data / 'brand_to_drug.csv'):
            if row['drug_id'] not in self.index or row['brand_id'] in self.medicines:
                raise ValueError('Brand mapping has duplicate IDs or unknown drugs')
            drug = drugs[row['drug_id']]
            self.medicines[row['brand_id']] = dict(
                brand_id=row['brand_id'], name=row.get('brand_latin') or row['brand_id'],
                cyrillic=row.get('brand_cyrillic', ''), drug_id=row['drug_id'],
                ingredient=drug['drug_name'], atc_codes=drug['atc_codes'])
        self.models = []
        for entry in checkpoint['models']:
            if entry['kind'] == 'gnn':
                model = SeverityModel(self.features.shape[1], 'gnn')
                model.load_state_dict(entry['state'])
                self.models.append(model.eval())
        if not self.models:
            raise ValueError('Checkpoint contains no GraphSAGE models')
        self.model_id = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

    def catalog(self):
        return dict(medicines=sorted(self.medicines.values(), key=lambda r: (r['name'].casefold(), r['brand_id'])),
                    model=dict(name='GraphSAGE', ensemble_size=len(self.models), id=self.model_id),
                    interpretation=INTERPRETATION)

    def predict(self, a, b):
        if not isinstance(a, str) or not isinstance(b, str) or a not in self.medicines or b not in self.medicines:
            raise ValueError('Select two medicines from the available list')
        left, right = self.medicines[a], self.medicines[b]
        if left['drug_id'] == right['drug_id']:
            raise ValueError('Select medicines with different active ingredients; this model does not support self-pairs')
        pairs = torch.tensor([[self.index[left['drug_id']], self.index[right['drug_id']]]], dtype=torch.long)
        with torch.inference_mode():
            probabilities = torch.stack([model(self.features, self.graph, pairs).softmax(1)
                                         for model in self.models]).mean(0)[0].tolist()
        if not all(math.isfinite(p) for p in probabilities):
            raise RuntimeError('Model returned invalid scores')
        label = CLASSES[max(range(4), key=probabilities.__getitem__)]
        return dict(severity=label, scores=dict(zip(CLASSES, probabilities)),
                    medicines=[left, right], model_id=self.model_id, interpretation=INTERPRETATION)


class Handler(BaseHTTPRequestHandler):
    predictor = None

    def send_payload(self, status, payload, content_type='application/json; charset=utf-8'):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/medicines':
            return self.send_payload(200, self.predictor.catalog())
        files = {'/': ('index.html', 'text/html; charset=utf-8'),
                 '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                 '/style.css': ('style.css', 'text/css; charset=utf-8')}
        if path not in files or not (STATIC / files[path][0]).is_file():
            return self.send_payload(404, {'error': 'Not found'})
        name, content_type = files[path]
        self.send_payload(200, (STATIC / name).read_bytes(), content_type)

    def do_POST(self):
        if urlsplit(self.path).path != '/api/predict':
            return self.send_payload(404, {'error': 'Not found'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 1 or length > 4096:
                return self.send_payload(413, {'error': 'Request body must be between 1 and 4096 bytes'})
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('Request must be a JSON object')
            result = self.predictor.predict(payload.get('medicine_a'), payload.get('medicine_b'))
        except (ValueError, UnicodeError) as error:
            return self.send_payload(400, {'error': str(error)})
        except Exception:
            logging.exception('Prediction failed')
            return self.send_payload(500, {'error': 'Prediction failed. See the server log for details.'})
        self.send_payload(200, result)


def create_server(predictor, host='127.0.0.1', port=8766):
    handler = type('GNNHandler', (Handler,), {'predictor': predictor})
    return ThreadingHTTPServer((host, port), handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/gnn_challenge')
    parser.add_argument('--model', type=Path, default=ROOT / 'reports/gnn/model.pt')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    try:
        predictor = Predictor(args.data, args.model)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f'Cannot load the GNN: {error}\nBuild the challenge snapshot and run scripts/gnn_severity.py train first.\n')
    with create_server(predictor, port=args.port) as server:
        print(f'Codex GNN UI: http://127.0.0.1:{server.server_port}/ (Ctrl+C to stop)', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
