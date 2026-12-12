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
from webapp.gnn_evidence import SourceEvidence
from webapp.gnn_embeddings import project_embeddings

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / 'gnn_static'
INTERPRETATION = ('Research model estimate, not a source-confirmed interaction or clinical advice. '
                  'none_documented means no record in the reference source, not that a combination is safe. '
                  'Class scores are not calibrated probabilities of harm.')


class Predictor:
    def __init__(self, data, model_path, registry=None):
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
        registry = Path(registry) if registry else data / 'registry_all.csv'
        self.full_registry = registry.is_file()
        if self.full_registry:
            for row in read_csv(registry):
                brand_id = row['product_id']
                if brand_id in self.medicines:
                    self.medicines[brand_id].update(strength=row.get('strength', ''), form=row.get('pharmacy_form', ''))
                    continue
                reasons = []
                if int(row.get('component_count') or 0) != 1:
                    reasons.append('Combination or complex product: the frozen model supports single ingredients only.')
                if row.get('route_context') != 'systemic':
                    reasons.append(f"Registry route is {row.get('route_context') or 'unknown'}; model eligibility requires a systemic route.")
                if not reasons:
                    reasons.append('No eligible ingredient node in the frozen model for this product.')
                self.medicines[brand_id] = dict(brand_id=brand_id, name=row['latin_name'].strip(),
                    cyrillic=row.get('cyrillic_name', ''), drug_id=None,
                    ingredient=row.get('generic_name_multiple', '').strip(), atc_codes=row.get('code', ''),
                    strength=row.get('strength', ''), form=row.get('pharmacy_form', ''),
                    unavailable_reason=' '.join(reasons))
        components_path = data / 'product_components.csv'
        components_by_brand = {}
        if components_path.is_file():
            for component in read_csv(components_path):
                components_by_brand.setdefault(component['brand_id'], []).append(component)
        for item in self.medicines.values():
            components = components_by_brand.get(item['brand_id'])
            if components is None:
                components = [dict(ingredient=item['ingredient'], drug_id=item['drug_id'] or '',
                                   mapping_basis='benchmark_mapping' if item['drug_id'] else 'unresolved',
                                   route='systemic' if item['drug_id'] else 'unknown')]
            for component in components:
                component['supported'] = component['drug_id'] in self.index
            item['components'] = components
            item['supported'] = all(c['supported'] for c in components)
            item['can_assess'] = any(c['supported'] for c in components)
            item['coverage'] = f"{sum(c['supported'] for c in components)}/{len(components)} ingredients mapped"
            if not item['supported']:
                missing = ', '.join(c['ingredient'] for c in components if not c['supported'])
                item['unavailable_reason'] = 'No unambiguous model ingredient for: ' + missing
            else:
                item.pop('unavailable_reason', None)
        self.drugs = drugs
        self.models = []
        self.encoder_seeds = []
        for entry in checkpoint['models']:
            if entry['kind'] == 'gnn':
                model = SeverityModel(self.features.shape[1], 'gnn')
                model.load_state_dict(entry['state'])
                self.models.append(model.eval())
                self.encoder_seeds.append(entry.get('seed', len(self.models)))
        if not self.models:
            raise ValueError('Checkpoint contains no GraphSAGE models')
        self.model_id = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
        self.evidence = SourceEvidence(data)
        self.embedding_spaces = []
        ids = list(self.index)
        for model, seed in zip(self.models, self.encoder_seeds):
            with torch.inference_mode():
                vectors = model.encode(self.features, self.graph).numpy()
            projection = project_embeddings(vectors)
            points = []
            for i, drug_id in enumerate(ids):
                drug = drugs[drug_id]
                points.append(dict(id=drug_id, name=drug['drug_name'], atc_codes=drug['atc_codes'],
                    group=drug['atc_codes'][:1] or 'Unclassified', position=projection['coordinates'][i],
                    degree=int((self.graph[i] > 0).sum()),
                    neighbors=[dict(id=ids[j], name=drugs[ids[j]]['drug_name'], distance=distance)
                               for j, distance in projection['nearest'][i]]))
            self.embedding_spaces.append(dict(seed=seed, points=points, method='PCA',
                dimensions=projection['dimensions'], explained_variance_ratio=projection['explained_variance_ratio'],
                retained_variance=projection['retained_variance']))

    def catalog(self):
        return dict(medicines=sorted(self.medicines.values(), key=lambda r: (r['name'].casefold(), r['brand_id'])),
                    model=dict(name='GraphSAGE', ensemble_size=len(self.models), id=self.model_id),
                    full_registry=self.full_registry, supported_count=sum(m['supported'] for m in self.medicines.values()),
                    interpretation=INTERPRETATION)

    def neighborhood(self, a, b, focus_id=None, limit=10):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit not in (10, 25, 50):
            raise ValueError('Neighbor limit must be 10, 25 or 50')
        if focus_id is not None and (not isinstance(focus_id, str) or focus_id not in self.index):
            raise ValueError('Unknown focus ingredient')
        selected = []
        for value in (a, b):
            if value in (None, ''):
                continue
            if not isinstance(value, str) or value not in self.medicines:
                raise ValueError('Unknown medicine ID')
            if value not in selected:
                selected.append(value)
        nodes, edges, focus = {}, [], []
        for brand_id in selected:
            m = self.medicines[brand_id]
            product = 'brand:' + brand_id
            nodes[product] = dict(id=product, label=m['name'], kind='product', detail=m.get('strength', ''), selected=True)
            for i, component in enumerate(m['components']):
                ingredient = component['drug_id'] if component['supported'] else f'unsupported:{brand_id}:{i}'
                nodes[ingredient] = dict(id=ingredient, label=component['ingredient'],
                    kind='drug' if component['supported'] else 'unsupported', selected=True,
                    detail=component['mapping_basis'] + '; route: ' + component.get('route', 'unknown'))
                edges.append(dict(source=product, target=ingredient, kind='mapping'))
                if component['supported'] and ingredient not in focus:
                    focus.append(ingredient)
        if focus_id and focus_id not in focus:
            focus.append(focus_id)
            nodes[focus_id] = dict(id=focus_id, label=self.drugs[focus_id]['drug_name'], kind='drug',
                                  selected=True, detail='Exploring training neighbors of this ingredient')
        neighbors = {}
        ids = list(self.index)
        for drug in focus:
            for i in torch.nonzero(self.graph[self.index[drug]] > 0).flatten().tolist():
                neighbor = ids[i]
                if neighbor not in focus:
                    neighbors[neighbor] = neighbors.get(neighbor, 0) + 1
        shown = sorted(neighbors, key=lambda d: (-neighbors[d], d))[:limit]
        for drug in shown:
            nodes[drug] = dict(id=drug, label=self.drugs[drug]['drug_name'], kind='drug', selected=False,
                               detail='Neighbor connected by a graded training pair')
        for drug in focus:
            for neighbor in shown:
                if self.graph[self.index[drug], self.index[neighbor]] > 0:
                    edges.append(dict(source=drug, target=neighbor, kind='training'))
        query_pairs = set()
        if len(selected) == 2:
            for left in self.medicines[selected[0]]['components']:
                for right in self.medicines[selected[1]]['components']:
                    if left['supported'] and right['supported'] and left['drug_id'] != right['drug_id']:
                        query_pairs.add(tuple(sorted((left['drug_id'], right['drug_id']))))
        for a, b in sorted(query_pairs):
            edges.append(dict(source=a, target=b, kind='query'))
        return dict(nodes=list(nodes.values()), edges=edges, total_neighbors=len(neighbors),
                    shown_neighbors=len(shown), focus_id=focus_id, limit=limit,
                    note='Training graph context, not an explanation or proof of the prediction. Edges do not include hidden test labels.')

    def predict(self, a, b):
        if not isinstance(a, str) or not isinstance(b, str) or a not in self.medicines or b not in self.medicines:
            raise ValueError('Select two medicines from the available list')
        left, right = self.medicines[a], self.medicines[b]
        cross_pairs, missing, shared, source_evidence = [], [], [], []
        for lc in left['components']:
            for rc in right['components']:
                item = dict(ingredient_a=lc['ingredient'], ingredient_b=rc['ingredient'],
                            drug_a_id=lc['drug_id'], drug_b_id=rc['drug_id'])
                source_evidence.append(dict(**item, evidence=self.evidence.lookup(lc['drug_id'], rc['drug_id'])))
                if not lc['supported'] or not rc['supported']:
                    missing.append(dict(**item, reason='Unresolved or unavailable ingredient mapping'))
                elif lc['drug_id'] == rc['drug_id']:
                    shared.append(dict(**item, reason='Shared ingredient: duplicate exposure and dose are not modeled'))
                else:
                    cross_pairs.append(item)
        results = []
        if cross_pairs:
            pairs = torch.tensor([[self.index[p['drug_a_id']], self.index[p['drug_b_id']]]
                                  for p in cross_pairs], dtype=torch.long)
            with torch.inference_mode():
                probabilities = torch.stack([model(self.features, self.graph, pairs).softmax(1)
                                             for model in self.models]).mean(0).tolist()
            for item, values in zip(cross_pairs, probabilities):
                if not all(math.isfinite(p) for p in values):
                    raise RuntimeError('Model returned invalid scores')
                label = CLASSES[max(range(4), key=values.__getitem__)]
                results.append(dict(**item, severity=label, scores=dict(zip(CLASSES, values))))
        worst = max(results, key=lambda p: CLASSES.index(p['severity'])) if results else None
        status = 'complete' if results and not missing and not shared else 'partial' if results else 'unavailable'
        warnings = []
        for medicine in (left, right):
            routes = {c.get('route', 'unknown') for c in medicine['components']}
            if routes != {'systemic'}:
                warnings.append(medicine['name'] + ': ingredient-level extrapolation; product route/formulation is not validated.')
        if len(left['components']) > 1 or len(right['components']) > 1:
            warnings.append('Combination-product aggregation is exploratory and has not been validated by the single-ingredient benchmark.')
        if missing or shared:
            warnings.append('Incomplete assessment: the highest assessed severity is not an overall severity for these products.')
        return dict(status=status, severity=worst['severity'] if worst and status == 'complete' else None,
                    highest_assessed_severity=worst['severity'] if worst else None,
                    scores=worst['scores'] if worst else {}, ingredient_pairs=results,
                    unassessed_pairs=missing, shared_ingredients=shared, warnings=warnings,
                    source_evidence=source_evidence,
                    coverage=dict(total_pairs=len(left['components']) * len(right['components']),
                                  predicted_pairs=len(results), unmapped_pairs=len(missing),
                                  shared_pairs=len(shared),
                                  source_statuses={s: sum(p['evidence']['status'] == s for p in source_evidence)
                                                   for s in sorted({p['evidence']['status'] for p in source_evidence})}),
                    assessed_pairs=len(results), total_pairs=len(left['components']) * len(right['components']),
                    aggregation='Highest predicted severity across distinct cross-product ingredient pairs. Scores refer only to the pair driving that maximum.',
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
        if path == '/api/embeddings':
            return self.send_payload(200, dict(model_id=self.predictor.model_id,
                spaces=self.predictor.embedding_spaces,
                note='Each space belongs to one trained encoder. Independently trained embeddings are not averaged. PCA projection distances are approximate; proximity is not interaction severity.'))
        files = {'/': ('index.html', 'text/html; charset=utf-8'),
                 '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                 '/ui-utils.mjs': ('ui-utils.mjs', 'text/javascript; charset=utf-8'),
                 '/embedding-viewer.mjs': ('embedding-viewer.mjs', 'text/javascript; charset=utf-8'),
                 '/embedding-math.mjs': ('embedding-math.mjs', 'text/javascript; charset=utf-8'),
                 '/style.css': ('style.css', 'text/css; charset=utf-8')}
        if path not in files or not (STATIC / files[path][0]).is_file():
            return self.send_payload(404, {'error': 'Not found'})
        name, content_type = files[path]
        self.send_payload(200, (STATIC / name).read_bytes(), content_type)

    def do_POST(self):
        endpoint = urlsplit(self.path).path
        if endpoint not in ('/api/predict', '/api/graph'):
            return self.send_payload(404, {'error': 'Not found'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 1 or length > 4096:
                return self.send_payload(413, {'error': 'Request body must be between 1 and 4096 bytes'})
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('Request must be a JSON object')
            if endpoint == '/api/predict':
                result = self.predictor.predict(payload.get('medicine_a'), payload.get('medicine_b'))
            else:
                result = self.predictor.neighborhood(payload.get('medicine_a'), payload.get('medicine_b'),
                                                     payload.get('focus_id'), payload.get('limit', 10))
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
    product_ready = (ROOT / 'data/gnn_products/drugs.csv').is_file() and (ROOT / 'reports/gnn_products/model.pt').is_file()
    parser.add_argument('--data', type=Path, default=ROOT / ('data/gnn_products' if product_ready else 'data/gnn_challenge'))
    parser.add_argument('--model', type=Path, default=ROOT / ('reports/gnn_products/model.pt' if product_ready else 'reports/gnn/model.pt'))
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--registry', type=Path, help='Optional full registry mapping CSV')
    args = parser.parse_args()
    try:
        predictor = Predictor(args.data, args.model, args.registry)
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
