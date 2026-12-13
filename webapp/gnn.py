"""Interactive predictions from the challenge GraphSAGE reference (scripts/gnn_reference.py).

Loads the saved ensemble (data/challenge/<release>/reference/gnn_model.pt) and the public release files,
rebuilds the inference graph from train.csv, and predicts the severity class for any two eligible brands.
Model predictions are research estimates; `none_documented` never means safe. Hidden test labels are never read.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ('none_documented', 'minor', 'moderate', 'major')
NOTE = ('Model estimate from the challenge GraphSAGE reference, trained on public DDInter-derived labels for '
        'listing-complete drugs. It is not a documented interaction and not a probability of harm; '
        'none_documented means no record, never "safe". Research use only.')


def _casefold(value):
    return '' if value is None or (isinstance(value, float) and np.isnan(value)) else str(value).casefold()


class GNNPredictor:
    def __init__(self, challenge_dir, reports_dir=None):
        import torch  # optional dependency (requirements-gnn.txt)
        from scripts.gnn_reference import GraphSAGEClassifier, node_features, normalized_adjacency, with_degree

        self.torch = torch
        directory = Path(challenge_dir)
        public = directory / 'public'
        artifact = torch.load(directory / 'reference/gnn_model.pt', map_location='cpu', weights_only=True)
        self.config = artifact['config']
        self.drug_ids = artifact['drug_ids']
        self.index = {d: i for i, d in enumerate(self.drug_ids)}
        drugs = pd.read_csv(public / 'drugs.csv', dtype=str, keep_default_na=False)
        if list(drugs.drug_id) != self.drug_ids:
            raise ValueError('Model artifact does not match drugs.csv; retrain with scripts/gnn_reference.py')
        self.drugs = drugs.set_index('drug_id')
        registry = pd.read_csv(public / 'registry.csv', dtype=str, keep_default_na=False)
        mapping = pd.read_csv(public / 'brand_to_drug.csv', dtype=str, keep_default_na=False)
        self.brands = registry.merge(mapping[['brand_id', 'drug_id', 'drug_name']], on='brand_id')
        self.brand_drug = dict(zip(self.brands.brand_id, self.brands.drug_id))
        self.train = pd.read_csv(public / 'train.csv', dtype=str, keep_default_na=False)
        self.train_label = {tuple(sorted((a, b))): s for a, b, s in
                            zip(self.train.drug_a_id, self.train.drug_b_id, self.train.severity)}
        tests = pd.read_json(public / 'test_input.jsonl', lines=True, dtype=str)
        self.test_pairs = {tuple(sorted((self.brand_drug[a], self.brand_drug[b])))
                           for a, b in zip(tests.brand_a_id, tests.brand_b_id)}
        graded = self.train[self.train.severity != 'none_documented']
        self.neighbors = defaultdict(set)
        for a, b in zip(graded.drug_a_id, graded.drug_b_id):
            self.neighbors[a].add(b)
            self.neighbors[b].add(a)
        self.degree = Counter(graded.drug_a_id) + Counter(graded.drug_b_id)

        atc = {d: [c for c in codes.split('|') if c] for d, codes in zip(drugs.drug_id, drugs.atc_codes)}
        x_base, vocabulary = node_features(self.drug_ids, atc, self.config['atc_lengths'])
        if vocabulary != artifact['vocabulary']:
            raise ValueError('ATC feature vocabulary differs from the trained model')
        edges = np.array([[self.index[a], self.index[b]] for a, b in zip(graded.drug_a_id, graded.drug_b_id)])
        adjacency, degree = normalized_adjacency(edges, len(self.drug_ids))
        features = with_degree(x_base, degree)
        self.models, self.embeddings = [], []
        for state in artifact['state_dicts']:
            model = GraphSAGEClassifier(artifact['input_dim'], self.config['hidden'], len(CLASSES), self.config['dropout'])
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                self.embeddings.append(model.encode(features, adjacency))
            self.models.append(model)
        self.metrics = self._metrics(reports_dir)

    @staticmethod
    def _metrics(reports_dir):
        if reports_dir is None:
            return None
        path = Path(reports_dir) / 'challenge_gnn_reference.json'
        if not path.exists():
            return None
        report = json.loads(path.read_text())
        test = report.get('test', {})
        return {'validation_macro_f1_mean': report.get('validation_macro_f1_mean'),
                'private_macro_f1': test.get('private', {}).get('macro_f1'),
                'private_macro_f1_95ci': test.get('private', {}).get('macro_f1_95ci'),
                'private_per_class_f1': {c: v.get('f1') for c, v in test.get('private', {}).get('per_class', {}).items()}}

    # ------------------------------------------------------------------ queries
    def status(self):
        return {'available': True, 'drugs': len(self.drug_ids), 'brands': int(self.brands.brand_id.nunique()),
                'training_pairs': len(self.train), 'seeds': len(self.models), 'metrics': self.metrics,
                'classes': list(CLASSES), 'note': NOTE}

    def search(self, query, limit=20):
        term = _casefold(query).strip()
        if len(term) < 2:
            return {'query': query, 'total_matches': 0, 'products': []}
        frame = self.brands
        haystack = (frame.brand_latin.map(_casefold) + ' ' + frame.brand_cyrillic.map(_casefold) + ' ' +
                    frame.drug_name.map(_casefold) + ' ' + frame.atc_code.map(_casefold) + ' ' + frame.brand_id.map(_casefold))
        hits = frame[haystack.str.contains(term, regex=False)].copy()
        hits['rank'] = np.where(hits.brand_latin.map(_casefold).str.startswith(term), 0,
                                np.where(hits.drug_name.map(_casefold).str.startswith(term), 1, 2))
        hits = hits.sort_values(['rank', 'brand_latin', 'strength', 'brand_id'])
        products = [{'product_id': r.brand_id, 'latin_name': r.brand_latin, 'cyrillic_name': r.brand_cyrillic,
                     'strength': r.strength, 'pharmacy_form': r.pharmaceutical_form, 'code': r.atc_code,
                     'generic_name_multiple': r.drug_name, 'mapping_coverage': 'Complete', 'drug_id': r.drug_id}
                    for r in hits.head(limit).itertuples()]
        return {'query': query, 'total_matches': len(hits), 'products': products}

    def _drug_summary(self, drug_id):
        row = self.drugs.loc[drug_id]
        return {'drug_id': drug_id, 'drug_name': row.drug_name, 'atc_codes': [c for c in row.atc_codes.split('|') if c],
                'training_interactions': int(self.degree.get(drug_id, 0)), 'brand_count': int(row.brand_count)}

    def predict(self, brand_a, brand_b):
        for brand in (brand_a, brand_b):
            if brand not in self.brand_drug:
                raise KeyError(f'Brand {brand} is not part of the challenge release (single-ingredient, systemic, '
                               'completely mapped, listing-complete drugs only).')
        drug_a, drug_b = self.brand_drug[brand_a], self.brand_drug[brand_b]
        brands = {b: self.brands[self.brands.brand_id == b].iloc[0] for b in (brand_a, brand_b)}
        result = {'brand_a': {'brand_id': brand_a, 'latin_name': brands[brand_a].brand_latin, 'strength': brands[brand_a].strength},
                  'brand_b': {'brand_id': brand_b, 'latin_name': brands[brand_b].brand_latin, 'strength': brands[brand_b].strength},
                  'drug_a': self._drug_summary(drug_a), 'drug_b': self._drug_summary(drug_b), 'note': NOTE,
                  'metrics': self.metrics}
        if drug_a == drug_b:
            result.update(same_drug=True, prediction=None, probabilities=None, pair_status='same_ingredient',
                          pair_status_text='Both brands contain the same active ingredient: possible duplication. '
                                           'The model does not predict interactions of a drug with itself.')
            return result
        torch = self.torch
        a, b = torch.tensor([self.index[drug_a]]), torch.tensor([self.index[drug_b]])
        per_seed = []
        with torch.no_grad():
            for model, h in zip(self.models, self.embeddings):
                ha, hb = h[a], h[b]
                logits = model.decoder(torch.cat([ha * hb, (ha - hb).abs()], dim=1))
                per_seed.append(torch.softmax(logits, dim=1).numpy()[0])
        probabilities = np.mean(per_seed, axis=0)
        key = tuple(sorted((drug_a, drug_b)))
        if key in self.train_label:
            status, text = 'training_pair', f'This pair is in the public training data, labelled {self.train_label[key]}.'
        elif key in self.test_pairs:
            status, text = 'held_out_test_pair', 'This pair is a held-out challenge test pair; its label is hidden.'
        else:
            status, text = 'unseen_pair', 'This pair is not in the released training or test data.'
        shared = sorted(self.neighbors[drug_a] & self.neighbors[drug_b])
        result.update(same_drug=False, prediction=CLASSES[int(probabilities.argmax())],
                      probabilities={c: round(float(p), 4) for c, p in zip(CLASSES, probabilities)},
                      seed_agreement=len({int(np.argmax(p)) for p in per_seed}) == 1,
                      pair_status=status, pair_status_text=text,
                      training_label=self.train_label.get(key),
                      shared_training_neighbors={'count': len(shared),
                                                 'examples': [self.drugs.loc[d].drug_name for d in shared[:10]]})
        return result


def load_predictor(challenge_dir, reports_dir=None):
    """Return (predictor or None, reason)."""
    challenge_dir = Path(challenge_dir)
    if not (challenge_dir / 'reference/gnn_model.pt').exists():
        return None, f'No trained model at {challenge_dir}/reference/gnn_model.pt; run `make challenge-gnn`.'
    try:
        return GNNPredictor(challenge_dir, reports_dir), None
    except ImportError:
        return None, 'PyTorch is not installed; install requirements-gnn.txt to enable model predictions.'
