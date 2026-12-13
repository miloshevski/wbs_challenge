"""Container entrypoint for the challenge reference solution (GraphSAGE, docs/challenge_spec.md §8).

    python -m scripts.gnn_container --data /data --input /data/test_input.jsonl --output /output/predictions.jsonl

Reads only the public release files in --data (drugs.csv, brand_to_drug.csv, train.csv), trains the fixed
three-seed ensemble (about 15 s on one CPU core, deterministic) unless --model points to a saved
gnn_model.pt, and writes one {"pair_id", "severity"} JSON object per input pair. Needs no network access and
never reads hidden labels. Brands are resolved by brand_a_id/brand_b_id; if those are absent, by a Latin brand
name that maps to exactly one drug.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.gnn_reference import (CLASS_INDEX, CONFIG, GraphSAGEClassifier, node_features, normalized_adjacency,
                                   stratified_holdout, train_one, with_degree)

CLASSES = ('none_documented', 'minor', 'moderate', 'major')


def load_release(data):
    data = Path(data)
    drugs = pd.read_csv(data / 'drugs.csv', dtype=str, keep_default_na=False)
    brands = pd.read_csv(data / 'brand_to_drug.csv', dtype=str, keep_default_na=False)
    train = pd.read_csv(data / 'train.csv', dtype=str, keep_default_na=False)
    registry_path = data / 'registry.csv'
    names = {}
    if registry_path.exists():
        registry = pd.read_csv(registry_path, dtype=str, keep_default_na=False).merge(brands[['brand_id', 'drug_id']], on='brand_id')
        for name, group in registry.groupby(registry.brand_latin.str.casefold()):
            if group.drug_id.nunique() == 1:
                names[name] = group.drug_id.iloc[0]
    return drugs, dict(zip(brands.brand_id, brands.drug_id)), names, train


def resolve(record, brand_drug, names, side):
    brand = record.get(f'brand_{side}_id')
    if brand in brand_drug:
        return brand_drug[brand]
    name = str(record.get(f'drug_{side}', '')).casefold()
    if name in names:
        return names[name]
    raise ValueError(f"pair {record.get('pair_id')}: cannot resolve medicine {side!r} "
                     f"(brand_{side}_id={brand!r}, drug_{side}={record.get(f'drug_{side}')!r})")


def ensemble_probabilities(drugs, train, pair_a, pair_b, model_path=None, config=CONFIG):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    drug_ids = list(drugs.drug_id)
    index = {d: i for i, d in enumerate(drug_ids)}
    atc = {d: [c for c in codes.split('|') if c] for d, codes in zip(drugs.drug_id, drugs.atc_codes)}
    x_base, vocabulary = node_features(drug_ids, atc, config['atc_lengths'])
    pairs = np.array([[index[a], index[b]] for a, b in zip(train.drug_a_id, train.drug_b_id)])
    labels = train.severity.map(CLASS_INDEX).to_numpy()
    graded = labels != CLASS_INDEX['none_documented']
    adjacency, degree = normalized_adjacency(pairs[graded], len(drug_ids))
    features = with_degree(x_base, degree)
    a = torch.tensor([index[d] for d in pair_a])
    b = torch.tensor([index[d] for d in pair_b])
    models = []
    if model_path:
        artifact = torch.load(model_path, map_location='cpu', weights_only=True)
        if artifact['drug_ids'] != drug_ids or artifact['vocabulary'] != vocabulary:
            raise ValueError('Model artifact does not match the release files')
        for state in artifact['state_dicts']:
            model = GraphSAGEClassifier(artifact['input_dim'], config['hidden'], len(CLASSES), config['dropout'])
            model.load_state_dict(state)
            models.append(model)
    else:
        val_mask = stratified_holdout(labels, config['validation_fraction'], np.random.default_rng(config['split_seed']))
        for seed in config['seeds']:
            model, score, epoch = train_one(seed, x_base, pairs, labels, ~val_mask, val_mask, len(drug_ids), config)
            print(f'seed {seed}: validation macro-F1 {score:.4f} (epoch {epoch})', file=sys.stderr, flush=True)
            models.append(model)
    probabilities = []
    with torch.no_grad():
        for model in models:
            model.eval()
            probabilities.append(torch.softmax(model(features, adjacency, a, b), dim=1).numpy())
    return np.mean(probabilities, axis=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default='/data', help='Directory with the public release files')
    parser.add_argument('--input', help='Input JSONL (default: <data>/test_input.jsonl)')
    parser.add_argument('--output', default='/output/predictions.jsonl')
    parser.add_argument('--model', help='Optional saved gnn_model.pt; otherwise the ensemble is trained')
    args = parser.parse_args(argv)
    drugs, brand_drug, names, train = load_release(args.data)
    input_path = Path(args.input) if args.input else Path(args.data) / 'test_input.jsonl'
    records = [json.loads(line) for line in input_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records:
        raise SystemExit('Input file has no pairs')
    pair_a = [resolve(r, brand_drug, names, 'a') for r in records]
    pair_b = [resolve(r, brand_drug, names, 'b') for r in records]
    probabilities = ensemble_probabilities(drugs, train, pair_a, pair_b, args.model)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for record, row in zip(records, probabilities):
            handle.write(json.dumps({'pair_id': record['pair_id'], 'severity': CLASSES[int(row.argmax())]}) + '\n')
    print(f'wrote {len(records)} predictions to {output}', file=sys.stderr)


if __name__ == '__main__':
    main()
