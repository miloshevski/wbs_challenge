"""Build an independent, audited severity challenge snapshot from local exports."""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ('none_documented', 'minor', 'moderate', 'major')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def split_pairs(rows, fraction, seed, minimum=3):
    """Stratify while retaining training coverage; never duplicate a pair."""
    rng = random.Random(seed)
    degree = Counter(d for r in rows for d in (r['drug_a_id'], r['drug_b_id']))
    held = set()
    for label in CLASSES:
        indices = [i for i, r in enumerate(rows) if r['severity'] == label]
        rng.shuffle(indices)
        target = round(len(indices) * fraction)
        count = 0
        for i in indices:
            if count == target:
                break
            a, b = rows[i]['drug_a_id'], rows[i]['drug_b_id']
            if degree[a] > minimum and degree[b] > minimum:
                held.add(i)
                degree[a] -= 1
                degree[b] -= 1
                count += 1
        if count != target:
            raise ValueError(f'Cannot satisfy coverage and stratification for {label}')
    return ([r for i, r in enumerate(rows) if i not in held],
            [r for i, r in enumerate(rows) if i in held])


def build(source, output, seed=2026):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = [source / 'ddi_product_mapping.csv', source / 'ddi_product_ingredients.csv',
             source / 'ddi_interactions.csv']
    products, ingredients, interactions = map(read_csv, paths)
    eligible = {r['product_id']: r for r in products if r['mapping_coverage'] == 'Complete'
                and r['route_context'] == 'systemic' and r['component_count'] == '1'}
    write_csv(output / 'registry_all.csv', products,
              ['product_id', 'latin_name', 'cyrillic_name', 'generic_name_multiple', 'code',
               'strength', 'pharmacy_form', 'component_count', 'route_context', 'mapping_coverage'])
    brands, drugs, atcs = [], {}, defaultdict(set)
    names = {r[k + '_id']: r[k + '_name'] for r in interactions for k in ('drug_a', 'drug_b')}
    for r in ingredients:
        if r['product_id'] not in eligible or r['accepted'] != '1' or r['source_route'] != 'unspecified':
            continue
        p, d = eligible[r['product_id']], r['ddinter_id']
        brands.append(dict(brand_id=p['product_id'], brand_latin=p['latin_name'],
                           brand_cyrillic=p['cyrillic_name'], drug_id=d))
        drugs[d] = names.get(d, r['ingredient_label'])
        if p['code']:
            atcs[d].add(p['code'])
    # Listing completeness uses ALL source records, including non-eligible nodes
    # and Unknown levels. A complete node has one file covering its entire list.
    neighbors, by_file = defaultdict(set), defaultdict(lambda: defaultdict(set))
    known, rows = set(), []
    for r in interactions:
        a, b = sorted((r['drug_a_id'], r['drug_b_id']))
        if a == b:
            continue
        for x, y in ((a, b), (b, a)):
            neighbors[x].add(y)
            for filename in r['source_files'].split('|'):
                by_file[x][filename].add(y)
        if a in drugs and b in drugs:
            if (a, b) in known:
                raise ValueError('Duplicate ingredient pair in source export')
            known.add((a, b))
            label = r['severity'].lower()
            if label in CLASSES[1:]:
                rows.append(dict(drug_a_id=a, drug_b_id=b, severity=label))
            elif label != 'unknown':
                raise ValueError(f'Unsupported source severity: {label}')
    complete = sorted(d for d in drugs if neighbors[d] and
                      any(s == neighbors[d] for s in by_file[d].values()))
    candidates = [p for p in itertools.combinations(complete, 2) if p not in known]
    rng = random.Random(seed)
    if len(candidates) < len(rows):
        raise ValueError('Insufficient coverage-controlled negative pairs')
    rows += [dict(drug_a_id=a, drug_b_id=b, severity='none_documented')
             for a, b in rng.sample(candidates, len(rows))]
    rows.sort(key=lambda r: (r['drug_a_id'], r['drug_b_id']))
    train, test = split_pairs(rows, .2, seed)
    train_pairs = {(r['drug_a_id'], r['drug_b_id']) for r in train}
    assert not train_pairs & {(r['drug_a_id'], r['drug_b_id']) for r in test}
    degree = Counter(d for r in train for d in (r['drug_a_id'], r['drug_b_id']))
    assert all(degree[r[k]] >= 3 for r in test for k in ('drug_a_id', 'drug_b_id'))
    for label in CLASSES:
        assert abs(sum(r['severity'] == label for r in train) / len(train) -
                   sum(r['severity'] == label for r in test) / len(test)) <= .01
    write_csv(output / 'drugs.csv', [dict(drug_id=d, drug_name=drugs[d], atc_codes='|'.join(sorted(atcs[d])))
                                    for d in sorted(drugs)], ['drug_id', 'drug_name', 'atc_codes'])
    write_csv(output / 'brand_to_drug.csv', brands, ['brand_id', 'brand_latin', 'brand_cyrillic', 'drug_id'])
    fields = ['drug_a_id', 'drug_b_id', 'severity']
    write_csv(output / 'train.csv', train, fields)
    grouped = defaultdict(list)
    for b in brands:
        grouped[b['drug_id']].append(b)
    # Public/private allocation is independent of graph coverage repair.
    public = set()
    for label in CLASSES:
        indices = [i for i, r in enumerate(test) if r['severity'] == label]
        rng.shuffle(indices)
        public.update(indices[:round(.3 * len(indices))])
    labels, inputs = [], []
    for i, r in enumerate(test):
        pair_id = f'p{i + 1:05d}'
        labels.append(dict(pair_id=pair_id, **r, leaderboard='public' if i in public else 'private'))
        inputs.append(dict(pair_id=pair_id, drug_a=rng.choice(grouped[r['drug_a_id']])['brand_id'],
                           drug_b=rng.choice(grouped[r['drug_b_id']])['brand_id']))
    write_csv(output / 'test_labels.csv', labels, ['pair_id', *fields, 'leaderboard'])
    with (output / 'test_input.jsonl').open('w') as f:
        for r in inputs:
            f.write(json.dumps(r) + '\n')
    manifest = dict(seed=seed, drugs=len(drugs), brands=len(brands), listing_complete=len(complete),
                    negative_candidates=len(candidates), train_counts=dict(Counter(r['severity'] for r in train)),
                    test_counts=dict(Counter(r['severity'] for r in test)),
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                    output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(output.iterdir()) if p.suffix in ('.csv', '.jsonl')},
                    pair_overlap=0, minimum_test_node_train_pairs=min(degree[r[k]] for r in test
                                                                 for k in ('drug_a_id', 'drug_b_id')))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/gnn_challenge'))
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.seed), indent=2))
