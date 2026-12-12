"""Build a broader ingredient graph for product exploration, separate from the benchmark."""
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.gnn_dataset import CLASSES, read_csv, write_csv


def component_identity(row):
    """Identify a substance without claiming its product route is validated."""
    if row['parse_status'].endswith('requires_review'):
        return ''
    if row['accepted'] == '1':
        return row['ddinter_id']
    candidates = [v for v in row['candidate_ids'].split('|') if v]
    return candidates[0] if len(candidates) == 1 else ''


def build(source, benchmark, output):
    output.mkdir(parents=True, exist_ok=True)
    products = read_csv(source / 'ddi_product_mapping.csv')
    components = read_csv(source / 'ddi_product_ingredients.csv')
    observations = read_csv(source / 'ddi_interactions.csv')
    names = {r[k + '_id']: r[k + '_name'] for r in observations for k in ('drug_a', 'drug_b')}
    products_by_id = {p['product_id']: p for p in products}
    resolved, atcs, grouped = [], defaultdict(set), defaultdict(list)
    for row in components:
        drug_id = component_identity(row)
        if drug_id not in names:
            drug_id = ''
        item = dict(brand_id=row['product_id'], component_index=row['component_index'],
                    ingredient=row['ingredient_label'], drug_id=drug_id,
                    mapping_basis='accepted_product_mapping' if row['accepted'] == '1' else
                                  'unique_identity_candidate_route_unverified' if drug_id else 'unresolved',
                    route=row['product_route'], parse_status=row['parse_status'])
        resolved.append(item)
        grouped[item['brand_id']].append(item)
        p = products_by_id[row['product_id']]
        if drug_id and p['component_count'] == '1' and p['code']:
            atcs[drug_id].add(p['code'])
    ids = {r['drug_id'] for r in resolved if r['drug_id']}
    # Protect the existing challenge holdout without opening its labels.
    brand_ids = {r['brand_id']: r['drug_id'] for r in read_csv(benchmark / 'brand_to_drug.csv')}
    held_out = set()
    for line in (benchmark / 'test_input.jsonl').read_text().splitlines():
        row = json.loads(line)
        held_out.add(tuple(sorted((brand_ids[row['drug_a']], brand_ids[row['drug_b']]))))
    # UI evidence is a separate artifact, never a feature or training input.
    evidence = [r for r in observations if r['drug_a_id'] in ids and r['drug_b_id'] in ids
                and tuple(sorted((r['drug_a_id'], r['drug_b_id']))) not in held_out]
    write_csv(output / 'source_evidence.csv', evidence,
              ['drug_a_id', 'drug_b_id', 'severity', 'source_files', 'source_record_count', 'severity_conflict'])
    write_csv(output / 'protected_pairs.csv', [dict(drug_a_id=a, drug_b_id=b) for a, b in sorted(held_out)],
              ['drug_a_id', 'drug_b_id'])
    known, neighbors, by_file = set(), defaultdict(set), defaultdict(lambda: defaultdict(set))
    train = []
    for row in observations:
        a, b = sorted((row['drug_a_id'], row['drug_b_id']))
        known.add((a, b))
        for x, y in ((a, b), (b, a)):
            neighbors[x].add(y)
            for filename in row['source_files'].split('|'):
                by_file[x][filename].add(y)
        if a in ids and b in ids and a != b and (a, b) not in held_out and row['severity'].lower() in CLASSES[1:]:
            train.append(dict(drug_a_id=a, drug_b_id=b, severity=row['severity'].lower()))
    complete = sorted(d for d in ids if neighbors[d] and any(s == neighbors[d] for s in by_file[d].values()))
    candidates = [p for p in itertools.combinations(complete, 2) if p not in known and p not in held_out]
    negatives = random.Random(2026).sample(candidates, min(len(train), len(candidates)))
    train.extend(dict(drug_a_id=a, drug_b_id=b, severity='none_documented') for a, b in negatives)
    train.sort(key=lambda r: (r['drug_a_id'], r['drug_b_id']))
    write_csv(output / 'train.csv', train, ['drug_a_id', 'drug_b_id', 'severity'])
    write_csv(output / 'drugs.csv', [dict(drug_id=d, drug_name=names[d], atc_codes='|'.join(sorted(atcs[d])))
                                   for d in sorted(ids)], ['drug_id', 'drug_name', 'atc_codes'])
    write_csv(output / 'registry_all.csv', products, ['product_id', 'latin_name', 'cyrillic_name',
              'generic_name_multiple', 'code', 'strength', 'pharmacy_form', 'component_count', 'route_context', 'mapping_coverage'])
    write_csv(output / 'product_components.csv', resolved, ['brand_id', 'component_index', 'ingredient',
              'drug_id', 'mapping_basis', 'route', 'parse_status'])
    brands = []
    for p in products:
        cs = grouped[p['product_id']]
        if len(cs) == 1 and cs[0]['drug_id']:
            brands.append(dict(brand_id=p['product_id'], brand_latin=p['latin_name'],
                               brand_cyrillic=p['cyrillic_name'], drug_id=cs[0]['drug_id']))
    write_csv(output / 'brand_to_drug.csv', brands, ['brand_id', 'brand_latin', 'brand_cyrillic', 'drug_id'])
    manifest = dict(drugs=len(ids), products=len(products), components=len(resolved),
                    fully_resolved_products=sum(all(c['drug_id'] for c in cs) for cs in grouped.values()),
                    partially_resolved_products=sum(any(c['drug_id'] for c in cs) and not all(c['drug_id'] for c in cs) for cs in grouped.values()),
                    class_counts=dict(Counter(r['severity'] for r in train)),
                    protected_benchmark_pairs=len(held_out), benchmark_pair_overlap=0,
                    input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [source / 'ddi_product_mapping.csv', source / 'ddi_product_ingredients.csv', source / 'ddi_interactions.csv']})
    assert not held_out & {(r['drug_a_id'], r['drug_b_id']) for r in train}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, default=Path('data/gnn_challenge'))
    parser.add_argument('--output', type=Path, default=Path('data/gnn_products'))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.benchmark, args.output), indent=2))
