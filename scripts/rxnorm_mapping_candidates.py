"""List registry ingredients that NLM RxNorm could link to a DDInter drug (review candidates only).

Uses the cached RxNav data (scripts/download_rxnav.py). A registry ingredient name and a DDInter name
are linked when both resolve by exact name to the same RxNorm ingredient (IN), or when the registry name
resolves to a precise ingredient (PIN, a salt/ester form) whose RxNorm-related IN is that ingredient.

Nothing here changes accepted mappings: the project currently forbids salt stripping, and route or
formulation conflicts are not resolved by identity. Output: data/processed/rxnorm_mapping_candidates.csv.
"""
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_rxnav(path):
    records = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        records[record['query'].casefold()] = record
    return records


def ingredient_of(record):
    """Return (set of IN RxCUIs, relation) for an exact-name RxNav record, or (set(), reason)."""
    if not record or not record['rxcuis']:
        return set(), 'no_rxnorm_concept'
    if len(record['rxcuis']) > 1:
        return set(), 'ambiguous_rxnorm_name'
    concept = record['concepts'][0]
    if concept.get('tty') == 'IN':
        return {concept['rxcui']}, 'same_rxnorm_ingredient'
    if concept.get('tty') == 'PIN':
        return {c['rxcui'] for c in concept.get('related', []) if c['tty'] == 'IN'}, 'rxnorm_precise_ingredient_of'
    return set(), f"rxnorm_tty_{concept.get('tty')}"


def build(root=ROOT):
    rxnav = load_rxnav(root / 'data/raw/rxnav/rxnav_identity.jsonl')
    kg = sqlite3.connect((root / 'data/intermediate/medication_kg.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    drugs = pd.read_sql('SELECT drug_id, drug_name, source_route FROM drugs', kg)
    components = pd.read_sql('''SELECT product_id, component_index, ingredient_label, normalized_ingredient, product_route,
        match_status, match_evidence FROM product_ingredients
        WHERE accepted=0 AND parse_status != 'complex_description_requires_review' ''', kg)
    kg.close()
    by_ingredient = defaultdict(set)
    names = dict(zip(drugs.drug_id, drugs.drug_name))
    for drug in drugs.itertuples():
        ins, relation = ingredient_of(rxnav.get(drug.drug_name.casefold()))
        if relation == 'same_rxnorm_ingredient' and drug.source_route == 'unspecified':
            for rxcui in ins:
                by_ingredient[rxcui].add(drug.drug_id)
    rows = []
    for component in components.itertuples():
        record = rxnav.get(component.normalized_ingredient.casefold())
        ins, relation = ingredient_of(record)
        hits = sorted(set().union(*(by_ingredient[i] for i in ins))) if ins else []
        if len(hits) != 1:
            continue
        concept = record['concepts'][0]
        rows.append({'product_id': component.product_id, 'component_index': component.component_index,
                     'ingredient_label': component.ingredient_label, 'product_route': component.product_route,
                     'current_match_status': component.match_status, 'current_reason': component.match_evidence,
                     'candidate_ddinter_id': hits[0], 'candidate_ddinter_name': names[hits[0]],
                     'rxnorm_relation': relation, 'rxnorm_concept': f"{concept['rxcui']} {concept['name']} ({concept['tty']})",
                     'rxnorm_ingredient_rxcuis': '|'.join(sorted(ins)), 'evidence_url': record['lookup_url'],
                     'blocked_by_route_or_formulation': component.match_evidence != 'no_identity_candidate',
                     'review_status': 'pending'})
    candidates = pd.DataFrame(rows)
    out = root / 'data/processed/rxnorm_mapping_candidates.csv'
    candidates.to_csv(out, index=False)
    summary = {'candidate_components': len(candidates),
               'products_touched': int(candidates.product_id.nunique()) if len(candidates) else 0,
               'by_current_reason_and_relation': {f'{k[0]} / {k[1]}': v for k, v in Counter(
                   zip(candidates.current_reason, candidates.rxnorm_relation)).items()} if len(candidates) else {},
               'note': ('Review candidates only. Route/formulation rows already had an identity candidate; RxNorm '
                        'does not resolve route conflicts. Salt (PIN) links require changing the no-salt rule.')}
    (root / 'reports/rxnorm_mapping_candidates.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    build()
