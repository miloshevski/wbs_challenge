"""Look up source-reported ingredient interactions for two mapped registry rows.

This is a graph/database inspection utility, not a patient-specific safety decision.
"""
import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_pair(db, first, second):
    db.row_factory = sqlite3.Row
    products = {}
    for product_id in (first, second):
        row = db.execute('SELECT * FROM products WHERE product_id=?', (product_id,)).fetchone()
        if row is None:
            raise ValueError(f'Unknown product ID: {product_id}. Use --search to find IDs.')
        products[product_id] = dict(row)
    first_components = [dict(row) for row in db.execute('SELECT * FROM product_ingredients WHERE product_id=?', (first,))]
    second_components = [dict(row) for row in db.execute('SELECT * FROM product_ingredients WHERE product_id=?', (second,))]
    first_ids = {row['ddinter_id'] for row in first_components if row['accepted']}
    second_ids = {row['ddinter_id'] for row in second_components if row['accepted']}
    records = {}
    for a in first_ids:
        for b in second_ids:
            if a == b:
                continue
            canonical_a, canonical_b = sorted((a, b))
            for interaction in db.execute('SELECT * FROM registry_interactions WHERE drug_a_id=? AND drug_b_id=?', (canonical_a, canonical_b)):
                record = dict(interaction)
                record['candidate_studies'] = [dict(row) for row in db.execute('''
                    SELECT nct_id,study_url,link_basis,review_status,supports_interaction,supports_source_severity
                    FROM study_pair_evidence WHERE pair_id=? ORDER BY nct_id''', (record['pair_id'],))]
                records[record['pair_id']] = record
    return {'product_a': products[first], 'product_b': products[second],
            'product_a_components': first_components, 'product_b_components': second_components,
            'mapping_complete_for_both': all(products[pid]['mapping_coverage'] == 'Complete' for pid in (first, second)),
            'source_reported_interactions': list(records.values()),
            'shared_ddinter_identity_candidates': sorted(first_ids & second_ids),
            'status': 'source_reported_interactions_found' if records else 'no_record_found_in_downloaded_sources',
            'interpretation': 'Source-level lookup only. Study links require review. Missing mappings or interaction records do not establish safety.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('product_a', nargs='?')
    parser.add_argument('product_b', nargs='?')
    parser.add_argument('--search', help='Search product names or ingredient descriptions; returns at most 50 rows')
    args = parser.parse_args()
    path = ROOT / 'data/intermediate/medication_kg.sqlite'
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        if args.search:
            term = args.search.casefold()
            rows = [dict(row) for row in db.execute('''SELECT product_id,latin_name,cyrillic_name,
                generic_name_multiple,strength,pharmacy_form,mapping_coverage FROM products ORDER BY product_id''')
                    if any(term in str(value).casefold() for value in row)]
            print(json.dumps({'total_matches': len(rows), 'products': rows[:50]}, indent=2, ensure_ascii=False))
        elif args.product_a and args.product_b:
            print(json.dumps(check_pair(db, args.product_a, args.product_b), indent=2, ensure_ascii=False))
        else:
            parser.error('Provide two product IDs, or --search TEXT')
