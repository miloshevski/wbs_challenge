"""Show documented records and model-estimated signals for two registry products.

Research output only: model signals are not documented interactions and a low or missing
signal never means a combination is safe. Run `make risk` first.
"""
import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    return db


def check(kg, risk, first, second):
    components = {}
    for product in (first, second):
        rows = kg.execute('SELECT ingredient_label, ddinter_id, accepted FROM product_ingredients WHERE product_id=?',
                          (product,)).fetchall()
        if not rows:
            raise ValueError(f'Unknown or unparsed product ID: {product}')
        components[product] = [dict(row) for row in rows]
    ids = {product: sorted({c['ddinter_id'] for c in items if c['accepted']}) for product, items in components.items()}
    signals, missing = [], []
    for a in ids[first]:
        for b in ids[second]:
            if a == b:
                continue
            low, high = sorted((a, b))
            row = risk.execute('SELECT * FROM registry_pair_signals WHERE drug_a_id=? AND drug_b_id=?', (low, high)).fetchone()
            if row is None:
                missing.append(f'{low}|{high}')
            else:
                signals.append(dict(row))
    signals.sort(key=lambda r: -r['interaction_signal'])
    return {'product_a': first, 'product_b': second,
            'unmapped_components': {p: [c['ingredient_label'] for c in items if not c['accepted']]
                                    for p, items in components.items()},
            'pair_signals': signals, 'pairs_without_profiles': missing,
            'interpretation': ('interaction_signal and major_if_interacting are model estimates from label side-effect '
                               'profiles. They are not documented interactions or probabilities of harm. Missing '
                               'profiles, unmapped components or low signals never establish safety.')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('product_a')
    parser.add_argument('product_b')
    args = parser.parse_args()
    with connect(ROOT / 'data/intermediate/medication_kg.sqlite') as kg, \
            connect(ROOT / 'data/intermediate/interaction_risk.sqlite') as risk:
        print(json.dumps(check(kg, risk, args.product_a, args.product_b), indent=2, ensure_ascii=False))
