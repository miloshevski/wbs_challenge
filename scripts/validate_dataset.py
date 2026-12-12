"""Check relational integrity and label eligibility after building the dataset."""
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate():
    with sqlite3.connect(ROOT / 'data/intermediate/integration.sqlite') as db:
        checks = {
            'one_match_record_per_product': '''SELECT COUNT(*) FROM (SELECT product_id FROM matches GROUP BY product_id HAVING COUNT(*)<>1)''',
            'all_products_have_match_record': '''SELECT COUNT(*) FROM products p LEFT JOIN matches m USING(product_id) WHERE m.product_id IS NULL''',
            'accepted_matches_reference_known_drugs': '''SELECT COUNT(*) FROM matches m LEFT JOIN drug_names n USING(stitch_flat_id) WHERE m.accepted=1 AND n.stitch_flat_id IS NULL''',
            'ambiguous_or_unmatched_never_accepted': '''SELECT COUNT(*) FROM matches WHERE accepted=1 AND match_status IN ('Ambiguous match','Unmatched')''',
            'accepted_requires_full_ingredient_evidence': '''SELECT COUNT(*) FROM matches WHERE accepted=1 AND match_evidence NOT IN ('full_ingredient_key_and_atc','full_ingredient_key_only','documented_ingredient_alias_and_atc')''',
            'unique_drug_effect_keys': '''SELECT COUNT(*) FROM (SELECT stitch_flat_id,stitch_stereo_id,effect_umls_id FROM drug_effects GROUP BY 1,2,3 HAVING COUNT(*)>1)''',
            'valid_target_classes': '''SELECT COUNT(*) FROM frequency_targets WHERE frequency_class IS NULL OR frequency_class NOT BETWEEN 1 AND 5''',
            'targets_have_no_unknown_or_conflicting_nonplacebo_observations': '''SELECT COUNT(*) FROM frequency_targets t JOIN frequencies_raw f USING(stitch_flat_id,stitch_stereo_id,effect_umls_id) WHERE f.meddra_type='PT' AND f.placebo='' AND (f.frequency_class IS NULL OR f.frequency_class<>t.frequency_class)''',
        }
        results = {name: db.execute(query).fetchone()[0] == 0 for name, query in checks.items()}
        results['sqlite_integrity'] = db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        stats = {
            'product_effect_pairs_with_any_nonplacebo_frequency': db.execute('''SELECT COUNT(*) FROM product_effects p WHERE EXISTS (SELECT 1 FROM frequencies_raw f WHERE f.stitch_flat_id=p.stitch_flat_id AND f.stitch_stereo_id=p.stitch_stereo_id AND f.effect_umls_id=p.effect_umls_id AND f.meddra_type='PT' AND f.placebo='')''').fetchone()[0],
            'product_effect_pairs_with_at_least_one_usable_nonplacebo_observation': db.execute('''SELECT COUNT(*) FROM product_effects p WHERE EXISTS (SELECT 1 FROM frequencies_raw f WHERE f.stitch_flat_id=p.stitch_flat_id AND f.stitch_stereo_id=p.stitch_stereo_id AND f.effect_umls_id=p.effect_umls_id AND f.meddra_type='PT' AND f.placebo='' AND f.frequency_class IS NOT NULL)''').fetchone()[0],
            'product_effect_pairs_with_consistent_target': db.execute('SELECT COUNT(*) FROM product_effects p JOIN frequency_targets t USING(stitch_flat_id,stitch_stereo_id,effect_umls_id)').fetchone()[0],
            'invalid_frequency_bounds_rows': db.execute("SELECT source_row, frequency_original,frequency_lower,frequency_upper FROM frequencies_raw WHERE frequency_class_reason='invalid_bounds'").fetchall(),
        }
    report = {'checks': results, 'additional_statistics': stats}
    (ROOT / 'reports/validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not all(results.values()):
        raise SystemExit('Dataset validation failed')


if __name__ == '__main__':
    validate()
