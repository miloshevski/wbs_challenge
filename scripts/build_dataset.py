"""Rebuild local product/SIDER links and auditable frequency datasets."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SE = ['stitch_flat_id', 'stitch_stereo_id', 'label_umls_id', 'meddra_type', 'effect_umls_id', 'effect_name']
FREQ = SE[:3] + ['placebo', 'frequency_original', 'frequency_lower', 'frequency_upper'] + SE[3:]
IND = ['stitch_flat_id', 'label_umls_id', 'detection_method', 'label_name', 'meddra_type', 'indication_umls_id', 'indication_name']
ATC = re.compile(r'^[A-Z]\d{2}[A-Z]{2}\d{2}$')


def normalize(value):
    value = unicodedata.normalize('NFKD', value).casefold()
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', value)).strip()


def ingredient_key(value):
    # Do not strip salts or infer chemical equivalence. Commas can also be
    # descriptive; requiring equality of the complete set avoids partial joins.
    return '|'.join(sorted(normalize(x) for x in re.split(r'[,;+]', value) if normalize(x)))


def frequency_class(label, lower, upper):
    """Classify only ranges that unambiguously fit the requested bins."""
    if label.casefold() == 'postmarketing':
        return None, 'postmarketing_unknown'
    try:
        lo, hi = float(lower), float(upper)
    except (TypeError, ValueError):
        return None, 'invalid_bounds'
    if not 0 <= lo <= hi <= 1:
        return None, 'invalid_bounds'
    def bucket(x):
        return 1 + sum(x >= t for t in (0.0001, 0.001, 0.01, 0.1))
    # SIDER's named bands use upper endpoints as category cutoffs. Only
    # recognize bands whose actual bounds match the proposed target bins.
    named = {('very rare', 0., .0001): 1,
             ('uncommon', .001, .01): 3, ('infrequent', .001, .01): 3,
             ('very common', .1, 1.): 5, ('very frequent', .1, 1.): 5}
    if (label.casefold(), lo, hi) in named:
        return named[label.casefold(), lo, hi], 'named_band'
    if bucket(lo) == bucket(hi):
        return bucket(lo), 'exact_percentage' if lo == hi else 'within_one_class'
    return None, 'range_crosses_classes'


def read_tsv(path, columns):
    # All source files are headerless. Keep empty strings and identifiers intact.
    frame = pd.read_csv(path, sep='\t', header=None, dtype=str, keep_default_na=False)
    if len(frame.columns) != len(columns):
        raise ValueError(f'{path}: unexpected column count {len(frame.columns)}')
    frame.columns = columns
    frame.insert(0, 'source_row', range(1, len(frame) + 1))
    return frame


def export_query(db, path, query):
    cursor = db.execute(query)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow([x[0] for x in cursor.description])
        count = 0
        for row in cursor:
            writer.writerow(row)
            count += 1
    return count


def build(root=ROOT):
    processed, intermediate, reports = (root / x for x in ('data/processed', 'data/intermediate', 'reports'))
    for directory in (processed, intermediate, reports):
        directory.mkdir(parents=True, exist_ok=True)
    sources = {'products': 'data/raw/macedonian/lekovi.csv',
               'drug_names': 'data/raw/sider/drug_names.tsv',
               'drug_atc': 'data/raw/sider/drug_atc.tsv',
               'side_effects': 'data/raw/sider/meddra_all_se.tsv.gz',
               'frequencies': 'data/raw/sider/meddra_freq.tsv.gz',
               'indications': 'data/raw/sider/meddra_all_indications.tsv.gz',
               'documentation': 'docs/sider-format.txt'}
    manifest = {key: {'path': name, 'sha256': hashlib.sha256((root / name).read_bytes()).hexdigest(),
                      'bytes': (root / name).stat().st_size} for key, name in sources.items()}
    products = pd.read_csv(root / sources['products'], dtype=str, keep_default_na=False)
    products.insert(0, 'product_id', [f'MKROW{i:06d}' for i in range(1, len(products)+1)])
    products.insert(1, 'source_csv_row', range(2, len(products)+2))
    products['normalized_ingredients'] = products.generic_name_multiple.map(ingredient_key)
    products['atc_code'] = products.code.str.strip().str.upper()
    names = read_tsv(root / sources['drug_names'], ['stitch_flat_id', 'sider_name'])
    atcs = read_tsv(root / sources['drug_atc'], ['stitch_flat_id', 'atc_code'])
    se = read_tsv(root / sources['side_effects'], SE)
    frequencies = read_tsv(root / sources['frequencies'], FREQ)
    indications = read_tsv(root / sources['indications'], IND)
    alias_path = root / 'config/ingredient_aliases.json'
    alias_records = json.loads(alias_path.read_text())
    aliases = {ingredient_key(r['registry_ingredient']): ingredient_key(r['sider_ingredient']) for r in alias_records}
    manifest['ingredient_aliases'] = {'path': str(alias_path.relative_to(root)), 'sha256': hashlib.sha256(alias_path.read_bytes()).hexdigest(), 'bytes': alias_path.stat().st_size}
    classes = [frequency_class(*row) for row in frequencies[['frequency_original', 'frequency_lower', 'frequency_upper']].itertuples(index=False, name=None)]
    frequencies['frequency_class'] = pd.array([x[0] for x in classes], dtype='Int64')
    frequencies['frequency_class_reason'] = [x[1] for x in classes]
    by_atc, by_ingredient, by_brand, drug_atcs = (defaultdict(set) for _ in range(4))
    drug_names = dict(zip(names.stitch_flat_id, names.sider_name))
    for row in atcs.itertuples():
        by_atc[row.atc_code].add(row.stitch_flat_id)
        drug_atcs[row.stitch_flat_id].add(row.atc_code)
    for row in names.itertuples():
        by_ingredient[ingredient_key(row.sider_name)].add(row.stitch_flat_id)
        by_brand[normalize(row.sider_name)].add(row.stitch_flat_id)
    matches, candidates = [], []
    for product in products.to_dict('records'):
        pid, key, code = product['product_id'], product['normalized_ingredients'], product['atc_code']
        a = by_atc[code] if ATC.fullmatch(code) else set()
        g = by_ingredient[key] if key else set()
        b = by_brand[normalize(product['latin_name'])]
        alias_candidates = by_ingredient[aliases[key]] if key in aliases else set()
        concordant = a & g
        combination = '|' in key or bool(re.search(r'combin|vaccine|electrolyte|nutrition', product['generic_name_multiple'], re.I))
        status, selected, accepted, reason = 'Unmatched', '', 0, 'no_candidate'
        if len(concordant) == 1:
            status, selected, accepted, reason = 'Exact match', next(iter(concordant)), 1, 'full_ingredient_key_and_atc'
        elif len(concordant) > 1:
            status, reason = 'Ambiguous match', 'multiple_concordant_sider_entities'
        elif len(g) == 1 and not a:
            status, selected, accepted, reason = 'Probable match', next(iter(g)), 1, 'full_ingredient_key_only'
        elif g and a:
            status, reason = 'Ambiguous match', 'ingredient_atc_conflict'
        elif len(g) > 1:
            status, reason = 'Ambiguous match', 'multiple_ingredient_candidates'
        elif len(alias_candidates & a) == 1:
            status, selected, accepted, reason = 'Probable match', next(iter(alias_candidates & a)), 1, 'documented_ingredient_alias_and_atc'
        elif a or b:
            status = 'Probable match' if len(a | b) == 1 and not combination else 'Ambiguous match'
            reason = 'combination_or_descriptive_ingredient_requires_review' if combination else 'atc_or_brand_only_requires_review'
            if status == 'Probable match':
                selected = next(iter(a | b))
        matches.append({'product_id': pid, 'match_status': status, 'accepted': accepted,
                        'stitch_flat_id': selected, 'sider_name': drug_names.get(selected, ''),
                        'match_evidence': reason, 'candidate_count': len(a | g | b | alias_candidates),
                        'combination_or_complex': int(combination),
                        'formulation_validated': 0})
        for drug in sorted(a | g | b | alias_candidates):
            candidates.append({'product_id': pid, 'stitch_flat_id': drug, 'sider_name': drug_names.get(drug, ''),
                               'atc_agrees': int(drug in a), 'full_ingredient_key_agrees': int(drug in g),
                               'documented_alias_agrees': int(drug in alias_candidates),
                               'brand_agrees': int(drug in b), 'sider_atcs': '|'.join(sorted(drug_atcs[drug]))})
    matches = pd.DataFrame(matches)
    candidates = pd.DataFrame(candidates)
    with sqlite3.connect(intermediate / 'integration.sqlite') as db:
        for table, frame in [('products', products), ('drug_names', names), ('drug_atc', atcs),
                             ('side_effects_raw', se), ('frequencies_raw', frequencies),
                             ('indications_raw', indications), ('matches', matches), ('match_candidates', candidates)]:
            frame.to_sql(table, db, if_exists='replace', index=False)
        db.executescript('''
        CREATE INDEX IF NOT EXISTS freq_key ON frequencies_raw(stitch_flat_id, stitch_stereo_id, effect_umls_id, meddra_type);
        DROP TABLE IF EXISTS drug_effects;
        CREATE TABLE drug_effects AS
        SELECT stitch_flat_id, stitch_stereo_id, effect_umls_id, effect_name FROM side_effects_raw WHERE meddra_type='PT'
        UNION
        SELECT stitch_flat_id, stitch_stereo_id, effect_umls_id, effect_name FROM frequencies_raw WHERE meddra_type='PT';
        CREATE INDEX drug_effect_key ON drug_effects(stitch_flat_id, stitch_stereo_id, effect_umls_id);
        DROP VIEW IF EXISTS product_effects;
        CREATE VIEW product_effects AS
        SELECT p.product_id, p.latin_name, p.cyrillic_name, p.generic_name_multiple, p.atc_code,
        p.strength, p.pharmacy_form, p.ean_code, p.solution_number,
        m.match_status, m.match_evidence, m.formulation_validated,
        d.stitch_flat_id, d.stitch_stereo_id, n.sider_name, d.effect_umls_id, d.effect_name
        FROM products p JOIN matches m USING(product_id)
        JOIN drug_effects d ON d.stitch_flat_id=m.stitch_flat_id
        JOIN drug_names n ON n.stitch_flat_id=d.stitch_flat_id WHERE m.accepted=1;
        DROP TABLE IF EXISTS frequency_targets;
        CREATE TABLE frequency_targets AS
        SELECT f.stitch_flat_id, f.stitch_stereo_id, f.effect_umls_id,
        MIN(f.effect_name) effect_name, MIN(f.frequency_class) frequency_class,
        COUNT(*) observation_count
        FROM frequencies_raw f
        WHERE f.meddra_type='PT' AND f.placebo=''
        AND f.stitch_flat_id IN (SELECT stitch_flat_id FROM matches WHERE accepted=1)
        GROUP BY f.stitch_flat_id, f.stitch_stereo_id, f.effect_umls_id
        HAVING COUNT(DISTINCT f.frequency_class)=1 AND COUNT(f.frequency_class)=COUNT(*);
        ''')
        outputs = {}
        queries = {
            'product_matches.csv': 'SELECT p.*, m.match_status,m.accepted,m.stitch_flat_id,m.sider_name,m.match_evidence,m.candidate_count,m.combination_or_complex,m.formulation_validated FROM products p JOIN matches m USING(product_id)',
            'match_candidates.csv': 'SELECT * FROM match_candidates',
            'review_required.csv': 'SELECT p.*, m.match_status,m.match_evidence,m.stitch_flat_id,m.sider_name FROM products p JOIN matches m USING(product_id) WHERE m.accepted=0',
            'macedonian_side_effects.csv.gz': 'SELECT * FROM product_effects',
            'macedonian_frequency_observations.csv.gz': '''SELECT p.*, f.source_row frequency_source_row,
                f.label_umls_id, f.placebo, f.frequency_original, f.frequency_lower, f.frequency_upper,
                f.frequency_class, f.frequency_class_reason FROM product_effects p
                JOIN frequencies_raw f USING(stitch_flat_id, stitch_stereo_id, effect_umls_id)
                WHERE f.meddra_type='PT' ''',
            'frequency_targets.csv': 'SELECT * FROM frequency_targets ORDER BY stitch_flat_id,stitch_stereo_id,effect_umls_id',
            'macedonian_indications.csv.gz': '''SELECT m.product_id, i.* FROM matches m JOIN indications_raw i
                ON i.stitch_flat_id=m.stitch_flat_id WHERE m.accepted=1 AND i.meddra_type='PT' '''}
        for name, query in queries.items():
            outputs[name] = export_query(db, processed / name, query)
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert db.execute("SELECT COUNT(*) FROM matches WHERE accepted=1 AND match_status IN ('Ambiguous match','Unmatched')").fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM frequency_targets WHERE frequency_class NOT BETWEEN 1 AND 5').fetchone()[0] == 0
        summary = {'product_count': len(products), 'unique_active_ingredient_strings': products.generic_name_multiple.nunique(),
                   'unique_normalized_ingredient_sets': products.normalized_ingredients.nunique(),
                   'unique_atc_codes': products.atc_code.nunique(), 'sider_drug_count': names.stitch_flat_id.nunique(),
                   'match_status_counts': dict(Counter(matches.match_status)), 'accepted_products': int(matches.accepted.sum()),
                   'coverage_percent': round(100 * matches.accepted.sum() / len(products), 2),
                   'accepted_sider_drugs': matches.loc[matches.accepted == 1, 'stitch_flat_id'].nunique(),
                   'accepted_products_with_side_effects': db.execute('SELECT COUNT(DISTINCT product_id) FROM product_effects').fetchone()[0],
                   'outputs_rows': outputs, 'frequency_target_class_distribution': dict(db.execute('SELECT frequency_class,COUNT(*) FROM frequency_targets GROUP BY frequency_class')),
                   'raw_frequency_class_reasons': dict(Counter(frequencies.frequency_class_reason)),
                   'source_rows': {k: len(v) for k, v in [('side_effects', se), ('frequencies', frequencies), ('indications', indications)]},
                   'source_duplicate_rows': {k: int(v.drop(columns='source_row').duplicated().sum()) for k, v in [('side_effects', se), ('frequencies', frequencies), ('indications', indications)]},
                   'missing_fields': {k: int((products[k] == '').sum()) for k in products.columns},
                   'duplicate_product_rows': int(products.drop(columns=['product_id','source_csv_row']).duplicated().sum()),
                   'invalid_atc_codes': products.loc[~products.atc_code.str.fullmatch(ATC), 'code'].value_counts().to_dict(),
                   'extended_atc_prefix_disagreements': int(((products.extended_atc != '') & (products.extended_atc.str[:7] != products.atc_code)).sum())}
    (reports / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    (reports / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    build(parser.parse_args().root)
