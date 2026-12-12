"""Build the interaction-severity challenge release (see docs/challenge_spec.md).

Outputs under data/challenge/<version>/:
  public/   registry.csv, brand_to_drug.csv, drugs.csv, train.csv, test_input.jsonl, sample_submission.jsonl
  hidden/   test_labels.csv (never published)
  manifest.json with SHA-256 checksums, and reports/challenge_dataset_audit.json with leakage checks.

`none_documented` means no record in the downloaded reference source; it never means safe.
The build fails if any leakage or consistency check fails.
"""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_interaction_risk import listing_complete_drugs

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('none_documented', 'minor', 'moderate', 'major')
GRADED = {'Major': 'major', 'Moderate': 'moderate', 'Minor': 'minor'}
RANK = {'Minor': 1, 'Moderate': 2, 'Major': 3}
DEFAULTS = {'seed': 20261212, 'test_fraction': 0.2, 'public_fraction': 0.3, 'none_ratio': 1.0, 'min_train_degree': 3,
            'drug_scope': 'complete', 'max_shortcut_gain': 0.02}
SAFETY = ('none_documented means no interaction record was found in the reference source for this pair. '
          'It does not mean the combination is safe. Research use only; not for clinical decisions.')


def pair_key(a, b):
    return (a, b) if a < b else (b, a)


# ----------------------------------------------------------------------------- inputs
def eligible_brands(db):
    """Single-ingredient, systemic, completely mapped products whose DDInter entity has an unspecified route."""
    brands = pd.read_sql('''
        SELECT p.product_id AS brand_id, p.latin_name AS brand_latin, p.cyrillic_name AS brand_cyrillic,
               p.code AS atc_code, p.pharmacy_form AS pharmaceutical_form, p.strength,
               i.ddinter_id AS drug_id, d.drug_name, i.match_status, i.match_evidence
        FROM products p JOIN product_ingredients i USING(product_id) JOIN drugs d ON d.drug_id = i.ddinter_id
        WHERE p.mapping_coverage = 'Complete' AND p.route_context = 'systemic' AND p.component_count = 1
          AND i.accepted = 1 AND d.source_route = 'unspecified'
        ORDER BY p.product_id''', db)
    names = brands.groupby(brands.brand_latin.str.casefold()).drug_id.nunique()
    ambiguous = set(names[names > 1].index)
    brands['name_maps_to_one_drug'] = ~brands.brand_latin.str.casefold().isin(ambiguous)
    # A drug must be reachable by at least one unambiguous brand name to appear in brand-level test inputs.
    reachable = set(brands.loc[brands.name_maps_to_one_drug, 'drug_id'])
    return brands[brands.drug_id.isin(reachable)].reset_index(drop=True)


def drug_table(brands):
    atc = brands.groupby('drug_id').atc_code.agg(lambda s: '|'.join(sorted({c for c in s if c})))
    names = brands.groupby('drug_id').drug_name.first()
    counts = brands.groupby('drug_id').brand_id.nunique()
    return pd.DataFrame({'drug_id': names.index, 'drug_name': names.values, 'atc_codes': atc.reindex(names.index).values,
                         'brand_count': counts.reindex(names.index).values})


def labelled_pairs(pairs, drugs):
    """Graded pairs (max severity), documented-but-Unknown pairs, among eligible drugs."""
    eligible = set(drugs)
    pairs = pairs[pairs.drug_a_id.isin(eligible) & pairs.drug_b_id.isin(eligible) & (pairs.drug_a_id != pairs.drug_b_id)]
    documented = {pair_key(a, b) for a, b in zip(pairs.drug_a_id, pairs.drug_b_id)}
    graded = {}
    for a, b, severity in zip(pairs.drug_a_id, pairs.drug_b_id, pairs.severity):
        if severity in RANK:
            key = pair_key(a, b)
            if key not in graded or RANK[severity] > RANK[graded[key]]:
                graded[key] = severity
    unknown_only = documented - set(graded)
    rows = [{'drug_a_id': a, 'drug_b_id': b, 'severity': GRADED[s]} for (a, b), s in sorted(graded.items())]
    return pd.DataFrame(rows), documented, unknown_only


def none_candidates(drugs, documented, complete):
    covered = sorted(d for d in drugs if d in complete)
    return [(a, b) for i, a in enumerate(covered) for b in covered[i + 1:] if (a, b) not in documented]


# ----------------------------------------------------------------------------- split
def stratified_split(frame, fraction, rng):
    test_index = []
    for _, group in frame.groupby('severity'):
        take = int(round(len(group) * fraction))
        test_index.extend(rng.choice(group.index.to_numpy(), size=take, replace=False).tolist())
    is_test = frame.index.isin(test_index)
    return frame[~is_test].copy(), frame[is_test].copy()


def degrees(frame):
    return Counter(frame.drug_a_id) + Counter(frame.drug_b_id)


def repair_coverage(train, test, min_degree, rng, max_rounds=10_000):
    """Move test pairs with under-covered drugs to train, replacing them with same-class train pairs."""
    train, test = train.copy(), test.copy()
    for _ in range(max_rounds):
        degree = degrees(train)
        weak = test[(test.drug_a_id.map(degree).fillna(0) < min_degree) |
                    (test.drug_b_id.map(degree).fillna(0) < min_degree)]
        if weak.empty:
            return train, test
        row = weak.iloc[0]
        test = test.drop(index=row.name)
        train = pd.concat([train, row.to_frame().T])
        degree = degrees(train)
        donors = train[(train.severity == row.severity) &
                       (train.drug_a_id.map(degree) > min_degree) & (train.drug_b_id.map(degree) > min_degree) &
                       (train.index != row.name)]
        if not donors.empty:
            pick = donors.loc[rng.choice(donors.index.to_numpy())]
            train = train.drop(index=pick.name)
            test = pd.concat([test, pick.to_frame().T])
    raise RuntimeError('Coverage repair did not converge')


def sample_brands(test, brands, rng):
    pool = brands[brands.name_maps_to_one_drug].groupby('drug_id')
    choices = {drug: group.sort_values('brand_id')[['brand_id', 'brand_latin']].to_numpy() for drug, group in pool}
    picked_a, picked_b = [], []
    for a, b in zip(test.drug_a_id, test.drug_b_id):
        picked_a.append(choices[a][rng.integers(len(choices[a]))])
        picked_b.append(choices[b][rng.integers(len(choices[b]))])
    return picked_a, picked_b


# ----------------------------------------------------------------------------- audit
def macro_f1(truth, predicted):
    scores = []
    for cls in CLASSES:
        tp = sum(1 for t, p in zip(truth, predicted) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(truth, predicted) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(truth, predicted) if t == cls and p != cls)
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


def coverage_shortcut(test, complete):
    """Macro-F1 of predicting from download coverage alone vs the best constant prediction."""
    truth = list(test.severity)
    shortcut = ['none_documented' if a in complete and b in complete else 'moderate'
                for a, b in zip(test.drug_a_id, test.drug_b_id)]
    constant = max(macro_f1(truth, [cls] * len(truth)) for cls in CLASSES)
    return round(macro_f1(truth, shortcut), 4), round(constant, 4)


def audit(train, test, test_labels, test_inputs, brands, unknown_only, min_degree, complete=frozenset(), max_gain=0.02):
    brand_drug = dict(zip(brands.brand_id, brands.drug_id))
    train_keys = {pair_key(a, b) for a, b in zip(train.drug_a_id, train.drug_b_id)}
    test_keys = {pair_key(a, b) for a, b in zip(test.drug_a_id, test.drug_b_id)}
    mapped = {pair_key(brand_drug[r['brand_a_id']], brand_drug[r['brand_b_id']]) for r in test_inputs}
    degree = degrees(train)
    proportions = {}
    for cls in CLASSES:
        tr = float((train.severity == cls).mean())
        te = float((test.severity == cls).mean())
        proportions[cls] = {'train': round(tr, 4), 'test': round(te, 4), 'diff_pp': round(100 * abs(tr - te), 2)}
    test_drugs = set(test.drug_a_id) | set(test.drug_b_id)
    checks = {
        'no_test_pair_in_train': not (train_keys & test_keys),
        'no_overlap_after_brand_mapping': not (mapped & train_keys) and mapped == test_keys,
        'every_test_drug_in_train': test_drugs <= set(degree),
        f'every_test_drug_has_{min_degree}_train_pairs': all(degree[d] >= min_degree for d in test_drugs),
        'class_proportions_within_1pp': all(v['diff_pp'] <= 1.0 for v in proportions.values()),
        'unknown_pairs_absent': not ((train_keys | test_keys) & unknown_only),
        'no_duplicate_pairs': len(train_keys) == len(train) and len(test_keys) == len(test),
        'no_self_pairs': all(a != b for a, b in zip(train.drug_a_id, train.drug_b_id)),
        'test_inputs_have_no_ingredient_fields': all(set(r) == {'pair_id', 'drug_a', 'drug_b', 'brand_a_id', 'brand_b_id'}
                                                     for r in test_inputs),
        'pair_ids_unique': test_labels.pair_id.is_unique and len(test_labels) == len(test_inputs),
        'all_classes_in_test': set(test.severity) == set(CLASSES),
    }
    shortcut, constant = coverage_shortcut(test, complete)
    checks['coverage_shortcut_uninformative'] = shortcut <= constant + max_gain
    proportions['_coverage_shortcut_macro_f1'] = {'shortcut': shortcut, 'best_constant': constant}
    return checks, proportions


# ----------------------------------------------------------------------------- build
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root=ROOT, version='v1', **options):
    config = {**DEFAULTS, **{k: v for k, v in options.items() if v is not None}}
    rng = np.random.default_rng(config['seed'])
    db = sqlite3.connect((root / 'data/intermediate/medication_kg.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    brands = eligible_brands(db)
    db.close()
    drugs = drug_table(brands)
    pairs = pd.read_csv(root / 'data/processed/ddi_interactions.csv.gz', dtype=str, keep_default_na=False)
    observations = pd.read_csv(root / 'data/processed/ddi_interaction_observations.csv.gz', dtype=str,
                               usecols=['pair_id', 'source_file', 'DDInterID_A', 'DDInterID_B'])
    complete = listing_complete_drugs(observations)
    if config['drug_scope'] == 'complete':
        # Use only drugs whose download listing is complete, so coverage cannot separate none_documented from graded.
        brands = brands[brands.drug_id.isin(complete)].reset_index(drop=True)
        drugs = drug_table(brands)
    elif config['drug_scope'] != 'all':
        raise ValueError('drug_scope must be "complete" or "all"')
    graded, documented, unknown_only = labelled_pairs(pairs, drugs.drug_id)
    candidates = none_candidates(drugs.drug_id, documented, complete)
    n_none = min(len(candidates), int(round(config['none_ratio'] * len(graded))))
    chosen = rng.choice(len(candidates), size=n_none, replace=False)
    none = pd.DataFrame([{'drug_a_id': candidates[i][0], 'drug_b_id': candidates[i][1], 'severity': 'none_documented'}
                         for i in sorted(chosen)])
    dataset = pd.concat([graded, none], ignore_index=True)
    train, test = stratified_split(dataset, config['test_fraction'], rng)
    train, test = repair_coverage(train, test, config['min_train_degree'], rng)
    names = dict(zip(drugs.drug_id, drugs.drug_name))

    # test ids, random A/B order, leaderboard parts, brand-level inputs
    test = test.sample(frac=1.0, random_state=int(rng.integers(2**31))).reset_index(drop=True)
    swap = rng.random(len(test)) < 0.5
    test.loc[swap, ['drug_a_id', 'drug_b_id']] = test.loc[swap, ['drug_b_id', 'drug_a_id']].to_numpy()
    test['pair_id'] = [f'p{i:05d}' for i in range(1, len(test) + 1)]
    test['leaderboard'] = 'private'
    public_ids = []
    for _, group in test.groupby('severity'):
        public_ids += rng.choice(group.index.to_numpy(), size=int(round(len(group) * config['public_fraction'])),
                                 replace=False).tolist()
    test.loc[public_ids, 'leaderboard'] = 'public'
    brand_a, brand_b = sample_brands(test, brands, rng)
    inputs = [{'pair_id': pid, 'drug_a': a[1], 'drug_b': b[1], 'brand_a_id': a[0], 'brand_b_id': b[0]}
              for pid, a, b in zip(test.pair_id, brand_a, brand_b)]
    test_labels = test[['pair_id', 'severity', 'leaderboard']]

    train_out = train.copy()
    ordered = [pair_key(a, b) for a, b in zip(train_out.drug_a_id, train_out.drug_b_id)]
    train_out['drug_a_id'] = [k[0] for k in ordered]
    train_out['drug_b_id'] = [k[1] for k in ordered]
    train_out = train_out.sort_values(['drug_a_id', 'drug_b_id']).reset_index(drop=True)
    train_out['drug_a_name'] = train_out.drug_a_id.map(names)
    train_out['drug_b_name'] = train_out.drug_b_id.map(names)
    train_out = train_out[['drug_a_id', 'drug_b_id', 'drug_a_name', 'drug_b_name', 'severity']]

    checks, proportions = audit(train, test, test_labels, inputs, brands, unknown_only, config['min_train_degree'],
                                complete, config['max_shortcut_gain'])
    failed = [name for name, ok in checks.items() if not ok]

    out = root / 'data/challenge' / version
    public, hidden = out / 'public', out / 'hidden'
    public.mkdir(parents=True, exist_ok=True)
    hidden.mkdir(parents=True, exist_ok=True)
    brands[['brand_id', 'brand_latin', 'brand_cyrillic', 'atc_code', 'pharmaceutical_form', 'strength']].to_csv(
        public / 'registry.csv', index=False)
    brands[['brand_id', 'drug_id', 'drug_name', 'match_status', 'match_evidence']].to_csv(public / 'brand_to_drug.csv', index=False)
    drugs.to_csv(public / 'drugs.csv', index=False)
    train_out.to_csv(public / 'train.csv', index=False)
    with (public / 'test_input.jsonl').open('w', encoding='utf-8') as handle:
        for record in inputs:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    with (public / 'sample_submission.jsonl').open('w', encoding='utf-8') as handle:
        for record in inputs:
            handle.write(json.dumps({'pair_id': record['pair_id'], 'severity': 'moderate'}) + '\n')
    (public / 'README.txt').write_text(SAFETY + '\nSee docs/challenge_spec.md for task, formats and rules.\n')
    test_labels.to_csv(hidden / 'test_labels.csv', index=False)

    files = {}
    for path in sorted(out.rglob('*')):
        if path.is_file() and path.name != 'manifest.json':
            files[str(path.relative_to(out))] = {'bytes': path.stat().st_size, 'sha256': sha256(path),
                                                 'access': 'hidden' if 'hidden' in path.parts else 'public'}
    report = {
        'version': version, 'generated_at': datetime.now(timezone.utc).isoformat(), 'config': config,
        'safety_statement': SAFETY,
        'eligibility': {'brands': int(brands.brand_id.nunique()), 'drugs': len(drugs),
                        'brands_excluded_from_test_sampling_ambiguous_name': int((~brands.name_maps_to_one_drug).sum()),
                        'listing_complete_drugs': int(sum(d in complete for d in drugs.drug_id))},
        'labels': {'graded_pairs': len(graded), 'graded_by_class': graded.severity.value_counts().to_dict(),
                   'unknown_only_pairs_excluded': len(unknown_only), 'none_documented_candidates': len(candidates),
                   'none_documented_sampled': n_none},
        'split': {'train': len(train), 'test': len(test),
                  'train_by_class': train.severity.value_counts().to_dict(),
                  'test_by_class': test.severity.value_counts().to_dict(),
                  'test_public': int((test.leaderboard == 'public').sum()),
                  'test_private': int((test.leaderboard == 'private').sum()),
                  'test_drugs': len(set(test.drug_a_id) | set(test.drug_b_id)),
                  'proportions': proportions},
        'checks': checks, 'failed_checks': failed,
        'sources': {'labels': 'DDInter 2.0 bulk downloads (8 ATC-group files), CC BY-NC-SA 4.0',
                    'registry': 'Supplied North Macedonia register snapshot (licence pending)'},
        'files': files,
    }
    (out / 'manifest.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    (root / 'reports').mkdir(exist_ok=True)
    (root / 'reports/challenge_dataset_audit.json').write_text(json.dumps({k: v for k, v in report.items() if k != 'files'},
                                                                          indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in ('eligibility', 'labels', 'split', 'checks')}, indent=2))
    if failed:
        raise SystemExit(f'Audit failed: {failed}')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', default='v1')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--none-ratio', type=float, dest='none_ratio')
    parser.add_argument('--test-fraction', type=float, dest='test_fraction')
    parser.add_argument('--drug-scope', choices=['complete', 'all'], dest='drug_scope')
    args = parser.parse_args()
    build(version=args.version, seed=args.seed, none_ratio=args.none_ratio, test_fraction=args.test_fraction,
          drug_scope=args.drug_scope)
