"""Approximate drug-pair interaction risk from single-drug label side-effect profiles.

Research baseline only. Inputs:
  * OnSIDES v3.1.1 label adverse effects (CC BY 4.0): data/raw/onsides/onsides-v3.1.1.zip
  * DDInter 2.0 downloaded pairs (labels): data/processed/ddi_interactions.csv.gz
  * Registry mappings: data/intermediate/medication_kg.sqlite

Outputs a model-estimated *signal* per drug pair. It is not a documented interaction,
not a probability of harm and never a statement that a combination is safe.
"""
import argparse
import json
import math
import re
import sqlite3
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from scripts.risk_model import LogisticModel, assign_folds, auroc, average_precision, brier

ROOT = Path(__file__).resolve().parents[1]
ONSIDES_ZIP = ROOT / 'data/raw/onsides/onsides-v3.1.1.zip'
RXNAV_CACHE = ROOT / 'data/raw/rxnav/rxcui_exact_name.json'
RXNAV_URL = 'https://rxnav.nlm.nih.gov/REST/rxcui.json?name={name}&search=0'
SECTION_BITS = {'AR': 1, 'BW': 2, 'WP': 4}
SEVERITY_RANK = {'Major': 3, 'Moderate': 2, 'Minor': 1, 'Unknown': 0}
SUPPORT_THRESHOLD = 0.2  # effect counts for a drug if listed on >= 20% of its single-ingredient labels
FOLDS = 5
UNLABELED_PER_POSITIVE = 3
INTERPRETATION = ('Model-estimated signal from single-drug label side-effect profiles, trained against the '
                  'downloaded DDInter records. It is not a documented interaction, not a probability of harm, '
                  'and a low score never means a combination is safe.')


# ----------------------------------------------------------------------------- OnSIDES
def _csv(bundle, name, **kwargs):
    return pd.read_csv(bundle.open(f'csv/{name}'), dtype=str, keep_default_na=False, **kwargs)


def load_onsides(path=ONSIDES_ZIP, chunk_size=2_000_000):
    """Return (ingredients, label_ingredient, effects, meddra) using single-ingredient labels only.

    Combination-product labels are excluded because their effects cannot be attributed to one ingredient.
    """
    with zipfile.ZipFile(path) as bundle:
        ingredients = _csv(bundle, 'vocab_rxnorm_ingredient.csv')
        product_to_label = _csv(bundle, 'product_to_rxnorm.csv')
        ingredient_to_product = _csv(bundle, 'vocab_rxnorm_ingredient_to_product.csv')
        labels = _csv(bundle, 'product_label.csv')
        meddra = _csv(bundle, 'vocab_meddra_adverse_effect.csv')
        links = product_to_label.merge(ingredient_to_product, left_on='rxnorm_product_id', right_on='product_id')
        links = links[['label_id', 'ingredient_id']].drop_duplicates()
        per_label = links.groupby('label_id').ingredient_id.nunique()
        single = links[links.label_id.isin(per_label[per_label == 1].index)].copy()
        single['label_id'] = single.label_id.astype(int)
        single = single.merge(labels[['label_id', 'source']].astype({'label_id': int}), on='label_id', how='left')
        label_to_ingredient = dict(zip(single.label_id, single.ingredient_id))
        rows = []
        with bundle.open('csv/product_adverse_effect.csv') as handle:
            for chunk in pd.read_csv(handle, usecols=['product_label_id', 'label_section', 'effect_meddra_id'],
                                     dtype={'label_section': str}, chunksize=chunk_size):
                chunk = chunk.dropna(subset=['product_label_id', 'effect_meddra_id'])
                chunk = chunk[chunk.product_label_id.astype(int).isin(label_to_ingredient)]
                rows.append(pd.DataFrame({
                    'label_id': chunk.product_label_id.astype(int).to_numpy(),
                    'meddra_id': chunk.effect_meddra_id.astype(int).to_numpy(),
                    'bit': chunk.label_section.map(SECTION_BITS).fillna(0).astype(int).to_numpy()}))
    mentions = pd.concat(rows, ignore_index=True)
    mentions['ingredient_id'] = mentions.label_id.map(label_to_ingredient)
    for section, bit in SECTION_BITS.items():
        mentions[section] = (mentions.bit == bit).astype(np.int8)
    per_label_effect = mentions.groupby(['ingredient_id', 'label_id', 'meddra_id'])[list(SECTION_BITS)].max().reset_index()
    label_counts = single.groupby('ingredient_id').label_id.nunique()
    effects = per_label_effect.groupby(['ingredient_id', 'meddra_id']).agg(
        label_count=('label_id', 'size'), AR=('AR', 'max'), BW=('BW', 'max'), WP=('WP', 'max')).reset_index()
    effects['sections'] = sum(effects[section].astype(int) * bit for section, bit in SECTION_BITS.items())
    effects = effects.drop(columns=list(SECTION_BITS))
    effects['ingredient_label_count'] = effects.ingredient_id.map(label_counts)
    effects['support'] = effects.label_count / effects.ingredient_label_count
    names = dict(zip(meddra.meddra_id.astype(int), meddra.meddra_name))
    effects['meddra_name'] = effects.meddra_id.map(names)
    sources = single.groupby('ingredient_id').source.agg(lambda s: '|'.join(sorted(set(s))))
    ingredients = ingredients.assign(single_label_count=ingredients.rxnorm_id.map(label_counts).fillna(0).astype(int),
                                     label_sources=ingredients.rxnorm_id.map(sources).fillna(''))
    return ingredients, effects


# ----------------------------------------------------------------------------- identity mapping
def rxnav_exact(names, cache_path=RXNAV_CACHE, offline=False, pause=0.08):
    """Exact-name RxNorm lookups (search=0: no approximate matching), cached locally."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    session = None
    for name in names:
        key = name.casefold()
        if key in cache or offline:
            continue
        session = session or requests.Session()
        url = RXNAV_URL.format(name=quote(name))
        response = session.get(url, timeout=30)
        response.raise_for_status()
        cache[key] = {'query': name, 'url': url, 'rxcuis': response.json().get('idGroup', {}).get('rxnormId', []),
                      'retrieved_at': datetime.now(timezone.utc).isoformat()}
        time.sleep(pause)
    if not offline:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True) + '\n')
    return cache


def map_ddinter_to_onsides(drugs, ingredients, rxnav):
    """Map DDInter entities to OnSIDES RxNorm ingredients without fuzzy matching or salt stripping.

    1. Complete case-insensitive name equality with an OnSIDES ingredient name.
    2. Otherwise an NLM RxNav exact-name lookup returning exactly one RxCUI that is an OnSIDES ingredient.
    Route-specific DDInter variants (ophthalmic, topical, ...) are not mapped: label profiles are systemic mixes.
    Ingredients claimed by more than one DDInter entity are rejected as ambiguous.
    """
    by_name = defaultdict(list)
    for rxcui, name in zip(ingredients.rxnorm_id, ingredients.rxnorm_name):
        by_name[name.casefold()].append(rxcui)
    known = set(ingredients.rxnorm_id)
    rows = []
    for drug in drugs.itertuples():
        record = {'drug_id': drug.drug_id, 'drug_name': drug.drug_name, 'source_route': drug.source_route,
                  'rxnorm_id': '', 'method': '', 'evidence_url': '', 'accepted': 0, 'reason': ''}
        if drug.source_route != 'unspecified':
            record['reason'] = 'route_specific_variant_not_mapped'
        else:
            exact = by_name.get(drug.drug_name.casefold(), [])
            lookup = rxnav.get(drug.drug_name.casefold(), {})
            hits = [cui for cui in lookup.get('rxcuis', []) if cui in known]
            if len(exact) == 1:
                record.update(rxnorm_id=exact[0], method='exact_name', accepted=1)
            elif len(exact) > 1:
                record['reason'] = 'ambiguous_exact_name'
            elif len(lookup.get('rxcuis', [])) == 1 and len(hits) == 1:
                record.update(rxnorm_id=hits[0], method='rxnav_exact_name', evidence_url=lookup['url'], accepted=1)
            elif len(lookup.get('rxcuis', [])) > 1:
                record['reason'] = 'ambiguous_rxnav_result'
            else:
                record['reason'] = 'no_onsides_ingredient'
        rows.append(record)
    mapping = pd.DataFrame(rows)
    claimed = mapping[mapping.accepted == 1].groupby('rxnorm_id').drug_id.nunique()
    duplicated = set(claimed[claimed > 1].index)
    clash = mapping.rxnorm_id.isin(duplicated) & (mapping.accepted == 1)
    mapping.loc[clash, ['accepted', 'reason']] = [0, 'ingredient_claimed_by_multiple_ddinter_ids']
    return mapping


# ----------------------------------------------------------------------------- features
def load_categories(path=ROOT / 'config/risk_categories.json'):
    config = json.loads(path.read_text())
    return {name: [p.casefold() for p in item['patterns']] for name, item in config['categories'].items()}


class DrugFeatures:
    """Drug-level matrices; pair features are read from drug x drug products."""

    def __init__(self, drug_ids, rxnorm_for_drug, effects, categories, threshold=SUPPORT_THRESHOLD):
        self.drug_ids = list(drug_ids)
        self.index = {drug: i for i, drug in enumerate(self.drug_ids)}
        rx_index = {rxnorm_for_drug[drug]: i for i, drug in enumerate(self.drug_ids)}
        kept = effects[effects.ingredient_id.isin(rx_index) & (effects.support >= threshold)].copy()
        effect_ids = sorted(kept.meddra_id.unique())
        self.effect_index = {e: j for j, e in enumerate(effect_ids)}
        self.effect_names = dict(zip(kept.meddra_id, kept.meddra_name))
        n, m = len(self.drug_ids), len(effect_ids)
        rows = kept.ingredient_id.map(rx_index).to_numpy()
        cols = kept.meddra_id.map(self.effect_index).to_numpy()
        self.binary = np.zeros((n, m), dtype=np.float32)
        self.support = np.zeros((n, m), dtype=np.float32)
        self.boxed = np.zeros((n, m), dtype=np.float32)
        self.warning = np.zeros((n, m), dtype=np.float32)
        self.binary[rows, cols] = 1
        self.support[rows, cols] = kept.support.to_numpy()
        self.boxed[rows, cols] = (kept.sections.to_numpy() & SECTION_BITS['BW']) > 0
        self.warning[rows, cols] = (kept.sections.to_numpy() & SECTION_BITS['WP']) > 0
        self.category_names = list(categories)
        self.category = np.zeros((n, len(categories)), dtype=np.float32)
        self.category_effects = {}
        names = pd.Series({e: str(self.effect_names.get(e, '')).casefold() for e in effect_ids})
        for k, (name, patterns) in enumerate(categories.items()):
            regex = '|'.join(re.escape(p) for p in patterns)
            matched = [self.effect_index[e] for e in names[names.str.contains(regex, regex=True)].index]
            self.category_effects[name] = matched
            if matched:
                self.category[:, k] = self.support[:, matched].max(axis=1)
        self.effect_count = self.binary.sum(axis=1)
        self._pairwise()

    def _pairwise(self):
        b = self.binary
        self.shared = b @ b.T
        union = self.effect_count[:, None] + self.effect_count[None, :] - self.shared
        self.jaccard = np.divide(self.shared, union, out=np.zeros_like(self.shared), where=union > 0)
        norms = np.linalg.norm(self.support, axis=1)
        dot = self.support @ self.support.T
        denom = norms[:, None] * norms[None, :]
        self.cosine = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
        self.shared_boxed = self.boxed @ self.boxed.T
        self.shared_warning = self.warning @ self.warning.T

    def feature_names(self, group='full'):
        size = ['log_effects_sum', 'log_effects_absdiff']
        similarity = ['jaccard', 'cosine', 'log_shared_boxed', 'log_shared_warning']
        categories = [f'both_{name}' for name in self.category_names]
        return {'size_only': size, 'similarity': similarity, 'categories': categories,
                'similarity_categories': similarity + categories, 'full': size + similarity + categories}[group]

    def pair_matrix(self, first, second):
        """Return the full feature matrix (columns = feature_names('full')) for index arrays."""
        i = np.asarray(first)
        j = np.asarray(second)
        ci, cj = self.effect_count[i], self.effect_count[j]
        columns = [np.log1p(ci) + np.log1p(cj), np.abs(np.log1p(ci) - np.log1p(cj)),
                   self.jaccard[i, j], self.cosine[i, j], np.log1p(self.shared_boxed[i, j]),
                   np.log1p(self.shared_warning[i, j])]
        both = np.minimum(self.category[i], self.category[j])
        return np.column_stack(columns + [both[:, k] for k in range(both.shape[1])]).astype(float)

    def shared_categories(self, i, j):
        return [name for k, name in enumerate(self.category_names)
                if self.category[i, k] > 0 and self.category[j, k] > 0]


def select(matrix, names, group, features):
    full = features.feature_names('full')
    return matrix[:, [full.index(name) for name in features.feature_names(group)]]


# ----------------------------------------------------------------------------- labels / universe
def listing_complete_drugs(observations):
    """DDInter drugs whose every downloaded pair appears in one ATC-group file.

    Heuristic for 'this drug's own group file was downloaded', so its absent pairs are less likely
    to be missing only because of download coverage. Absent pairs remain unknown, never negative.
    """
    long = pd.concat([observations[['pair_id', 'source_file']].assign(drug=observations.DDInterID_A),
                      observations[['pair_id', 'source_file']].assign(drug=observations.DDInterID_B)])
    total = long.groupby('drug').pair_id.nunique()
    per_file = long.groupby(['drug', 'source_file']).pair_id.nunique().reset_index()
    per_file['total'] = per_file.drug.map(total)
    return set(per_file.loc[per_file.pair_id == per_file.total, 'drug'])


def documented_pairs(pairs, featured):
    rank = pairs.assign(rank=pairs.severity.map(SEVERITY_RANK).fillna(0))
    rank = rank[rank.drug_a_id.isin(featured) & rank.drug_b_id.isin(featured) & (rank.drug_a_id != rank.drug_b_id)]
    best = rank.sort_values('rank', ascending=False).drop_duplicates('pair_id')
    return {(a, b) if a < b else (b, a): severity for a, b, severity in zip(best.drug_a_id, best.drug_b_id, best.severity)}


def universe(features, complete, documented):
    """All unordered featured pairs where at least one drug has a complete download listing."""
    ids = features.drug_ids
    n = len(ids)
    i, j = np.triu_indices(n, k=1)
    covered = np.array([drug in complete for drug in ids])
    keep = covered[i] | covered[j]
    i, j = i[keep], j[keep]
    keys = [(ids[a], ids[b]) if ids[a] < ids[b] else (ids[b], ids[a]) for a, b in zip(i, j)]
    severity = np.array([documented.get(key, '') for key in keys], dtype=object)
    return i, j, severity


# ----------------------------------------------------------------------------- evaluation
GROUPS = ('size_only', 'similarity', 'categories', 'similarity_categories', 'full')


def evaluate(features, i, j, y, fold_of, groups=GROUPS, subsample=None, seed=7):
    """Drug-disjoint cross-validation. Train on pairs with both drugs outside the test fold.

    Reports 'one_new' (exactly one test-fold drug) and 'both_new' (both drugs unseen) pairs.
    """
    full = features.pair_matrix(i, j)
    folds_i = np.array([fold_of[features.drug_ids[a]] for a in i])
    folds_j = np.array([fold_of[features.drug_ids[b]] for b in j])
    rng = np.random.default_rng(seed)
    results = {group: defaultdict(list) for group in groups}
    for fold in range(FOLDS):
        in_i, in_j = folds_i == fold, folds_j == fold
        train = ~in_i & ~in_j
        tests = {'one_new': in_i ^ in_j, 'both_new': in_i & in_j}
        train_index = np.flatnonzero(train)
        if subsample:
            positives = train_index[y[train_index] == 1]
            negatives = train_index[y[train_index] == 0]
            take = min(len(negatives), subsample * len(positives))
            train_index = np.concatenate([positives, rng.choice(negatives, take, replace=False)])
        for group in groups:
            columns = [features.feature_names('full').index(name) for name in features.feature_names(group)]
            model = LogisticModel(l2=1.0).fit(full[train_index][:, columns], y[train_index])
            for split, mask in tests.items():
                if not mask.any() or y[mask].min() == y[mask].max():
                    continue
                score = model.decision_function(full[mask][:, columns])
                results[group][f'{split}_auroc'].append(auroc(y[mask], score))
                results[group][f'{split}_average_precision'].append(average_precision(y[mask], score))
                results[group][f'{split}_base_rate'].append(float(y[mask].mean()))
                results[group][f'{split}_pairs'].append(int(mask.sum()))
    summary = {}
    for group, metrics in results.items():
        summary[group] = {}
        for metric, values in metrics.items():
            if metric.endswith('_pairs'):
                summary[group][metric] = int(np.sum(values))
            else:
                summary[group][metric] = {'mean': round(float(np.mean(values)), 4), 'sd': round(float(np.std(values)), 4)}
    return summary


# ----------------------------------------------------------------------------- build
def build(root=ROOT, offline=False):
    started = time.time()
    kg = sqlite3.connect((root / 'data/intermediate/medication_kg.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    drugs = pd.read_sql('SELECT drug_id, drug_name, source_route FROM drugs', kg)
    registry_drugs = set(pd.read_sql('SELECT DISTINCT ddinter_id FROM product_ingredients WHERE accepted=1', kg).ddinter_id)
    registry_names = pd.read_sql('''SELECT ddinter_id, COUNT(DISTINCT product_id) AS product_count FROM product_ingredients
                                    WHERE accepted=1 GROUP BY ddinter_id''', kg)
    kg.close()
    ingredients, effects = load_onsides(root / 'data/raw/onsides/onsides-v3.1.1.zip')
    print(f'OnSIDES: {len(effects):,} ingredient/effect rows from single-ingredient labels', flush=True)
    exact_names = set(ingredients.rxnorm_name.str.casefold())
    pending = [name for name, route in zip(drugs.drug_name, drugs.source_route)
               if route == 'unspecified' and name.casefold() not in exact_names]
    rxnav = rxnav_exact(pending, root / 'data/raw/rxnav/rxcui_exact_name.json', offline=offline)
    mapping = map_ddinter_to_onsides(drugs, ingredients, rxnav)
    with_labels = set(ingredients.loc[ingredients.single_label_count > 0, 'rxnorm_id'])
    no_labels = (mapping.accepted == 1) & ~mapping.rxnorm_id.isin(with_labels)
    mapping.loc[no_labels, ['accepted', 'reason']] = [0, 'no_single_ingredient_onsides_labels']
    accepted = mapping[mapping.accepted == 1]
    rx_for = dict(zip(accepted.drug_id, accepted.rxnorm_id))
    categories = load_categories(root / 'config/risk_categories.json')
    features = DrugFeatures(sorted(rx_for), rx_for, effects, categories)
    featured = set(features.drug_ids)
    print(f'Mapped {len(featured)} DDInter drugs to OnSIDES profiles', flush=True)

    pairs = pd.read_csv(root / 'data/processed/ddi_interactions.csv.gz', dtype=str, keep_default_na=False)
    observations = pd.read_csv(root / 'data/processed/ddi_interaction_observations.csv.gz', dtype=str,
                               usecols=['pair_id', 'source_file', 'DDInterID_A', 'DDInterID_B'])
    complete = listing_complete_drugs(observations)
    documented = documented_pairs(pairs, featured)
    i, j, severity = universe(features, complete, documented)
    y_any = (severity != '').astype(int)
    fold_of = assign_folds(features.drug_ids, FOLDS)
    print(f'Universe: {len(i):,} pairs, {int(y_any.sum()):,} documented', flush=True)
    presence_eval = evaluate(features, i, j, y_any, fold_of, subsample=UNLABELED_PER_POSITIVE)

    graded = np.isin(severity, ['Major', 'Moderate', 'Minor'])
    severity_index = np.flatnonzero(graded)
    y_major = (severity[severity_index] == 'Major').astype(int)
    severity_eval = evaluate(features, i[severity_index], j[severity_index], y_major, fold_of)

    # final models on all available pairs
    full_matrix = features.pair_matrix(i, j)
    rng = np.random.default_rng(11)
    positives = np.flatnonzero(y_any == 1)
    negatives = np.flatnonzero(y_any == 0)
    train = np.concatenate([positives, rng.choice(negatives, min(len(negatives), UNLABELED_PER_POSITIVE * len(positives)),
                                                  replace=False)])
    presence_model = LogisticModel(l2=1.0).fit(full_matrix[train], y_any[train])
    severity_model = LogisticModel(l2=1.0).fit(full_matrix[severity_index], y_major)
    names = features.feature_names('full')

    # score every pair among registry-mapped drugs that have profiles
    registry_featured = [d for d in features.drug_ids if d in registry_drugs]
    ri, rj = np.triu_indices(len(registry_featured), k=1)
    gi = np.array([features.index[registry_featured[a]] for a in ri], dtype=int)
    gj = np.array([features.index[registry_featured[b]] for b in rj], dtype=int)
    matrix = features.pair_matrix(gi, gj)
    signal = presence_model.predict_proba(matrix)
    major = severity_model.predict_proba(matrix)
    contributions = presence_model.contributions(matrix)
    percentile = pd.Series(signal).rank(pct=True).to_numpy()
    drug_name = dict(zip(drugs.drug_id, drugs.drug_name))
    product_count = dict(zip(registry_names.ddinter_id, registry_names.product_count))
    rows = []
    for k, (a, b) in enumerate(zip(gi, gj)):
        da, db = features.drug_ids[a], features.drug_ids[b]
        if da > db:
            da, db, a, b = db, da, b, a
        top = np.argsort(-contributions[k])[:3]
        rows.append({
            'pair_id': f'{da}|{db}', 'drug_a_id': da, 'drug_a_name': drug_name[da], 'drug_b_id': db,
            'drug_b_name': drug_name[db],
            'documented_in_download': (da, db) in documented, 'source_severity': documented.get((da, db), ''),
            'drug_a_listing_complete': da in complete, 'drug_b_listing_complete': db in complete,
            'interaction_signal': round(float(signal[k]), 4), 'signal_percentile': round(float(percentile[k]), 4),
            'major_if_interacting': round(float(major[k]), 4),
            'shared_risk_categories': '|'.join(features.shared_categories(a, b)),
            'shared_effects': int(features.shared[a, b]), 'jaccard': round(float(features.jaccard[a, b]), 4),
            'top_signal_features': '|'.join(f'{names[t]}:{contributions[k, t]:+.2f}' for t in top if contributions[k, t] > 0),
            'drug_a_registry_products': int(product_count.get(da, 0)), 'drug_b_registry_products': int(product_count.get(db, 0)),
            'interpretation': 'model_signal_not_documented_interaction'})
    scored = pd.DataFrame(rows).sort_values(['documented_in_download', 'interaction_signal'], ascending=[True, False])

    # persist
    out_db = root / 'data/intermediate/interaction_risk.sqlite'
    out_db.unlink(missing_ok=True)
    profiles = effects[effects.ingredient_id.isin(set(rx_for.values()))]
    with sqlite3.connect(out_db) as db:
        mapping.to_sql('onsides_mapping', db, index=False)
        profiles.to_sql('onsides_ingredient_effects', db, index=False)
        scored.to_sql('registry_pair_signals', db, index=False)
        db.execute('CREATE INDEX signal_pair ON registry_pair_signals(drug_a_id, drug_b_id)')
        pd.DataFrame({'feature': names, 'presence_coef': presence_model.coef_, 'major_coef': severity_model.coef_}
                     ).to_sql('model_coefficients', db, index=False)
    processed = root / 'data/processed'
    scored.to_csv(processed / 'interaction_risk_registry_pairs.csv.gz', index=False)
    scored[~scored.documented_in_download].head(1000).to_csv(root / 'data/previews/interaction_risk_undocumented_top.csv', index=False)
    mapping.to_csv(processed / 'onsides_ddinter_mapping.csv', index=False)

    summary = {
        'generated_at': datetime.now(timezone.utc).isoformat(), 'interpretation': INTERPRETATION,
        'sources': {'onsides': 'OnSIDES v3.1.1 (CC BY 4.0), single-ingredient labels only',
                    'labels': 'DDInter 2.0 downloaded pairs (CC BY-NC-SA 4.0); absent pairs are unlabeled, not negative',
                    'identity': 'exact name or NLM RxNav exact-name (search=0) lookup'},
        'support_threshold': SUPPORT_THRESHOLD,
        'mapping': {'ddinter_drugs': len(mapping), 'accepted': int(mapping.accepted.sum()),
                    'by_method': mapping[mapping.accepted == 1].method.value_counts().to_dict(),
                    'rejected_reasons': mapping[mapping.accepted == 0].reason.value_counts().to_dict(),
                    'registry_mapped_ddinter_drugs': len(registry_drugs),
                    'registry_drugs_with_profiles': len(registry_featured)},
        'profiles': {'drugs': len(features.drug_ids), 'effect_terms': len(features.effect_index),
                     'median_effects_per_drug': float(np.median(features.effect_count)),
                     'category_drug_counts': {name: int((features.category[:, k] > 0).sum())
                                              for k, name in enumerate(features.category_names)}},
        'universe': {'pairs': int(len(i)), 'documented': int(y_any.sum()),
                     'listing_complete_drugs_featured': int(sum(d in complete for d in features.drug_ids)),
                     'severity_counts': pd.Series(severity[severity != '']).value_counts().to_dict()},
        'evaluation': {'design': f'{FOLDS}-fold drug-disjoint CV by ingredient; train on pairs with both drugs outside '
                                 'the test fold; unlabeled pairs subsampled 3:1 in training only',
                       'documented_interaction': presence_eval, 'major_vs_moderate_minor': severity_eval},
        'coefficients': {'documented_interaction': dict(zip(names, np.round(presence_model.coef_, 4).tolist())),
                         'major_vs_moderate_minor': dict(zip(names, np.round(severity_model.coef_, 4).tolist()))},
        'registry_scored_pairs': {'pairs': len(scored), 'documented': int(scored.documented_in_download.sum()),
                                  'undocumented': int((~scored.documented_in_download).sum())},
        'runtime_seconds': round(time.time() - started, 1),
    }
    (root / 'reports/interaction_risk_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (root / 'reports/interaction_risk_report.md').write_text(render_report(summary, scored))
    print(json.dumps({k: summary[k] for k in ('mapping', 'universe', 'registry_scored_pairs')}, indent=2))
    print(json.dumps(summary['evaluation'], indent=1))
    return summary


def _fmt(metric):
    return f"{metric['mean']:.3f} ± {metric['sd']:.3f}" if isinstance(metric, dict) else str(metric)


def render_report(summary, scored):
    lines = ['# Interaction-risk baseline from label side-effect profiles', '', f"> {summary['interpretation']}", '',
             '## Data', '',
             f"- Profiles: OnSIDES v3.1.1 single-ingredient labels; effect kept when listed on ≥{int(SUPPORT_THRESHOLD * 100)}% "
             f"of a drug's labels. {summary['profiles']['drugs']} DDInter drugs mapped "
             f"({summary['mapping']['by_method']}); {summary['mapping']['registry_drugs_with_profiles']} of "
             f"{summary['mapping']['registry_mapped_ddinter_drugs']} registry-mapped DDInter drugs have profiles.",
             f"- Universe: {summary['universe']['pairs']:,} featured pairs where at least one drug has a complete download "
             f"listing; {summary['universe']['documented']:,} are documented in the DDInter download.",
             '- Absent pairs are unlabeled (unknown), not negatives. Probabilities are therefore relative signals.', '',
             '## Drug-disjoint evaluation', '']
    for task, title in (('documented_interaction', 'Documented interaction vs unlabeled'),
                        ('major_vs_moderate_minor', 'Major vs Moderate/Minor (documented, graded pairs)')):
        lines += [f'### {title}', '', '| Features | AUROC one-new | AP one-new | AUROC both-new | AP both-new | base rate (one-new) |',
                  '| --- | --- | --- | --- | --- | --- |']
        for group, metrics in summary['evaluation'][task].items():
            lines.append(f"| {group} | {_fmt(metrics.get('one_new_auroc', '—'))} | {_fmt(metrics.get('one_new_average_precision', '—'))} | "
                         f"{_fmt(metrics.get('both_new_auroc', '—'))} | {_fmt(metrics.get('both_new_average_precision', '—'))} | "
                         f"{_fmt(metrics.get('one_new_base_rate', '—'))} |")
        lines.append('')
    lines += ['`size_only` uses only profile sizes (a popularity/label-length baseline). Gains of other feature sets over it '
              'indicate signal from shared side effects rather than from how well-documented a drug is.', '',
              '## Registry pairs', '',
              f"{summary['registry_scored_pairs']['pairs']:,} pairs among registry-mapped drugs were scored "
              f"({summary['registry_scored_pairs']['undocumented']:,} without a downloaded DDInter record). "
              'Top undocumented signals (review candidates only):', '',
              '| Pair | Signal | Percentile | Shared risk categories |', '| --- | --- | --- | --- |']
    top = scored[~scored.documented_in_download].head(15)
    for row in top.itertuples():
        lines.append(f'| {row.drug_a_name} + {row.drug_b_name} | {row.interaction_signal:.3f} | {row.signal_percentile:.3f} | '
                     f'{row.shared_risk_categories.replace("|", ", ") or "—"} |')
    lines += ['', '## Limitations', '',
              '- Single-drug label effects cannot capture pharmacokinetic mechanisms (enzyme/transporter effects).',
              '- DDInter labels are incomplete downloads with many Unknown severities; no true negatives exist.',
              '- Label effect lists reflect labelling practice and population, not dose, route or patient factors.',
              '- Route-specific DDInter variants and combination-only ingredients have no profile.',
              '- Results require expert review before any clinical interpretation and never establish safety.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Use only the cached RxNav lookups')
    build(offline=parser.parse_args().offline)
